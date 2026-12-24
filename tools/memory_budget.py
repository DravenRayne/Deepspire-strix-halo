#!/usr/bin/env python3
"""DeepRiver memory budget from real model metadata and live host memory.

Computes, before anything is loaded, what a run needs:

  device-resident dense weights + routers + compressed KV (full context)
  + prefill/score workspaces + 16K wide-prefill scratch + optional DSpark
  + optional vision + optional LoRA adapter factors + Engram staging
  + 256 MiB Engram row cache + host overhead + RAM prompt cache + host headroom

and what is left for the streamed expert cache. Two independent ceilings are
applied and the smaller wins:

  * host:  MemAvailable - (our fixed allocations) - headroom
  * GTT:   gtt_total - foreign GPU use - (our device allocations) - reserve

MemAvailable already accounts for reclaimable page cache and for other
processes' memory, so only our own non-reclaimable allocations are subtracted
from it. GTT is a separate hardware ceiling on GPU-mapped buffers; foreign use
is subtracted there once, not twice.

The Engram table is never resident: it stays on NVMe and is read row by row.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_inspect import inspect  # noqa: E402

GIB = 1024 ** 3
MIB = 1024 ** 2

# Engine constants (mirrored from runtime/). Keep in sync with the C++ side.
N_LAYER = 40
N_EMBD = 5120
N_HEAD = 64
N_HEAD_DIM = 512
N_EXPERT = 384
N_INDEXER_HEAD = 32
N_INDEXER_HEAD_DIM = 128
KV_SOURCE_LAYERS = (2, 8, 14, 20)
INDEX_SOURCE_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
CANDIDATE_SOURCE_LAYER = 20
N_VOCAB = 129280
N_HC = 4
N_ENGRAM_LAYER = 2
N_ENGRAM_COLS = 24
N_ENGRAM_HEAD_DIM = 256
ENGRAM_IN = N_ENGRAM_COLS * N_ENGRAM_HEAD_DIM
WAVE_RING = 16
WAVE_MAX_ROWS = 128
# Pinned host staging (v41_decode.cpp): two Engram buffer sets (current and
# lookahead) for each of the two Engram layers, plus the embedding/one-hot
# pre-mix buffer, the wave ring and the routed-expert prediction table.
PINNED_EMBD_FLOATS = N_EMBD + N_HC

# FP4 compressed KV rows (v41_decode.cpp): code + scale bytes.
COMP_ROW_BYTES = N_HEAD_DIM // 2 + N_HEAD_DIM // 16          # 288
INDEX_ROW_BYTES = N_INDEXER_HEAD_DIM // 2 + N_INDEXER_HEAD_DIM // 32  # 68

# Device-side fixed costs that are not derived from a tensor file.
GTT_RESERVE_GIB = 2.0        # keep GPU allocations away from the hard limit
HOST_OVERHEAD_GIB = 1.0      # process, tokenizer, queues, page tables
ENGRAM_ROW_CACHE_GIB = 0.25  # EngramRowCache: 256 MiB host row cache (engram_row_cache.h)
# Expert store stage rows (runtime/expert_store.cpp / store.hpp defaults).
DEMAND_STAGE_ROWS = 64
PREFETCH_STAGE_ROWS = 96
DEMAND_STAGE_MIN = 8
PREFETCH_STAGE_MIN = 8
STAGE_ROWS_MAX = 512
# Continuation RAM-cache backing (continuation_adapter.cpp).
CONT_BACKING_PAGE = 65536
CONT_BACKING_META = 1024
CONT_BACKING_HEADER = 4096
CONT_BACKING_RESERVE = 4 * MIB
CONT_CHUNK_ROWS = 2048
RAM_FLOOR_BYTES = 1 * GIB
# DSpark upload widens every F16 tensor except the Markov tables; W2 F16/BF16
# with the shipped shape is quantized to Q4_M256.
DSPARK_MARKOV_RANK = 256
DSPARK_Q2S64_BLOCK_BYTES = 72
# Wide prefill extra scratch beyond the narrow 2048-row batch: upstream maps
# up to 16,384 rows on demand (v41_decode.cpp: ~9,358 MiB at 32K context,
# ~9,406 MiB at 256K, ~9,574 MiB at 1M). Reserve the worst case so a long
# prompt does not take it out of RuntimeAdmission headroom.
WIDE_PREFILL_SCRATCH_GIB = 9.5
# Aliased bounded wide prefill layout (DS41_WIDE_SPLIT=1, 13 patches): the wide
# rows are VMM-mapped on demand (2.08 GiB measured at the 9216-row cap, 0.297
# MiB/extra row) and WidePrefill::Acquire maps only within live available memory
# without releasing the cache; the static planner keeps a small margin (0.5 GiB
# at 9216 rows) so the cache grant stays at the ~88 GiB baseline.
SPLIT_WIDE_PREFILL_SCRATCH_GIB = 0.5
WIDE_PREFILL_BATCH = 16384
# EXL3 routed-expert scratch and runtime headroom, mirrored from v41_decode.cpp
# and expert_store.cpp/runner.cpp. 6 route slots per token row; the engine
# chunks prefill rows at min(DS41_EXL3_CHUNK_ROWS,
# max(prefill_batch, wide_prefill_cap when DS41_WIDE_SPLIT=1)), with both F32
# partial buffers at least 20 split rows of the up projection.
EXL3_CHUNK_ROWS = 9216
EXL3_MIN_CHUNK_ROWS = 16
EXL3_N_FF = 2304
EXL3_ROUTE_SLOTS = 6
EXL3_MIN_UP_SPLIT_ROWS = 20
# Multi-row verify/multi-row bucket tables (Activation scratch, S6).
EXL3_GROUP_SLOTS = 384
EXL3_BUCKET_BYTES = 48
EXL3_BUCKET_SCRATCH_BYTES = EXL3_GROUP_SLOTS * EXL3_BUCKET_BYTES + 4
# S7 grouped WMMA prefill task buckets (16 B) and packed-row order (4 B),
# sized for the chunk's slots just like the xh/part buffers.
EXL3_WMMA_BUCKET_BYTES = 16
EXL3_GROUP_ORDER_BYTES = 4
# serving expert-cache headroom (runner.cpp kExl3ExpertHeadroomBytes); the
# non-serving FitExpertCache path reserves 3 GiB (expert_store.cpp
# kExl3Reserve) because it sizes the cache before the decoder allocates the
# EXL3 scratch, which this planner counts separately for the serving lane.
EXL3_RUNTIME_HEADROOM_GIB = 1.0
# extra margin before mapping a wide prefill pass (runner.cpp
# kExl3WidePrefillMarginBytes).
EXL3_WIDE_PREFILL_MARGIN_GIB = 0.5
# Runtime-pinned EXL3 sidecar geometry/checkpoint identity (runtime/exl3_manifest.h).
EXL3_EXPECTED_GEOMETRY = {
    "layers": N_LAYER,
    "experts": N_EXPERT,
    "hidden": N_EMBD,
    "inter": 2304,
}
EXL3_EXPECTED_FINGERPRINT = (
    "a889b310042153ea540ad4b1a5a6f3376a2f5b33574ee9716aa453b38ad1d368"
)
VISION_SCRATCH_GIB = 0.5     # encoder activations up to 1024 image tokens
DSPARK_EXTRA_GIB = 0.5       # draft head (Q2) + per-batch verification scratch
LORA_SCRATCH_GIB = 0.008     # 8 MiB margin over 16-byte aligned factors


def compress_ratio(layer: int) -> int:
    if layer < 2:
        return 0
    return 2 if layer < CANDIDATE_SOURCE_LAYER else 1


def kv_bytes_per_token() -> int:
    # v41_decode.cpp allocates both the compressed KV rows and the index rows
    # only inside the KV-source branch (ds41_layer_is_kv_source), which is
    # KV_SOURCE_LAYERS (a subset of INDEX_SOURCE_LAYERS).
    total = 0
    for layer in KV_SOURCE_LAYERS:
        ratio = compress_ratio(layer)
        total += (COMP_ROW_BYTES + INDEX_ROW_BYTES) // ratio
    return total


PROFILES = {
    # name: (minimum host headroom GiB, proposed expert cache cap GiB or None)
    # A cap is a ceiling, never an allocation: the real cache is the smaller of
    # the host and GTT budgets, and of the cap. "maximum" has no cap.
    "safe": (16.0, 32.0),
    "balanced": (8.0, 64.0),
    "performance": (6.0, 85.0),
    "maximum": (4.0, None),
    # Workspace launches run under RuntimeAdmission, which keeps
    # max(8 GiB, 8% of RAM) beyond the engine's footprint. The workspace
    # profile keeps 12% of RAM (at least 12 GiB) so the same live memory
    # calculation always fits that admission reserve; the cache still scales
    # with context and with live MemAvailable.
    "workspace": (12.0, None),
}


def meminfo() -> dict:
    values = {}
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts:
                values[key] = int(parts[0]) * 1024  # kB -> bytes
    return values


def gtt() -> tuple[int, int] | tuple[None, None]:
    for total_path in glob.glob("/sys/class/drm/card*/device/mem_info_gtt_total"):
        device = os.path.dirname(total_path)
        try:
            with open(total_path, encoding="ascii") as f:
                total = int(f.read().strip())
            with open(os.path.join(device, "mem_info_gtt_used"), encoding="ascii") as f:
                used = int(f.read().strip())
            return total, used
        except OSError:
            continue
    return None, None


def first_shard(model_root: str) -> str:
    candidates = [f for f in sorted(os.listdir(model_root))
                  if "-00001-of-" in f and f.endswith(".gguf")]
    if len(candidates) != 1:
        raise SystemExit(f"expected one *-00001-of-*.gguf in {model_root}, "
                         f"found {len(candidates)}")
    return os.path.join(model_root, candidates[0])


def shard_paths(first: str) -> list[str]:
    count = int(first.rsplit("-of-", 1)[1].split(".")[0])
    prefix = first.rsplit("-00001-of-", 1)[0]
    return [f"{prefix}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]



UINT64_MAX = (1 << 64) - 1


def _strict_env_uint(env: dict, name: str, default: int,
                     lo: int, hi: int, clamp: bool) -> int:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    if not isinstance(raw, str) or not raw.isascii() or not raw.isdigit():
        raise ValueError(
            f"invalid {name} value {raw!r} (expected a decimal integer)")
    value = int(raw)
    # C++ ParseStrictEnvU64 uses strtoull, which rejects overflow past
    # ULLONG_MAX instead of letting an arbitrary-precision value clamp.
    if value > UINT64_MAX:
        raise ValueError(
            f"invalid {name} value {raw!r} (exceeds 2^64-1)")
    if value < lo or value > hi:
        if clamp:
            return lo if value < lo else hi
        raise ValueError(f"{name} value {value} is outside {lo}..{hi}")
    return value


def exl3_chunk_rows(env: dict | None = None) -> int:
    env = os.environ if env is None else env
    return _strict_env_uint(env, "DS41_EXL3_CHUNK_ROWS", EXL3_CHUNK_ROWS,
                            EXL3_MIN_CHUNK_ROWS, EXL3_CHUNK_ROWS, True)


def exl3_tile_height(env: dict | None = None) -> int:
    env = os.environ if env is None else env
    raw = env.get("DS41_EXL3_TILE_HEIGHT")
    if raw is None or raw == "":
        return 0
    if raw in ("32", "128"):
        return int(raw)
    raise ValueError(
        f"invalid DS41_EXL3_TILE_HEIGHT value {raw!r} (expected 32 or 128)")


def exl3_wide_cap_rows(env: dict | None = None) -> int:
    env = os.environ if env is None else env
    value = _strict_env_uint(env, "DS41_WIDE_PREFILL_ROWS",
                             WIDE_PREFILL_BATCH, 2048, WIDE_PREFILL_BATCH,
                             True)
    return max(2048, min(WIDE_PREFILL_BATCH, value // 16 * 16))


def exl3_wide_split_enabled(env: dict | None = None) -> bool:
    env = os.environ if env is None else env
    raw = env.get("DS41_WIDE_SPLIT")
    if raw is None or raw == "" or raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(
        f"invalid DS41_WIDE_SPLIT value {raw!r} (expected 0 or 1)")


def demand_stage_rows(env: dict | None = None) -> int:
    env = os.environ if env is None else env
    return _strict_env_uint(env, "DS41_DEMAND_STAGE_ROWS", DEMAND_STAGE_ROWS,
                            DEMAND_STAGE_MIN, STAGE_ROWS_MAX, False)


def prefetch_stage_rows(env: dict | None = None) -> int:
    env = os.environ if env is None else env
    return _strict_env_uint(env, "DS41_PREFETCH_STAGE_ROWS",
                            PREFETCH_STAGE_ROWS, PREFETCH_STAGE_MIN,
                            STAGE_ROWS_MAX, False)


def prefill_batch_value(raw: str) -> int:
    """Validate the engine's effective prefill batch (16..4096, x16)."""
    if not isinstance(raw, str) or not raw.isascii() or not raw.isdigit():
        raise ValueError(
            f"invalid PREFILL_BATCH value {raw!r} (expected a decimal integer)")
    value = int(raw)
    if value > UINT64_MAX:
        raise ValueError(
            f"invalid PREFILL_BATCH value {raw!r} (exceeds 2^64-1)")
    if value < 16 or value > 4096 or value % 16 != 0:
        raise ValueError(
            f"PREFILL_BATCH value {value} must be a multiple of 16 in 16..4096")
    return value


def validate_exl3_env(env: dict | None = None) -> None:
    env = os.environ if env is None else env
    exl3_chunk_rows(env)
    exl3_tile_height(env)
    exl3_wide_cap_rows(env)
    exl3_wide_split_enabled(env)
    demand_stage_rows(env)
    prefetch_stage_rows(env)


def exl3_scratch_row_limit(prefill_batch: int, env: dict | None = None) -> int:
    env = os.environ if env is None else env
    pb = prefill_batch or 2048
    wide_rows = (exl3_wide_cap_rows(env)
                 if exl3_wide_split_enabled(env) else 0)
    return max(16, min(exl3_chunk_rows(env), max(pb, wide_rows)))


def exl3_scratch_bytes(prefill_batch: int, env: dict | None = None) -> int:
    """Mirror v41_decode.cpp's EXL3 scratch (F16 xh_a/b + F32 part_a/b,
    verify buckets and S7 grouped tasks/order)."""
    cap_rows = exl3_scratch_row_limit(prefill_batch, env)
    slots = cap_rows * EXL3_ROUTE_SLOTS
    min_up_split = EXL3_MIN_UP_SPLIT_ROWS * EXL3_ROUTE_SLOTS * EXL3_N_FF
    part_a = max(slots * N_EMBD, slots * EXL3_N_FF, min_up_split)
    part_b = max(slots * EXL3_N_FF, min_up_split)
    return (slots * N_EMBD * 2 * 2 + (part_a + part_b) * 4 +
            EXL3_BUCKET_SCRATCH_BYTES +
            slots * (EXL3_WMMA_BUCKET_BYTES + EXL3_GROUP_ORDER_BYTES))


def exl3_sidecar_accounting(path: str, env: dict | None = None) -> dict:
    """Parse/validate the pinned Mia sidecar and return active record bytes."""
    from pathlib import Path
    import verify_exl3_sidecar as verifier

    env = os.environ if env is None else env
    sidecar_id = (env.get("DS41_EXL3_SIDECAR_ID") or "").strip() or None
    if sidecar_id is not None:
        if len(sidecar_id) != 64 or any(
                c not in "0123456789abcdef" for c in sidecar_id):
            raise ValueError("invalid DS41_EXL3_SIDECAR_ID pin")
    info = verifier.verify_sidecar(
        Path(path),
        manifest_only=True,
        workers=1,
        expected_sidecar_id=sidecar_id,
        expected_fingerprint=EXL3_EXPECTED_FINGERPRINT,
        expected_geometry=dict(EXL3_EXPECTED_GEOMETRY),
    )
    return {
        "record_bytes": info["record_bytes"],
        "records": info["records"],
        "layers": info["layers"],
        "experts_per_layer": info["experts_per_layer"],
        "size_classes": info["size_classes"],
        "sidecar_id": info["sidecar_id"],
        "fingerprint": info["fingerprint"],
        "bin_bytes": info["bin_bytes"],
        "max_record_bytes": info["max_record_bytes"],
    }

def model_accounting(model_root: str) -> dict:
    headers = [inspect(p) for p in shard_paths(first_shard(model_root))]
    tensors = {}
    engram = None
    for header in headers:
        for t in header["tensors"]:
            if t["name"] == "per_layer_token_embd.weight":
                engram = t
            else:
                tensors[t["name"]] = t
    routed_piece_bytes = []
    routed_experts = N_EXPERT
    for suffix in ("ffn_gate_exps.weight", "ffn_up_exps.weight",
                   "ffn_down_exps.weight"):
        pieces = []
        for name, tensor in tensors.items():
            if not name.endswith(suffix):
                continue
            dims = tensor.get("dims") or []
            experts = int(dims[-1]) if len(dims) >= 3 else N_EXPERT
            if experts <= 0 or tensor["nbytes"] % experts:
                raise ValueError(
                    f"routed tensor {name} size {tensor['nbytes']} is not "
                    f"divisible by {experts} experts")
            pieces.append(tensor["nbytes"] // experts)
            if len(dims) >= 3:
                routed_experts = experts
        if pieces:
            routed_piece_bytes.append(max(pieces))
    if len(routed_piece_bytes) != 3:
        # Sparse test fixtures may omit some projections; keep stage sizing
        # conservative for whatever is present.
        if not routed_piece_bytes:
            routed_piece_bytes = [0, 0, 0]
    routed = sum(tensors[n]["nbytes"] for n in tensors
                 if n.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight",
                                "ffn_down_exps.weight")))
    token_embd = tensors["token_embd.weight"]["nbytes"]  # host-mapped
    total = sum(t["nbytes"] for t in tensors.values())
    return {
        "backbone_bytes": total,
        "routed_bytes": routed,
        "routed_piece_bytes": routed_piece_bytes,
        "token_embd_bytes": token_embd,
        # Device-resident dense weights: everything not streamed and not
        # decoded on the host.
        "resident_dense_bytes": total - routed - token_embd,
        "engram_bytes": 0 if engram is None else engram["nbytes"],
        "experts": routed_experts,
        "layers": N_LAYER,
    }


def adapter_factor_bytes(paths: list[str]) -> int:
    """Resident factor bytes for registered text LoRA adapters.

    Gufo keeps each factor in FP16 when every value fits (FitsHalf) and in
    FP32 otherwise (runtime/lora/device_lora.cpp). The GGUF header does not
    carry that value-range guarantee, so budget every factor at its full file
    size (conservative: arbitrary F32 adapters may remain FP32) plus 8 MiB
    alignment/scratch.
    """
    total = 0
    for path in paths:
        info = inspect(path)
        for t in info["tensors"]:
            name = t.get("name", "")
            if not (name.endswith(".lora_a") or name.endswith(".lora_b")):
                continue
            total += t["nbytes"]
    if paths:
        total += int(LORA_SCRATCH_GIB * GIB)
    return total


def pinned_staging_accounting(prefill_batch: int,
                              wide_rows: int | None = None) -> dict:
    """Pinned host staging allocations from v41_decode.cpp.

    At 2048 rows the two Engram buffer sets alone allocate 201,326,592 bytes
    (0.1875 GiB); the embedding/one-hot buffer adds 41,975,808 bytes.
    """
    cap = max(16, prefill_batch // 16 * 16)
    engram = 2 * N_ENGRAM_LAYER * cap * ENGRAM_IN * 4
    embd = cap * PINNED_EMBD_FLOATS * 4
    wave = WAVE_RING * WAVE_MAX_ROWS * 4
    rows = max(cap, wide_rows or 0)
    pred = N_LAYER * rows * EXL3_ROUTE_SLOTS * 4
    return {
        "engram_bytes": engram,
        "embd_bytes": embd,
        "wave_bytes": wave,
        "pred_bytes": pred,
        "total_bytes": engram + embd + wave + pred,
    }


def expert_stage_bytes(acct: dict, env: dict | None = None,
                       exl3_info: dict | None = None) -> dict:
    """Device demand/prefetch stage bytes (expert_store.cpp/store.cpp)."""
    env = os.environ if env is None else env
    demand_rows = demand_stage_rows(env)
    prefetch_rows = prefetch_stage_rows(env)
    if exl3_info is not None:
        max_record = int(exl3_info["max_record_bytes"])
        # Record-mode stage strides round every record up to 4 KiB.
        stride = (max_record + 4095) // 4096 * 4096
        piece_bytes = [stride]
        n_expert = int(exl3_info.get("experts_per_layer", N_EXPERT))
    else:
        piece_bytes = [int(b) for b in acct.get("routed_piece_bytes", [])]
        n_expert = int(acct.get("experts", N_EXPERT))
    demand = sum(b * min(n_expert, demand_rows) for b in piece_bytes)
    prefetch = sum(b * prefetch_rows for b in piece_bytes)
    return {
        "demand_rows": demand_rows,
        "prefetch_rows": prefetch_rows,
        "demand_bytes": demand,
        "prefetch_bytes": prefetch,
        "total_bytes": demand + prefetch,
    }


def _align(value: int, align: int) -> int:
    return (value + align - 1) // align * align


def dspark_tensor_device_bytes(tensor: dict, name: str) -> int:
    """One DSpark source tensor's uploaded bytes, aligned to 256.

    v41_dspark.cpp widens every F16 tensor to F32 except markov_w1/w2; a
    rank-256 F16/BF16 markov_w2 of the full vocabulary is quantized to
    Q4_M256 instead.
    """
    ttype = tensor.get("type", "")
    dims = tensor.get("dims") or []
    elements = 1
    for d in dims:
        elements *= int(d)
    if name in ("markov_w2.weight", "dflash.dspark.markov.w2"):
        if (ttype in ("F16", "BF16") and len(dims) >= 2 and
                int(dims[0]) == DSPARK_MARKOV_RANK and
                elements == DSPARK_MARKOV_RANK * N_VOCAB):
            qs = _align(N_VOCAB * 128, 256)
            return _align(qs + N_VOCAB * 16, 256)
        raw = tensor.get("nbytes", 0)
    elif (name in ("markov_w1.weight", "dflash.dspark.markov.w1") or
          ttype != "F16"):
        raw = tensor.get("nbytes", 0)
    else:
        raw = elements * 4
    return _align(int(raw), 256)


DSPARK_STAGE_SUFFIXES = (
    "hc_attn_fn.weight", "hc_attn_scale.weight", "hc_attn_base.weight",
    "attn_norm.weight", "attn_q_a.weight", "attn_q_a_norm.weight",
    "attn_q_b.weight", "attn_kv.weight", "attn_kv_a_norm.weight",
    "attn_sinks.weight", "attn_output_a.weight", "attn_output_b.weight",
    "hc_ffn_fn.weight", "hc_ffn_scale.weight", "hc_ffn_base.weight",
    "ffn_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
)


def dspark_device_bytes(path: str) -> int:
    """Device allocation bytes of the DSpark drafter upload (widened F16)."""
    info = inspect(path)
    total = 0
    for tensor in info["tensors"]:
        name = tensor.get("name", "")
        total += dspark_tensor_device_bytes(tensor, name)
    return total


def _pages(bytes_value: int) -> int:
    return (bytes_value + CONT_BACKING_PAGE - 1) // CONT_BACKING_PAGE


def _layout_state_ratio(layer: int) -> int:
    if layer not in KV_SOURCE_LAYERS:
        return 0
    return 2 if layer < CANDIDATE_SOURCE_LAYER else 1


def full_context_backing_bytes(context: int, dspark: bool,
                               vocab: int = N_VOCAB) -> int:
    """Mirror ContinuationAdapter::FullContextBackingBytes()."""
    blocks = 0
    row_parts = (N_HEAD_DIM // 2, N_HEAD_DIM // 16,
                 N_INDEXER_HEAD_DIM // 2, N_INDEXER_HEAD_DIM // 32)
    # Tokens component: context rows of int, 2048 rows per chunk.
    rows = context
    blocks += (rows // CONT_CHUNK_ROWS *
               _pages(CONT_CHUNK_ROWS * 4) +
               _pages((rows % CONT_CHUNK_ROWS) * 4))
    pool_bytes = 0
    for layer in range(N_LAYER):
        ratio = _layout_state_ratio(layer)
        if not ratio:
            continue
        rows = context // ratio + 1
        for row_bytes in row_parts:
            blocks += (rows // CONT_CHUNK_ROWS *
                       _pages(CONT_CHUNK_ROWS * row_bytes) +
                       _pages((rows % CONT_CHUNK_ROWS) * row_bytes))
        pool_bytes += 2 * ratio * N_HEAD_DIM * 4
    private_states = [
        N_LAYER * 128 * N_HEAD_DIM * 4,  # window rings
        pool_bytes,                       # compressor frontiers
        vocab * 4,                        # frontier logits
        20,                               # Metadata (5 x uint32)
    ]
    if dspark:
        # DrafterRange (8 bytes) + 3 stage rings of 128 x 512 floats.
        private_states.append(8 + 3 * 128 * N_HEAD_DIM * 4)
    for state_bytes in private_states:
        blocks += _pages(state_bytes)
    plan = CONT_BACKING_HEADER + blocks * (CONT_BACKING_PAGE + CONT_BACKING_META)
    return CONT_BACKING_RESERVE + (plan + 8) // 9 * 10


def _cma_counted(mi: dict) -> int:
    cma_free = int(mi.get("CmaFree", 0))
    cma_area = max(int(mi.get("CmaTotal", 0)), cma_free)
    file_pages = (int(mi.get("Active(file)", 0)) +
                  int(mi.get("Inactive(file)", 0)))
    cma_page_cache = min(file_pages, max(cma_area - cma_free, 0))
    return cma_free + cma_page_cache


def automatic_ram_cache_bytes(context: int, sessions: int, dspark: bool,
                              disk_cache: bool, available: int,
                              mi: dict) -> int:
    """Automatic RAM prompt-cache budget (runner.cpp + host_budget.cpp)."""
    checkpoint = full_context_backing_bytes(context, dspark, N_VOCAB)
    if disk_cache:
        total = max(checkpoint, RAM_FLOOR_BYTES)
    else:
        total = max(checkpoint * sessions, RAM_FLOOR_BYTES)
    share = total // sessions + (1 if total % sessions else 0)
    streamed_budget = share * sessions
    pinnable = max(0, available - _cma_counted(mi))
    return min(pinnable // 2, streamed_budget)


def parse_cache_ram_setting(raw: str | None) -> tuple[str, int | None]:
    """Classify CACHE_RAM_BYTES: auto (empty/unset), disabled, or explicit."""
    if raw is None:
        return "auto", None
    text = str(raw).strip()
    if text == "":
        return "auto", None
    if text.lower() in ("off", "none", "no", "0"):
        return "disabled", 0
    if not text.isascii() or not text.isdigit():
        raise ValueError(
            f"invalid CACHE_RAM_BYTES value {raw!r} (expected off, none, 0, "
            "or a decimal byte count)")
    if int(text) > UINT64_MAX:
        raise ValueError(
            f"invalid CACHE_RAM_BYTES value {raw!r} (exceeds 2^64-1)")
    value = int(text)
    if value == 0:
        return "disabled", 0
    return "explicit", value


def parse_expert_cache_setting(raw: str | None) -> int | None:
    """Parse EXPERT_CACHE_BYTES: empty auto, positive explicit; 0 invalid."""
    if raw is None:
        return None
    text = str(raw).strip()
    if text == "":
        return None
    if not text.isascii() or not text.isdigit():
        raise ValueError(
            f"invalid EXPERT_CACHE_BYTES value {raw!r} (expected a decimal "
            "byte count)")
    if int(text) > (1 << 63) - 1:
        raise ValueError(
            f"invalid EXPERT_CACHE_BYTES value {raw!r} (exceeds 2^63-1)")
    value = int(text)
    if value == 0:
        raise ValueError(
            "EXPERT_CACHE_BYTES must be positive when set (empty means "
            "automatic)")
    return value


def disk_cache_enabled_from_setting(raw: str | None) -> bool:
    text = "" if raw is None else str(raw).strip()
    if text.lower() in ("off", "none", "no", "0"):
        return False
    return True


def positive_int(text: str) -> int:
    if not isinstance(text, str) or not text.isascii() or not text.isdigit():
        raise argparse.ArgumentTypeError(f"not a decimal integer: {text}")
    value = int(text)
    if value > UINT64_MAX:
        raise argparse.ArgumentTypeError(f"exceeds 2^64-1: {text}")
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0: {text}")
    return value


def prefill_batch_arg(text: str) -> int:
    try:
        return prefill_batch_value(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc))


def non_negative_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text}")
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0: {text}")
    return value


def non_negative_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text}")
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0: {text}")
    return value


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", required=True)
    ap.add_argument("--dspark")
    ap.add_argument("--mmproj")
    ap.add_argument("--lora", action="append", default=[],
                    help="registered text LoRA GGUF adapter; repeatable")
    ap.add_argument("--exl3-expert-sidecar", default=None,
                    help="EXL3 routed-expert sidecar directory (also "
                         "EXL3_EXPERT_SIDECAR / DS41_EXL3_SIDECAR); adds "
                         "the EXL3 chunk scratch to the device budget")
    ap.add_argument("--context", type=positive_int, default=1048576)
    ap.add_argument("--sessions", type=positive_int, default=1)
    ap.add_argument("--prefill-batch", type=prefill_batch_arg, default=None)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="maximum")
    ap.add_argument("--expert-cache-bytes", type=positive_int, default=None,
                    help="explicit positive cache size; empty means automatic")
    ap.add_argument("--cache-ram-bytes", default=None,
                    help="RAM prompt-cache bytes, off/none/0, or omit for auto")
    ap.add_argument("--disk-cache", dest="disk_cache", action="store_true",
                    default=None, help="disk prompt cache enabled (default)")
    ap.add_argument("--no-disk-cache", dest="disk_cache", action="store_false",
                    help="disk prompt cache disabled")
    ap.add_argument("--available-bytes", type=non_negative_int, default=None,
                    help="override MemAvailable (for planning/reporting)")
    ap.add_argument("--gtt-reserve-gib", type=non_negative_float,
                    default=GTT_RESERVE_GIB)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        validate_exl3_env(os.environ)
        env_prefill = os.environ.get("DS41_PREFILL_BATCH")
        if args.prefill_batch is None:
            args.prefill_batch = (prefill_batch_value(env_prefill)
                                  if env_prefill not in (None, "")
                                  else 2048)
        elif env_prefill not in (None, ""):
            env_value = prefill_batch_value(env_prefill)
            if env_value != args.prefill_batch:
                raise ValueError(
                    "DS41_PREFILL_BATCH and --prefill-batch disagree "
                    f"({env_prefill} vs {args.prefill_batch})")
        explicit = args.expert_cache_bytes
        if explicit is None:
            explicit = parse_expert_cache_setting(
                os.environ.get("EXPERT_CACHE_BYTES"))
        raw_ram = args.cache_ram_bytes
        if raw_ram is None:
            raw_ram = os.environ.get("CACHE_RAM_BYTES")
        cache_ram_mode, cache_ram_setting = parse_cache_ram_setting(raw_ram)
    except ValueError as exc:
        print(f"memory_budget: {exc}", file=sys.stderr)
        return 1
    disk_cache = args.disk_cache
    if disk_cache is None:
        disk_cache = disk_cache_enabled_from_setting(
            os.environ.get("CACHE_DISK"))
    if args.exl3_expert_sidecar is not None:
        if not args.exl3_expert_sidecar.strip():
            print("memory_budget: --exl3-expert-sidecar must not be empty",
                  file=sys.stderr)
            return 1
        exl3_sidecar = args.exl3_expert_sidecar
    else:
        exl3_sidecar = (os.environ.get("EXL3_EXPERT_SIDECAR") or
                        os.environ.get("DS41_EXL3_SIDECAR") or "").strip()
    exl3_info = None
    if exl3_sidecar:
        try:
            exl3_info = exl3_sidecar_accounting(exl3_sidecar)
        except Exception as exc:  # noqa: BLE001
            print(f"memory_budget: invalid EXL3 sidecar {exl3_sidecar}: {exc}",
                  file=sys.stderr)
            return 1
    acct = model_accounting(args.model_root)
    mi = meminfo()
    total = mi["MemTotal"]
    available = args.available_bytes if args.available_bytes is not None else mi["MemAvailable"]
    gtt_total, gtt_used = gtt()
    if cache_ram_mode == "explicit":
        cache_ram_bytes = int(cache_ram_setting)
    elif cache_ram_mode == "disabled":
        cache_ram_bytes = 0
    else:
        cache_ram_bytes = automatic_ram_cache_bytes(
            args.context, args.sessions, bool(args.dspark), disk_cache,
            available, mi)

    # Device-resident pieces.
    router_bytes = N_LAYER * N_EMBD * N_EXPERT * 2          # BF16 router copy
    kv_bytes_per_session = args.context * kv_bytes_per_token() + args.context * 8 + MIB
    kv_bytes = kv_bytes_per_session * args.sessions
    # Prefill activations (~0.6 MiB/token at the 2048 default batch), the
    # indexer score buffer (capped at 256 MiB by the engine) and a 1 GiB
    # device reserve: the engine's own kExpertHeadroomBytes plus rows.
    scratch_bytes = (1 * GIB) + int(args.prefill_batch * 0.6 * MIB) + (256 * MIB)
    # Upstream maps the extra rows of a 16K-row wide prompt on demand; when
    # the default batch is already 16K rows no extra wide allocation exists.
    pb = args.prefill_batch or 2048
    # Optional wide-prefill capacity cap from the engine (DS41_WIDE_PREFILL_ROWS):
    # maps fewer transient rows and leaves the reclaimed room to the expert cache.
    wide_cap = exl3_wide_cap_rows(os.environ)
    wide_scale = max(0.0, min(1.25, (wide_cap - pb) /
                               (WIDE_PREFILL_BATCH - 2048))) if pb < wide_cap else 0.0
    split_layout = exl3_wide_split_enabled(os.environ)
    wide_scratch = int(
        (SPLIT_WIDE_PREFILL_SCRATCH_GIB if split_layout
         else WIDE_PREFILL_SCRATCH_GIB) * GIB * wide_scale)
    dspark_bytes = 0
    if args.dspark:
        dspark_bytes = (dspark_device_bytes(args.dspark) +
                        int(DSPARK_EXTRA_GIB * GIB))
    vision_bytes = 0
    if args.mmproj:
        vision_bytes = inspect(args.mmproj)["tensor_bytes"] + int(VISION_SCRATCH_GIB * GIB)
    adapter_bytes = adapter_factor_bytes(args.lora)
    exl3_scratch = exl3_scratch_bytes(args.prefill_batch) if exl3_sidecar else 0
    exl3_headroom = int(EXL3_RUNTIME_HEADROOM_GIB * GIB) if exl3_sidecar else 0
    exl3_wide_margin = (int(EXL3_WIDE_PREFILL_MARGIN_GIB * GIB)
                        if exl3_sidecar and wide_scratch > 0 else 0)
    stage = expert_stage_bytes(acct, os.environ, exl3_info)
    stage_demand = stage["demand_bytes"]
    stage_prefetch = stage["prefetch_bytes"]
    stage_total = stage["total_bytes"]
    pinned = pinned_staging_accounting(pb, max(pb, wide_cap))
    engram_staging = pinned["engram_bytes"]
    embd_pinned = pinned["embd_bytes"]
    wave_pinned = pinned["wave_bytes"]
    pred_pinned = pinned["pred_bytes"]
    pinned_total = pinned["total_bytes"]
    engram_row_cache = int(ENGRAM_ROW_CACHE_GIB * GIB)
    host_overhead = int(HOST_OVERHEAD_GIB * GIB)

    device_fixed = (acct["resident_dense_bytes"] + router_bytes + kv_bytes
                    + scratch_bytes + wide_scratch + exl3_wide_margin
                    + dspark_bytes + vision_bytes + adapter_bytes + exl3_scratch
                    + stage_total)
    host_fixed = (device_fixed + pinned_total + engram_row_cache
                  + cache_ram_bytes + host_overhead + exl3_headroom)

    headroom_gib, cap_gib = PROFILES[args.profile]
    if args.profile == "safe":
        headroom = int(max(headroom_gib * GIB, 0.12 * total))
    elif args.profile == "workspace":
        headroom = int(max(headroom_gib * GIB, 0.12 * total))
    else:
        headroom = int(headroom_gib * GIB)

    host_room = available - host_fixed - headroom
    if gtt_total:
        gtt_room = (gtt_total - gtt_used - device_fixed -
                    int(args.gtt_reserve_gib * GIB) - exl3_headroom)
    else:
        gtt_room = host_room

    cache = max(0, min(host_room, gtt_room))
    limited_by = "host" if host_room <= gtt_room else "gtt"
    max_cache = cache
    cap = None if cap_gib is None else int(cap_gib * GIB)
    if cap is not None and cache > cap:
        cache = cap
        limited_by = "profile cap"

    if explicit is not None:
        # An explicit size ignores the profile cap and the automatic 8 GiB
        # floor, but must fit the physical ceilings that leave 4 GiB to host.
        max_cache = max(0, min(host_room, gtt_room))
        cache = explicit
        limited_by = "explicit"
    else:
        max_cache = max(0, min(host_room, gtt_room))

    if exl3_info is not None:
        expert_bytes = exl3_info["record_bytes"]
        expert_count = exl3_info["layers"] * exl3_info["experts_per_layer"]
    else:
        expert_bytes = acct["routed_bytes"]
        expert_count = N_LAYER * N_EXPERT
    per_expert = expert_bytes // expert_count if expert_count else 0
    cache_pct = 0.0 if expert_bytes == 0 else 100.0 * cache / expert_bytes

    if explicit is not None:
        ok = explicit <= max_cache
    else:
        ok = cache >= 8 * GIB

    result = {
        "ok": ok,
        "profile": args.profile,
        "context": args.context,
        "sessions": args.sessions,
        "model": {
            "backbone_gib": acct["backbone_bytes"] / GIB,
            "routed_experts_gib": expert_bytes / GIB,
            "gguf_routed_experts_gib": acct["routed_bytes"] / GIB,
            "resident_dense_gib": acct["resident_dense_bytes"] / GIB,
            "token_embd_gib": acct["token_embd_bytes"] / GIB,
            "engram_on_disk_gib": acct["engram_bytes"] / GIB,
            "per_expert_bytes": per_expert,
            "expert_lane": "exl3-sidecar" if exl3_info is not None else "gguf",
        },
        "allocations": [
            {"label": "dense weights (device)", "gib": acct["resident_dense_bytes"] / GIB,
             "kind": "device"},
            {"label": "router BF16 copy", "gib": router_bytes / GIB, "kind": "device"},
            {"label": f"KV cache ({args.sessions} session x {args.context} tokens)",
             "gib": kv_bytes / GIB, "kind": "device"},
            {"label": "prefill + score workspace", "gib": scratch_bytes / GIB,
             "kind": "device"},
            {"label": "wide prefill scratch (16K rows, transient)", "gib": wide_scratch / GIB,
             "kind": "device"},
            {"label": "EXL3 wide prefill margin", "gib": exl3_wide_margin / GIB,
             "kind": "device"},
            {"label": "DSpark drafter + draft head", "gib": dspark_bytes / GIB,
             "kind": "device"},
            {"label": "vision projector + scratch", "gib": vision_bytes / GIB,
             "kind": "device"},
            {"label": f"LoRA adapter factors ({len(args.lora)} file(s))", "gib": adapter_bytes / GIB,
             "kind": "device"},
            {"label": "EXL3 routed-expert chunk scratch", "gib": exl3_scratch / GIB,
             "kind": "device"},
            {"label": f"expert demand stage ({stage['demand_rows']} rows)",
             "gib": stage_demand / GIB, "kind": "device"},
            {"label": f"expert prefetch stage ({stage['prefetch_rows']} rows)",
             "gib": stage_prefetch / GIB, "kind": "device"},
            {"label": "Engram staging (pinned)", "gib": engram_staging / GIB,
             "kind": "host"},
            {"label": "embedding pinned staging", "gib": embd_pinned / GIB,
             "kind": "host"},
            {"label": "prediction/wave pinned staging",
             "gib": (pred_pinned + wave_pinned) / GIB, "kind": "host"},
            {"label": "Engram row cache (256 MiB)", "gib": engram_row_cache / GIB,
             "kind": "host"},
            {"label": "RAM prompt cache"
             + (" (automatic)" if cache_ram_mode == "auto" else ""),
             "gib": cache_ram_bytes / GIB, "kind": "host"},
            {"label": "process overhead", "gib": host_overhead / GIB, "kind": "host"},
            {"label": "EXL3 runtime expert-cache headroom", "gib": exl3_headroom / GIB,
             "kind": "reserve"},
            {"label": "host headroom", "gib": headroom / GIB, "kind": "reserve"},
            {"label": "GTT reserve", "gib": args.gtt_reserve_gib, "kind": "reserve"},
        ],
        "budget": {
            "mem_total_gib": total / GIB,
            "mem_available_gib": available / GIB,
            "gtt_total_gib": None if gtt_total is None else gtt_total / GIB,
            "gtt_foreign_gib": None if gtt_used is None else gtt_used / GIB,
            "device_fixed_gib": device_fixed / GIB,
            "host_fixed_gib": host_fixed / GIB,
            "host_room_gib": host_room / GIB,
            "gtt_room_gib": gtt_room / GIB,
            "headroom_gib": headroom / GIB,
            "kv_bytes_per_token": kv_bytes_per_token(),
            "scratch_gib": scratch_bytes / GIB,
            "wide_scratch_gib": wide_scratch / GIB,
            "dspark_gib": dspark_bytes / GIB,
            "vision_gib": vision_bytes / GIB,
            "adapter_gib": adapter_bytes / GIB,
            "exl3_scratch_gib": exl3_scratch / GIB,
            "exl3_chunk_rows": (exl3_scratch_row_limit(pb)
                                if exl3_sidecar else 0),
            "exl3_headroom_gib": exl3_headroom / GIB,
            "exl3_wide_margin_gib": exl3_wide_margin / GIB,
            "exl3_sidecar": exl3_sidecar,
            "exl3_record_bytes": (exl3_info["record_bytes"]
                                  if exl3_info is not None else 0),
            "exl3_sidecar_id": (exl3_info["sidecar_id"]
                                if exl3_info is not None else ""),
            "stage_demand_rows": stage["demand_rows"],
            "stage_prefetch_rows": stage["prefetch_rows"],
            "stage_demand_bytes": stage_demand,
            "stage_prefetch_bytes": stage_prefetch,
            "stage_total_bytes": stage_total,
            "stage_demand_gib": stage_demand / GIB,
            "stage_prefetch_gib": stage_prefetch / GIB,
            "stage_gib": stage_total / GIB,
            "engram_staging_gib": engram_staging / GIB,
            "embd_pinned_gib": embd_pinned / GIB,
            "pred_pinned_gib": pred_pinned / GIB,
            "wave_pinned_gib": wave_pinned / GIB,
            "pinned_staging_gib": pinned_total / GIB,
            "engram_row_cache_gib": engram_row_cache / GIB,
            "ram_cache_mode": cache_ram_mode,
            "ram_cache_bytes": cache_ram_bytes,
            "ram_cache_gib": cache_ram_bytes / GIB,
            "disk_cache": disk_cache,
        },
        "expert_cache": {
            "bytes": cache,
            "gib": cache / GIB,
            "max_gib": max_cache / GIB,
            "cap_gib": None if cap is None else cap / GIB,
            "limited_by": limited_by,
            "explicit": explicit is not None,
            "share_of_experts_pct": cache_pct,
            "experts_equivalent": cache // per_expert if per_expert else 0,
        },
        "warnings": [],
    }
    if explicit is not None and explicit > max_cache:
        result["warnings"].append(
            f"requested expert cache {explicit / GIB:.1f} GiB exceeds the "
            f"{max_cache / GIB:.1f} GiB the host and GTT budgets allow")
    if cache < 8 * GIB:
        if explicit is not None:
            result["warnings"].append(
                "explicit expert cache is below 8 GiB; accepted because it "
                "fits the physical budget")
        else:
            result["warnings"].append(
                "less than 8 GiB would remain for the expert cache; free other GPU "
                "memory or lower the context")
    if args.profile == "maximum":
        result["warnings"].append(
            "maximum profile leaves 4 GiB of host headroom and 2 GiB of GTT "
            "reserve; the desktop may become sluggish during long prefills")
    if args.profile == "workspace":
        result["warnings"].append(
            f"workspace profile leaves {headroom / GIB:.1f} GiB of host headroom "
            "for BlackRiver RuntimeAdmission (12% of RAM, at least 12 GiB)")
    if gtt_used and gtt_total and gtt_used > 0.05 * gtt_total:
        result["warnings"].append(
            f"{gtt_used / GIB:.1f} GiB of GTT is used by other workloads; the "
            "resolved cache already excludes it")

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        b, m, c = result["budget"], result["model"], result["expert_cache"]
        print(f"profile: {args.profile}  context: {args.context}  sessions: {args.sessions}")
        print(f"  model:    backbone {m['backbone_gib']:.2f} GiB "
              f"(experts {m['routed_experts_gib']:.2f}, dense {m['resident_dense_gib']:.2f}), "
              f"Engram {m['engram_on_disk_gib']:.2f} GiB on disk")
        for a in result["allocations"]:
            if a["gib"] > 0:
                print(f"  {a['kind']:7s}  {a['label']:<42s} {a['gib']:7.2f} GiB")
        print(f"  host:     MemTotal {b['mem_total_gib']:.1f}, "
              f"MemAvailable {b['mem_available_gib']:.1f} -> room {b['host_room_gib']:.1f} GiB")
        if b["gtt_total_gib"]:
            print(f"  gtt:      total {b['gtt_total_gib']:.1f}, foreign "
                  f"{b['gtt_foreign_gib']:.1f} -> room {b['gtt_room_gib']:.1f} GiB")
        print(f"  cache:    {c['gib']:.2f} GiB ({c['share_of_experts_pct']:.1f}% of "
              f"routed experts, ~{c['experts_equivalent']:,} rows), limited by {c['limited_by']}")
        for w in result["warnings"]:
            print(f"  warning:  {w}")
        print("  ok" if ok else "  NOT ENOUGH MEMORY")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
