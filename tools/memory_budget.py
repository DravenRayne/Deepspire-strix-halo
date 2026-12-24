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
N_ENGRAM_COLS = 24

# FP4 compressed KV rows (v41_decode.cpp): code + scale bytes.
COMP_ROW_BYTES = N_HEAD_DIM // 2 + N_HEAD_DIM // 16          # 288
INDEX_ROW_BYTES = N_INDEXER_HEAD_DIM // 2 + N_INDEXER_HEAD_DIM // 32  # 68

# Device-side fixed costs that are not derived from a tensor file.
GTT_RESERVE_GIB = 2.0        # keep GPU allocations away from the hard limit
HOST_OVERHEAD_GIB = 1.0      # process, tokenizer, queues, page tables
ENGRAM_STAGING_GIB = 0.06    # pinned double buffers for 2048-token batches
ENGRAM_ROW_CACHE_GIB = 0.25  # EngramRowCache: 256 MiB host row cache (engram_row_cache.h)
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
    total = 0
    for layer in KV_SOURCE_LAYERS:
        total += COMP_ROW_BYTES // compress_ratio(layer)
    for layer in INDEX_SOURCE_LAYERS:
        total += INDEX_ROW_BYTES // compress_ratio(layer)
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



def _strict_env_uint(env: dict, name: str, default: int,
                     lo: int, hi: int, clamp: bool) -> int:
    raw = env.get(name)
    if raw is None or raw == "":
        return default
    if not isinstance(raw, str) or not raw.isascii() or not raw.isdigit():
        raise ValueError(
            f"invalid {name} value {raw!r} (expected a decimal integer)")
    value = int(raw)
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


def validate_exl3_env(env: dict | None = None) -> None:
    env = os.environ if env is None else env
    exl3_chunk_rows(env)
    exl3_tile_height(env)
    exl3_wide_cap_rows(env)
    exl3_wide_split_enabled(env)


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
    routed = sum(tensors[n]["nbytes"] for n in tensors
                 if n.endswith(("ffn_gate_exps.weight", "ffn_up_exps.weight",
                                "ffn_down_exps.weight")))
    token_embd = tensors["token_embd.weight"]["nbytes"]  # host-mapped
    total = sum(t["nbytes"] for t in tensors.values())
    return {
        "backbone_bytes": total,
        "routed_bytes": routed,
        "token_embd_bytes": token_embd,
        # Device-resident dense weights: everything not streamed and not
        # decoded on the host.
        "resident_dense_bytes": total - routed - token_embd,
        "engram_bytes": 0 if engram is None else engram["nbytes"],
        "experts": N_EXPERT,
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


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text}")
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0: {text}")
    return value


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
    ap.add_argument("--prefill-batch", type=positive_int, default=2048)
    ap.add_argument("--profile", choices=sorted(PROFILES), default="maximum")
    ap.add_argument("--expert-cache-bytes", type=non_negative_int, default=None,
                    help="explicit cache size; still checked against free memory")
    ap.add_argument("--cache-ram-bytes", type=non_negative_int, default=4 * 1024 ** 3,
                    help="RAM prompt-cache budget; competes with the expert cache")
    ap.add_argument("--available-bytes", type=non_negative_int, default=None,
                    help="override MemAvailable (for planning/reporting)")
    ap.add_argument("--gtt-reserve-gib", type=non_negative_float,
                    default=GTT_RESERVE_GIB)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        validate_exl3_env(os.environ)
    except ValueError as exc:
        print(f"memory_budget: {exc}", file=sys.stderr)
        return 1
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
        dspark_bytes = inspect(args.dspark)["tensor_bytes"] + int(DSPARK_EXTRA_GIB * GIB)
    vision_bytes = 0
    if args.mmproj:
        vision_bytes = inspect(args.mmproj)["tensor_bytes"] + int(VISION_SCRATCH_GIB * GIB)
    adapter_bytes = adapter_factor_bytes(args.lora)
    exl3_scratch = exl3_scratch_bytes(args.prefill_batch) if exl3_sidecar else 0
    exl3_headroom = int(EXL3_RUNTIME_HEADROOM_GIB * GIB) if exl3_sidecar else 0
    exl3_wide_margin = (int(EXL3_WIDE_PREFILL_MARGIN_GIB * GIB)
                        if exl3_sidecar and wide_scratch > 0 else 0)
    engram_staging = int(ENGRAM_STAGING_GIB * GIB)
    engram_row_cache = int(ENGRAM_ROW_CACHE_GIB * GIB)
    host_overhead = int(HOST_OVERHEAD_GIB * GIB)

    device_fixed = (acct["resident_dense_bytes"] + router_bytes + kv_bytes
                    + scratch_bytes + wide_scratch + exl3_wide_margin
                    + dspark_bytes + vision_bytes + adapter_bytes + exl3_scratch)
    host_fixed = (device_fixed + engram_staging + engram_row_cache
                  + args.cache_ram_bytes + host_overhead + exl3_headroom)

    headroom_gib, cap_gib = PROFILES[args.profile]
    if args.profile == "safe":
        headroom = int(max(headroom_gib * GIB, 0.12 * total))
    elif args.profile == "workspace":
        headroom = int(max(headroom_gib * GIB, 0.12 * total))
    else:
        headroom = int(headroom_gib * GIB)

    host_room = available - host_fixed - headroom
    if gtt_total:
        gtt_room = gtt_total - gtt_used - device_fixed - int(args.gtt_reserve_gib * GIB)
    else:
        gtt_room = host_room

    cache = max(0, min(host_room, gtt_room))
    limited_by = "host" if host_room <= gtt_room else "gtt"
    max_cache = cache
    cap = None if cap_gib is None else int(cap_gib * GIB)
    if cap is not None and cache > cap:
        cache = cap
        limited_by = "profile cap"

    explicit = args.expert_cache_bytes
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
            {"label": "Engram staging (pinned)", "gib": engram_staging / GIB,
             "kind": "host"},
            {"label": "Engram row cache (256 MiB)", "gib": engram_row_cache / GIB,
             "kind": "host"},
            {"label": "RAM prompt cache", "gib": args.cache_ram_bytes / GIB,
             "kind": "host"},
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
            "engram_row_cache_gib": engram_row_cache / GIB,
            "ram_cache_gib": args.cache_ram_bytes / GIB,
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
