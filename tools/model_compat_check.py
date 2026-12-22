#!/usr/bin/env python3
"""Static compatibility check: DeepSeek V4.1 Flash 1214 GGUF vs DeepRiver engine.

Reads GGUF headers only (no tensor data, no GPU, no model load) and verifies:

* the shard layout (Engram table shard, split bookkeeping, tensor totals);
* every tensor the engine binds, with the exact dimensions it expects;
* the architecture constants validated by config_validate_model;
* all 384 routed experts in every layer;
* the tokenizer, chat template and Engram hash metadata;
* the DSpark drafter and vision projector metadata.

Exit code 0 = every check passed. Any mismatch is printed and returns 1.
This is a Phase A (static) check; it does not prove inference correctness.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from gguf_inspect import inspect, TYPE_NAMES  # noqa: E402

# Engine constants (model_data_internal.h), mirrored here on purpose: a change
# in either side must make this check fail.
N_LAYER = 40
N_EMBD = 5120
N_VOCAB = 129280
N_HEAD = 64
N_HEAD_KV = 1
N_HEAD_DIM = 512
N_ROT = 64
N_OUT_GROUP = 8
N_LORA_Q = 1280
N_LORA_O = 1024
N_EXPERT = 384
N_EXPERT_USED = 6
N_EXPERT_SHARED = 1
N_FF_EXP = 2304
N_SWA = 128
N_INDEXER_HEAD = 32
N_INDEXER_HEAD_DIM = 128
N_INDEXER_TOP_K = 512
N_HC = 4
N_HC_ITER = 20
N_KV_SOURCE_LAYERS = (2, 8, 14, 20)
N_INDEX_SOURCE_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
N_CANDIDATE_SOURCE_LAYER = 20
N_CANDIDATE_BLOCK_SIZE = 8
N_CANDIDATE_TOPK_BLOCKS = 2048
N_ENGRAM_LAYERS = (1, 14)
N_ENGRAM_MAX_NGRAM = 4
N_ENGRAM_HEADS = 8
N_ENGRAM_HEAD_DIM = 256
N_ENGRAM_COLS = (N_ENGRAM_MAX_NGRAM - 1) * N_ENGRAM_HEADS
N_ENGRAM_COMPRESSED_VOCAB = 99092
N_ENGRAM_PAD_TOKEN = 2
ROPE_FREQ_BASE = 10000.0
ROPE_SCALE_FACTOR = 16.0
ROPE_ORIG_CTX = 65536
COMPRESS_ROPE_FREQ_BASE = 160000.0
EXPERT_WEIGHT_SCALE = 1.5
SWIGLU_CLAMP = 10.0

DSPARK_STAGES = 3
DSPARK_BLOCK = 5
DSPARK_TARGET_LAYERS = (37, 38, 39)
DSPARK_EXPERTS = 128
DSPARK_EXPERTS_USED = 3
DSPARK_MARKOV_RANK = 256
DSPARK_NOISE_TOKEN = 128799

VISION = {
    "clip.vision.projection_dim": 5120,
    "clip.vision.patch_size": 14,
    "clip.vision.embedding_length": 1024,
    "clip.vision.feed_forward_length": 2816,
    "clip.vision.block_count": 32,
    "clip.vision.attention.head_count": 16,
    "clip.vision.projector.scale_factor": 3,
    "clip.vision.image_min_pixels": 544 * 544,
}

DENSE_TYPES = {"F16", "BF16", "F32", "Q8_0", "Q5_K", "Q6_K", "MXFP8"}
ROUTED_GATE_UP_TYPES = {
    "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "MXFP4",
}
ROUTED_DOWN_TYPES = ROUTED_GATE_UP_TYPES | {"IQ3_S", "Q2_K", "Q3_K"}
ENGRAM_TYPES = {"Q8_0", "Q5_K", "Q6_K", "IQ4_NL", "MXFP8"}


class Checker:
    def __init__(self):
        self.failures = []
        self.notes = []

    def check(self, condition, message):
        if not condition:
            self.failures.append(message)
        return condition

    def fail(self, message):
        self.failures.append(message)


def array_values(kv, key):
    value = kv.get(key)
    if not isinstance(value, dict):
        return None
    values = value.get("values")
    return values if isinstance(values, list) else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-root", required=True, help="directory holding the shards")
    ap.add_argument("--first-shard", default=None,
                    help="first backbone shard (default: the only *-00001-of-*.gguf)")
    ap.add_argument("--dspark", default=None)
    ap.add_argument("--mmproj", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    root = args.model_root
    first = args.first_shard
    if first is None:
        candidates = [f for f in sorted(os.listdir(root))
                      if "-00001-of-" in f and f.endswith(".gguf")]
        if len(candidates) != 1:
            print(f"error: expected exactly one *-00001-of-*.gguf in {root}, "
                  f"found {len(candidates)}", file=sys.stderr)
            return 2
        first = candidates[0]
    first_path = first if os.path.isabs(first) else os.path.join(root, first)
    count = int(first_path.rsplit("-of-", 1)[1].split(".")[0])
    prefix = first_path.rsplit("-00001-of-", 1)[0]
    shards = [f"{prefix}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]

    c = Checker()
    headers = []
    for path in shards:
        if not c.check(os.path.isfile(path), f"missing shard {path}"):
            return finish(c, args)
        headers.append(inspect(path, keep_arrays=True))

    # --- layout -----------------------------------------------------------
    engram_tensor = "per_layer_token_embd.weight"
    engram_shards = [i for i, h in enumerate(headers)
                     if any(t["name"] == engram_tensor for t in h["tensors"])]
    c.check(len(engram_shards) == 1,
            f"expected exactly one Engram shard, found {engram_shards}")
    if len(engram_shards) != 1:
        return finish(c, args)
    engram_index = engram_shards[0]
    engram = headers[engram_index]
    c.check(len(engram["tensors"]) == 1,
            f"Engram shard holds {len(engram['tensors'])} tensors, expected 1")
    c.check(engram_index + 1 != 1 or count == 1,
            "Engram table sits in the metadata shard")

    total_tensors = sum(h["n_tensors"] for h in headers)
    declared = [h["kv"].get("split.tensors.count") for h in headers
                if "split.tensors.count" in h["kv"]]
    c.check(bool(declared), "no shard declares split.tensors.count")
    if declared:
        c.check(all(d == declared[0] for d in declared),
                f"split.tensors.count disagrees across shards: {declared}")
        c.check(declared[0] == total_tensors,
                f"shards hold {total_tensors} tensors, split declares {declared[0]}")
    for i, h in enumerate(headers):
        c.check(h["kv"].get("split.no") == i,
                f"shard {i + 1} declares split.no {h['kv'].get('split.no')}")
        c.check(h["kv"].get("split.count") == count,
                f"shard {i + 1} declares split.count {h['kv'].get('split.count')}")

    # --- backbone tensors -------------------------------------------------
    tensors = {}
    for i, h in enumerate(headers):
        if i == engram_index:
            continue
        for t in h["tensors"]:
            c.check(t["name"] not in tensors, f"duplicate tensor {t['name']}")
            tensors[t["name"]] = t

    meta = headers[0]["kv"]
    c.check(meta.get("general.architecture") == "deepseek41",
            f"architecture is {meta.get('general.architecture')!r}")
    c.check(meta.get("deepseek41.block_count") == N_LAYER, "block_count")
    c.check(meta.get("deepseek41.embedding_length") == N_EMBD, "embedding_length")
    c.check(meta.get("deepseek41.attention.head_count") == N_HEAD, "head_count")
    c.check(meta.get("deepseek41.attention.head_count_kv") == N_HEAD_KV, "head_count_kv")
    c.check(meta.get("deepseek41.attention.key_length") == N_HEAD_DIM, "key_length")
    c.check(meta.get("deepseek41.attention.value_length") == N_HEAD_DIM, "value_length")
    c.check(meta.get("deepseek41.rope.dimension_count") == N_ROT, "rope dims")
    c.check(meta.get("deepseek41.attention.q_lora_rank") == N_LORA_Q, "q_lora")
    c.check(meta.get("deepseek41.attention.output_lora_rank") == N_LORA_O, "o_lora")
    c.check(meta.get("deepseek41.attention.output_group_count") == N_OUT_GROUP, "groups")
    c.check(meta.get("deepseek41.attention.sliding_window") == N_SWA, "sliding window")
    c.check(meta.get("deepseek41.expert_count") == N_EXPERT, "expert_count")
    c.check(meta.get("deepseek41.expert_used_count") == N_EXPERT_USED, "expert_used_count")
    c.check(meta.get("deepseek41.expert_shared_count") == N_EXPERT_SHARED, "shared experts")
    c.check(meta.get("deepseek41.expert_feed_forward_length") == N_FF_EXP, "expert ff")
    c.check(meta.get("deepseek41.expert_gating_func") == 4, "gating function")
    c.check(meta.get("deepseek41.hash_layer_count") == 0, "hash_layer_count")
    c.check(meta.get("deepseek41.hyper_connection.count") == N_HC, "hyper connections")
    c.check(meta.get("deepseek41.hyper_connection.sinkhorn_iterations") == N_HC_ITER,
            "sinkhorn iterations")
    c.check(meta.get("deepseek41.attention.indexer.head_count") == N_INDEXER_HEAD, "indexer heads")
    c.check(meta.get("deepseek41.attention.indexer.key_length") == N_INDEXER_HEAD_DIM,
            "indexer key length")
    c.check(meta.get("deepseek41.attention.indexer.top_k") == N_INDEXER_TOP_K, "indexer top_k")
    c.check(meta.get("deepseek41.attention.indexer.candidate_block_size") == N_CANDIDATE_BLOCK_SIZE,
            "candidate block size")
    c.check(meta.get("deepseek41.attention.indexer.candidate_top_k_blocks") == N_CANDIDATE_TOPK_BLOCKS,
            "candidate top_k blocks")
    c.check(meta.get("deepseek41.attention.indexer.candidate_source_layer") == N_CANDIDATE_SOURCE_LAYER,
            "candidate source layer")
    c.check(meta.get("deepseek41.rope.scaling.original_context_length") == ROPE_ORIG_CTX,
            "rope original context")
    c.check(abs(float(meta.get("deepseek41.rope.freq_base", 0)) - ROPE_FREQ_BASE) < 1e-6, "rope base")
    c.check(abs(float(meta.get("deepseek41.rope.scaling.factor", 0)) - ROPE_SCALE_FACTOR) < 1e-6,
            "rope scale")
    c.check(abs(float(meta.get("deepseek41.attention.compress_rope_freq_base", 0))
                 - COMPRESS_ROPE_FREQ_BASE) < 1e-6, "compressed rope base")
    c.check(abs(float(meta.get("deepseek41.expert_weights_scale", 0)) - EXPERT_WEIGHT_SCALE) < 1e-6,
            "expert weights scale")
    c.check(meta.get("deepseek41.expert_weights_norm") is True, "expert weights norm")
    c.check(abs(float(meta.get("deepseek41.attention.layer_norm_rms_epsilon", 0)) - 1e-20) < 1e-25,
            "rms epsilon")
    c.check(abs(float(meta.get("deepseek41.hyper_connection.epsilon", 0)) - 1e-6) < 1e-12,
            "hc epsilon")
    c.check(meta.get("deepseek41.context_length") == 1048576, "native context")

    c.check(array_values(meta, "deepseek41.attention.kv_source_layers") == list(N_KV_SOURCE_LAYERS),
            "kv_source_layers")
    c.check(array_values(meta, "deepseek41.attention.indexer.source_layers")
            == list(N_INDEX_SOURCE_LAYERS), "indexer source layers")
    c.check(array_values(meta, "deepseek41.ple.layers") == list(N_ENGRAM_LAYERS),
            "ple layers")
    c.check(meta.get("deepseek41.ple.ngram_size") == N_ENGRAM_MAX_NGRAM, "ngram size")
    c.check(meta.get("deepseek41.ple.heads_per_ngram") == N_ENGRAM_HEADS, "heads per ngram")
    c.check(meta.get("deepseek41.embedding_length_per_layer_input") == N_ENGRAM_HEAD_DIM,
            "engram head dim")
    c.check(meta.get("deepseek41.engram.pad_token_id") == N_ENGRAM_PAD_TOKEN, "engram pad token")

    ratios = array_values(meta, "deepseek41.attention.compress_ratios")
    expected_ratios = [0 if il < 2 else (2 if il < N_CANDIDATE_SOURCE_LAYER else 1)
                       for il in range(N_LAYER)]
    c.check(isinstance(ratios, list) and ratios[:N_LAYER] == expected_ratios,
            f"compress_ratios {ratios[:N_LAYER] if isinstance(ratios, list) else None} != {expected_ratios}")
    c.check(isinstance(ratios, list) and all(r == 0 for r in ratios[N_LAYER:]),
            "compress_ratios tail is not zero")

    clamps = array_values(meta, "deepseek41.swiglu_clamp_exp")
    c.check(isinstance(clamps, list) and len(clamps) >= N_LAYER and all(
        isinstance(v, (int, float)) and abs(v - SWIGLU_CLAMP) < 1e-6
        for v in clamps[:N_LAYER]), "swiglu clamp exp")
    clamps = array_values(meta, "deepseek41.swiglu_clamp_shexp")
    c.check(isinstance(clamps, list) and len(clamps) >= N_LAYER and all(
        isinstance(v, (int, float)) and abs(v - SWIGLU_CLAMP) < 1e-6
        for v in clamps[:N_LAYER]), "swiglu clamp shexp")

    token_map = array_values(meta, "deepseek41.engram.token_map")
    c.check(isinstance(token_map, list) and len(token_map) == N_VOCAB,
            "engram token map length")
    if isinstance(token_map, list) and token_map:
        c.check(all(isinstance(v, int) for v in token_map), "engram token map ints")
        c.check(max(token_map) == N_ENGRAM_COMPRESSED_VOCAB - 1,
                f"engram token map max {max(token_map)}")
        c.check(len(set(token_map)) == N_ENGRAM_COMPRESSED_VOCAB,
                "engram token map does not cover the compressed vocabulary")
    head_vocab = array_values(meta, "deepseek41.ple.head_vocab_sizes")
    head_offsets = array_values(meta, "deepseek41.ple.head_offsets")
    expected_heads = len(N_ENGRAM_LAYERS) * N_ENGRAM_COLS
    c.check(isinstance(head_vocab, list) and len(head_vocab) == expected_heads,
            "engram head count")
    c.check(isinstance(head_offsets, list) and len(head_offsets) == expected_heads,
            "engram head offsets count")
    table = engram["tensors"][0] if len(engram["tensors"]) == 1 else None
    if table is not None:
        c.check(table["type"] in ENGRAM_TYPES, f"Engram row type {table['type']}")
    if (isinstance(head_vocab, list) and isinstance(head_offsets, list)
            and head_vocab and head_offsets
            and len(head_offsets) >= len(head_vocab)):
        row = 0
        for i, n in enumerate(head_vocab):
            c.check(head_offsets[i] == row, f"engram head offset {i}")
            row += n
        if table is not None:
            c.check(tuple(table["dims"]) == (N_ENGRAM_HEAD_DIM, row),
                    f"Engram table dims {table['dims']} != {(N_ENGRAM_HEAD_DIM, row)}")
            c.notes.append(f"Engram: shard {engram_index + 1}/{count}, "
                           f"{table['type']}, {table['dims'][1]:,} rows, "
                           f"{table['nbytes'] / 2**30:.2f} GiB")

    # --- per-layer tensors ------------------------------------------------
    q_dim = N_HEAD * N_HEAD_DIM
    group_dim = N_HEAD_DIM * (N_HEAD // N_OUT_GROUP)
    out_low = N_OUT_GROUP * N_LORA_O
    index_q = N_INDEXER_HEAD * N_INDEXER_HEAD_DIM
    engram_in = N_ENGRAM_COLS * N_ENGRAM_HEAD_DIM
    engram_out = N_EMBD * (N_HC + 1)
    hc_dim = N_EMBD * N_HC
    mixes = 2 * N_HC + N_HC * N_HC

    def need(name, dims, types=None, label=""):
        t = tensors.get(name)
        if t is None:
            c.fail(f"missing tensor {name}")
            return None
        if dims is not None and tuple(t["dims"]) != tuple(dims):
            c.fail(f"{name} dims {t['dims']} != {dims}")
        if types is not None and t["type"] not in types:
            c.fail(f"{name} type {t['type']} not in {sorted(types)}")
        return t

    need("token_embd.weight", (N_EMBD, N_VOCAB), DENSE_TYPES)
    need("output_norm.weight", (N_EMBD,), {"F32"})
    need("output.weight", (N_EMBD, N_VOCAB), DENSE_TYPES)

    for il in range(N_LAYER):
        p = f"blk.{il}."
        need(p + "hc_attn_fn.weight", (hc_dim, mixes), {"F32"})
        need(p + "hc_attn_scale.weight", (3,), {"F32"})
        need(p + "hc_attn_base.weight", (mixes,), {"F32"})
        need(p + "attn_norm.weight", (N_EMBD,), {"F32"})
        need(p + "attn_q_a.weight", (N_EMBD, N_LORA_Q), DENSE_TYPES)
        need(p + "attn_q_a_norm.weight", (N_LORA_Q,), {"F32"})
        need(p + "attn_q_b.weight", (N_LORA_Q, q_dim), DENSE_TYPES)
        need(p + "attn_kv.weight", (N_EMBD, N_HEAD_DIM), DENSE_TYPES)
        need(p + "attn_kv_a_norm.weight", (N_HEAD_DIM,), {"F32"})
        need(p + "attn_sinks.weight", (N_HEAD,), {"F32"})
        need(p + "attn_output_a.weight", (group_dim, out_low), DENSE_TYPES)
        need(p + "attn_output_b.weight", (out_low, N_EMBD), DENSE_TYPES)

        if il in N_KV_SOURCE_LAYERS:
            need(p + "attn_compressor_kv.weight", (N_EMBD, N_HEAD_DIM), DENSE_TYPES)
            need(p + "attn_compressor_norm.weight", (N_HEAD_DIM,), {"F32"})
            if il < N_CANDIDATE_SOURCE_LAYER:
                need(p + "attn_compressor_gate.weight", (N_EMBD, N_HEAD_DIM), DENSE_TYPES)
            else:
                c.check(p + "attn_compressor_gate.weight" not in tensors,
                        f"{p}attn_compressor_gate on a ratio-1 layer")
            need(p + "indexer.attn_k.weight", (N_HEAD_DIM, N_INDEXER_HEAD_DIM), DENSE_TYPES)
            need(p + "indexer.k_norm.weight", (N_INDEXER_HEAD_DIM,), {"F32"})
        if il in N_INDEX_SOURCE_LAYERS:
            need(p + "indexer.attn_q_b.weight", (N_LORA_Q, index_q), DENSE_TYPES)
            need(p + "indexer.proj.weight", (N_EMBD, N_INDEXER_HEAD), DENSE_TYPES)
        if il in N_ENGRAM_LAYERS:
            need(p + "engram_gate.weight", (N_EMBD, N_HC), {"F32"})
            need(p + "engram_kv.weight", (engram_in, engram_out), DENSE_TYPES)

        need(p + "hc_ffn_fn.weight", (hc_dim, mixes), {"F32"})
        need(p + "hc_ffn_scale.weight", (3,), {"F32"})
        need(p + "hc_ffn_base.weight", (mixes,), {"F32"})
        need(p + "ffn_norm.weight", (N_EMBD,), {"F32"})
        need(p + "ffn_gate_inp.weight", (N_EMBD, N_EXPERT), {"BF16", "F32"})
        need(p + "exp_probs_b.bias", (N_EXPERT,), {"F32"})
        need(p + "exp_probs_b_vl.bias", (N_EXPERT,), {"F32"})
        gate = need(p + "ffn_gate_exps.weight", (N_EMBD, N_FF_EXP, N_EXPERT),
                    ROUTED_GATE_UP_TYPES)
        up = need(p + "ffn_up_exps.weight", (N_EMBD, N_FF_EXP, N_EXPERT),
                  ROUTED_GATE_UP_TYPES)
        down = need(p + "ffn_down_exps.weight", (N_FF_EXP, N_EMBD, N_EXPERT),
                    ROUTED_DOWN_TYPES)
        if gate and up:
            c.check(gate["type"] == up["type"],
                    f"{p}gate/up expert types differ")
        if gate and down:
            c.check(down["type"] in ROUTED_DOWN_TYPES,
                    f"{p}down expert type {down['type']} unsupported")
        need(p + "ffn_gate_shexp.weight", (N_EMBD, N_FF_EXP), DENSE_TYPES)
        need(p + "ffn_up_shexp.weight", (N_EMBD, N_FF_EXP), DENSE_TYPES)
        need(p + "ffn_down_shexp.weight", (N_FF_EXP, N_EMBD), DENSE_TYPES)

    # --- tokenizer --------------------------------------------------------
    tok = array_values(meta, "tokenizer.ggml.tokens") or []
    c.check(isinstance(tok, list) and len(tok) == N_VOCAB,
            f"tokenizer has {len(tok) if isinstance(tok, list) else 'invalid'} tokens")
    c.check("tokenizer.chat_template" in meta, "chat template missing")
    c.check(meta.get("tokenizer.ggml.bos_token_id") == 0, "bos token")
    c.check(meta.get("tokenizer.ggml.eos_token_id") == 1, "eos token")
    c.check(meta.get("tokenizer.ggml.add_bos_token") is False, "add_bos")

    # --- DSpark -----------------------------------------------------------
    if args.dspark:
        d = inspect(args.dspark, keep_arrays=True)
        dkv = d["kv"]
        arch = dkv.get("general.architecture")
        lucebox = arch == "deepseek41-dflash-draft"
        c.check(arch == "dflash" or lucebox, "dspark arch")
        kp = arch + "."
        c.check(dkv.get(kp + "block_count") == DSPARK_STAGES, "dspark stages")
        c.check(dkv.get(kp + ("dflash.block_size" if lucebox else "block_size")) == DSPARK_BLOCK,
                "dspark block size")
        c.check(dkv.get(kp + "expert_count") == DSPARK_EXPERTS, "dspark experts")
        c.check(dkv.get(kp + "expert_used_count") == DSPARK_EXPERTS_USED,
                "dspark used experts")
        target_key = kp + ("dflash.target_layer_ids" if lucebox else "target_layers")
        c.check(array_values(dkv, target_key) == list(DSPARK_TARGET_LAYERS),
                f"dspark target layers {array_values(dkv, target_key)}")
        mask = dkv.get(kp + "dflash.mask_token_id",
                       dkv.get(kp + "mask_token_id",
                               dkv.get("tokenizer.ggml.mask_token_id")))
        c.check(mask == DSPARK_NOISE_TOKEN, f"dspark mask token {mask}")
        names = {t["name"]: t for t in d["tensors"]}
        c.check(len(names) == d["n_tensors"], "dspark tensor names unique")
        if lucebox:
            top = {
                "dflash.fc.weight": (len(DSPARK_TARGET_LAYERS) * N_EMBD, N_EMBD),
                "dflash.hidden_norm.weight": (N_EMBD,),
                "output_norm.weight": (N_EMBD,),
                "dflash.dspark.markov.w1": (DSPARK_MARKOV_RANK, N_VOCAB),
                "dflash.dspark.markov.w2": (DSPARK_MARKOV_RANK, N_VOCAB),
                "dflash.dspark.confidence.weight": (N_EMBD + DSPARK_MARKOV_RANK,),
            }
        else:
            top = {
                "fc.weight": (len(DSPARK_TARGET_LAYERS) * N_EMBD, N_EMBD),
                "enc.output_norm.weight": (N_EMBD,),
                "markov_w1.weight": (DSPARK_MARKOV_RANK, N_VOCAB),
                "markov_w2.weight": (DSPARK_MARKOV_RANK, N_VOCAB),
                "conf_proj.weight": (N_EMBD + DSPARK_MARKOV_RANK, 1),
            }
        for n, dims in top.items():
            t = names.get(n)
            c.check(t is not None and tuple(t["dims"]) == dims,
                    f"dspark {n}: {None if t is None else t['dims']} != {dims}")
        for s in range(DSPARK_STAGES):
            for suffix, dims in {
                "ffn_gate_exps.weight": (N_EMBD, N_FF_EXP, DSPARK_EXPERTS),
                "ffn_up_exps.weight": (N_EMBD, N_FF_EXP, DSPARK_EXPERTS),
                "ffn_down_exps.weight": (N_FF_EXP, N_EMBD, DSPARK_EXPERTS),
                "ffn_gate_inp.weight": (N_EMBD, DSPARK_EXPERTS),
                "attn_output_a.weight": (N_HEAD_DIM * (N_HEAD // N_OUT_GROUP),
                                         N_OUT_GROUP * N_LORA_O),
            }.items():
                t = names.get(f"blk.{s}.{suffix}")
                c.check(t is not None and tuple(t["dims"]) == dims,
                        f"dspark blk.{s}.{suffix} shape")
        c.notes.append(f"DSpark: {d['n_tensors']} tensors, "
                       f"{d['tensor_bytes'] / 2**30:.2f} GiB")

    # --- vision -----------------------------------------------------------
    if args.mmproj:
        v = inspect(args.mmproj, keep_arrays=True)
        vkv = v["kv"]
        c.check(vkv.get("general.architecture") == "clip", "mmproj arch")
        c.check(vkv.get("clip.projector_type") == "deepseek41v", "mmproj projector")
        for key, want in VISION.items():
            c.check(vkv.get(key) == want, f"{key} {vkv.get(key)} != {want}")
        c.check(abs(float(vkv.get("clip.vision.attention.layer_norm_epsilon", 0)) - 1e-6) < 1e-12,
                "mmproj epsilon")
        c.check(array_values(vkv, "clip.vision.image_mean") == [0.5, 0.5, 0.5],
                "mmproj image mean")
        c.check(array_values(vkv, "clip.vision.image_std") == [0.5, 0.5, 0.5],
                "mmproj image std")
        vn = {t["name"]: t for t in v["tensors"]}
        for n, dims in {"v.patch_embd.weight": (14, 14, 3, 1024),
                        "mm.1.weight": (1024 * 9, 5120),
                        "mm.2.weight": (5120, 5120)}.items():
            t = vn.get(n)
            c.check(t is not None and tuple(t["dims"]) == dims, f"mmproj {n} shape")
        c.check(len(vn) == 298, f"mmproj tensor count {len(vn)}")
        c.notes.append(f"Vision: {v['n_tensors']} tensors, "
                       f"{v['tensor_bytes'] / 2**20:.1f} MiB")

    # --- resident / streamed accounting ----------------------------------
    routed = [n for n in tensors if n.endswith("ffn_gate_exps.weight")
              or n.endswith("ffn_up_exps.weight") or n.endswith("ffn_down_exps.weight")]
    routed_bytes = sum(tensors[n]["nbytes"] for n in routed)
    total_bytes = sum(t["nbytes"] for t in tensors.values())
    c.notes.append(f"Backbone: {len(tensors)} tensors, {total_bytes / 2**30:.2f} GiB")
    c.notes.append(f"Routed experts: {len(routed)} tensors, {routed_bytes / 2**30:.2f} GiB "
                   f"({N_EXPERT} experts in all {N_LAYER} layers)")
    c.notes.append(f"Not routed (dense + shared + head): {(total_bytes - routed_bytes) / 2**30:.2f} GiB")

    return finish(c, args)


def finish(c, args):
    if args.json:
        print(json.dumps({"ok": not c.failures, "failures": c.failures,
                          "notes": c.notes}, indent=2))
    else:
        for note in c.notes:
            print(f"  ok  {note}")
        if c.failures:
            print()
            for f in c.failures:
                print(f"FAIL  {f}")
            print(f"\n{len(c.failures)} check(s) failed")
        else:
            print("\nall static compatibility checks passed")
    return 0 if not c.failures else 1


if __name__ == "__main__":
    sys.exit(main())
