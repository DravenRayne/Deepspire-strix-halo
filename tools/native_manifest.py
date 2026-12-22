#!/usr/bin/env python3
"""Validate and fingerprint a converted native-precision backbone.

Reads GGUF headers only unless --hash is given. Checks the lossless layout
(40 layers, 384 experts, MXFP4 routed experts, MXFP8 dense, BF16 embedding and
head, F32 norms/router) and writes a manifest carrying sizes, per-shard
SHA-256 and the external Engram identity. The manifest is what the native
profile and the runtime cache identity use.

  tools/native_manifest.py --dir ".../DeepSeek-V4.1-Flash-1214-Native-Lossless" \
      --engram ".../DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file" \
      [--hash]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_inspect import inspect  # noqa: E402

GIB = 1024 ** 3
LAYERS = 40
EXPERTS = 384
MXFP4, MXFP8, BF16, F32 = 39, 43, 30, 0

EXPERT_SUFFIXES = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")


def sha256_file(path: str, chunk: int = 64 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sidecar_sha256(path: str) -> str:
    """First SHA-256 token from a sidecar file (two- or three-field lines)."""
    try:
        text = open(path, encoding="ascii", errors="replace").read()
    except OSError:
        return ""
    for line in text.splitlines():
        for token in line.split():
            if len(token) == 64 and all(ch in "0123456789abcdefABCDEF" for ch in token):
                return token.lower()
    return ""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--engram", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--hash", action="store_true")
    args = ap.parse_args(argv)

    shards = sorted(f for f in os.listdir(args.dir) if f.endswith(".gguf"))
    if not shards:
        raise SystemExit("no GGUF shards in " + args.dir)
    prefix = shards[0].rsplit("-00001-of-", 1)[0]
    count = int(shards[0].rsplit("-of-", 1)[1].split(".")[0])
    expected = [f"{prefix}-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]
    missing = [f for f in expected if f not in shards]
    if missing:
        raise SystemExit("missing shards: " + ", ".join(missing))

    headers = [inspect(os.path.join(args.dir, f)) for f in expected]
    problems = []
    tensors = {}
    total_tensors = 0
    for i, (name, h) in enumerate(zip(expected, headers)):
        total_tensors += h["n_tensors"]
        kv = h["kv"]
        if kv.get("split.no") != i:
            problems.append(f"{name}: split.no {kv.get('split.no')} != {i}")
        if kv.get("split.count") != count:
            problems.append(f"{name}: split.count {kv.get('split.count')} != {count}")
        for t in h["tensors"]:
            if t["name"] in tensors:
                problems.append(f"{name}: duplicate tensor {t['name']}")
            tensors[t["name"]] = t
    declared = [h["kv"].get("split.tensors.count") for h in headers]
    if any(d is None for d in declared):
        problems.append("one or more shards lack split.tensors.count")
    elif any(d != declared[0] for d in declared):
        problems.append(f"split.tensors.count disagrees across shards: {declared}")
    elif declared[0] != total_tensors:
        problems.append(f"tensor total {total_tensors} != declared {declared[0]}")

    meta = headers[0]["kv"]
    for key, want in (("general.architecture", "deepseek41"),
                      ("deepseek41.block_count", LAYERS),
                      ("deepseek41.expert_count", EXPERTS)):
        if meta.get(key) != want:
            problems.append(f"{key} = {meta.get(key)!r}, expected {want!r}")

    def need(name, dims=None, types=None):
        t = tensors.get(name)
        if t is None:
            problems.append(f"missing {name}")
            return
        if dims is not None and tuple(t["dims"]) != tuple(dims):
            problems.append(f"{name}: dims {t['dims']} != {dims}")
        if types is not None and t["type_id"] not in types:
            problems.append(f"{name}: type {t['type']} not in {types}")

    need("token_embd.weight", (5120, 129280), {BF16})
    need("output.weight", (5120, 129280), {BF16})
    need("output_norm.weight", (5120,), {F32})
    for il in range(LAYERS):
        p = f"blk.{il}."
        need(p + "ffn_gate_inp.weight", (5120, EXPERTS), {F32})
        need(p + "ffn_gate_exps.weight", (5120, 2304, EXPERTS), {MXFP4})
        need(p + "ffn_up_exps.weight", (5120, 2304, EXPERTS), {MXFP4})
        need(p + "ffn_down_exps.weight", (2304, 5120, EXPERTS), {MXFP4})
        need(p + "ffn_gate_shexp.weight", (5120, 2304), {MXFP8})
        need(p + "ffn_up_shexp.weight", (5120, 2304), {MXFP8})
        need(p + "ffn_down_shexp.weight", (2304, 5120), {MXFP8})
        need(p + "attn_q_a.weight", (5120, 1280), {MXFP8})
        need(p + "attn_q_b.weight", (1280, 32768), {MXFP8})
        need(p + "attn_kv.weight", (5120, 512), {MXFP8})
        need(p + "attn_output_a.weight", (4096, 8192), {MXFP8})
        need(p + "attn_output_b.weight", (8192, 5120), {MXFP8})
        need(p + "attn_norm.weight", (5120,), {F32})
        need(p + "ffn_norm.weight", (5120,), {F32})

    files = []
    total_bytes = 0
    for name, h in zip(expected, headers):
        path = os.path.join(args.dir, name)
        entry = {"name": name, "bytes": os.path.getsize(path),
                 "tensors": h["n_tensors"]}
        if args.hash:
            entry["sha256"] = sha256_file(path)
        files.append(entry)
        total_bytes += entry["bytes"]

    if not os.path.isfile(args.engram):
        engram_size = 0
        engram_sha = ""
        problems.append(f"Engram file missing: {args.engram}")
    else:
        engram_size = os.path.getsize(args.engram)
        engram_sha = sidecar_sha256(args.engram + ".sha256")
        if args.hash:
            actual = sha256_file(args.engram)
            if engram_sha and engram_sha != actual:
                problems.append(
                    f"Engram SHA-256 {actual} does not match sidecar {engram_sha}")
            engram_sha = actual
    if engram_size != 202758032592:
        problems.append(f"Engram size {engram_size} != 202758032592")

    out = {
        "schema": "deepriver-native-manifest-v1",
        "backbone": "DeepSeek-V4.1-Flash-1214 lossless",
        "converter": "libosmos v0.31.0 ds4_lossless_gguf.py (MIT)",
        "format": {"experts": "MXFP4", "dense": "MXFP8",
                   "embedding": "BF16", "head": "BF16", "small": "F32/BF16"},
        "shards": files,
        "shard_count": count,
        "tensor_count": total_tensors,
        "backbone_bytes": total_bytes,
        "engram": {"path": args.engram, "bytes": engram_size,
                   "type": "MXFP8", "sha256": engram_sha},
        "problems": problems,
    }
    outpath = args.out or os.path.join(args.dir, "native-manifest.json")
    with open(outpath, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"shards {count}, tensors {total_tensors}, backbone {total_bytes/GIB:.2f} GiB")
    print(f"engram {engram_size/1e9:.2f} GB ({engram_sha[:16] + '...' if engram_sha else 'no sidecar hash'})")
    print(f"manifest: {outpath}")
    if problems:
        for p in problems:
            print("FAIL", p)
        return 1
    print("native manifest: valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
