#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline verifier for DeepRiver/Crucible v3 EXL3 expert sidecars.

This is the one-time/full integrity pass. DeepRiver's runtime deliberately
does not hash the 98.7 GiB sidecar or 109 GiB source pack at startup; it only
parses manifest.tsv and compares the pinned checkpoint fingerprint and optional
sidecar_id. Run this tool after building a sidecar, or when auditing one.

Checks:
  * manifest.tsv v3 metadata, exact columns, geometry, all layer/expert rows,
    alignment, section bounds/sizes/overlap, record alignment/no overlap,
    duplicate/missing experts, per-record SHA-256 hex.
  * manifest.json consistency with manifest.tsv and sidecar_id =
    SHA-256(manifest.tsv bytes).
  * experts.bin size and every record's SHA-256 (unless --manifest-only).
  * with --root: source pack checkpoint fingerprint (re-hashes all direct
    non-Engram safetensors shards) and fail-closed `.bias` marker scan.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import struct
import sys
import time
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import build_dsv41_expert_sidecar as builder  # noqa: E402

FORMAT = "crucible-dsv41-expert-sidecar"
VERSION = 3
RECORD_ALIGN = 4096
SECTION_ALIGN = 256
HEX64 = re.compile(r"^[0-9a-f]{64}$")
UINT_RE = re.compile(r"^(0|[1-9][0-9]*)$")
SUPPORTED_ROUTED_WIDTHS = (1, 15, 2, 25)
COLUMNS = (
    ["layer", "expert", "offset", "length"]
    + [
        f"{p}_{suffix}"
        for p in ("w1", "w2", "w3")
        for suffix in (
            "k",
            "tiles_off",
            "tiles_bytes",
            "in_off",
            "in_bytes",
            "out_off",
            "out_bytes",
        )
    ]
    + ["sha256"]
)


class VerifyError(RuntimeError):
    pass


def parse_uint(text: str, what: str) -> int:
    if not UINT_RE.match(text):
        raise VerifyError(f"invalid {what}: {text!r}")
    value = int(text)
    if value > 0xFFFFFFFFFFFFFFFF:
        raise VerifyError(f"{what} out of range: {text!r}")
    return value


def parse_int(text: str, what: str) -> int:
    if not text or text[0] in "+-":
        raise VerifyError(f"invalid {what}: {text!r}")
    return parse_uint(text, what)


def width_code_from_trellis_words(words_u16: int) -> int:
    if words_u16 == 24:
        return 15
    if words_u16 == 40:
        return 25
    if words_u16 == 56:
        return 35
    if 16 <= words_u16 <= 128 and words_u16 % 16 == 0:
        return words_u16 // 16
    return -1


def tile_dwords(k: int) -> int:
    if k > 8 and k % 10 == 5 and 1 <= k // 10 <= 6:
        return 4 * (2 * (k // 10) + 1)
    if 1 <= k <= 8:
        return 8 * k
    raise VerifyError(f"unsupported EXL3 width code {k}")


def parse_manifest_tsv(data: bytes, expected: dict | None = None):
    """Parse manifest.tsv bytes; returns (meta, records) or raises VerifyError.

    Mirrors Crucible's Dsv41ExpertStore::LoadManifest checks plus DeepRiver's
    routed width set and optional pinned metadata values.
    """
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VerifyError(f"manifest.tsv is not UTF-8: {exc}") from exc
    lines = text.splitlines()
    metadata: dict[str, str] = {}
    saw_columns = False
    saw_any = False
    records: dict[tuple[int, int], dict] = {}
    for line_no, line in enumerate(lines, 1):
        if not line:
            continue
        saw_any = True
        if line.startswith("#"):
            if saw_columns:
                raise VerifyError(
                    f"manifest.tsv:{line_no}: metadata after columns header"
                )
            body = line[1:].lstrip(" \t")
            if "=" not in body:
                raise VerifyError(f"manifest.tsv:{line_no}: bad metadata line")
            key, value = body.split("=", 1)
            if not key:
                raise VerifyError(f"manifest.tsv:{line_no}: empty metadata key")
            if key in metadata:
                raise VerifyError(
                    f"manifest.tsv:{line_no}: duplicate metadata {key}"
                )
            metadata[key] = value
            continue
        if not saw_columns:
            if line.split("\t") != COLUMNS:
                raise VerifyError(
                    f"manifest.tsv:{line_no}: unexpected columns header"
                )
            meta = metadata
            if len(meta) != 7:
                raise VerifyError(
                    f"manifest.tsv: expected 7 metadata keys, saw {len(meta)}: "
                    f"{sorted(meta)}"
                )
            expected_meta = {
                "format": FORMAT,
                "version": str(VERSION),
            }
            for key, want in expected_meta.items():
                if meta.get(key) != want:
                    raise VerifyError(
                        f"manifest.tsv: metadata {key}={meta.get(key)!r}, "
                        f"expected {want!r}"
                    )
            for key in (
                "layers",
                "experts",
                "hidden",
                "inter",
                "checkpoint_fingerprint",
            ):
                if key not in meta:
                    raise VerifyError(f"manifest.tsv: missing metadata {key}")
            layers = parse_int(meta["layers"], "manifest layers")
            experts = parse_int(meta["experts"], "manifest experts")
            hidden = parse_int(meta["hidden"], "manifest hidden")
            inter = parse_int(meta["inter"], "manifest inter")
            if layers <= 0 or experts <= 0 or hidden <= 0 or inter <= 0:
                raise VerifyError("manifest.tsv: non-positive geometry")
            if len(meta) != 7:
                raise VerifyError("manifest.tsv: unexpected metadata key set")
            fingerprint = meta["checkpoint_fingerprint"]
            if not HEX64.match(fingerprint):
                raise VerifyError(
                    "manifest.tsv: checkpoint_fingerprint is not lowercase SHA-256"
                )
            for key, want in (expected or {}).items():
                if key in meta and meta[key] != str(want):
                    raise VerifyError(
                        f"manifest.tsv: pinned {key}={meta[key]!r}, "
                        f"expected {want!r}"
                    )
                if key not in meta and key in (
                    "format",
                    "version",
                    "layers",
                    "experts",
                    "hidden",
                    "inter",
                    "checkpoint_fingerprint",
                ):
                    raise VerifyError(f"manifest.tsv: missing metadata {key}")
            meta["__layers_int"] = layers
            meta["__experts_int"] = experts
            meta["__hidden_int"] = hidden
            meta["__inter_int"] = inter
            saw_columns = True
            continue
        fields = line.split("\t")
        if len(fields) != 26:
            raise VerifyError(
                f"manifest.tsv:{line_no}: expected 26 fields, got {len(fields)}"
            )
        layer = parse_int(fields[0], f"manifest.tsv:{line_no} layer")
        expert = parse_int(fields[1], f"manifest.tsv:{line_no} expert")
        if layer >= meta["__layers_int"] or expert >= meta["__experts_int"]:
            raise VerifyError(
                f"manifest.tsv:{line_no}: layer/expert out of range"
            )
        offset = parse_uint(fields[2], f"manifest.tsv:{line_no} offset")
        length = parse_uint(fields[3], f"manifest.tsv:{line_no} length")
        if length == 0 or offset % RECORD_ALIGN or length % RECORD_ALIGN:
            raise VerifyError(
                f"manifest.tsv:{line_no}: unaligned or empty record"
            )
        sha = fields[25]
        if not HEX64.match(sha):
            raise VerifyError(f"manifest.tsv:{line_no}: invalid record sha256")
        spans: list[tuple[int, int]] = []
        proj_flat: dict[str, int] = {}
        in_dims = (meta["__hidden_int"], meta["__inter_int"], meta["__hidden_int"])
        out_dims = (meta["__inter_int"], meta["__hidden_int"], meta["__inter_int"])
        for idx, p in enumerate(("w1", "w2", "w3")):
            base = 4 + idx * 7
            k = parse_int(fields[base], f"manifest.tsv:{line_no} {p}_k")
            if k not in SUPPORTED_ROUTED_WIDTHS:
                raise VerifyError(
                    f"manifest.tsv:{line_no}: unsupported routed width code "
                    f"{k} for {p}"
                )
            try:
                d = tile_dwords(k)
            except VerifyError as exc:
                raise VerifyError(f"manifest.tsv:{line_no}: {exc}") from exc
            tiles_off = parse_uint(fields[base + 1], f"{p}_tiles_off")
            tiles_bytes = parse_uint(fields[base + 2], f"{p}_tiles_bytes")
            in_off = parse_uint(fields[base + 3], f"{p}_in_off")
            in_bytes = parse_uint(fields[base + 4], f"{p}_in_bytes")
            out_off = parse_uint(fields[base + 5], f"{p}_out_off")
            out_bytes = parse_uint(fields[base + 6], f"{p}_out_bytes")
            for off in (tiles_off, in_off, out_off):
                if off % SECTION_ALIGN:
                    raise VerifyError(
                        f"manifest.tsv:{line_no}: unaligned {p} section"
                    )
            exp_tiles = (
                (out_dims[idx] // 16)
                * (in_dims[idx] // 16)
                * d
                * 4
            )
            exp_in = in_dims[idx] * 2
            exp_out = out_dims[idx] * 2
            if (
                tiles_bytes != exp_tiles
                or in_bytes != exp_in
                or out_bytes != exp_out
            ):
                raise VerifyError(
                    f"manifest.tsv:{line_no}: {p} section sizes do not match "
                    "manifest geometry"
                )
            for off, size, label in (
                (tiles_off, tiles_bytes, "tiles"),
                (in_off, in_bytes, "in"),
                (out_off, out_bytes, "out"),
            ):
                if off > length or size > length - off:
                    raise VerifyError(
                        f"manifest.tsv:{line_no}: {p}.{label} outside record"
                    )
                spans.append((off, off + size))
            proj_flat[f"{p}_k"] = k
            proj_flat[f"{p}_in_dim"] = in_dims[idx]
            proj_flat[f"{p}_out_dim"] = out_dims[idx]
            proj_flat[f"{p}_tiles_off"] = tiles_off
            proj_flat[f"{p}_tiles_bytes"] = tiles_bytes
            proj_flat[f"{p}_in_off"] = in_off
            proj_flat[f"{p}_in_bytes"] = in_bytes
            proj_flat[f"{p}_out_off"] = out_off
            proj_flat[f"{p}_out_bytes"] = out_bytes
        spans.sort()
        for i in range(1, len(spans)):
            if spans[i][0] < spans[i - 1][1]:
                raise VerifyError(
                    f"manifest.tsv:{line_no}: overlapping sections in record"
                )
        key = (layer, expert)
        if key in records:
            raise VerifyError(
                f"manifest.tsv:{line_no}: duplicate entry {key}"
            )
        records[key] = {
            "layer": layer,
            "expert": expert,
            "offset": offset,
            "length": length,
            "sha256": sha,
            **proj_flat,
        }
    if not saw_any:
        raise VerifyError("manifest.tsv is empty")
    if not saw_columns:
        raise VerifyError("manifest.tsv: missing columns header")
    meta.pop("__layers_int")
    meta.pop("__experts_int")
    meta.pop("__hidden_int")
    meta.pop("__inter_int")
    total = int(metadata["layers"]) * int(metadata["experts"])
    if len(records) != total:
        raise VerifyError(
            f"manifest.tsv: has {len(records)} of {total} experts"
        )
    return metadata, records


def check_manifest_json(
    path: Path, manifest_bytes: bytes, meta: dict, records: dict, bin_size: int
) -> str:
    """Validate manifest.json against manifest.tsv; returns computed sidecar_id."""
    computed_id = hashlib.sha256(manifest_bytes).hexdigest()
    if not path.is_file():
        raise VerifyError(f"missing manifest.json: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise VerifyError(f"invalid manifest.json: {exc}") from exc
    if not isinstance(doc, dict):
        raise VerifyError("manifest.json is not an object")
    expect_top = {
        "format": FORMAT,
        "version": VERSION,
        "bin": "experts.bin",
        "alignment": SECTION_ALIGN,
        "record_alignment": RECORD_ALIGN,
        "layers": int(meta["layers"]),
        "experts_per_layer": int(meta["experts"]),
        "hidden_size": int(meta["hidden"]),
        "moe_intermediate_size": int(meta["inter"]),
        "checkpoint_fingerprint": meta["checkpoint_fingerprint"],
        "records": len(records),
        "bin_bytes": bin_size,
    }
    for key, want in expect_top.items():
        if doc.get(key) != want:
            raise VerifyError(
                f"manifest.json: {key}={doc.get(key)!r}, expected {want!r}"
            )
    if "sidecar_id" in doc and doc["sidecar_id"] != computed_id:
        raise VerifyError(
            f"manifest.json: sidecar_id={doc.get('sidecar_id')!r}, "
            f"expected SHA-256(manifest.tsv)={computed_id!r}"
        )
    experts = doc.get("experts")
    if not isinstance(experts, list) or len(experts) != len(records):
        raise VerifyError("manifest.json: experts array count mismatch")
    seen: set[tuple[int, int]] = set()
    for entry in experts:
        if not isinstance(entry, dict):
            raise VerifyError("manifest.json: non-object expert entry")
        try:
            key = (int(entry["layer"]), int(entry["expert"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise VerifyError(f"manifest.json: bad expert key: {exc}") from exc
        if key in seen:
            raise VerifyError(f"manifest.json: duplicate expert {key}")
        seen.add(key)
        row = records.get(key)
        if row is None:
            raise VerifyError(f"manifest.json: unknown expert {key}")
        if entry.get("offset") != row["offset"] or entry.get("length") != row["length"]:
            raise VerifyError(f"manifest.json: span mismatch for {key}")
        if entry.get("sha256") != row["sha256"]:
            raise VerifyError(f"manifest.json: sha256 mismatch for {key}")
        for p in ("w1", "w2", "w3"):
            jp = entry.get(p)
            if not isinstance(jp, dict):
                raise VerifyError(f"manifest.json: missing {p} for {key}")
            rp = {
                "k": jp.get("k"),
                "in_dim": jp.get("in_dim"),
                "out_dim": jp.get("out_dim"),
                "tiles_off": jp.get("tiles_off"),
                "tiles_bytes": jp.get("tiles_bytes"),
                "in_off": jp.get("in_scale_off"),
                "in_bytes": jp.get("in_scale_bytes"),
                "out_off": jp.get("out_scale_off"),
                "out_bytes": jp.get("out_scale_bytes"),
            }
            if rp != {k: row[f"{p}_{k}"] for k in rp}:
                raise VerifyError(
                    f"manifest.json: {p} mismatch for expert {key}"
                )
    return computed_id


def hash_records(bin_path: Path, records: dict, workers: int) -> None:
    ordered = sorted(records.values(), key=lambda r: r["offset"])
    previous_end = 0
    spans = []
    for row in ordered:
        if row["offset"] < previous_end:
            raise VerifyError(
                f"overlapping records at layer {row['layer']} expert {row['expert']}"
            )
        end = row["offset"] + row["length"]
        previous_end = end
        spans.append((row["offset"], row["length"], row["sha256"], row["layer"], row["expert"]))
    file_size = bin_path.stat().st_size
    if spans and spans[-1][0] + spans[-1][1] > file_size:
        raise VerifyError("manifest record lies outside experts.bin")

    fd = os.open(bin_path, os.O_RDONLY)
    try:
        def verify_one(item):
            offset, length, want, layer, expert = item
            h = hashlib.sha256()
            pos = 0
            chunk = 4 << 20
            while pos < length:
                want_len = min(chunk, length - pos)
                data = os.pread(fd, want_len, offset + pos)
                if len(data) != want_len:
                    raise VerifyError(
                        f"short read for layer {layer} expert {expert}"
                    )
                h.update(data)
                pos += want_len
            got = h.hexdigest()
            if got != want:
                raise VerifyError(
                    f"record digest mismatch at layer {layer} expert {expert}: "
                    f"got {got}, want {want}"
                )

        if workers <= 1:
            for item in spans:
                verify_one(item)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                # Keep a bounded window of queued jobs.
                futures = set()
                it = iter(spans)
                for _ in range(workers * 2):
                    try:
                        futures.add(pool.submit(verify_one, next(it)))
                    except StopIteration:
                        break
                while futures:
                    done, futures = concurrent.futures.wait(
                        futures, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    for fut in done:
                        fut.result()
                        try:
                            futures.add(pool.submit(verify_one, next(it)))
                        except StopIteration:
                            pass
    finally:
        os.close(fd)


def verify_sidecar(
    sidecar: Path,
    root: Path | None = None,
    manifest_only: bool = False,
    workers: int = 4,
    expected_sidecar_id: str | None = None,
    expected_fingerprint: str | None = None,
) -> dict:
    sidecar = sidecar.resolve()
    manifest_path = sidecar / "manifest.tsv"
    json_path = sidecar / "manifest.json"
    bin_path = sidecar / "experts.bin"
    try:
        manifest_bytes = manifest_path.read_bytes()
    except OSError as exc:
        raise VerifyError(f"cannot read {manifest_path}: {exc}") from exc
    expected = {}
    if expected_sidecar_id:
        expected["sidecar_id"] = expected_sidecar_id
    if expected_fingerprint:
        expected["checkpoint_fingerprint"] = expected_fingerprint
    meta, records = parse_manifest_tsv(manifest_bytes, expected)
    computed_sidecar_id = hashlib.sha256(manifest_bytes).hexdigest()
    if expected_sidecar_id and computed_sidecar_id != expected_sidecar_id:
        raise VerifyError(
            f"manifest.tsv sidecar_id {computed_sidecar_id} != pinned "
            f"{expected_sidecar_id}"
        )
    if not bin_path.is_file():
        raise VerifyError(f"missing {bin_path}")
    bin_size = bin_path.stat().st_size
    computed = check_manifest_json(json_path, manifest_bytes, meta, records, bin_size)
    if computed != computed_sidecar_id:
        raise VerifyError("manifest.tsv SHA-256 mismatch")
    for row in records.values():
        if row["offset"] + row["length"] > bin_size:
            raise VerifyError(
                f"record outside experts.bin at layer {row['layer']} "
                f"expert {row['expert']}"
            )
    if root is not None:
        root = root.resolve()
        actual_fp = builder.checkpoint_fingerprint(root)
        if actual_fp != meta["checkpoint_fingerprint"]:
            raise VerifyError(
                "source checkpoint fingerprint mismatch: "
                f"got {actual_fp}, manifest has {meta['checkpoint_fingerprint']}"
            )
        builder.reject_expert_bias(
            json.loads((root / "model.safetensors.index.json").read_text())[
                "weight_map"
            ].keys()
        )
    if not manifest_only:
        t0 = time.time()
        hash_records(bin_path, records, workers)
        dt = time.time() - t0
        print(
            f"verified {len(records)} records, {bin_size} bytes in {dt:.1f}s "
            f"({bin_size / 2**30 / max(dt, 1e-9):.2f} GiB/s)",
            file=sys.stderr,
        )
    sizes = sorted({r["length"] for r in records.values()})
    return {
        "records": len(records),
        "bin_bytes": bin_size,
        "sidecar_id": computed_sidecar_id,
        "fingerprint": meta["checkpoint_fingerprint"],
        "size_classes": len(sizes),
        "min_record_bytes": sizes[0],
        "max_record_bytes": sizes[-1],
        "records_by_k": {
            p: {
                str(k): sum(
                    1 for r in records.values() if r[f"{p}_k"] == k
                )
                for k in SUPPORTED_ROUTED_WIDTHS
            }
            for p in ("w1", "w2", "w3")
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sidecar", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=None,
                    help="re-hash the source checkpoint fingerprint too")
    ap.add_argument("--manifest-only", action="store_true",
                    help="skip the experts.bin record SHA-256 pass")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--expected-sidecar-id", default=None)
    ap.add_argument("--expected-fingerprint", default=None)
    args = ap.parse_args()
    try:
        info = verify_sidecar(
            args.sidecar,
            root=args.root,
            manifest_only=args.manifest_only,
            workers=max(1, args.workers),
            expected_sidecar_id=args.expected_sidecar_id,
            expected_fingerprint=args.expected_fingerprint,
        )
    except VerifyError as exc:
        print(f"verify_exl3_sidecar: FAIL: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(info, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
