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
  * manifest.json consistency with manifest.tsv, sidecar_id =
    SHA-256(manifest.tsv bytes), and a valid whole-file bin_sha256 (bound to
    CURRENT bin_sha256 for generation layouts).
  * experts.bin size, every record's SHA-256, and the whole-file SHA-256
    against both manifest.json and CURRENT (unless --manifest-only, which
    skips hashing experts.bin and therefore cannot check its digest).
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
import stat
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


GENERATION_FORMAT = builder.GENERATION_FORMAT
GENERATIONS_DIR = builder.GENERATIONS_DIR
CURRENT_FILE = builder.CURRENT_FILE


class VerifyError(RuntimeError):
    pass


class VerifyRetry(VerifyError):
    pass


def open_regular_nofollow(path: Path, label: str):
    """Open a regular file without following a final-component symlink."""
    flags = (os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
             | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_NONBLOCK", 0))
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise VerifyError(f"cannot open {label} {path}: {exc}") from exc
    try:
        st = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        raise VerifyError(f"cannot stat {label} {path}: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise VerifyError(f"{label} is not a regular file: {path}")
    return fd, st.st_size


def read_regular_nofollow_with_stat(
    path: Path, label: str, max_bytes: int | None = None
) -> tuple[bytes, os.stat_result]:
    fd, size = open_regular_nofollow(path, label)
    try:
        st = os.fstat(fd)
        if max_bytes is not None and size > max_bytes:
            raise VerifyError(f"{label} is too large: {path} ({size} bytes)")
        chunks = []
        remaining = size
        while remaining:
            data = os.read(fd, min(1 << 20, remaining))
            if not data:
                raise VerifyError(f"short read of {label} {path}")
            chunks.append(data)
            remaining -= len(data)
        return b"".join(chunks), st
    except OSError as exc:
        raise VerifyError(f"cannot read {label} {path}: {exc}") from exc
    finally:
        os.close(fd)


def read_regular_nofollow(path: Path, label: str, max_bytes: int | None = None) -> bytes:
    data, _st = read_regular_nofollow_with_stat(path, label, max_bytes)
    return data


def parse_generation_pointer(data: bytes) -> dict:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise VerifyError(f"CURRENT is not UTF-8: {exc}") from exc
    values: dict[str, str] = {}
    for line_no, line in enumerate(text.splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        if not sep or not key:
            raise VerifyError(f"CURRENT:{line_no}: malformed line")
        if key in values:
            raise VerifyError(f"CURRENT:{line_no}: duplicate {key}")
        values[key] = value
    required = {"format", "generation", "sidecar_id", "bin_sha256", "bin_bytes"}
    if set(values) != required:
        raise VerifyError("CURRENT: unexpected or missing fields")
    if values["format"] != GENERATION_FORMAT:
        raise VerifyError(f"CURRENT: format={values['format']!r}")
    if not builder.is_generation_name(values["generation"]):
        raise VerifyError("CURRENT: invalid generation name")
    for key in ("sidecar_id", "bin_sha256"):
        if not HEX64.match(values[key]):
            raise VerifyError(f"CURRENT: invalid {key}")
    if not UINT_RE.match(values["bin_bytes"]):
        raise VerifyError("CURRENT: invalid bin_bytes")
    return {
        "format": values["format"],
        "generation": values["generation"],
        "sidecar_id": values["sidecar_id"],
        "bin_sha256": values["bin_sha256"],
        "bin_bytes": int(values["bin_bytes"]),
    }


def resolve_sidecar(sidecar: Path) -> dict:
    base = sidecar.resolve()
    current_path = base / CURRENT_FILE
    try:
        st = os.lstat(current_path)
    except FileNotFoundError:
        return {"base": base, "dir": base, "current": None,
                "current_bytes": None, "current_stat": None}
    if not stat.S_ISREG(st.st_mode):
        raise VerifyError(f"{CURRENT_FILE} is not a regular file: {current_path}")
    current_bytes, current_stat = read_regular_nofollow_with_stat(
        current_path, CURRENT_FILE, max_bytes=4096)
    pointer = parse_generation_pointer(current_bytes)
    gen_dir = base / GENERATIONS_DIR / pointer["generation"]
    for path, label in ((base / GENERATIONS_DIR, GENERATIONS_DIR),
                        (gen_dir, pointer["generation"])):
        try:
            gst = os.lstat(path)
        except FileNotFoundError as exc:
            raise VerifyRetry(f"sidecar generation disappeared: {label}") from exc
        if not stat.S_ISDIR(gst.st_mode):
            raise VerifyError(f"{label} is not a directory: {path}")
    return {"base": base, "dir": gen_dir, "current": pointer,
            "current_bytes": current_bytes, "current_stat": current_stat}


def require_sidecar_file(path: Path, label: str, retryable: bool) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError as exc:
        if retryable:
            raise VerifyRetry(f"sidecar generation file disappeared: {label}") from exc
        raise VerifyError(f"cannot open {label} {path}: No such file") from exc
    if not stat.S_ISREG(st.st_mode):
        raise VerifyError(f"{label} is not a regular file: {path}")


def hash_whole_file(fd: int, size: int) -> str:
    h = hashlib.sha256()
    pos = 0
    while pos < size:
        chunk = os.pread(fd, min(4 << 20, size - pos), pos)
        if not chunk:
            raise VerifyError("short read while hashing experts.bin")
        h.update(chunk)
        pos += len(chunk)
    return h.hexdigest()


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
    if words_u16 == 72:
        return 45
    if words_u16 == 88:
        return 55
    if words_u16 == 104:
        return 65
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
            if hidden % 128 or inter % 128:
                raise VerifyError(
                    "manifest.tsv: hidden and inter must be multiples of 128"
                )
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
    path: Path,
    manifest_bytes: bytes,
    meta: dict,
    records: dict,
    bin_size: int,
    expected_bin_sha256: str | None = None,
) -> tuple[str, str, bytes, os.stat_result]:
    """Validate manifest.json against manifest.tsv and manifest geometry.

    Requires a well-formed whole-file ``bin_sha256`` and, when supplied,
    binds it to the expected value (CURRENT's bin_sha256 for generation
    layouts). Returns (computed sidecar_id, bin_sha256, raw bytes, stat).
    """
    computed_id = hashlib.sha256(manifest_bytes).hexdigest()
    try:
        raw, raw_stat = read_regular_nofollow_with_stat(
            path, "manifest.json", max_bytes=512 << 20)
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        if isinstance(exc, VerifyError):
            raise
        raise VerifyError(f"invalid manifest.json: {exc}") from exc
    if not isinstance(doc, dict):
        raise VerifyError("manifest.json is not an object")

    def exact_int(value, what: str) -> int:
        if type(value) is not int:
            raise VerifyError(f"manifest.json: {what} must be an integer")
        return value

    expect_str = {
        "format": FORMAT,
        "bin": "experts.bin",
        "checkpoint_fingerprint": meta["checkpoint_fingerprint"],
    }
    for key, want in expect_str.items():
        value = doc.get(key)
        if type(value) is not str or value != want:
            raise VerifyError(
                f"manifest.json: {key}={value!r}, expected {want!r}"
            )
    expect_int = {
        "version": VERSION,
        "alignment": SECTION_ALIGN,
        "record_alignment": RECORD_ALIGN,
        "layers": int(meta["layers"]),
        "experts_per_layer": int(meta["experts"]),
        "hidden_size": int(meta["hidden"]),
        "moe_intermediate_size": int(meta["inter"]),
        "records": len(records),
        "bin_bytes": bin_size,
    }
    for key, want in expect_int.items():
        value = doc.get(key)
        if type(value) is not int or value != want:
            raise VerifyError(
                f"manifest.json: {key}={value!r}, expected {want!r}"
            )
    sidecar_id = doc.get("sidecar_id")
    if type(sidecar_id) is not str or not HEX64.match(sidecar_id):
        raise VerifyError("manifest.json: missing or invalid sidecar_id")
    if sidecar_id != computed_id:
        raise VerifyError(
            f"manifest.json: sidecar_id={sidecar_id!r}, "
            f"expected SHA-256(manifest.tsv)={computed_id!r}"
        )
    bin_sha256 = doc.get("bin_sha256")
    if type(bin_sha256) is not str or not HEX64.match(bin_sha256):
        raise VerifyError("manifest.json: missing or invalid bin_sha256")
    if expected_bin_sha256 is not None and bin_sha256 != expected_bin_sha256:
        raise VerifyError(
            "manifest.json bin_sha256 does not match CURRENT bin_sha256"
        )
    experts = doc.get("experts")
    if not isinstance(experts, list) or len(experts) != len(records):
        raise VerifyError("manifest.json: experts array count mismatch")
    seen: set[tuple[int, int]] = set()
    for entry in experts:
        if not isinstance(entry, dict):
            raise VerifyError("manifest.json: non-object expert entry")
        layer_raw = entry.get("layer")
        expert_raw = entry.get("expert")
        if type(layer_raw) is not int or type(expert_raw) is not int:
            raise VerifyError("manifest.json: bad expert key")
        key = (layer_raw, expert_raw)
        if key in seen:
            raise VerifyError(f"manifest.json: duplicate expert {key}")
        seen.add(key)
        row = records.get(key)
        if row is None:
            raise VerifyError(f"manifest.json: unknown expert {key}")
        if (type(entry.get("offset")) is not int
                or type(entry.get("length")) is not int
                or entry.get("offset") != row["offset"]
                or entry.get("length") != row["length"]):
            raise VerifyError(f"manifest.json: span mismatch for {key}")
        if (type(entry.get("sha256")) is not str
                or entry.get("sha256") != row["sha256"]):
            raise VerifyError(f"manifest.json: sha256 mismatch for {key}")
        for p in ("w1", "w2", "w3"):
            jp = entry.get(p)
            if not isinstance(jp, dict):
                raise VerifyError(f"manifest.json: missing {p} for {key}")
            expected = {
                "k": row[f"{p}_k"],
                "in_dim": row[f"{p}_in_dim"],
                "out_dim": row[f"{p}_out_dim"],
                "tiles_off": row[f"{p}_tiles_off"],
                "tiles_bytes": row[f"{p}_tiles_bytes"],
                "in_scale_off": row[f"{p}_in_off"],
                "in_scale_bytes": row[f"{p}_in_bytes"],
                "out_scale_off": row[f"{p}_out_off"],
                "out_scale_bytes": row[f"{p}_out_bytes"],
            }
            for field, want in expected.items():
                got = jp.get(field)
                if type(got) is not int or got != want:
                    raise VerifyError(
                        f"manifest.json: {p}.{field} mismatch for expert {key}"
                    )
    return computed_id, bin_sha256, raw, raw_stat


def validate_record_spans(records: dict, bin_size: int) -> None:
    """Common global span check: no overlap, no span outside the bin file."""
    ordered = sorted(records.values(), key=lambda r: (r["offset"], r["layer"], r["expert"]))
    previous_end = 0
    for row in ordered:
        if row["offset"] < previous_end:
            raise VerifyError(
                f"overlapping records at layer {row['layer']} expert {row['expert']}"
            )
        end = row["offset"] + row["length"]
        if end > bin_size:
            raise VerifyError(
                f"record outside experts.bin at layer {row['layer']} "
                f"expert {row['expert']}"
            )
        previous_end = end


def hash_records(fd: int, records: dict, workers: int) -> None:
    spans = []
    for row in sorted(records.values(), key=lambda r: r["offset"]):
        spans.append((row["offset"], row["length"], row["sha256"], row["layer"], row["expert"]))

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


def _verify_sidecar_resolved(
    resolved: dict,
    root: Path | None,
    manifest_only: bool,
    workers: int,
    expected_sidecar_id: str | None,
    expected_fingerprint: str | None,
    expected_geometry: dict | None,
) -> dict:
    sidecar = resolved["base"]
    side_dir = resolved["dir"]
    pointer = resolved["current"]
    retryable = pointer is not None
    manifest_path = side_dir / "manifest.tsv"
    json_path = side_dir / "manifest.json"
    bin_path = side_dir / "experts.bin"
    identity_keys = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    content_keys = ("st_dev", "st_ino", "st_size", "st_mtime_ns")

    def current_pointer_changed() -> bool:
        # A concurrent rebuild publishes the new CURRENT and then unlinks the
        # old immutable generation.  Unlinking the open old file updates its
        # ctime/link count, so a changed identity is a retryable generation
        # change when CURRENT moved on, but tampering when it did not.  For a
        # flat/legacy layout (no CURRENT at resolve time), CURRENT appearing
        # signals concurrent first publication and is also retryable.
        if resolved["current_bytes"] is None:
            try:
                os.lstat(sidecar / CURRENT_FILE)
            except FileNotFoundError:
                return False
            except OSError:
                return True
            return True
        try:
            current_bytes, current_stat = read_regular_nofollow_with_stat(
                sidecar / CURRENT_FILE, CURRENT_FILE, max_bytes=4096)
        except Exception:  # noqa: BLE001
            return True
        if current_bytes != resolved["current_bytes"]:
            return True
        initial_stat = resolved.get("current_stat")
        if initial_stat is not None and any(
            getattr(current_stat, k) != getattr(initial_stat, k)
            for k in identity_keys
        ):
            return True
        return False

    def recheck_unchanged(
        path: Path,
        label: str,
        initial_bytes: bytes,
        initial_stat: os.stat_result,
    ) -> None:
        try:
            data, st = read_regular_nofollow_with_stat(path, label)
        except VerifyError as exc:
            if current_pointer_changed() or retryable:
                raise VerifyRetry(
                    f"{label} disappeared during verification") from exc
            raise VerifyError(
                f"{label} changed during verification: {exc}") from exc
        if data != initial_bytes:
            if current_pointer_changed():
                raise VerifyRetry("sidecar generation changed during verification")
            raise VerifyError(f"{label} changed during verification")
        if any(getattr(st, k) != getattr(initial_stat, k)
               for k in identity_keys):
            if current_pointer_changed():
                raise VerifyRetry("sidecar generation changed during verification")
            if retryable and all(
                getattr(st, k) == getattr(initial_stat, k)
                for k in content_keys
            ):
                raise VerifyRetry(
                    f"{label} metadata changed during concurrent publication")
            raise VerifyError(f"{label} changed during verification")

    if retryable:
        require_sidecar_file(manifest_path, "manifest.tsv", True)
        require_sidecar_file(json_path, "manifest.json", True)
        require_sidecar_file(bin_path, "experts.bin", True)
    try:
        manifest_bytes, manifest_stat = read_regular_nofollow_with_stat(
            manifest_path, "manifest.tsv", max_bytes=64 << 20)
    except VerifyError as exc:
        if current_pointer_changed():
            raise VerifyRetry(str(exc)) from exc
        if retryable and "No such file" in str(exc):
            raise VerifyRetry(str(exc)) from exc
        raise
    expected = {}
    if expected_sidecar_id:
        expected["sidecar_id"] = expected_sidecar_id
    if expected_fingerprint:
        expected["checkpoint_fingerprint"] = expected_fingerprint
    if expected_geometry:
        expected.update(expected_geometry)
    meta, records = parse_manifest_tsv(manifest_bytes, expected)
    computed_sidecar_id = hashlib.sha256(manifest_bytes).hexdigest()
    if expected_sidecar_id and computed_sidecar_id != expected_sidecar_id:
        raise VerifyError(
            f"manifest.tsv sidecar_id {computed_sidecar_id} != pinned "
            f"{expected_sidecar_id}"
        )
    try:
        bin_fd, bin_size = open_regular_nofollow(bin_path, "experts.bin")
    except VerifyError as exc:
        if current_pointer_changed():
            raise VerifyRetry(str(exc)) from exc
        if retryable and "No such file" in str(exc):
            raise VerifyRetry(str(exc)) from exc
        raise
    try:
        initial_stat = os.fstat(bin_fd)
        try:
            computed, manifest_bin_sha, json_bytes, json_stat = check_manifest_json(
                json_path, manifest_bytes, meta, records, bin_size,
                expected_bin_sha256=(
                    pointer["bin_sha256"] if pointer is not None else None),
            )
        except VerifyError as exc:
            if current_pointer_changed():
                raise VerifyRetry(str(exc)) from exc
            if retryable and "No such file" in str(exc):
                raise VerifyRetry(str(exc)) from exc
            raise
        if computed != computed_sidecar_id:
            raise VerifyError("manifest.tsv SHA-256 mismatch")
        if pointer is not None and bin_size != pointer["bin_bytes"]:
            raise VerifyRetry("CURRENT bin_bytes does not match experts.bin")
        validate_record_spans(records, bin_size)
        if pointer is not None and computed_sidecar_id != pointer["sidecar_id"]:
            raise VerifyRetry("CURRENT sidecar_id does not match its manifest.tsv")
        if root is not None:
            root = root.resolve()
            try:
                actual_fp = builder.checkpoint_fingerprint(root)
            except Exception as exc:  # noqa: BLE001
                raise VerifyError(f"source checkpoint verification failed: {exc}") from exc
            if actual_fp != meta["checkpoint_fingerprint"]:
                raise VerifyError(
                    "source checkpoint fingerprint mismatch: "
                    f"got {actual_fp}, manifest has {meta['checkpoint_fingerprint']}"
                )
            try:
                index = json.loads(
                    (root / "model.safetensors.index.json").read_text()
                )
                builder.reject_expert_bias(index["weight_map"].keys())
            except Exception as exc:  # noqa: BLE001
                raise VerifyError(f"source bias scan failed: {exc}") from exc
        if not manifest_only:
            t0 = time.time()
            hash_records(bin_fd, records, workers)
            full_bin_sha = hash_whole_file(bin_fd, bin_size)
            if full_bin_sha != manifest_bin_sha:
                raise VerifyError(
                    "experts.bin digest does not match manifest.json bin_sha256"
                )
            if pointer is not None and full_bin_sha != pointer["bin_sha256"]:
                raise VerifyError(
                    "experts.bin digest does not match CURRENT bin_sha256"
                )
            dt = time.time() - t0
            print(
                f"verified {len(records)} records, {bin_size} bytes in {dt:.1f}s "
                f"({bin_size / 2**30 / max(dt, 1e-9):.2f} GiB/s)",
                file=sys.stderr,
            )
        final_stat = os.fstat(bin_fd)
        if any(getattr(initial_stat, k) != getattr(final_stat, k)
               for k in identity_keys):
            if current_pointer_changed():
                raise VerifyRetry("sidecar generation changed during verification")
            # A concurrent rebuild can rename/unlink legacy top-level hardlinks
            # before CURRENT switches, changing only ctime/nlink on the
            # immutable generation inode. If the content identity (inode,
            # size, mtime) is unchanged, retry; real tampering changes it.
            if retryable and all(
                getattr(initial_stat, k) == getattr(final_stat, k)
                for k in content_keys
            ):
                raise VerifyRetry(
                    "sidecar generation link metadata changed during verification")
            raise VerifyError("experts.bin changed during verification")
        # Recheck the path still names the inode we verified (no rename swap).
        try:
            path_stat = os.lstat(bin_path)
        except FileNotFoundError as exc:
            if retryable or current_pointer_changed():
                raise VerifyRetry("experts.bin disappeared during verification") from exc
            raise VerifyError("experts.bin disappeared during verification") from exc
        if (path_stat.st_dev != final_stat.st_dev
                or path_stat.st_ino != final_stat.st_ino
                or path_stat.st_size != final_stat.st_size):
            if current_pointer_changed():
                raise VerifyRetry("sidecar generation changed during verification")
            raise VerifyError("experts.bin path changed during verification")
        recheck_unchanged(manifest_path, "manifest.tsv",
                          manifest_bytes, manifest_stat)
        recheck_unchanged(json_path, "manifest.json",
                          json_bytes, json_stat)
        if current_pointer_changed():
            raise VerifyRetry("sidecar generation changed during verification")
    finally:
        os.close(bin_fd)
    sizes = sorted({r["length"] for r in records.values()})
    total_record_bytes = sum(r["length"] for r in records.values())
    return {
        "records": len(records),
        "record_bytes": total_record_bytes,
        "layers": int(meta["layers"]),
        "experts_per_layer": int(meta["experts"]),
        "bin_bytes": bin_size,
        "sidecar_id": computed_sidecar_id,
        "fingerprint": meta["checkpoint_fingerprint"],
        "size_classes": len(sizes),
        "min_record_bytes": sizes[0],
        "max_record_bytes": sizes[-1],
        "generation": pointer["generation"] if pointer is not None else None,
        "bin_sha256": manifest_bin_sha,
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


def verify_sidecar(
    sidecar: Path,
    root: Path | None = None,
    manifest_only: bool = False,
    workers: int = 4,
    expected_sidecar_id: str | None = None,
    expected_fingerprint: str | None = None,
    expected_geometry: dict | None = None,
) -> dict:
    last_error: VerifyRetry | None = None
    for attempt in range(5):
        try:
            resolved = resolve_sidecar(sidecar)
            return _verify_sidecar_resolved(
                resolved, root, manifest_only, workers, expected_sidecar_id,
                expected_fingerprint, expected_geometry)
        except VerifyRetry as exc:
            last_error = exc
            if attempt < 4:
                time.sleep(0.01 * (attempt + 1))
    assert last_error is not None
    raise VerifyError(str(last_error))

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
