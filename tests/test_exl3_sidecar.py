#!/usr/bin/env python3
"""CPU-only tests for the EXL3 sidecar builder/verifier (Session S2 / M1).

No GPU is required. Synthetic safetensors shards cover the builder and offline
verifier including fail-closed cases. The real Mia layer-0 sidecar parity check
runs when the layer-0 sidecar and source pack are present (override the sidecar
directory with DS41_EXL3_SIDECAR_DIR).

Run: python3 tests/test_exl3_sidecar.py
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import build_dsv41_expert_sidecar as builder  # noqa: E402
import exl3_ref as ref  # noqa: E402
import memory_budget  # noqa: E402
import verify_exl3_sidecar as verifier  # noqa: E402

MUL1 = 0x83DCD12D
MUL24 = 0x00DCD12D
HIDDEN = 128
INTER = 128

failures: list[str] = []


def check(condition: bool, what: str) -> None:
    if not condition:
        failures.append(what)


def active_dir(sidecar: Path) -> Path:
    return Path(verifier.resolve_sidecar(sidecar)["dir"])


def check_raises(fn, exc_type, needle: str, what: str) -> None:
    try:
        fn()
    except exc_type as exc:
        if needle not in str(exc):
            failures.append(f"{what}: unexpected message {exc}")
        return
    failures.append(f"{what}: did not raise")


def fnv1a64_bytes(data: bytes) -> int:
    digest = 1469598103934665603
    for byte in data:
        digest ^= byte
        digest *= 1099511628211
        digest &= 0xFFFFFFFFFFFFFFFF
    return digest


def _trellis_words(k: int) -> int:
    return 2 * ref.tile_dwords(k)


def _make_tensor_list(
    experts: int = 1,
    layers: int = 1,
    hidden: int = HIDDEN,
    inter: int = INTER,
    ks: tuple[tuple[int, int, int], ...] = ((15, 25, 15),),
    marker: int = MUL1,
    extra_bias: bool = False,
):
    tensors = []
    seed = 1
    for layer in range(layers):
        for expert in range(experts):
            k_triple = ks[(layer * experts + expert) % len(ks)]
            for p, in_dim, out_dim, k in (
                ("w1", hidden, inter, k_triple[0]),
                ("w2", inter, hidden, k_triple[1]),
                ("w3", hidden, inter, k_triple[2]),
            ):
                ep = f"layers.{layer}.ffn.experts.{expert}.{p}"
                words = _trellis_words(k)
                n_trellis = (in_dim // 16) * (out_dim // 16) * words * 2
                trellis = bytes((i * 73 + seed * 19 + 5) & 0xFF for i in range(n_trellis))
                suh = np.array(
                    [np.float16(0.5 + ((i + seed) % 7) / 8.0) for i in range(in_dim)],
                    dtype="<f2",
                )
                svh = np.array(
                    [np.float16(0.25 + ((i * 3 + seed) % 5) / 8.0) for i in range(out_dim)],
                    dtype="<f2",
                )
                tensors += [
                    (ep + ".trellis", "I16", [in_dim // 16, out_dim // 16, words], trellis),
                    (ep + ".mul1", "I32", [1], struct.pack("<I", marker)),
                    (ep + ".suh", "F16", [in_dim], suh.tobytes()),
                    (ep + ".svh", "F16", [out_dim], svh.tobytes()),
                ]
                if extra_bias:
                    bias = bytes(struct.pack("<H", 0x3C00) * out_dim)
                    tensors.append((ep + ".bias", "F16", [out_dim], bias))
                seed += 1
    return tensors


def _safetensors_bytes(tensors) -> bytes:
    header = {}
    payload = bytearray()
    for name, dtype, shape, data in tensors:
        begin = len(payload)
        payload.extend(data)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [begin, len(payload)],
        }
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack("<Q", len(hb)) + hb + bytes(payload)


def _write_ckpt(
    root: Path,
    *,
    experts: int = 1,
    layers: int = 1,
    hidden: int = HIDDEN,
    inter: int = INTER,
    ks: tuple[tuple[int, int, int], ...] = ((15, 25, 15),),
    marker: int = MUL1,
    extra_bias: bool = False,
):
    root.mkdir(parents=True, exist_ok=True)
    tensors = _make_tensor_list(
        experts=experts,
        layers=layers,
        hidden=hidden,
        inter=inter,
        ks=ks,
        marker=marker,
        extra_bias=extra_bias,
    )
    weight_map = {name: "model.safetensors" for name, *_ in tensors}
    (root / "config.json").write_text('{"model_type":"deepseek_v41"}')
    (root / "quantization_config.json").write_text(
        json.dumps({"quant_method": "exl3", "codebook": "mul1"})
    )
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    (root / "model.safetensors").write_bytes(_safetensors_bytes(tensors))


def test_builder_and_verifier_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "ckpt"
        out = tmp_path / "sidecar"
        _write_ckpt(ckpt, experts=2, ks=((15, 25, 15), (1, 2, 1)))
        builder.build(ckpt, out, layers=1, experts=2, hidden=HIDDEN, inter=INTER)
        manifest_text = (out / "manifest.tsv").read_text()
        manifest_bytes = (out / "manifest.tsv").read_bytes()
        lines = manifest_text.splitlines()
        meta = {}
        for line in lines:
            if line.startswith("#"):
                key, value = line[1:].strip().split("=", 1)
                meta[key] = value
            else:
                break
        check(meta["format"] == "crucible-dsv41-expert-sidecar", "manifest format")
        check(meta["version"] == "3", "manifest v3")
        check(meta["layers"] == "1" and meta["experts"] == "2", "manifest geometry")
        sidecar_id = hashlib.sha256(manifest_bytes).hexdigest()
        manifest_json = json.loads((out / "manifest.json").read_text())
        check(manifest_json["sidecar_id"] == sidecar_id, "manifest.json sidecar_id")
        check(manifest_bytes == manifest_text.encode("utf-8"),
              "manifest.tsv is written as exact LF bytes")
        check(b"\r\n" not in manifest_bytes, "manifest.tsv has no CRLF bytes")
        check(manifest_json["records"] == 2, "manifest.json record count")
        check(
            manifest_json["bin_bytes"] == (out / "experts.bin").stat().st_size,
            "manifest.json bin_bytes",
        )
        columns = next(line for line in lines if line.startswith("layer\t")).split("\t")
        check(len(columns) == 26 and columns[-1] == "sha256", "26 manifest columns")
        first_row = next(
            line for line in lines if line and not line.startswith("#") and not line.startswith("layer\t")
        ).split("\t")
        check(len(first_row) == 26, "26 manifest row fields")
        check(first_row[4] == "15" and first_row[11] == "25" and first_row[18] == "15",
              "mixed K recorded in manifest")
        payload = (out / "experts.bin").read_bytes()
        offset, length = int(first_row[2]), int(first_row[3])
        digest = hashlib.sha256(payload[offset : offset + length]).hexdigest()
        check(first_row[25] == digest, "record sha256 matches payload")
        info = verifier.verify_sidecar(out, workers=1)
        check(info["records"] == 2, "verifier record count")
        check(info["records_by_k"]["w1"]["15"] == 1, "verifier by_k w1")
        check(info["records_by_k"]["w2"]["25"] == 1, "verifier by_k w2")
        check(info["sidecar_id"] == sidecar_id, "verifier sidecar_id")
        check(info["size_classes"] >= 2, "multiple record size classes")
        info = verifier.verify_sidecar(out, manifest_only=True, workers=1)
        check(info["records"] == 2, "verifier manifest-only path")


def test_builder_rejects_expert_bias():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "ckpt"
        out = tmp_path / "sidecar"
        _write_ckpt(ckpt, extra_bias=True)
        check_raises(
            lambda: builder.build(ckpt, out, layers=1, experts=1, hidden=HIDDEN, inter=INTER),
            ValueError,
            "bias",
            "builder rejects source expert .bias",
        )
        check(not (out / "experts.bin").exists(), "bias rejection leaves no output")


def test_builder_rejects_unsupported_marker():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "ckpt"
        out = tmp_path / "sidecar"
        _write_ckpt(ckpt, marker=MUL24)
        check_raises(
            lambda: builder.build(ckpt, out, layers=1, experts=1, hidden=HIDDEN, inter=INTER),
            ValueError,
            "mul1 marker",
            "builder rejects unsupported mul marker",
        )


def test_builder_truncated_scale_fails_closed_and_keeps_live_output():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "ckpt"
        out = tmp_path / "sidecar"
        _write_ckpt(ckpt)
        shard = (ckpt / "model.safetensors").read_bytes()
        (ckpt / "model.safetensors").write_bytes(shard[:-1])
        out.mkdir()
        (out / "experts.bin").write_bytes(b"LIVE-SIDECAR")
        check_raises(
            lambda: builder.build(ckpt, out, layers=1, experts=1, hidden=HIDDEN, inter=INTER),
            ValueError,
            "outside shard payload",
            "truncated scale fails closed",
        )
        check((out / "experts.bin").read_bytes() == b"LIVE-SIDECAR",
              "failed build keeps live output")
        check(not list(out.glob(".*.tmp")), "failed build cleans temp files")


def test_source_weight_change_changes_fingerprint():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "ckpt"
        _write_ckpt(ckpt)
        fp1 = builder.checkpoint_fingerprint(ckpt)
        (ckpt / ".hidden.safetensors").write_bytes(b"hidden-one")
        check(builder.checkpoint_fingerprint(ckpt) == fp1, "hidden file ignored")
        shard = bytearray((ckpt / "model.safetensors").read_bytes())
        shard[-1] ^= 0x01
        (ckpt / "model.safetensors").write_bytes(bytes(shard))
        check(builder.checkpoint_fingerprint(ckpt) != fp1,
              "source weight change changes fingerprint")


def test_ignores_predictable_temp_symlinks():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "ckpt"
        out = tmp_path / "sidecar"
        _write_ckpt(ckpt)
        out.mkdir()
        victim = tmp_path / "victim"
        victim.write_bytes(b"untouched")
        for name in ("experts.bin.tmp", "manifest.tsv.tmp", "manifest.json.tmp"):
            (out / name).symlink_to(victim)
        builder.build(ckpt, out, layers=1, experts=1, hidden=HIDDEN, inter=INTER)
        check(victim.read_bytes() == b"untouched", "temp symlink victim untouched")
        check(not list(out.glob(".*.tmp")), "builder cleans temp files")


def test_verifier_detects_corruption():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "ckpt"
        out = tmp_path / "sidecar"
        _write_ckpt(ckpt, experts=2, ks=((15, 25, 15), (1, 2, 1)))
        builder.build(ckpt, out, layers=1, experts=2, hidden=HIDDEN, inter=INTER)

        # Corrupt one payload byte -> per-record digest mismatch.
        payload = bytearray((out / "experts.bin").read_bytes())
        payload[len(payload) // 2] ^= 0x01
        (out / "experts.bin").write_bytes(bytes(payload))
        check_raises(
            lambda: verifier.verify_sidecar(out, workers=1),
            verifier.VerifyError,
            "record digest mismatch",
            "verifier catches corrupted record",
        )
        payload[len(payload) // 2] ^= 0x01
        (out / "experts.bin").write_bytes(bytes(payload))
        verifier.verify_sidecar(out, manifest_only=True, workers=1)

        # Truncated experts.bin -> outside span.
        (out / "experts.bin").write_bytes(bytes(payload[:-4096]))
        check_raises(
            lambda: verifier.verify_sidecar(out, manifest_only=True, workers=1),
            verifier.VerifyError,
            "manifest.json",
            "verifier rejects truncated experts.bin (json bin_bytes)",
        )
        (out / "experts.bin").write_bytes(bytes(payload))

        # Tampered manifest.tsv -> sidecar_id mismatch vs manifest.json.
        tsv = (out / "manifest.tsv").read_text()
        tampered = tsv.replace("# version=3", "# version=3\n# sidecar_id=oops")
        (out / "manifest.tsv").write_text(tampered)
        check_raises(
            lambda: verifier.verify_sidecar(out, manifest_only=True, workers=1),
            verifier.VerifyError,
            "",
            "verifier rejects tampered manifest.tsv",
        )
        (out / "manifest.tsv").write_text(tsv)

        # Extra .bias column -> unexpected columns header.
        bad_header = tsv.replace("sha256", "bias")
        (out / "manifest.tsv").write_text(bad_header)
        check_raises(
            lambda: verifier.verify_sidecar(out, manifest_only=True, workers=1),
            verifier.VerifyError,
            "unexpected columns",
            "verifier rejects .bias manifest column",
        )
        (out / "manifest.tsv").write_text(tsv)

        # Wrong pinned sidecar_id.
        check_raises(
            lambda: verifier.verify_sidecar(
                out,
                manifest_only=True,
                workers=1,
                expected_sidecar_id="0" * 64,
            ),
            verifier.VerifyError,
            "sidecar_id",
            "verifier checks pinned sidecar_id",
        )



def _build_small(ckpt: Path, out: Path, **kwargs) -> None:
    builder.build(ckpt, out, layers=kwargs.get("layers", 1),
                  experts=kwargs.get("experts", 1),
                  hidden=kwargs.get("hidden", HIDDEN),
                  inter=kwargs.get("inter", INTER))


def test_builder_rejects_unsupported_width_and_bad_geometry():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "ckpt"
        out = tmp_path / "sidecar"
        _write_ckpt(ckpt, ks=((3, 3, 3),))
        check_raises(
            lambda: _build_small(ckpt, out),
            ValueError,
            "w1.trellis",
            "builder rejects unsupported routed width with tensor name",
        )
        check(not (out / "experts.bin").exists(),
              "unsupported width leaves no output")
        ckpt2 = tmp_path / "ckpt2"
        out2 = tmp_path / "sidecar2"
        _write_ckpt(ckpt2)
        check_raises(
            lambda: _build_small(ckpt2, out2, hidden=HIDDEN + 1),
            ValueError,
            "multiples of 128",
            "builder rejects unaligned hidden geometry",
        )
        check_raises(
            lambda: _build_small(ckpt2, out2, inter=INTER - 1),
            ValueError,
            "multiples of 128",
            "builder rejects unaligned inter geometry",
        )
        check(not out2.exists() or not (out2 / "experts.bin").exists(),
              "bad geometry leaves no live output")


def test_verifier_rejects_bad_geometry_and_manifest_only_overlap():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "ckpt"
        out = tmp_path / "sidecar"
        _write_ckpt(ckpt, experts=2, ks=((15, 25, 15), (1, 2, 1)))
        _build_small(ckpt, out, experts=2)
        raw = (out / "manifest.tsv").read_bytes().replace(
            b"# hidden=128", b"# hidden=129")
        check_raises(
            lambda: verifier.parse_manifest_tsv(raw),
            verifier.VerifyError,
            "multiples of 128",
            "verifier rejects non-128-aligned geometry",
        )
        # Corrupt record offsets so records overlap across layers/experts,
        # keep manifest.json consistent with the TSV and test manifest-only.
        lines = (out / "manifest.tsv").read_text().splitlines()
        rows = [i for i, line in enumerate(lines)
                if line and not line.startswith("#") and not line.startswith("layer\t")]
        fields = lines[rows[1]].split("\t")
        fields[2] = fields[2]  # keep row shape
        first = lines[rows[0]].split("\t")
        fields[2] = first[2]  # duplicate span start
        lines[rows[1]] = "\t".join(fields)
        tsv = ("\n".join(lines) + "\n").encode("utf-8")
        new_id = hashlib.sha256(tsv).hexdigest()
        doc = json.loads((out / "manifest.json").read_text())
        doc["sidecar_id"] = new_id
        entry = next(e for e in doc["experts"]
                     if (e["layer"], e["expert"]) ==
                     (int(fields[0]), int(fields[1])))
        entry["offset"] = int(fields[2])
        (out / "manifest.tsv").write_bytes(tsv)
        (out / "manifest.json").write_text(json.dumps(doc))
        check_raises(
            lambda: verifier.verify_sidecar(out, manifest_only=True, workers=1),
            verifier.VerifyError,
            "overlapping records",
            "manifest-only verification rejects overlapping records",
        )


def test_verifier_rejects_manifest_symlinks_and_strict_json():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "ckpt"
        out = tmp_path / "sidecar"
        _write_ckpt(ckpt)
        _build_small(ckpt, out)

        active = active_dir(out)
        # symlink experts.bin -> must be rejected without following it
        real_bin = tmp_path / "real-experts.bin"
        out_bin = active / "experts.bin"
        out_bin.rename(real_bin)
        out_bin.symlink_to(real_bin)
        check_raises(
            lambda: verifier.verify_sidecar(out, manifest_only=True, workers=1),
            verifier.VerifyError,
            "experts.bin",
            "verifier rejects symlinked experts.bin",
        )
        out_bin.unlink()
        real_bin.rename(out_bin)

        # symlink manifest.tsv
        real_tsv = tmp_path / "real-manifest.tsv"
        out_tsv = active / "manifest.tsv"
        out_tsv.rename(real_tsv)
        out_tsv.symlink_to(real_tsv)
        check_raises(
            lambda: verifier.verify_sidecar(out, manifest_only=True, workers=1),
            verifier.VerifyError,
            "manifest.tsv",
            "verifier rejects symlinked manifest.tsv",
        )
        out_tsv.unlink()
        real_tsv.rename(out_tsv)

        # missing sidecar_id
        doc = json.loads((out / "manifest.json").read_text())
        original_doc = dict(doc)
        doc.pop("sidecar_id")
        (out / "manifest.json").write_text(json.dumps(doc))
        check_raises(
            lambda: verifier.verify_sidecar(out, manifest_only=True, workers=1),
            verifier.VerifyError,
            "sidecar_id",
            "verifier requires manifest.json sidecar_id",
        )
        # bool/float integer coercion must fail strict JSON validation
        for field, value in (("version", True), ("records", 1.0),
                             ("bin_bytes", float(original_doc["bin_bytes"]))):
            doc = dict(original_doc)
            doc[field] = value
            (out / "manifest.json").write_text(json.dumps(doc))
            check_raises(
                lambda: verifier.verify_sidecar(out, manifest_only=True, workers=1),
                verifier.VerifyError,
                field,
                f"verifier rejects non-integer manifest.json {field}",
            )
        (out / "manifest.json").write_text(json.dumps(original_doc))


def test_builder_atomic_publication_fault_injection():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        old_ckpt = tmp_path / "old-ckpt"
        new_ckpt = tmp_path / "new-ckpt"
        _write_ckpt(old_ckpt, experts=1, ks=((15, 25, 15),))
        _write_ckpt(new_ckpt, experts=2, ks=((15, 25, 15), (1, 2, 1)))
        original_replace = builder.os.replace
        for fail_at in range(1, 9):
            out = tmp_path / f"sidecar-{fail_at}"
            _build_small(old_ckpt, out)
            old_id = json.loads((out / "manifest.json").read_text())["sidecar_id"]
            calls = {"n": 0}
            def flaky_replace(src, dst):
                calls["n"] += 1
                if calls["n"] == fail_at:
                    raise OSError(f"injected replace failure {fail_at}")
                return original_replace(src, dst)
            builder.os.replace = flaky_replace
            failed = False
            try:
                _build_small(new_ckpt, out, experts=2)
            except OSError:
                failed = True
            finally:
                builder.os.replace = original_replace
            # Either the complete old or the complete new generation loads.
            info = verifier.verify_sidecar(out, manifest_only=True, workers=1)
            if failed:
                check(info["sidecar_id"] == old_id,
                      f"fault at replace {fail_at} rolls back to old sidecar")
            else:
                check(info["records"] == 2,
                      f"fault at replace {fail_at} leaves complete new sidecar")
            check(not list(out.glob(".*.tmp")),
                  f"fault at replace {fail_at} leaves no temp/backup files")


def test_verifier_source_io_errors_fail_closed():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "ckpt"
        out = tmp_path / "sidecar"
        _write_ckpt(ckpt)
        _build_small(ckpt, out)
        verifier.verify_sidecar(out, root=ckpt, manifest_only=True, workers=1)
        (ckpt / "config.json").unlink()
        check_raises(
            lambda: builder.checkpoint_fingerprint(ckpt),
            ValueError,
            "missing source file",
            "fingerprint propagates missing config",
        )
        check_raises(
            lambda: verifier.verify_sidecar(out, root=ckpt,
                                            manifest_only=True, workers=1),
            verifier.VerifyError,
            "source checkpoint",
            "root verification fails on missing source file",
        )
        # Missing shards must also fail rather than fingerprint an empty list.
        empty = tmp_path / "empty"
        empty.mkdir()
        (_write_ckpt(tmp_path / "other"))
        (empty / "config.json").write_text("{}")
        (empty / "quantization_config.json").write_text("{}")
        (empty / "model.safetensors.index.json").write_text("{}")
        check_raises(
            lambda: builder.checkpoint_fingerprint(empty),
            ValueError,
            "no weight_map",
            "fingerprint rejects missing source shards",
        )
        # Index-listed shard missing from disk must fail closed.
        missing = tmp_path / "missing-shard"
        _write_ckpt(missing)
        idx = json.loads((missing / "model.safetensors.index.json").read_text())
        idx["weight_map"]["unused.tensor"] = "unused-shard.safetensors"
        (missing / "model.safetensors.index.json").write_text(json.dumps(idx))
        check_raises(
            lambda: builder.checkpoint_fingerprint(missing),
            ValueError,
            "missing index-listed shard",
            "fingerprint requires every index-listed shard",
        )
        # Unreadable shard propagates as a failed fingerprint.
        unreadable = tmp_path / "unreadable"
        _write_ckpt(unreadable)
        shard = unreadable / "model.safetensors"
        shard.chmod(0)
        try:
            if os.geteuid() != 0:
                check_raises(
                    lambda: builder.checkpoint_fingerprint(unreadable),
                    ValueError,
                    "cannot read source shard",
                    "fingerprint fails on unreadable shard",
                )
        finally:
            shard.chmod(0o644)
        # Directory listing failure fails closed.
        with mock.patch.object(Path, "iterdir",
                               side_effect=OSError("listing denied")):
            check_raises(
                lambda: builder.checkpoint_fingerprint(tmp_path / "ckpt"),
                ValueError,
                "cannot fingerprint",
                "fingerprint propagates directory listing failure",
            )


def _write_tiny_gguf(path: Path, routed_dims=(64, 64, 1)):
    def put_u32(buf, v):
        buf.extend(struct.pack("<I", v))

    def put_u64(buf, v):
        buf.extend(struct.pack("<Q", v))

    def put_str(buf, text):
        b = text.encode()
        put_u64(buf, len(b))
        buf.extend(b)

    tensors = [
        ("token_embd.weight", [32, 32], 0),
        ("output.weight", [32, 32], 0),
        ("blk.0.ffn_gate_exps.weight", list(routed_dims), 0),
        ("blk.0.ffn_up_exps.weight", list(routed_dims), 0),
        ("blk.0.ffn_down_exps.weight", list(routed_dims), 0),
    ]
    out = bytearray()
    put_u32(out, 0x46554747)
    put_u32(out, 3)
    put_u64(out, len(tensors))
    put_u64(out, 0)  # kv
    offset = 0
    for name, dims, ttype in tensors:
        put_str(out, name)
        put_u32(out, len(dims))
        for d in dims:
            put_u64(out, d)
        put_u32(out, ttype)
        put_u64(out, offset)
        offset += 32
    out.extend(b"\0" * ((-len(out)) % 32))
    out.extend(b"\0" * offset)
    path.write_bytes(bytes(out))


def test_memory_budget_uses_sidecar_manifest_and_exl3_scratch():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "ckpt"
        out = tmp_path / "sidecar"
        _write_ckpt(ckpt, ks=((15, 25, 15),))
        _build_small(ckpt, out)
        info = verifier.verify_sidecar(out, manifest_only=True, workers=1)
        old_geo = dict(memory_budget.EXL3_EXPECTED_GEOMETRY)
        old_fp = memory_budget.EXL3_EXPECTED_FINGERPRINT
        memory_budget.EXL3_EXPECTED_GEOMETRY = {
            "layers": 1, "experts": 1, "hidden": HIDDEN, "inter": INTER}
        memory_budget.EXL3_EXPECTED_FINGERPRINT = info["fingerprint"]
        try:
            acct = memory_budget.exl3_sidecar_accounting(str(out))
            check(acct["record_bytes"] == info["record_bytes"],
                  "sidecar accounting exposes record bytes")
            root = tmp_path / "model"
            root.mkdir()
            _write_tiny_gguf(root / "m-00001-of-00001.gguf")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = memory_budget.main([
                    "--model-root", str(root),
                    "--exl3-expert-sidecar", str(out),
                    "--context", "1024", "--sessions", "1",
                    "--prefill-batch", "2048", "--cache-ram-bytes", "0",
                    "--available-bytes", str(200 * memory_budget.GIB), "--json"])
            check(rc in (None, 0), "memory budget accepts valid EXL3 sidecar")
            doc = json.loads(buf.getvalue())
            check(doc["model"]["expert_lane"] == "exl3-sidecar",
                  "memory budget reports EXL3 expert lane")
            check(abs(doc["model"]["routed_experts_gib"]
                      - info["record_bytes"] / memory_budget.GIB) < 1e-9,
                  "memory budget uses sidecar record bytes for expert share")
            check(doc["model"]["gguf_routed_experts_gib"]
                  != doc["model"]["routed_experts_gib"],
                  "sidecar and GGUF routed sizes are distinct")
            check(abs(doc["budget"]["exl3_scratch_gib"]
                      - memory_budget.exl3_scratch_bytes(2048) / memory_budget.GIB)
                  < 1e-9, "memory budget accounts C++ EXL3 scratch formula")
            check(abs(doc["budget"]["exl3_headroom_gib"] - 1.0) < 1e-9,
                  "memory budget mirrors EXL3 runtime headroom")
            check(abs(doc["budget"]["exl3_wide_margin_gib"] - 0.5) < 1e-9,
                  "memory budget mirrors EXL3 wide prefill margin")
            old_env = os.environ.get("DS41_EXL3_CHUNK_ROWS")
            os.environ["DS41_EXL3_CHUNK_ROWS"] = "16"
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = memory_budget.main([
                        "--model-root", str(root),
                        "--exl3-expert-sidecar", str(out),
                        "--context", "1024", "--sessions", "1",
                        "--prefill-batch", "2048", "--cache-ram-bytes", "0",
                        "--available-bytes", str(200 * memory_budget.GIB), "--json"])
                doc = json.loads(buf.getvalue())
                check(abs(doc["budget"]["exl3_scratch_gib"]
                          - memory_budget.exl3_scratch_bytes(16) / memory_budget.GIB)
                      < 1e-9,
                      "CHUNK_ROWS env changes planned EXL3 scratch")
            finally:
                if old_env is None:
                    os.environ.pop("DS41_EXL3_CHUNK_ROWS", None)
                else:
                    os.environ["DS41_EXL3_CHUNK_ROWS"] = old_env
            # Present-empty explicit option is rejected.
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = memory_budget.main([
                    "--model-root", str(root), "--exl3-expert-sidecar", "",
                    "--context", "1024", "--cache-ram-bytes", "0",
                    "--available-bytes", str(200 * memory_budget.GIB), "--json"])
            check(rc != 0 and "must not be empty" in err.getvalue(),
                  "memory budget rejects present-empty sidecar option")
            # Missing/malformed sidecar fails closed in the planner.
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = memory_budget.main([
                    "--model-root", str(root), "--exl3-expert-sidecar",
                    str(tmp_path / "missing"), "--context", "1024",
                    "--cache-ram-bytes", "0", "--available-bytes",
                    str(200 * memory_budget.GIB), "--json"])
            check(rc != 0 and "invalid EXL3 sidecar" in err.getvalue(),
                  "memory budget fails closed on missing sidecar")
            # Wrong geometry / unrelated fingerprint are rejected against the
            # runtime pins.
            memory_budget.EXL3_EXPECTED_GEOMETRY = old_geo
            memory_budget.EXL3_EXPECTED_FINGERPRINT = old_fp
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = memory_budget.main([
                    "--model-root", str(root), "--exl3-expert-sidecar", str(out),
                    "--context", "1024", "--cache-ram-bytes", "0",
                    "--available-bytes", str(200 * memory_budget.GIB), "--json"])
            check(rc != 0 and "invalid EXL3 sidecar" in err.getvalue(),
                  "memory budget rejects wrong geometry/fingerprint")
            memory_budget.EXL3_EXPECTED_GEOMETRY = {
                "layers": 1, "experts": 1, "hidden": HIDDEN, "inter": INTER}
            memory_budget.EXL3_EXPECTED_FINGERPRINT = info["fingerprint"]
            active_manifest = active_dir(out) / "manifest.json"
            active_manifest.unlink()
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = memory_budget.main([
                    "--model-root", str(root), "--exl3-expert-sidecar", str(out),
                    "--context", "1024", "--cache-ram-bytes", "0",
                    "--available-bytes", str(200 * memory_budget.GIB), "--json"])
            check(rc != 0 and "invalid EXL3 sidecar" in err.getvalue(),
                  "memory budget fails closed on malformed sidecar")
        finally:
            memory_budget.EXL3_EXPECTED_GEOMETRY = old_geo
            memory_budget.EXL3_EXPECTED_FINGERPRINT = old_fp


def test_generation_publication_and_mutation_recheck():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt = tmp_path / "ckpt"
        out = tmp_path / "sidecar"
        _write_ckpt(ckpt, experts=2, ks=((15, 25, 15), (1, 2, 1)))
        _build_small(ckpt, out, experts=2)
        resolved = verifier.resolve_sidecar(out)
        check(resolved["current"] is not None, "builder publishes CURRENT")
        check((out / "CURRENT").is_file(), "CURRENT file exists")
        check(resolved["dir"].parent.name == "generations",
              "CURRENT points at immutable generation directory")
        info = verifier.verify_sidecar(out, workers=1)
        check(info["generation"] == resolved["current"]["generation"],
              "verifier reports bound generation")
        check(info["bin_sha256"] == resolved["current"]["bin_sha256"],
              "verifier checks CURRENT bin digest")
        # Appending to experts.bin during verification is caught by the
        # post-hash identity/size recheck.
        active_bin = resolved["dir"] / "experts.bin"
        original_hash_records = verifier.hash_records
        appended = {"done": False}
        def mutating_hash(fd, records, workers):
            original_hash_records(fd, records, workers)
            if not appended["done"]:
                with open(active_bin, "ab") as f:
                    f.write(b"\0" * 4096)
                appended["done"] = True
        verifier.hash_records = mutating_hash
        try:
            check_raises(
                lambda: verifier.verify_sidecar(out, workers=1),
                verifier.VerifyError,
                "changed during verification",
                "verifier rechecks bin identity/size after hashing",
            )
        finally:
            verifier.hash_records = original_hash_records
            # restore the generation file to its validated size
            with open(active_bin, "r+b") as f:
                f.truncate(resolved["current"]["bin_bytes"])

MIA_EXPECTED = {
    "w1": (15, 5120, 2304, 0x5EBD53835EF2B67F),
    "w2": (25, 2304, 5120, 0xF9637041398EEB1D),
    "w3": (15, 5120, 2304, 0x13497446F115F0D3),
}


def test_concurrent_reader_during_rebuild():
    import threading
    import time
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        old_ckpt = tmp_path / "old"
        new_ckpt = tmp_path / "new"
        _write_ckpt(old_ckpt, experts=1, ks=((15, 25, 15),))
        _write_ckpt(new_ckpt, experts=2, ks=((15, 25, 15), (1, 2, 1)))
        out = tmp_path / "sidecar"
        _build_small(old_ckpt, out)
        stop = threading.Event()
        errors: list[str] = []
        seen = set()
        def reader():
            while not stop.is_set():
                try:
                    info = verifier.verify_sidecar(out, manifest_only=True,
                                                    workers=1)
                    seen.add((info["records"], info["sidecar_id"]))
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{type(exc).__name__}: {exc}")
                    return
        thread = threading.Thread(target=reader)
        thread.start()
        time.sleep(0.02)
        _build_small(new_ckpt, out, experts=2)
        time.sleep(0.02)
        stop.set()
        thread.join(timeout=10)
        check(not errors, f"concurrent reader saw no mixed generation: {errors[:1]}")
        check(any(records == 2 for records, _ in seen),
              "concurrent reader observed the new generation")
        final = verifier.verify_sidecar(out, manifest_only=True, workers=1)
        check(final["records"] == 2, "concurrent rebuild final sidecar is valid")


def test_real_mia_layer0_record_parity():
    sidecar_dir = Path(
        os.environ.get(
            "DS41_EXL3_SIDECAR_DIR",
            "/opt/models/deepriver/mia-1214-exl3-155-expert-sidecar-layer0",
        )
    )
    mia_root = Path(
        os.environ.get(
            "DS41_EXL3_MIA_ROOT", "/opt/models/deepriver/mia-1214-exl3-155"
        )
    )
    if not (sidecar_dir / "manifest.tsv").is_file() or not (
        mia_root / "routed-00.safetensors"
    ).is_file():
        print("note: Mia layer-0 sidecar or source pack absent; real check skipped")
        return
    manifest_bytes = (sidecar_dir / "manifest.tsv").read_bytes()
    meta, records = verifier.parse_manifest_tsv(manifest_bytes)
    check(meta["layers"] == "1" and meta["experts"] == "384",
          "layer-0 sidecar geometry")
    row = records[(0, 0)]
    check(row["offset"] == 0 and row["length"] == 8155136,
          "layer-0 expert 0 span")
    check(
        row["sha256"]
        == "5667a2d24fa2fd71fddd675aed1b10a843135cc6e0a48e8372a958cc9918f5d2",
        "layer-0 expert 0 sha256",
    )
    bin_path = sidecar_dir / "experts.bin"
    with bin_path.open("rb") as f:
        f.seek(row["offset"])
        record = f.read(row["length"])
    check(len(record) == row["length"], "layer-0 expert 0 record read")
    check(
        hashlib.sha256(record).hexdigest() == row["sha256"],
        "layer-0 expert 0 record digest",
    )
    shard = mia_root / "routed-00.safetensors"
    for p in ("w1", "w2", "w3"):
        k, in_dim, out_dim, expected_hash = MIA_EXPECTED[p]
        check(row[f"{p}_k"] == k, f"layer-0 {p} width code")
        trellis_src = ref.load_safetensors_tensor(
            shard, f"layers.0.ffn.experts.0.{p}.trellis"
        )
        suh_src = ref.load_safetensors_tensor(
            shard, f"layers.0.ffn.experts.0.{p}.suh"
        )
        svh_src = ref.load_safetensors_tensor(
            shard, f"layers.0.ffn.experts.0.{p}.svh"
        )
        tiles = np.frombuffer(
            record,
            dtype="<u4",
            count=row[f"{p}_tiles_bytes"] // 4,
            offset=row[f"{p}_tiles_off"],
        ).reshape(out_dim // 16, in_dim // 16, ref.tile_dwords(k))
        unpacked = ref.unpack_crucible_tiles(tiles, in_dim, out_dim, k)
        check(
            np.array_equal(unpacked, trellis_src),
            f"layer-0 {p} sidecar tiles round-trip vs source",
        )
        suh = np.frombuffer(
            record,
            dtype="<f2",
            count=in_dim,
            offset=row[f"{p}_in_off"],
        )
        svh = np.frombuffer(
            record,
            dtype="<f2",
            count=out_dim,
            offset=row[f"{p}_out_off"],
        )
        check(np.array_equal(suh, suh_src), f"layer-0 {p} suh parity")
        check(np.array_equal(svh, svh_src), f"layer-0 {p} svh parity")
        x = np.array(
            [((i * 37 + 11) % 257 - 128) / 64.0 for i in range(in_dim)],
            dtype=np.float32,
        )
        y = ref.host_mul1_matvec(tiles, suh, svh, x, in_dim, out_dim, k)
        digest = fnv1a64_bytes(y.astype("<f4").tobytes())
        check(digest == expected_hash, f"layer-0 {p} sidecar matvec hash")


def main() -> int:
    tests = [
        test_builder_and_verifier_roundtrip,
        test_builder_rejects_expert_bias,
        test_builder_rejects_unsupported_marker,
        test_builder_truncated_scale_fails_closed_and_keeps_live_output,
        test_source_weight_change_changes_fingerprint,
        test_ignores_predictable_temp_symlinks,
        test_verifier_detects_corruption,
        test_builder_rejects_unsupported_width_and_bad_geometry,
        test_verifier_rejects_bad_geometry_and_manifest_only_overlap,
        test_verifier_rejects_manifest_symlinks_and_strict_json,
        test_builder_atomic_publication_fault_injection,
        test_verifier_source_io_errors_fail_closed,
        test_memory_budget_uses_sidecar_manifest_and_exl3_scratch,
        test_generation_publication_and_mutation_recheck,
        test_concurrent_reader_during_rebuild,
        test_real_mia_layer0_record_parity,
    ]
    for test in tests:
        try:
            test()
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{test.__name__} raised {type(exc).__name__}: {exc}")
    if failures:
        for failure in failures:
            print(f"FAIL  {failure}")
        print(f"{len(failures)} failure(s)")
        return 1
    print("exl3_sidecar tests: all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
