#!/usr/bin/env python3
"""CPU-only tests for the EXL3 sidecar builder/verifier (Session S2 / M1).

No GPU is required. Synthetic safetensors shards cover the builder and offline
verifier including fail-closed cases. The real Mia layer-0 sidecar parity check
runs when the layer-0 sidecar and source pack are present (override the sidecar
directory with DS41_EXL3_SIDECAR_DIR).

Run: python3 tests/test_exl3_sidecar.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import build_dsv41_expert_sidecar as builder  # noqa: E402
import exl3_ref as ref  # noqa: E402
import verify_exl3_sidecar as verifier  # noqa: E402

MUL1 = 0x83DCD12D
MUL24 = 0x00DCD12D
HIDDEN = 128
INTER = 128

failures: list[str] = []


def check(condition: bool, what: str) -> None:
    if not condition:
        failures.append(what)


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
        sidecar_id = hashlib.sha256(manifest_text.encode()).hexdigest()
        manifest_json = json.loads((out / "manifest.json").read_text())
        check(manifest_json["sidecar_id"] == sidecar_id, "manifest.json sidecar_id")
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


MIA_EXPECTED = {
    "w1": (15, 5120, 2304, 0x5EBD53835EF2B67F),
    "w2": (25, 2304, 5120, 0xF9637041398EEB1D),
    "w3": (15, 5120, 2304, 0x13497446F115F0D3),
}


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
