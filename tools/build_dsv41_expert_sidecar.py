#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a DeepRiver/Crucible v3 routed-expert sidecar from the Mia EXL3 pack.

Adapted from Crucible v0.53.0 `tools/build_dsv41_expert_sidecar.py`, peeled
commit 10260e8024e3aec8eb0b386f51f3f64fc2481694 (annotated tag object
2e75d5f5456f7478cf4490b5112f0e341ae3e555). Crucible is Apache-2.0; see
THIRD_PARTY_NOTICES.md. DeepRiver additions: fail-closed rejection of
unsupported expert `.bias` tensors and `sidecar_id` (SHA-256 of manifest.tsv)
recorded in manifest.json.

Each expert becomes one O_DIRECT-friendly record containing w1/w2/w3 tiles
already repacked to Crucible's [out/16, in/16, tile_dwords] layout, followed by
their F16 input/output scales. A manifest records the sections and per-record
payload digests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path


ALIGN = 256
RECORD_ALIGN = 4096
MUL1_MARKER = 0x83DCD12D
FORMAT = "crucible-dsv41-expert-sidecar"
VERSION = 3
EXPERT_BIAS_RE = re.compile(
    r"^layers\.\d+\.ffn\.experts\.\d+\.w[123]\.bias$"
)
SUPPORTED_ROUTED_WIDTHS = (1, 15, 2, 25)
GENERATION_FORMAT = "deepriver-exl3-generation-v1"
GENERATIONS_DIR = "generations"
CURRENT_FILE = "CURRENT"


def is_generation_name(name: str) -> bool:
    return bool(name) and name not in (".", "..") and all(
        c.isalnum() or c in "._-" for c in name
    )


def reject_expert_bias(names) -> None:
    for name in names:
        if EXPERT_BIAS_RE.match(name):
            raise ValueError(
                f"unsupported EXL3 expert bias tensor {name}: "
                ".bias is rejected in this pass"
            )


def file_sha256(path: Path) -> str:
    """SHA-256 of a source file; I/O errors propagate (fail closed)."""
    if not path.is_file():
        raise FileNotFoundError(f"missing source file: {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_engram_sidecar(name: str) -> bool:
    suffix = ".safetensors"
    if not name.endswith(suffix):
        return False
    stem = name[: -len(suffix)]
    return (
        stem == "ngram_embedding"
        or (stem.startswith("ngram_embedding-") and len(stem) > len("ngram_embedding-"))
        or (stem.startswith("engram-") and len(stem) > len("engram-"))
    )


def checkpoint_fingerprint(root: Path) -> str:
    names = ("config.json", "quantization_config.json", "model.safetensors.index.json")
    try:
        text = "".join(f"{name}:{file_sha256(root / name)}\n" for name in names)
        index = json.loads((root / "model.safetensors.index.json").read_text())
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise ValueError("model.safetensors.index.json has no weight_map")
        listed = set()
        for shard in weight_map.values():
            if not isinstance(shard, str) or not shard:
                raise ValueError("model.safetensors.index.json has an invalid shard name")
            if "/" in shard or "\\" in shard or shard in (".", ".."):
                raise ValueError(f"invalid shard name in index: {shard!r}")
            listed.add(shard)
        entries = sorted(root.iterdir(), key=lambda p: p.name)
    except OSError as exc:
        raise ValueError(f"cannot fingerprint source checkpoint {root}: {exc}") from exc
    except ValueError:
        raise
    disk = {
        p.name
        for p in entries
        if not p.name.startswith(".")
        and p.name.endswith(".safetensors")
        and not is_engram_sidecar(p.name)
        and p.is_file()
    }
    weights = sorted(listed | disk)
    if not weights:
        raise ValueError(f"source checkpoint {root} has no safetensors shards")
    missing = sorted(listed - disk)
    if missing:
        raise ValueError(
            f"source checkpoint {root} is missing index-listed shard(s): "
            + ", ".join(missing)
        )
    for name in weights:
        shard = root / name
        if not shard.is_file():
            raise ValueError(f"missing source shard: {shard}")
        try:
            text += f"{name}:{file_sha256(shard)}\n"
        except OSError as exc:
            raise ValueError(
                f"cannot read source shard {shard}: {exc}"
            ) from exc
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def width_code(words_u16: int, tensor_name: str = "") -> int:
    if words_u16 == 16:
        return 1
    if words_u16 == 24:
        return 15
    if words_u16 == 32:
        return 2
    if words_u16 == 40:
        return 25
    suffix = f" for {tensor_name}" if tensor_name else ""
    raise ValueError(
        f"unsupported routed EXL3 trellis I16 words {words_u16}{suffix}; "
        f"supported width codes are {SUPPORTED_ROUTED_WIDTHS}"
    )


def open_shard(path: Path):
    f = open(path, "rb")
    mm = None
    try:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        size = len(mm)
        if size < 8:
            raise ValueError(f"safetensors shard too short: {path}")
        (n,) = struct.unpack_from("<Q", mm, 0)
        if n > size - 8:
            raise ValueError(f"safetensors header length out of range: {path}")
        header = json.loads(mm[8 : 8 + n].decode("utf-8"))
        header.pop("__metadata__", None)
        base = 8 + n
        return f, mm, header, base
    except BaseException:
        if mm is not None:
            mm.close()
        f.close()
        raise


def info(header, base, file_size, name):
    try:
        t = header[name]
    except KeyError as e:
        raise KeyError(f"missing tensor {name}") from e
    if not isinstance(t, dict) or "data_offsets" not in t or "dtype" not in t or "shape" not in t:
        raise ValueError(f"bad tensor metadata for {name}")
    begin, end = t["data_offsets"]
    if (
        not isinstance(begin, int)
        or not isinstance(end, int)
        or begin < 0
        or end < begin
        or base > file_size
        or end > file_size - base
    ):
        raise ValueError(f"tensor {name} data_offsets outside shard payload")
    return t["dtype"], tuple(t["shape"]), base + begin, base + end


def check_scale(header, base, file_size, name, length):
    dtype, shape, off, end = info(header, base, file_size, name)
    if dtype != "F16" or shape != (length,):
        raise ValueError(f"bad scale {name}: {dtype} {shape}, expected F16 ({length},)")
    if end - off != length * 2:
        raise ValueError(f"bad scale byte size {name}: {end - off}")
    return off, end


def pad_to(pos: int, start: int, align: int) -> int:
    rel = pos - start
    return pos + ((-rel) % align)


def align_abs(pos: int, align: int) -> int:
    return pos + ((-pos) % align)


def fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def validate_geometry(layers: int, experts: int, hidden: int, inter: int) -> None:
    if layers <= 0 or experts <= 0:
        raise ValueError(f"layers and experts must be positive: {layers}, {experts}")
    if hidden <= 0 or inter <= 0 or hidden % 128 or inter % 128:
        raise ValueError(
            "hidden and inter must be positive multiples of 128: "
            f"{hidden}, {inter}"
        )


def build(root: Path, out_dir: Path, layers: int, experts: int, hidden: int, inter: int):
    import numpy as np

    validate_geometry(layers, experts, hidden, inter)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError("model.safetensors.index.json has no weight_map")
    reject_expert_bias(weight_map.keys())
    fingerprint = checkpoint_fingerprint(root)

    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "experts.bin"
    manifest_path = out_dir / "manifest.json"
    tsv_path = out_dir / "manifest.tsv"
    tmp_paths = set()

    def cleanup_temps():
        for path in list(tmp_paths):
            try:
                path.unlink()
            except OSError:
                pass
            tmp_paths.discard(path)

    def write_bytes_temp(prefix, data: bytes):
        fd, name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=out_dir)
        path = Path(name)
        tmp_paths.add(path)
        file_obj = None
        try:
            file_obj = os.fdopen(fd, "wb")
            with file_obj:
                file_obj.write(data)
                file_obj.flush()
                os.fsync(file_obj.fileno())
            return path
        except BaseException:
            if file_obj is None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            cleanup_temps()
            raise

    records = []
    shard_cache = {}
    written = 0

    def shard(name):
        if name not in shard_cache:
            shard_cache[name] = open_shard(root / name)
        return shard_cache[name]

    def shard_for(tensor_name):
        try:
            return weight_map[tensor_name]
        except KeyError as e:
            raise KeyError(f"index has no {tensor_name}") from e

    bin_fd, bin_tmp_name = tempfile.mkstemp(prefix=f".{bin_path.name}.", suffix=".tmp", dir=out_dir)
    bin_tmp = Path(bin_tmp_name)
    tmp_paths.add(bin_tmp)
    bin_hasher = hashlib.sha256()
    out = None
    try:
        out = os.fdopen(bin_fd, "wb", buffering=8 * 1024 * 1024)
        with out:
            for layer in range(layers):
                prefix = f"layers.{layer}.ffn.experts."
                t0 = prefix + "0.w1.trellis"
                layer_shards = {shard_for(t0)}
                for e in range(experts):
                    for p in ("w1", "w2", "w3"):
                        layer_shards.add(shard_for(f"{prefix}{e}.{p}.trellis"))
                loaded = [(n, shard(n)) for n in sorted(layer_shards)]
                for _, (_, _mm, header, _base) in loaded:
                    reject_expert_bias(header.keys())
                layer_t0 = time.time()

                for e in range(experts):
                    ep = f"{prefix}{e}"
                    record_offset = align_abs(out.tell(), RECORD_ALIGN)
                    if record_offset != out.tell():
                        out.write(b"\0" * (record_offset - out.tell()))
                    start = out.tell()
                    hasher = hashlib.sha256()

                    def emit(data):
                        hasher.update(data)
                        bin_hasher.update(data)
                        out.write(data)

                    record = {
                        "layer": layer,
                        "expert": e,
                        "offset": record_offset,
                        "w1": None,
                        "w2": None,
                        "w3": None,
                    }

                    for p, in_dim, out_dim in (
                        ("w1", hidden, inter),
                        ("w2", inter, hidden),
                        ("w3", hidden, inter),
                    ):
                        tn = f"{ep}.{p}.trellis"
                        sn = shard_for(tn)
                        _, (_, mm, header, base) = next(x for x in loaded if x[0] == sn)
                        mm_size = len(mm)

                        dtype, shape, off, end = info(header, base, mm_size, tn)
                        if dtype != "I16" or len(shape) != 3:
                            raise ValueError(f"bad trellis {tn}: {dtype} {shape}")
                        a_blocks, b_blocks, words = shape
                        if a_blocks != in_dim // 16 or b_blocks != out_dim // 16:
                            raise ValueError(f"bad trellis shape {tn}: {shape} for {in_dim}x{out_dim}")
                        k = width_code(words, tn)
                        tile_bytes = a_blocks * b_blocks * words * 2
                        if end - off != tile_bytes:
                            raise ValueError(f"bad trellis byte count {tn}")

                        mdtype, mshape, moff, mend = info(header, base, mm_size, f"{ep}.{p}.mul1")
                        if mdtype != "I32" or mshape not in ((), (1,)) or mend - moff != 4:
                            raise ValueError(f"bad mul1 marker {ep}.{p}.mul1: {mdtype} {mshape}")
                        marker = struct.unpack_from("<I", mm, moff)[0]
                        if marker != MUL1_MARKER:
                            raise ValueError(f"unexpected mul1 marker {marker:#x} on {ep}.{p}")

                        suh_off, suh_end = check_scale(
                            header, base, mm_size, f"{ep}.{p}.suh", in_dim
                        )
                        svh_off, svh_end = check_scale(
                            header, base, mm_size, f"{ep}.{p}.svh", out_dim
                        )

                        pos = pad_to(out.tell(), start, ALIGN)
                        if pos != out.tell():
                            emit(b"\0" * (pos - out.tell()))
                        tiles_rel = out.tell() - start
                        if off + tile_bytes > mm_size:
                            raise ValueError(f"trellis slice outside shard for {tn}")
                        raw = np.frombuffer(mm, dtype=np.uint8, count=tile_bytes, offset=off).reshape(
                            a_blocks, b_blocks, words * 2
                        )
                        repacked = np.ascontiguousarray(raw.transpose(1, 0, 2))
                        emit(memoryview(repacked).cast("B"))
                        del raw, repacked
                        tiles_len = tile_bytes

                        pos = pad_to(out.tell(), start, ALIGN)
                        if pos != out.tell():
                            emit(b"\0" * (pos - out.tell()))
                        in_rel = out.tell() - start
                        in_data = mm[suh_off:suh_end]
                        if len(in_data) != suh_end - suh_off:
                            raise ValueError(f"short scale slice for {ep}.{p}.suh")
                        emit(in_data)

                        pos = pad_to(out.tell(), start, ALIGN)
                        if pos != out.tell():
                            emit(b"\0" * (pos - out.tell()))
                        out_rel = out.tell() - start
                        out_data = mm[svh_off:svh_end]
                        if len(out_data) != svh_end - svh_off:
                            raise ValueError(f"short scale slice for {ep}.{p}.svh")
                        emit(out_data)

                        record[p] = {
                            "k": k,
                            "in_dim": in_dim,
                            "out_dim": out_dim,
                            "tiles_off": tiles_rel,
                            "tiles_bytes": tiles_len,
                            "in_scale_off": in_rel,
                            "in_scale_bytes": in_dim * 2,
                            "out_scale_off": out_rel,
                            "out_scale_bytes": out_dim * 2,
                        }

                    end_rec = align_abs(out.tell(), RECORD_ALIGN)
                    if end_rec != out.tell():
                        emit(b"\0" * (end_rec - out.tell()))
                    record["length"] = end_rec - start
                    record["sha256"] = hasher.hexdigest()
                    records.append(record)
                    written += 1

                dt = time.time() - layer_t0
                print(
                    f"layer {layer + 1}/{layers}: {experts} experts in {dt:.1f}s "
                    f"({written} total, {out.tell() / 2**30:.2f} GiB written)",
                    flush=True,
                )
                for _, (f, mm, _h, _b) in loaded:
                    mm.close()
                    f.close()
                shard_cache.clear()

            bin_bytes = out.tell()
            out.flush()
            os.fsync(out.fileno())
    except BaseException:
        if out is None:
            try:
                os.close(bin_fd)
            except OSError:
                pass
        for f, mm, _h, _b in list(shard_cache.values()):
            try:
                mm.close()
            except Exception:
                pass
            try:
                f.close()
            except Exception:
                pass
        shard_cache.clear()
        cleanup_temps()
        raise

    cols = ["layer", "expert", "offset", "length"]
    for p in ("w1", "w2", "w3"):
        cols += [p + "_k", p + "_tiles_off", p + "_tiles_bytes", p + "_in_off", p + "_in_bytes",
                 p + "_out_off", p + "_out_bytes"]
    cols.append("sha256")

    tsv_lines = [
        f"# format={FORMAT}",
        f"# version={VERSION}",
        f"# layers={layers}",
        f"# experts={experts}",
        f"# hidden={hidden}",
        f"# inter={inter}",
        f"# checkpoint_fingerprint={fingerprint}",
        "\t".join(cols),
    ]
    for r in records:
        row = [r["layer"], r["expert"], r["offset"], r["length"]]
        for p in ("w1", "w2", "w3"):
            s = r[p]
            row += [s["k"], s["tiles_off"], s["tiles_bytes"], s["in_scale_off"], s["in_scale_bytes"],
                    s["out_scale_off"], s["out_scale_bytes"]]
        row.append(r["sha256"])
        tsv_lines.append("\t".join(map(str, row)))
    tsv_bytes = ("\n".join(tsv_lines) + "\n").encode("utf-8")
    sidecar_id = hashlib.sha256(tsv_bytes).hexdigest()

    manifest = {
        "format": FORMAT,
        "version": VERSION,
        "source": "Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark",
        "bin": "experts.bin",
        "alignment": ALIGN,
        "record_alignment": RECORD_ALIGN,
        "layers": layers,
        "experts_per_layer": experts,
        "hidden_size": hidden,
        "moe_intermediate_size": inter,
        "checkpoint_fingerprint": fingerprint,
        "sidecar_id": sidecar_id,
        "records": written,
        "bin_bytes": bin_bytes,
        "bin_sha256": bin_hasher.hexdigest(),
        "experts": records,
    }

    bin_sha256 = manifest["bin_sha256"]
    generation_name = f"{sidecar_id[:16]}-{time.time_ns()}"
    generations_dir = out_dir / GENERATIONS_DIR
    generations_dir.mkdir(parents=True, exist_ok=True)
    gen_tmp = Path(tempfile.mkdtemp(prefix=".generation.", suffix=".tmp",
                                    dir=out_dir))
    tmp_paths.add(gen_tmp)
    gen_dir = generations_dir / generation_name
    backups: dict[Path, Path] = {}
    placed: list[Path] = []
    old_generation: Path | None = None
    current_tmp: Path | None = None
    current_path = out_dir / CURRENT_FILE
    previous_current_bytes: bytes | None = None
    committed = False
    try:
        manifest_tmp = write_bytes_temp(
            ".manifest.json.",
            json.dumps(manifest, separators=(",", ":")).encode("utf-8"),
        )
        tsv_tmp = write_bytes_temp(".manifest.tsv.", tsv_bytes)
        # Move the complete file set into a temporary generation directory
        # first, fsync it, then rename the whole directory into generations/.
        for tmp, name in ((bin_tmp, "experts.bin"), (tsv_tmp, "manifest.tsv"),
                          (manifest_tmp, "manifest.json")):
            os.replace(tmp, gen_tmp / name)
            tmp_paths.discard(tmp)
            with open(gen_tmp / name, "rb") as handle:
                os.fsync(handle.fileno())
        fsync_directory(gen_tmp)
        os.rename(gen_tmp, gen_dir)
        tmp_paths.discard(gen_tmp)
        fsync_directory(generations_dir)

        # Capture the exact previous CURRENT bytes before the atomic pointer
        # commit so a later failure can roll the pointer back. Also remember
        # the active generation for cleanup only after a successful switch.
        if current_path.exists():
            previous_current_bytes = current_path.read_bytes()
            for line in previous_current_bytes.decode("utf-8").splitlines():
                if line.startswith("generation="):
                    old_name = line.split("=", 1)[1]
                    if is_generation_name(old_name):
                        old_generation = generations_dir / old_name
                    break
        pointer = (
            f"# DeepRiver EXL3 sidecar generation v1\n"
            f"format={GENERATION_FORMAT}\n"
            f"generation={generation_name}\n"
            f"sidecar_id={sidecar_id}\n"
            f"bin_sha256={bin_sha256}\n"
            f"bin_bytes={bin_bytes}\n"
        ).encode("utf-8")
        current_tmp = write_bytes_temp(".CURRENT.", pointer)
        fsync_directory(out_dir)
        os.replace(current_tmp, current_path)
        committed = True
        tmp_paths.discard(current_tmp)
        current_tmp = None
        fsync_directory(out_dir)

        # Publish the pointer before updating legacy top-level hardlinks so
        # generation-aware readers never see a half-updated flat file set.
        for gen_file, target in (
            (gen_dir / "experts.bin", bin_path),
            (gen_dir / "manifest.tsv", tsv_path),
            (gen_dir / "manifest.json", manifest_path),
        ):
            link_tmp = Path(tempfile.mktemp(prefix=f".{target.name}.link.",
                                            suffix=".tmp", dir=out_dir))
            tmp_paths.add(link_tmp)
            os.link(gen_file, link_tmp)
            if target.exists():
                fd, bak_name = tempfile.mkstemp(
                    prefix=f".{target.name}.bak.", suffix=".tmp", dir=out_dir)
                os.close(fd)
                bak = Path(bak_name)
                bak.unlink()
                os.replace(target, bak)
                backups[target] = bak
            os.replace(link_tmp, target)
            tmp_paths.discard(link_tmp)
            placed.append(target)
    except BaseException as exc:
        import shutil

        def restore_legacy_links() -> None:
            for target in reversed(placed):
                try:
                    target.unlink()
                except OSError:
                    pass
            for target, bak in backups.items():
                try:
                    os.replace(bak, target)
                except OSError:
                    pass

        if not committed:
            # CURRENT has not switched: restore any legacy links and remove
            # the unpublished generation.
            restore_legacy_links()
            cleanup_temps()
            shutil.rmtree(gen_dir, ignore_errors=True)
            if gen_tmp.exists():
                shutil.rmtree(gen_tmp, ignore_errors=True)
            raise

        # CURRENT was committed. Roll it back atomically to the previous
        # pointer (or remove it on first publication) before removing the new
        # generation so CURRENT never names a deleted directory.
        restore_error: BaseException | None = None
        try:
            if previous_current_bytes is None:
                try:
                    current_path.unlink()
                except FileNotFoundError:
                    pass
                fsync_directory(out_dir)
            else:
                restore_tmp = write_bytes_temp(
                    ".CURRENT.restore.", previous_current_bytes)
                os.replace(restore_tmp, current_path)
                tmp_paths.discard(restore_tmp)
                fsync_directory(out_dir)
        except BaseException as restore_exc:
            restore_error = restore_exc

        if restore_error is not None:
            # Pointer rollback failed: CURRENT still names the new generation,
            # so preserve it and its top-level links. If first-publication
            # rollback removed CURRENT before a later step failed, put the new
            # pointer back so CURRENT remains valid. Keep placed links; for a
            # target moved aside but not replaced, restore its backup. Clean
            # only temporary files.
            if previous_current_bytes is None and not current_path.exists():
                try:
                    preserve_tmp = write_bytes_temp(".CURRENT.", pointer)
                    os.replace(preserve_tmp, current_path)
                    tmp_paths.discard(preserve_tmp)
                    fsync_directory(out_dir)
                except BaseException:
                    pass
            for target, bak in list(backups.items()):
                if target.exists():
                    try:
                        bak.unlink()
                    except OSError:
                        pass
                else:
                    try:
                        os.replace(bak, target)
                    except OSError:
                        pass
            cleanup_temps()
            if hasattr(exc, "add_note"):
                exc.add_note(
                    f"failed to restore previous {CURRENT_FILE}: {restore_error}"
                )
            raise
        restore_legacy_links()
        cleanup_temps()
        shutil.rmtree(gen_dir, ignore_errors=True)
        if gen_tmp.exists():
            shutil.rmtree(gen_tmp, ignore_errors=True)
        raise
    else:
        for bak in backups.values():
            try:
                bak.unlink()
            except OSError:
                pass
        # The generation pointer is the atomic commit point. Older generations
        # are removed after the switch; readers that raced the deletion retry
        # resolution and pick up the new CURRENT.
        if old_generation is not None and old_generation != gen_dir:
            import shutil
            shutil.rmtree(old_generation, ignore_errors=True)
    print(f"done: {written} experts, {bin_bytes} bytes -> {bin_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--experts", type=int, default=384)
    ap.add_argument("--hidden", type=int, default=5120)
    ap.add_argument("--inter", type=int, default=2304)
    args = ap.parse_args()
    build(args.root, args.out, args.layers, args.experts, args.hidden, args.inter)


if __name__ == "__main__":
    main()
