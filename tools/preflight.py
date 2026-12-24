#!/usr/bin/env python3
"""DeepRiver preflight: every read-only gate start.sh needs, in one place.

Checks, in order:

 1. the pinned model files exist and have the pinned sizes (and optionally
    hashes) -- no weights are read unless --hash-mode full is explicit;
 2. the GGUF shard layout and the 1214 compatibility report;
 3. host memory and the expert-cache budget for the selected profile;
 4. the listen address and port;
 5. other substantial GPU workloads (ComfyUI, Ollama, llama-server, GTT use);
 6. the server binary and its dynamic libraries.

It never loads a model, never touches the GPU and never starts anything.
Exit codes: 0 ok, 3 model, 4 memory, 5 port, 6 coexistence, 7 install.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import shutil
import socket
import subprocess
import sys

GIB = 1024 ** 3
HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)

EXIT_MODEL = 3
EXIT_MEMORY = 4
EXIT_PORT = 5
EXIT_COEXIST = 6
EXIT_INSTALL = 7

GPU_PROCESS_PATTERNS = (
    ("comfyui", ("ComfyUI", "comfyui", "comfy-api-proxy")),
    ("ollama", ("ollama",)),
    ("llama-server", ("llama-server", "llama.cpp/build/bin/llama")),
    ("gufo", ("gufo serve",)),
    ("halogen", ("halogen-flash-server",)),
)


def parse_env(path: str) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path or not os.path.exists(path):
        return values
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            key, sep, value = line.partition("=")
            if not sep:
                continue
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            values[key] = value
    return values


def file_sha256(path: str, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


OPTIONAL_ROLES = ("dspark", "mmproj")


def check_one_file(path: str, label: str, pinned_size: int, pinned_sha: str | None,
                   hash_mode: str, notes: list) -> str | None:
    if not os.path.isfile(path) or not os.access(path, os.R_OK):
        return f"missing {label}"
    size = os.path.getsize(path)
    if size != pinned_size:
        return f"{label}: size {size} != pinned {pinned_size}"
    if hash_mode == "full" and pinned_sha:
        notes.append(f"hashing {label} (explicit --hash-mode full)")
        digest = file_sha256(path)
        if digest != pinned_sha:
            return f"{label}: sha256 {digest} != pinned {pinned_sha}"
        notes.append(f"{label}: sha256 matches the pinned revision")
    elif hash_mode == "sample" and pinned_sha:
        with open(path, "rb") as f:
            head = hashlib.sha256(f.read(8 << 20)).hexdigest()[:16]
            f.seek(max(0, size - (8 << 20)))
            tail = hashlib.sha256(f.read(8 << 20)).hexdigest()[:16]
        notes.append(f"{label}: head/tail {head}/{tail}")
    return None


def check_files(manifest: dict, root: str, hash_mode: str,
                selected_optional: dict | None = None) -> tuple[list, list]:
    """Check required manifest files and the actually selected optional files.

    The dspark and mmproj manifest entries describe the reference files, but
    the launcher can select a different drafter or projector (or disable them
    entirely). Validate the selected paths rather than always checking the
    manifest entries for files the engine will never open.
    """
    selected_optional = selected_optional or {}
    problems, notes = [], []
    for entry in manifest["files"]:
        if entry.get("role") in OPTIONAL_ROLES:
            continue
        path = os.path.join(root, entry["path"])
        problem = check_one_file(path, entry["path"], entry["size"],
                                 entry.get("sha256"), hash_mode, notes)
        if problem:
            problems.append(problem)

    for role in OPTIONAL_ROLES:
        path = selected_optional.get(role, "")
        if not path:
            continue
        matched = None
        for entry in manifest["files"]:
            if entry.get("role") != role:
                continue
            candidate = os.path.join(root, entry["path"])
            if os.path.realpath(candidate) == os.path.realpath(path):
                matched = entry
                break
        if matched is None:
            # Explicit non-pinned policy: the file must exist, be readable and
            # non-empty; the compatibility checker validates its layout. In
            # full/sample hash modes its digest/head-tail is recorded in notes.
            if not os.path.isfile(path) or not os.access(path, os.R_OK):
                problems.append(f"missing {role} file: {path}")
            elif os.path.getsize(path) == 0:
                problems.append(f"empty {role} file: {path}")
            else:
                notes.append(
                    f"{path}: {role} is not the pinned manifest entry; "
                    "compatibility check validates its layout")
                if hash_mode == "full":
                    notes.append(f"hashing {path} (explicit --hash-mode full)")
                    notes.append(f"{path}: sha256 {file_sha256(path)} (not pinned)")
                elif hash_mode == "sample":
                    size = os.path.getsize(path)
                    with open(path, "rb") as f:
                        head = hashlib.sha256(f.read(8 << 20)).hexdigest()[:16]
                        f.seek(max(0, size - (8 << 20)))
                        tail = hashlib.sha256(f.read(8 << 20)).hexdigest()[:16]
                    notes.append(f"{path}: head/tail {head}/{tail} (not pinned)")
            continue
        problem = check_one_file(path, matched["path"], matched["size"],
                                 matched.get("sha256"), hash_mode, notes)
        if problem:
            problems.append(problem)
    return problems, notes


def run_json(script: str, args: list[str],
             env: dict[str, str] | None = None) -> tuple[int, dict | None, str]:
    proc = subprocess.run([sys.executable, os.path.join(HERE, script), *args, "--json"],
                          capture_output=True, text=True, env=env)
    if not proc.stdout.strip():
        return proc.returncode, None, proc.stderr.strip()
    try:
        return proc.returncode, json.loads(proc.stdout), proc.stderr.strip()
    except json.JSONDecodeError:
        return proc.returncode, None, proc.stdout[:2000]



def extra_arg_option(extra: str, option: str) -> tuple[bool, str | None, bool]:
    """(present, last value, missing_value) of `option` in EXTRA_ARGS."""
    if not extra.strip():
        return False, None, False
    try:
        tokens = shlex.split(extra)
    except ValueError:
        tokens = extra.split()
    present = False
    value = None
    missing = False
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == option:
            present = True
            if i + 1 >= len(tokens):
                missing = True
                value = None
                i += 1
                continue
            value = tokens[i + 1]
            missing = False
            i += 2
            continue
        if token.startswith(option + "="):
            present = True
            value = token.split("=", 1)[1]
            missing = False
        i += 1
    return present, value, missing


def extra_arg_value(extra: str, option: str) -> str | None:
    """Last value of `option` in shell-like EXTRA_ARGS text, or None."""
    _present, value, missing = extra_arg_option(extra, option)
    return None if missing else value


def resolve_exl3_sidecar(cli: str | None, extra: str | None,
                         env_value: str | None) -> str:
    if cli is not None:
        return cli
    if extra is not None:
        return extra
    return (env_value or "").strip()


UINT64_MAX = (1 << 64) - 1


def parse_decimal_setting(name: str, raw: str | None, fallback: int,
                          lo: int | None = None,
                          hi: int | None = None) -> int:
    if raw is None or str(raw).strip() == "":
        return fallback
    text = str(raw).strip()
    if not text.isascii() or not text.isdigit():
        raise ValueError(
            f"invalid {name} value {raw!r} (expected a decimal integer)")
    if int(text) > UINT64_MAX:
        raise ValueError(f"invalid {name} value {raw!r} (exceeds 2^64-1)")
    value = int(text)
    if lo is not None and value < lo or hi is not None and value > hi:
        raise ValueError(f"{name} value {value} is outside {lo}..{hi}")
    return value


def parse_prefill_batch(raw: str) -> int:
    if not raw.isascii() or not raw.isdigit():
        raise ValueError(
            f"invalid PREFILL_BATCH value {raw!r} (expected a decimal integer)")
    if int(raw) > UINT64_MAX:
        raise ValueError(f"invalid PREFILL_BATCH value {raw!r} (exceeds 2^64-1)")
    value = int(raw)
    if value < 16 or value > 4096 or value % 16 != 0:
        raise ValueError(
            f"PREFILL_BATCH value {value} must be a multiple of 16 in 16..4096")
    return value


def parse_cache_ram_setting(raw: str | None) -> tuple[str, int | None]:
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
    if raw is None or str(raw).strip() == "":
        return None
    text = str(raw).strip()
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


def disk_cache_enabled_setting(raw: str | None) -> bool:
    text = "" if raw is None else str(raw).strip()
    return text.lower() not in ("off", "none", "no", "0")


def sidecar_sha256(path: str) -> str:
    """First SHA-256 token from a sidecar (two- or three-field lines)."""
    try:
        text = open(path, encoding="ascii", errors="replace").read()
    except OSError:
        return ""
    for line in text.splitlines():
        for token in line.split():
            if len(token) == 64 and all(c in "0123456789abcdefABCDEF" for c in token):
                return token.lower()
    return ""


def check_port(host: str, port: int) -> tuple[bool, str]:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError as exc:
            return False, str(exc)
    return True, "free"


def gtt_total_used() -> tuple[int | None, int | None]:
    import glob
    for used_path in glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used"):
        device = os.path.dirname(used_path)
        try:
            used = int(open(used_path, encoding="ascii").read().strip())
            total = int(open(os.path.join(device, "mem_info_gtt_total"),
                             encoding="ascii").read().strip())
            return total, used
        except OSError:
            continue
    return None, None


def gtt_used() -> int | None:
    return gtt_total_used()[1]


def gpu_workloads() -> list[dict]:
    found = []
    ps = subprocess.run(["ps", "-eo", "pid=,comm=,args="], capture_output=True, text=True)
    for line in ps.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        pid, _, rest = line.partition(" ")
        comm, _, args = rest.partition(" ")
        for label, patterns in GPU_PROCESS_PATTERNS:
            if label == "gufo" and "deepriver" in args.lower():
                label = "deepriver"
            if any(p in args for p in patterns):
                found.append({"kind": label, "pid": int(pid), "cmd": args[:200]})
                break
    return found


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(PROJECT, "config", "deepriver.env"))
    ap.add_argument("--model-root", default=None)
    ap.add_argument("--dspark", default=None)
    ap.add_argument("--mmproj", default=None)
    ap.add_argument("--lora", action="append", default=[],
                    help="registered text LoRA adapter path; repeatable")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--context", type=int, default=None)
    ap.add_argument("--sessions", type=int, default=None)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--prefill-batch", type=int, default=None)
    ap.add_argument("--expert-cache-bytes", type=int, default=None)
    ap.add_argument("--exl3-expert-sidecar", default=None,
                    help="EXL3 routed-expert sidecar directory (also "
                         "EXL3_EXPERT_SIDECAR / DS41_EXL3_SIDECAR)")
    ap.add_argument("--disable-exl3", "--no-exl3-expert-sidecar",
                    dest="disable_exl3", action="store_true",
                    help="force the GGUF lane, ignoring sidecar env/EXTRA_ARGS")
    ap.add_argument("--allow-coexist", action="store_true")
    ap.add_argument("--hash-mode", choices=("none", "sample", "full"), default="none")
    ap.add_argument("--skip-compat", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    env = parse_env(args.config)
    base = env.get("DEEPRIVER_BASE_CONFIG", "")
    if base:
        if not os.path.isabs(base):
            base = os.path.join(PROJECT, base)
        # The role file wins over the base; os.environ still wins over both.
        merged = parse_env(base)
        merged.update(env)
        env = merged

    def setting(name: str, fallback=None):
        # scripts/load-config.sh exports every sourced value (set -a), so a
        # key present on the process environment -- including an explicitly
        # exported empty overlay value -- wins over the parsed config file.
        if name in os.environ:
            return os.environ[name]
        return env.get(name, fallback)

    def setting_or(name: str, fallback):
        value = setting(name)
        return fallback if value in (None, "") else value

    # Child tools see the merged configuration environment; an explicitly
    # exported empty override must win the same way as in start.sh.
    subprocess_env = dict(env)
    subprocess_env.update(os.environ)

    config_problems = []
    model_root = args.model_root or setting_or("MODEL_ROOT", None)
    dspark_enabled = setting_or("DSPARK_ENABLED", "0") == "1"
    vision_enabled = setting_or("VISION_ENABLED", "0") == "1"
    dspark = args.dspark if args.dspark is not None else (
        setting_or("DSPARK_MODEL", "") if dspark_enabled else "")
    mmproj = args.mmproj if args.mmproj is not None else (
        setting_or("MMPROJ_MODEL", "") if vision_enabled else "")
    loras = [p for p in (args.lora or []) if p]
    if not loras:
        raw_lora = setting_or("DS41_LORA", "")
        if raw_lora and raw_lora.lower() not in ("off", "none", "0"):
            loras = [raw_lora]
    host = args.host or setting_or("HOST", "127.0.0.1")
    try:
        port_raw = (str(args.port) if args.port is not None
                    else setting_or("PORT", None))
        context_raw = (str(args.context) if args.context is not None
                       else setting_or("CONTEXT", None))
        sessions_raw = (str(args.sessions) if args.sessions is not None
                        else setting_or("SESSIONS", None))
        port = parse_decimal_setting("PORT", port_raw, 8091, 1, 65535)
        context = parse_decimal_setting("CONTEXT", context_raw,
                                        32768, 512, 2097152)
        sessions = parse_decimal_setting("SESSIONS", sessions_raw,
                                         1, 1, 1024)
        profile = args.profile or setting_or("MEMORY_PROFILE", "safe")
        raw_prefill = setting_or("PREFILL_BATCH", "2048")
        env_prefill = os.environ.get("DS41_PREFILL_BATCH")
        if env_prefill not in (None, ""):
            prefill_batch = parse_prefill_batch(env_prefill)
        elif args.prefill_batch is not None:
            prefill_batch = parse_prefill_batch(str(args.prefill_batch))
        else:
            prefill_batch = parse_prefill_batch(str(raw_prefill))
        explicit_cache = args.expert_cache_bytes
        if explicit_cache is not None:
            if explicit_cache <= 0:
                raise ValueError(
                    "EXPERT_CACHE_BYTES must be positive when set (empty "
                    "means automatic)")
        else:
            explicit_cache = parse_expert_cache_setting(
                setting("EXPERT_CACHE_BYTES", ""))
        cache_ram_mode, cache_ram_bytes = parse_cache_ram_setting(
            setting("CACHE_RAM_BYTES", ""))
    except ValueError as exc:
        config_problems.append(str(exc))
        port = args.port if args.port is not None else 8091
        context = args.context if args.context is not None else 32768
        sessions = args.sessions if args.sessions is not None else 1
        profile = args.profile or setting_or("MEMORY_PROFILE", "safe")
        prefill_batch = args.prefill_batch if args.prefill_batch is not None else 2048
        explicit_cache = args.expert_cache_bytes
        cache_ram_mode, cache_ram_bytes = "auto", None
    disk_cache_enabled = disk_cache_enabled_setting(
        setting("CACHE_DISK", ""))
    extra_present, extra_exl3, extra_missing = extra_arg_option(
        setting("EXTRA_ARGS", ""), "--exl3-expert-sidecar")
    # Launcher configuration (EXL3_EXPERT_SIDECAR, local overlay or caller
    # environment) takes precedence over the engine's DS41_EXL3_SIDECAR env.
    env_exl3 = (setting("EXL3_EXPERT_SIDECAR", "") or "").strip()
    if not env_exl3:
        env_exl3 = (setting("DS41_EXL3_SIDECAR", "") or "").strip()
    sidecar_problems = []
    if args.disable_exl3 and args.exl3_expert_sidecar is not None:
        sidecar_problems.append(
            "--disable-exl3 conflicts with --exl3-expert-sidecar")
    if args.exl3_expert_sidecar is not None and not args.exl3_expert_sidecar.strip():
        sidecar_problems.append("--exl3-expert-sidecar must not be empty")
    if not args.disable_exl3:
        if extra_missing:
            sidecar_problems.append("--exl3-expert-sidecar in EXTRA_ARGS needs a value")
        elif extra_present and not (extra_exl3 or "").strip():
            sidecar_problems.append("--exl3-expert-sidecar in EXTRA_ARGS must not be empty")
    if args.disable_exl3:
        # Explicit disable wins over environment/config and EXTRA_ARGS.
        exl3_sidecar = ""
    elif args.exl3_expert_sidecar is not None:
        exl3_sidecar = args.exl3_expert_sidecar
    elif extra_present:
        exl3_sidecar = extra_exl3 or ""
    else:
        exl3_sidecar = env_exl3
    dspark = dspark if dspark and dspark.lower() not in ("off", "none", "0") else ""
    mmproj = mmproj if mmproj and mmproj.lower() not in ("off", "none", "0") else ""
    binary = setting_or("SERVER_BINARY",
                        os.path.join(PROJECT, "bin", "gufo"))

    report: dict = {"ok": False, "config": {
        "model_root": model_root, "host": host, "port": port,
        "context": context, "sessions": sessions, "profile": profile,
        "prefill_batch": prefill_batch,
        "dspark": dspark, "mmproj": mmproj, "lora": loras, "binary": binary,
        "cache_ram_mode": cache_ram_mode,
        "cache_ram_bytes": cache_ram_bytes,
        "cache_disk": setting("CACHE_DISK", ""),
        "cache_disk_enabled": disk_cache_enabled,
        "exl3_sidecar": exl3_sidecar,
    }, "problems": list(config_problems) + list(sidecar_problems),
        "warnings": [], "notes": []}

    if dspark_enabled and args.dspark is None and not dspark:
        report["problems"].append("DSPARK_ENABLED=1 but DSPARK_MODEL is empty or disabled")
    if vision_enabled and args.mmproj is None and not mmproj:
        report["problems"].append("VISION_ENABLED=1 but MMPROJ_MODEL is empty or disabled")
    if report["problems"]:
        return finish(report, args, EXIT_MODEL)
    if exl3_sidecar:
        if not os.path.isdir(exl3_sidecar):
            report["problems"].append(
                f"EXL3 sidecar directory not found: {exl3_sidecar}")
            return finish(report, args, EXIT_MODEL)
        if not os.access(os.path.join(exl3_sidecar, "manifest.tsv"), os.R_OK):
            report["problems"].append(
                f"EXL3 sidecar manifest not readable: "
                f"{os.path.join(exl3_sidecar, 'manifest.tsv')}")
            return finish(report, args, EXIT_MODEL)
    if not model_root or not os.path.isdir(model_root):
        report["problems"].append(f"model root not found: {model_root}")
        return finish(report, args, EXIT_MODEL)
    for path in loras:
        if not os.path.isfile(path) or not os.access(path, os.R_OK):
            report["problems"].append(f"LoRA adapter not found or unreadable: {path}")
            return finish(report, args, EXIT_MODEL)

    native = os.environ.get("DS41_NATIVE_BACKBONE") == "1"
    turbo_manifest = os.path.join(model_root, "turbo-manifest.json")
    turbo = (not native) and os.path.isfile(turbo_manifest)
    if exl3_sidecar and (native or turbo):
        report["problems"].append(
            "EXL3 sidecar requires the mixed GGUF backbone (native/turbo "
            "profiles are not supported)")
        return finish(report, args, EXIT_MODEL)
    if native or turbo:
        # The native and Turbo backbones have their own manifests; the mixed
        # checkpoint's documents and Engram shard do not apply to them.
        manifest_file = (os.path.join(model_root, "native-manifest.json")
                         if native else turbo_manifest)
        if not os.path.isfile(manifest_file):
            report["problems"].append(f"missing manifest: {manifest_file}")
            return finish(report, args, EXIT_MODEL)
        with open(manifest_file, encoding="utf-8") as f:
            nm = json.load(f)
        if native:
            for shard in nm.get("shards", []):
                path = os.path.join(model_root, shard["name"])
                if not os.path.isfile(path) or os.path.getsize(path) != shard["bytes"]:
                    report["problems"].append(f"{shard['name']} is missing or has the wrong size")
            engram = os.environ.get("DS41_ENGRAM_PATH") or setting("ENGRAM_MXFP8_PATH", "")
            if engram:
                expected = nm.get("engram", {})
                if not os.path.isfile(engram) or not os.access(engram, os.R_OK):
                    report["problems"].append(
                        f"MXFP8 Engram table missing or unreadable: {engram}")
                else:
                    if os.path.getsize(engram) != expected.get("bytes"):
                        report["problems"].append(
                            "MXFP8 Engram size does not match the native manifest")
                    expected_sha = expected.get("sha256", "")
                    if expected_sha:
                        recorded = sidecar_sha256(engram + ".sha256")
                        if recorded and recorded != expected_sha.lower():
                            report["problems"].append(
                                "MXFP8 Engram sidecar SHA-256 does not match the native manifest")
                        if args.hash_mode == "full":
                            report["notes"].append(
                                f"hashing {engram} (explicit --hash-mode full)")
                            actual = file_sha256(engram)
                            if actual != expected_sha.lower():
                                report["problems"].append(
                                    "MXFP8 Engram sha256 does not match the native manifest")
                            else:
                                report["notes"].append(
                                    "MXFP8 Engram sha256 matches the native manifest")
                        elif not recorded:
                            report["notes"].append(
                                "MXFP8 Engram content digest not verified (no sidecar; "
                                "use --hash-mode full to verify the manifest digest)")
        else:
            # Turbo split: verify every shard named by the split exists.
            firsts = [f for f in sorted(os.listdir(model_root))
                      if f.endswith(".gguf") and "-00001-of-" in f]
            if len(firsts) != 1:
                report["problems"].append("Turbo candidate must have one *-00001-of-*.gguf")
            else:
                first = firsts[0]
                prefix, tail = first.rsplit("-00001-of-", 1)
                count = int(tail.split(".")[0])
                for i in range(1, count + 1):
                    shard = f"{prefix}-{i:05d}-of-{count:05d}.gguf"
                    if not os.path.isfile(os.path.join(model_root, shard)):
                        report["problems"].append(f"Turbo shard missing: {shard}")
            engram = os.environ.get("DS41_ENGRAM_PATH") or setting("ENGRAM_MXFP8_PATH", "")
            if engram and not os.path.isfile(engram):
                report["problems"].append("MXFP8 Engram table missing")
        if report["problems"]:
            return finish(report, args, EXIT_MODEL)
    else:
        manifest_path = os.path.join(PROJECT, "config", "model-manifest.json")
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)

        # 1. Files.
        manifest_root = setting("MODEL_HOME", "") or os.path.dirname(model_root)
        selected_optional = {}
        if dspark:
            selected_optional["dspark"] = dspark
        if mmproj:
            selected_optional["mmproj"] = mmproj
        file_problems, file_notes = check_files(
            manifest, manifest_root, args.hash_mode, selected_optional)
        report["problems"].extend(file_problems)
        report["notes"].extend(file_notes)
        if file_problems:
            return finish(report, args, EXIT_MODEL)

    # 2. Layout + architecture compatibility. The native backbone has its own
    # manifest and tensor inventory (tools/native_manifest.py); the mixed
    # checkpoint's checker does not apply.
    if not args.skip_compat and not native and not turbo:
        compat_args = ["--model-root", model_root]
        if dspark:
            compat_args += ["--dspark", dspark]
        if mmproj:
            compat_args += ["--mmproj", mmproj]
        code, compat, err = run_json("model_compat_check.py", compat_args,
                                     env=subprocess_env)
        report["compat"] = compat
        if compat is None:
            report["problems"].append(f"compatibility check failed to run: {err}")
            return finish(report, args, EXIT_MODEL)
        if code != 0:
            report["problems"].extend(compat.get("failures", ["compatibility check failed"]))
            return finish(report, args, EXIT_MODEL)

    # 3. Memory.
    budget_args = ["--model-root", model_root, "--context", str(context),
                   "--sessions", str(sessions), "--profile", profile,
                   "--prefill-batch", str(prefill_batch)]
    if dspark:
        budget_args += ["--dspark", dspark]
    if mmproj:
        budget_args += ["--mmproj", mmproj]
    for path in loras:
        budget_args += ["--lora", path]
    if explicit_cache is not None:
        budget_args += ["--expert-cache-bytes", str(explicit_cache)]
    if exl3_sidecar:
        budget_args += ["--exl3-expert-sidecar", exl3_sidecar]
    if cache_ram_mode == "explicit":
        budget_args += ["--cache-ram-bytes", str(cache_ram_bytes)]
    elif cache_ram_mode == "disabled":
        budget_args += ["--cache-ram-bytes", "off"]
    budget_args += ["--disk-cache" if disk_cache_enabled else "--no-disk-cache"]
    code, budget, err = run_json("memory_budget.py", budget_args,
                                 env=subprocess_env)
    report["budget"] = budget
    if budget is None:
        report["problems"].append(f"memory budget failed to run: {err}")
        return finish(report, args, EXIT_MEMORY)
    if code != 0:
        report["problems"].extend(budget.get("warnings", ["not enough memory"]))
        return finish(report, args, EXIT_MEMORY)
    report["warnings"].extend(budget.get("warnings", []))
    budget_ram = (budget.get("budget") or {}).get("ram_cache_bytes")
    if budget_ram is not None:
        report["config"]["cache_ram_bytes"] = int(budget_ram)

    # 4. Port.
    free, detail = check_port(host, port)
    report["port"] = {"host": host, "port": port, "free": free, "detail": detail}
    if not free:
        report["problems"].append(f"{host}:{port} is already in use ({detail})")
        return finish(report, args, EXIT_PORT)

    # 5. Other GPU workloads.
    workloads = gpu_workloads()
    gtt = gtt_used()
    report["workloads"] = workloads
    report["gtt_used_gib"] = None if gtt is None else gtt / GIB
    foreign = [w for w in workloads if w["kind"] not in ("deepriver",)]
    comfy = [w for w in foreign if w["kind"] == "comfyui"]
    details = []
    if gtt is not None:
        total_gtt, _ = gtt_total_used()
        if total_gtt:
            details.append(f"GPU memory in use: {gtt / GIB:.1f} of "
                           f"{total_gtt / GIB:.1f} GiB")
    share = (report.get("budget") or {}).get("expert_cache", {}).get("gib")
    if share is not None:
        details.append(f"Sharing right now would leave {share:.1f} GiB of "
                       "expert cache")
    detail = (" " + ". ".join(details) + ".") if details else ""
    if comfy and not args.allow_coexist:
        report["problems"].append(
            "ComfyUI is running (" +
            ", ".join(f"pid {w['pid']}" for w in comfy) + ")." + detail +
            " Stop it yourself, or rerun with --allow-coexist to share the "
            "machine deliberately.")
        return finish(report, args, EXIT_COEXIST)
    if gtt and gtt > int(setting("COEXIST_GTT_LIMIT_GIB", "4")) * GIB and not args.allow_coexist:
        report["problems"].append(
            "Other GPU work is active." + detail +
            " Stop it, or rerun with --allow-coexist.")
        return finish(report, args, EXIT_COEXIST)
    if foreign:
        report["warnings"].append(
            "other model/GPU processes: " +
            ", ".join(f"{w['kind']} pid {w['pid']}" for w in foreign))

    # 6. Installation.
    if not os.path.isfile(binary) or not os.access(binary, os.X_OK):
        report["problems"].append(f"server binary not found or not executable: {binary} "
                                  "(run scripts/build.sh)")
        return finish(report, args, EXIT_INSTALL)
    try:
        ldd = subprocess.run(["ldd", binary], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        report["problems"].append(f"ldd failed: {exc}")
        return finish(report, args, EXIT_INSTALL)
    if ldd.returncode != 0:
        report["problems"].append(
            f"ldd failed (exit {ldd.returncode}): {ldd.stderr.strip()[:200]}")
        return finish(report, args, EXIT_INSTALL)
    if "not found" in ldd.stdout:
        missing = [line.strip() for line in ldd.stdout.splitlines() if "not found" in line]
        report["problems"].append("missing shared libraries: " + "; ".join(missing))
        return finish(report, args, EXIT_INSTALL)
    report["binary"] = {"path": binary, "size": os.path.getsize(binary)}
    if shutil.which("rocminfo") is None:
        report["warnings"].append("rocminfo not on PATH; GPU check skipped")
    else:
        try:
            info = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            report["problems"].append(f"rocminfo failed: {exc}")
            return finish(report, args, EXIT_INSTALL)
        if info.returncode != 0:
            report["problems"].append(
                f"rocminfo failed (exit {info.returncode}): {info.stderr.strip()[:200]}")
            return finish(report, args, EXIT_INSTALL)
        if "gfx1151" not in info.stdout:
            report["problems"].append("GPU target gfx1151 not found in rocminfo output")
            return finish(report, args, EXIT_INSTALL)
        report["gpu"] = "gfx1151"

    report["ok"] = True
    return finish(report, args, 0)


def finish(report: dict, args, code: int) -> int:
    if args.json:
        print(json.dumps(report, indent=2))
        return code
    cfg = report["config"]
    print(f"model root : {cfg['model_root']}")
    print(f"listen     : {cfg['host']}:{cfg['port']}")
    print(f"profile    : {cfg['profile']}  context {cfg['context']}  sessions {cfg['sessions']}")
    print(f"drafter    : {cfg['dspark'] or 'off'}")
    print(f"vision     : {cfg['mmproj'] or 'off'}")
    if cfg.get("lora"):
        print(f"lora       : {', '.join(cfg['lora'])}")
    if cfg.get("exl3_sidecar"):
        print(f"EXL3 sidecar: {cfg['exl3_sidecar']}")
    if report.get("budget"):
        cache = report["budget"]["expert_cache"]
        print(f"expert cache: {cache['gib']:.2f} GiB "
              f"({cache['share_of_experts_pct']:.1f}% of routed experts)")
    if report.get("gtt_used_gib") is not None:
        print(f"GPU memory in use by others: {report['gtt_used_gib']:.1f} GiB")
    for note in report.get("notes", []):
        print(f"  note  {note}")
    for warning in report.get("warnings", []):
        print(f"  warn  {warning}")
    for problem in report.get("problems", []):
        print(f"  BLOCK {problem}")
    print("preflight: OK" if code == 0 else "preflight: BLOCKED")
    return code


if __name__ == "__main__":
    sys.exit(main())
