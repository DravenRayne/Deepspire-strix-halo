#!/usr/bin/env python3
"""CPU-only tests for the DeepRiver analysis tools.

No model, no GPU, no dependencies beyond the standard library.
Run: python3 tests/test_tools.py
"""

import contextlib
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
sys.path.insert(0, os.path.join(ROOT, "tools", "turbo"))

import gguf_inspect  # noqa: E402
import memory_budget  # noqa: E402
import preflight  # noqa: E402

failures = []


def check(condition, what):
    if not condition:
        failures.append(what)


def put_u32(out, v):
    out += struct.pack("<I", v)


def put_u64(out, v):
    out += struct.pack("<Q", v)


def put_str(out, s):
    b = s.encode()
    put_u64(out, len(b))
    out += b


def write_gguf(path, tensors, kv):
    """Minimal GGUF v3 writer: kv is a list of (key, type, value-bytes)."""
    out = bytearray()
    put_u32(out, 0x46554747)
    put_u32(out, 3)
    put_u64(out, len(tensors))
    put_u64(out, len(kv))
    for key, vtype, value in kv:
        put_str(out, key)
        put_u32(out, vtype)
        out += value
    offset = 0
    for name, dims, ttype in tensors:
        put_str(out, name)
        put_u32(out, len(dims))
        for d in dims:
            put_u64(out, d)
        put_u32(out, ttype)
        put_u64(out, offset)
        offset += 32
    out += b"\0" * ((-len(out)) % 32)
    out += b"\0" * offset
    with open(path, "wb") as f:
        f.write(out)


def u16_kv(v):
    return struct.pack("<H", v)


def u32_kv(v):
    return struct.pack("<I", v)


def str_kv(s):
    b = bytearray()
    put_str(b, s)
    return bytes(b)


def kv_spec(no, count, tensors):
    return [
        ("split.no", 2, u16_kv(no)),
        ("split.count", 2, u16_kv(count)),
        ("split.tensors.count", 4, u32_kv(tensors)),
    ]


def test_inspector():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "a.gguf")
        tensors = [
            ("per_layer_token_embd.weight", [256, 768022850], 20),
            ("output.weight", [5120, 129280], 13),
        ]
        write_gguf(path, tensors, kv_spec(0, 1, 2) + [
            ("general.architecture", 8, str_kv("deepseek41")),
        ])
        info = gguf_inspect.inspect(path)
        check(info["n_tensors"] == 2, "inspector tensor count")
        check(info["kv"]["general.architecture"] == "deepseek41", "inspector arch")
        check(info["kv"]["split.count"] == 1, "inspector split")
        check(len(info["tensors"]) == 2, "inspector tensor list")
        check(info["tensor_bytes"] > 0, "inspector tensor bytes")
        # IQ4_NL 256 values = 144 bytes per row
        engram = [t for t in info["tensors"] if t["name"].startswith("per_layer")][0]
        check(engram["nbytes"] == 768022850 * 144, "IQ4_NL row size")


def test_inspector_types_and_partial_blocks():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "types.gguf")
        tensors = [
            ("q8_1.weight", [32], 9),
            ("mxfp8.weight", [32], 43),
            ("partial.weight", [33], 8),
        ]
        write_gguf(path, tensors, [])
        info = gguf_inspect.inspect(path)
        by_name = {t["name"]: t for t in info["tensors"]}
        check(by_name["q8_1.weight"]["nbytes"] == 36, "Q8_1 is 36 bytes per block")
        check(by_name["mxfp8.weight"]["type"] == "MXFP8", "type 43 is named MXFP8")
        check(by_name["mxfp8.weight"]["nbytes"] == 33, "MXFP8 block size")
        check(by_name["partial.weight"]["nbytes"] == 68, "partial block rounds up")


def test_kv_accounting():
    check(memory_budget.compress_ratio(0) == 0, "layer 0 ratio")
    check(memory_budget.compress_ratio(2) == 2, "layer 2 ratio")
    check(memory_budget.compress_ratio(20) == 1, "layer 20 ratio")
    check(memory_budget.kv_bytes_per_token() == 890, "KV bytes/token")


def test_profiles():
    check(set(memory_budget.PROFILES) == {"safe", "balanced", "performance", "maximum", "workspace"},
          "profile names")
    check(memory_budget.PROFILES["safe"][1] == 32.0, "safe cap 32 GiB")
    check(memory_budget.PROFILES["balanced"][1] == 64.0, "balanced cap 64 GiB")
    check(memory_budget.PROFILES["performance"][1] == 85.0, "performance cap 85 GiB")
    check(memory_budget.PROFILES["maximum"][1] is None, "maximum is uncapped")
    check(memory_budget.PROFILES["workspace"][1] is None, "workspace is uncapped")


def test_env_parser():
    with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False) as f:
        f.write('# comment\nHOST=127.0.0.1\nPATH_WITH_SPACE="/a b/c"\nexport PORT=9000\n')
        name = f.name
    env = preflight.parse_env(name)
    os.unlink(name)
    check(env["HOST"] == "127.0.0.1", "env scalar")
    check(env["PATH_WITH_SPACE"] == "/a b/c", "env quoted")
    check(env["PORT"] == "9000", "env export")


def test_preflight_optional_files():
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "home")
        os.makedirs(root)
        with open(os.path.join(root, "backbone.gguf"), "wb") as f:
            f.write(b"xxxx")
        manifest = {"files": [
            {"path": "backbone.gguf", "role": "backbone", "size": 4, "sha256": None},
            {"path": "pinned-dspark.gguf", "role": "dspark", "size": 10, "sha256": None},
            {"path": "pinned-mmproj.gguf", "role": "mmproj", "size": 20, "sha256": None},
        ]}
        problems, notes = preflight.check_files(manifest, root, "none")
        check(problems == [], "disabled optional manifest roles are skipped")

        custom_dspark = os.path.join(tmp, "DeepSeek-V4.1-Flash-1214-DSpark.gguf")
        custom_mmproj = os.path.join(tmp, "custom-mmproj.gguf")
        with open(custom_dspark, "wb") as f:
            f.write(b"1234567")
        with open(custom_mmproj, "wb") as f:
            f.write(b"12345")
        problems, notes = preflight.check_files(
            manifest, root, "none",
            {"dspark": custom_dspark, "mmproj": custom_mmproj})
        check(problems == [], "selected custom optional files are accepted")
        check(any("not the pinned manifest entry" in n for n in notes),
              "selected custom optional path is noted")

        problems, _ = preflight.check_files(
            manifest, root, "none", {"dspark": os.path.join(tmp, "missing.gguf")})
        check(any("missing dspark" in p for p in problems),
              "missing selected dspark is blocked")

        pinned_mmproj = os.path.join(root, "pinned-mmproj.gguf")
        with open(pinned_mmproj, "wb") as f:
            f.write(b"short")
        problems, _ = preflight.check_files(
            manifest, root, "none", {"mmproj": pinned_mmproj})
        check(any("mmproj" in p and "pinned" in p for p in problems),
              "selected pinned optional file size is still checked")

        empty = os.path.join(tmp, "empty-mmproj.gguf")
        open(empty, "wb").close()
        problems, _ = preflight.check_files(
            manifest, root, "none", {"mmproj": empty})
        check(any("empty mmproj" in p for p in problems),
              "non-pinned optional empty file is rejected")
        problems, notes = preflight.check_files(
            manifest, root, "full", {"mmproj": custom_mmproj})
        check(problems == [], "non-pinned optional full hash check succeeds")
        check(any("sha256" in n and "not pinned" in n for n in notes),
              "non-pinned optional full hash is recorded")


def write_file(path, content, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    if mode is not None:
        os.chmod(path, mode)


def test_stop_honors_base_config():
    with tempfile.TemporaryDirectory() as tmp:
        proj = os.path.join(tmp, "proj")
        os.makedirs(os.path.join(proj, "scripts"))
        os.makedirs(os.path.join(proj, "config"))
        shutil.copy2(os.path.join(ROOT, "stop.sh"), os.path.join(proj, "stop.sh"))
        shutil.copy2(os.path.join(ROOT, "scripts", "load-config.sh"),
                     os.path.join(proj, "scripts", "load-config.sh"))
        run_dir = os.path.join(tmp, "custom-run")
        os.makedirs(run_dir)
        write_file(os.path.join(proj, "config", "base.env"),
                   f'RUN_DIR="{run_dir}"\nSERVER_BINARY="{sys.executable}"\n')
        write_file(os.path.join(proj, "config", "role.env"),
                   "DEEPRIVER_BASE_CONFIG=config/base.env\n")
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)", "serve"])
        try:
            with open(f"/proc/{proc.pid}/stat", encoding="utf-8") as f:
                starttime = f.read().split()[21]
            write_file(os.path.join(run_dir, "deepriver.pid"), f"{proc.pid}\n")
            write_file(os.path.join(run_dir, "deepriver.process.json"),
                       json.dumps({"starttime": starttime,
                                   "binary": sys.executable}))
            result = subprocess.run(
                ["bash", os.path.join(proj, "stop.sh"),
                 "--config", os.path.join(proj, "config", "role.env"), "--status"],
                capture_output=True, text=True, timeout=10)
            check(result.returncode == 0, "stop --status with base config succeeds")
            check(f"DeepRiver is running: pid {proc.pid}" in result.stdout,
                  "stop.sh honors base-config RUN_DIR")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def test_build_watch_propagates_failure():
    with tempfile.TemporaryDirectory() as tmp:
        proj = os.path.join(tmp, "proj")
        os.makedirs(os.path.join(proj, "scripts"))
        os.makedirs(os.path.join(proj, "build", "out"))
        shutil.copy2(os.path.join(ROOT, "scripts", "build-watch.sh"),
                     os.path.join(proj, "scripts", "build-watch.sh"))
        bindir = os.path.join(tmp, "bin")
        os.makedirs(bindir)
        write_file(os.path.join(bindir, "ninja"),
                   "#!/usr/bin/env bash\necho fake-ninja\nexit 42\n", 0o755)
        write_file(os.path.join(bindir, "nice"),
                   "#!/bin/sh\nshift 2\nexec \"$@\"\n", 0o755)
        write_file(os.path.join(bindir, "ionice"),
                   "#!/bin/sh\n[ \"$1\" = \"-c3\" ] && shift\nexec \"$@\"\n", 0o755)
        env = os.environ.copy()
        env["PATH"] = bindir + os.pathsep + env["PATH"]
        env["SAMPLE_SECONDS"] = "0.05"
        env["UPGRADE_AFTER"] = "999999"
        result = subprocess.run(
            ["bash", os.path.join(proj, "scripts", "build-watch.sh")],
            env=env, capture_output=True, text=True, timeout=20)
        check(result.returncode == 42,
              f"build-watch returns ninja status (got {result.returncode})")
        check("ninja exited rc=42" in result.stdout,
              "build-watch logs the ninja failure")


def test_list_profiles_no_spurious_errors():
    with tempfile.TemporaryDirectory() as tmp:
        proj = os.path.join(tmp, "proj")
        os.makedirs(os.path.join(proj, "config"))
        os.makedirs(os.path.join(proj, "scripts"))
        shutil.copy2(os.path.join(ROOT, "start.sh"),
                     os.path.join(proj, "start.sh"))
        shutil.copy2(os.path.join(ROOT, "scripts", "load-config.sh"),
                     os.path.join(proj, "scripts", "load-config.sh"))
        shutil.copy2(os.path.join(ROOT, "config", "model-profiles.json"),
                     os.path.join(proj, "config", "model-profiles.json"))
        write_file(os.path.join(proj, "config", "deepriver.env"),
                   'MODEL_ROOT="/nonexistent/models/IQ2_XXS"\n'
                   'MODEL_HOME="/nonexistent/models"\n')
        result = subprocess.run(
            ["bash", os.path.join(proj, "start.sh"), "--list-profiles"],
            capture_output=True, text=True, timeout=20)
        check(result.returncode == 0,
              "--list-profiles succeeds with missing optional model dirs")
        check("failed at line" not in result.stderr,
              "--list-profiles emits no ERR-trap messages")
        check("flash" in result.stdout, "--list-profiles prints the profile table")
        check("flash-exl3" in result.stdout,
              "--list-profiles includes the legacy EXL3 alias")
        flash_row = [line for line in result.stdout.splitlines()
                     if line.startswith("flash ")]
        check(flash_row and flash_row[0].split()[1] == "yes" and
              "Deepspire-V4.1-Flash-EXL3" in flash_row[0],
              "--list-profiles marks flash as the default EXL3 profile")
        iq2_row = [line for line in result.stdout.splitlines()
                   if line.startswith("flash-iq2 ")]
        check(iq2_row and "Deepspire-V4.1-Flash-IQ2XXS" in iq2_row[0],
              "--list-profiles names the flash-iq2 fallback")


def test_exl3_launcher_profile_and_sidecar():
    with tempfile.TemporaryDirectory() as tmp:
        proj = os.path.join(tmp, "proj")
        os.makedirs(os.path.join(proj, "config"))
        os.makedirs(os.path.join(proj, "scripts"))
        os.makedirs(os.path.join(proj, "tools"))
        shutil.copy2(os.path.join(ROOT, "start.sh"),
                     os.path.join(proj, "start.sh"))
        shutil.copy2(os.path.join(ROOT, "scripts", "load-config.sh"),
                     os.path.join(proj, "scripts", "load-config.sh"))
        shutil.copy2(os.path.join(ROOT, "config", "model-profiles.json"),
                     os.path.join(proj, "config", "model-profiles.json"))
        shutil.copy2(os.path.join(ROOT, "tools", "shell_args.py"),
                     os.path.join(proj, "tools", "shell_args.py"))
        shard = os.path.join(tmp, "fake-00001-of-00001.gguf")
        write_file(shard, "fake")
        sidecar = os.path.join(tmp, "exl3-sidecar")
        os.makedirs(sidecar)
        write_file(os.path.join(sidecar, "manifest.tsv"), "fake\n")
        args_file = os.path.join(tmp, "preflight-args.txt")
        write_file(os.path.join(proj, "tools", "preflight.py"), '''\
#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
exl3 = ""
for i, token in enumerate(args):
    if token == "--exl3-expert-sidecar" and i + 1 < len(args):
        exl3 = args[i + 1]
    elif token.startswith("--exl3-expert-sidecar="):
        exl3 = token.split("=", 1)[1]
with open(os.environ["STUB_PREFLIGHT_ARGS"], "w", encoding="utf-8") as f:
    f.write("\\n".join(args))
    for key in ("EXL3_EXPERT_SIDECAR", "DS41_EXL3_SIDECAR"):
        f.write(f"\\nenv:{key}={os.environ.get(key, '')}")
print(json.dumps({
    "ok": True,
    "config": {
        "binary": "bin/gufo", "host": "127.0.0.1", "port": 8091,
        "context": 32768, "sessions": 1, "profile": "maximum",
        "dspark": "", "mmproj": "", "lora": [], "exl3_sidecar": exl3,
    },
    "budget": {
        "budget": {
            "mem_total_gib": 125.0, "mem_available_gib": 100.0,
            "host_room_gib": 80.0, "headroom_gib": 4.0,
            "gtt_total_gib": 112.0, "gtt_foreign_gib": 0.0,
            "gtt_room_gib": 90.0,
        },
        "model": {
            "routed_experts_gib": 98.7, "resident_dense_gib": 5.5,
            "backbone_gib": 104.0, "engram_on_disk_gib": 103.0,
            "per_expert_bytes": 7000000,
        },
        "expert_cache": {
            "bytes": 1000000000, "gib": 0.93, "limited_by": "test",
            "cap_gib": None, "share_of_experts_pct": 1.0,
        },
        "allocations": [],
    },
    "warnings": [], "notes": [],
}))
''', 0o755)
        config = os.path.join(proj, "config", "deepriver.env")
        write_file(config,
                   f'MODEL_ROOT="{tmp}"\n'
                   f'FIRST_SHARD="{shard}"\n'
                   'DSPARK_ENABLED=0\nVISION_ENABLED=0\n'
                   'MEMORY_PROFILE=maximum\n'
                   'CACHE_RAM_BYTES=1073741824\n'
                   'CACHE_DISK_BYTES=34359738368\n'
                   'SERVED_MODEL_NAME=raw-config-model\n')
        env = os.environ.copy()
        env["STUB_PREFLIGHT_ARGS"] = args_file
        env.pop("DS41_EXL3_SIDECAR", None)
        env.pop("EXL3_EXPERT_SIDECAR", None)
        env.pop("DEEPRIVER_DEFAULT_PROFILE", None)

        def run(*args, extra_env=None, cfg=config):
            run_env = dict(env)
            if extra_env:
                run_env.update(extra_env)
            if os.path.exists(args_file):
                os.unlink(args_file)
            result = subprocess.run(
                ["bash", os.path.join(proj, "start.sh"), "--config", cfg,
                 "--print-config", *args],
                capture_output=True, text=True, timeout=20, env=run_env)
            recorded = []
            if os.path.exists(args_file):
                recorded = open(args_file, encoding="utf-8").read().splitlines()
            return result, recorded

        result, _ = run()
        check(result.returncode != 0 and
              "needs a verified EXL3 routed-expert sidecar" in result.stderr,
              "bare default start fails closed without a sidecar")
        check("scripts/setup-models.sh" in result.stderr and
              "--profile flash-iq2" in result.stderr,
              "missing-sidecar failure gives setup and fallback instructions")

        result, _ = run("--profile", "flash")
        check(result.returncode != 0 and
              "needs a verified EXL3 routed-expert sidecar" in result.stderr,
              "default flash EXL3 profile fails closed without a sidecar")

        result, _ = run("--profile", "flash-exl3")
        check(result.returncode != 0 and
              "needs a verified EXL3 routed-expert sidecar" in result.stderr,
              "legacy flash-exl3 alias fails closed without a sidecar")

        result, recorded = run(extra_env={"EXL3_EXPERT_SIDECAR": sidecar})
        check(result.returncode == 0,
              "bare default start launches EXL3 with a sidecar")
        check(f"EXL3 sidecar {sidecar}" in result.stdout,
              "print-config reports the default EXL3 lane")
        check("served model      Deepspire-V4.1-Flash-EXL3" in result.stdout,
              "default profile uses the new EXL3 served name")
        check("blackriver-deepriver-flash-1214" in result.stdout and
              "ds-v4.1-flash-1214" in result.stdout,
              "default profile keeps both legacy served aliases")
        check("--exl3-expert-sidecar" in recorded and sidecar in recorded,
              "default launcher forwards the resolved sidecar to preflight")

        result, recorded = run("--profile", "flash-iq2",
                               extra_env={"EXL3_EXPERT_SIDECAR": sidecar,
                                          "DS41_EXL3_SIDECAR": sidecar})
        check(result.returncode == 0, "flash-iq2 fallback starts")
        check("GGUF (streamed IQ2_XXS)" in result.stdout,
              "flash-iq2 stays on the GGUF lane")
        check("served model      Deepspire-V4.1-Flash-IQ2XXS" in result.stdout,
              "flash-iq2 uses the new fallback served name")
        check("--exl3-expert-sidecar" not in recorded,
              "flash-iq2 omits the sidecar from preflight")
        check("--disable-exl3" in recorded,
              "flash-iq2 tells preflight to suppress global EXL3 env")
        check(not any(line.startswith("env:EXL3_EXPERT_SIDECAR=") and
                      line != "env:EXL3_EXPERT_SIDECAR=" for line in recorded) and
              not any(line.startswith("env:DS41_EXL3_SIDECAR=") and
                      line != "env:DS41_EXL3_SIDECAR=" for line in recorded),
              "flash-iq2 scrubs both EXL3 sidecar env variables")

        result, recorded = run("--profile", "flash-iq2",
                               "--exl3-expert-sidecar", sidecar,
                               extra_env={"EXL3_EXPERT_SIDECAR": sidecar})
        check(result.returncode == 0 and
              "EXL3 sidecar " + sidecar in result.stdout and
              sidecar in recorded,
              "explicit launcher flag opts flash-iq2 into EXL3")
        check("--disable-exl3" not in recorded,
              "explicit sidecar on flash-iq2 is not suppressed")

        result, recorded = run("--profile", "flash-exl3",
                               extra_env={"EXL3_EXPERT_SIDECAR": sidecar})
        check(result.returncode == 0 and
              "EXL3 sidecar " + sidecar in result.stdout,
              "legacy flash-exl3 profile launches with sidecar")

        # DEEPRIVER_DEFAULT_PROFILE can change or disable the implicit profile.
        cfg_iq2 = os.path.join(proj, "config", "iq2-default.env")
        write_file(cfg_iq2,
                   Path(config).read_text(encoding="utf-8") +
                   "DEEPRIVER_DEFAULT_PROFILE=flash-iq2\n")
        result, recorded = run(cfg=cfg_iq2,
                               extra_env={"EXL3_EXPERT_SIDECAR": sidecar})
        check(result.returncode == 0 and
              "GGUF (streamed IQ2_XXS)" in result.stdout and
              "Deepspire-V4.1-Flash-IQ2XXS" in result.stdout,
              "DEEPRIVER_DEFAULT_PROFILE=flash-iq2 changes the bare default")
        check("--disable-exl3" in recorded,
              "flash-iq2 default suppresses global EXL3 env")

        cfg_none = os.path.join(proj, "config", "raw-default.env")
        write_file(cfg_none,
                   Path(config).read_text(encoding="utf-8") +
                   "DEEPRIVER_DEFAULT_PROFILE=none\n")
        result, recorded = run(cfg=cfg_none)
        check(result.returncode == 0 and
              "served model      raw-config-model" in result.stdout and
              "GGUF (streamed IQ2_XXS)" in result.stdout,
              "DEEPRIVER_DEFAULT_PROFILE=none keeps the legacy raw config lane")

        # EXTRA_ARGS is read from configuration, not from this environment.
        with open(config, "a", encoding="utf-8") as f:
            f.write(f'EXTRA_ARGS=\'--exl3-expert-sidecar "{sidecar}"\'\n')
        result, recorded = run(extra_env={"EXL3_EXPERT_SIDECAR": sidecar})
        check(result.returncode == 0 and sidecar in recorded,
              "EXTRA_ARGS sidecar works with the default EXL3 profile")
        result, _ = run("--exl3-expert-sidecar", sidecar)
        check(result.returncode != 0,
              "duplicate CLI and EXTRA_ARGS sidecar paths are rejected")
        check("both on the start.sh command line and in EXTRA_ARGS" in result.stderr,
              "duplicate sidecar error explains the conflict")

        # --list-profiles marks the default profile and EXL3 availability.
        env_with = dict(env)
        env_with["EXL3_EXPERT_SIDECAR"] = sidecar
        listed = subprocess.run(
            ["bash", os.path.join(proj, "start.sh"), "--list-profiles"],
            capture_output=True, text=True, timeout=20, env=env_with)
        flash_rows = [line for line in listed.stdout.splitlines()
                      if line.startswith("flash ")]
        legacy_rows = [line for line in listed.stdout.splitlines()
                       if line.startswith("flash-exl3 ")]
        iq2_rows = [line for line in listed.stdout.splitlines()
                    if line.startswith("flash-iq2 ")]
        check(listed.returncode == 0 and flash_rows and
              flash_rows[0].split()[1] == "yes" and
              " sidecar " in flash_rows[0] and " yes " in flash_rows[0],
              "--list-profiles marks flash default/EXL3 available with a sidecar")
        check(legacy_rows and " sidecar " in legacy_rows[0] and
              " yes " in legacy_rows[0],
              "--list-profiles marks legacy flash-exl3 available with a sidecar")
        check(iq2_rows and " yes " in iq2_rows[0],
              "--list-profiles marks flash-iq2 available without EXL3")
        listed = subprocess.run(
            ["bash", os.path.join(proj, "start.sh"), "--list-profiles"],
            capture_output=True, text=True, timeout=20, env=env)
        flash_rows = [line for line in listed.stdout.splitlines()
                      if line.startswith("flash ")]
        legacy_rows = [line for line in listed.stdout.splitlines()
                       if line.startswith("flash-exl3 ")]
        iq2_rows = [line for line in listed.stdout.splitlines()
                    if line.startswith("flash-iq2 ")]
        check(flash_rows and " NO " in flash_rows[0] and
              "needs EXL3_EXPERT_SIDECAR" in listed.stdout,
              "--list-profiles marks flash unavailable without a sidecar")
        check(legacy_rows and " NO " in legacy_rows[0],
              "--list-profiles marks legacy flash-exl3 unavailable without a sidecar")
        check(iq2_rows and " yes " in iq2_rows[0],
              "--list-profiles keeps flash-iq2 available without EXL3")

def test_bench_stream_retains_reasoning():
    import bench as harness

    class FakeResponse:
        def __init__(self, lines):
            self.lines = lines

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            return iter(self.lines)

    events = [
        b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n',
        b'data: {"choices":[{"delta":{"content":"answer"}}]}\n',
        b'data: {"choices":[],"usage":{"prompt_tokens":1,"completion_tokens":2}}\n',
        b'data: [DONE]\n',
    ]
    original = harness.urllib.request.urlopen
    harness.urllib.request.urlopen = lambda *a, **k: FakeResponse(events)
    try:
        result = harness.stream("http://example.invalid", {"model": "m"})
    finally:
        harness.urllib.request.urlopen = original
    check(result["chunks"] == 2, "stream counts content and reasoning chunks")
    check(result["text"] == "answer", "stream retains content")
    check(result["reasoning_content"] == "think", "stream retains reasoning content")


def test_campaign_hashes_reasoning():
    import campaign

    def fake_request(reply):
        def request(_payload):
            return {
                "first_token_s": 0.1, "total_s": 0.2,
                "text": "answer", "reasoning_content": reply,
                "usage": {"prompt_tokens": 1, "completion_tokens": 2,
                          "draft_tokens": 0, "draft_tokens_accepted": 0},
            }
        return request

    original = campaign.request
    try:
        campaign.request = fake_request("think A")
        a = campaign.decode_record("x", "prompt", 2, 0.0)
        campaign.request = fake_request("think B")
        b = campaign.decode_record("x", "prompt", 2, 0.0)
    finally:
        campaign.request = original
    check(a["text_sha256"] == b["text_sha256"], "content hash unchanged by reasoning")
    check(a["reasoning_sha256"] != b["reasoning_sha256"],
          "campaign records reasoning hash")
    check(a["output_sha256"] != b["output_sha256"],
          "campaign output hash covers reasoning changes")


def test_prefill_payload_is_cache_busted():
    import bench as harness

    prompts = []

    def fake_stream(_url, payload, timeout=1200):
        prompts.append(payload)
        return {"first_token_s": 0.5, "total_s": 0.6,
                "usage": {"prompt_tokens": 100}}

    original = harness.stream
    harness.stream = fake_stream
    try:
        args = types.SimpleNamespace(prompt_tokens=100)
        harness.one("http://example.invalid", "m", "prefill", args)
        harness.one("http://example.invalid", "m", "prefill", args)
    finally:
        harness.stream = original
    check(len(prompts) == 2, "prefill benchmark issues both requests")
    check(all(p.get("cache_prompt") is False for p in prompts),
          "prefill benchmark disables prompt caching")
    contents = [p["messages"][0]["content"] for p in prompts]
    check(contents[0] != contents[1], "prefill benchmark uses a unique prefix")
    check(all(c.startswith("[bench ") for c in contents),
          "prefill benchmark prefixes prompts with its unique tag")


def test_stats_parses_timestamps_and_labels():
    import stats as stats_tool
    text = (
        '# HELP x\n'
        'gufo_slot_prompt_tokens_total{slot="0"} 12\n'
        'gufo_slot_prompt_tokens_total{slot="1"} 3 1700000000\n'
        'gufo_prefix_cache_hits_total 5.5 1700000000\n'
    )
    metrics = stats_tool.parse_metrics(text)
    check(metrics.get("gufo_slot_prompt_tokens_total") == 15.0,
          "prometheus labeled samples add")
    check(abs(metrics.get("gufo_prefix_cache_hits_total", 0) - 5.5) < 1e-9,
          "prometheus optional timestamp is not read as value")


def test_plan_recipe_normalizes_per_token_reads():
    import plan_recipe
    plan = plan_recipe.uniform_plan("IQ2_XXS", "IQ2_XXS")
    counts = [[0] * plan_recipe.EXPERTS for _ in range(plan_recipe.LAYERS)]
    counts[0][0] = 4
    counts[1][1] = 6
    rows = [2, 3] + [1] * (plan_recipe.LAYERS - 2)
    kcost = {"IQ2_XXS": {"decode_gbps": 100.0}}
    result = plan_recipe.simulate_cache(
        plan, counts, 0.0, 100.0, kcost, rows, top_k=2)
    per_expert = plan_recipe.layer_expert_bytes("IQ2_XXS", "IQ2_XXS") // plan_recipe.EXPERTS
    expected = (4 * per_expert / 2 + 6 * per_expert / 3) / (1 << 20)
    check(abs(result["read_mib_per_token"] - expected) < 1e-9,
          "planner normalizes per-layer reads by token rows")
    check(result["experts_cached"] == 0, "zero cache caches no experts")


def test_regression_probe_uses_log_offset():
    import regression_probe
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "deepriver.log")
        write_file(path,
                   "2026-12-22 12:00:00 request=r1 event=completed prompt_tokens=1\n")
        requests, intervals, offset = regression_probe.server_log(path, 0)
        check(len(requests) == 1 and intervals == [], "probe reads initial log")
        with open(path, "a", encoding="utf-8") as f:
            f.write("2026-12-22 12:00:01 expert cache interval: x\n")
            f.write("2026-12-22 12:00:02 request=r2 event=completed prompt_tokens=2\n")
        requests, intervals, offset = regression_probe.server_log(path, offset)
        check(len(requests) == 1 and "prompt_tokens=2" in requests[0],
              "probe reads only new lines after byte offset")
        check(len(intervals) == 1, "probe reads new interval after byte offset")


def test_native_manifest_sidecar_hash():
    import native_manifest
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "engram.sha256")
        digest = "a" * 64
        write_file(path, f"{digest}  engram.gguf\n")
        check(native_manifest.sidecar_sha256(path) == digest,
              "sha256sum two-field sidecar parses")
        write_file(path, f"12345 999 {digest}\n")
        check(native_manifest.sidecar_sha256(path) == digest,
              "three-field sidecar parses")


def test_model_compat_malformed_metadata_does_not_crash():
    import model_compat_check
    with tempfile.TemporaryDirectory() as tmp:
        first = os.path.join(tmp, "x-00001-of-00002.gguf")
        second = os.path.join(tmp, "x-00002-of-00002.gguf")
        write_gguf(first, [("output.weight", [5120, 129280], 13)],
                   [("split.no", 2, u16_kv(0)), ("split.count", 2, u16_kv(2))])
        write_gguf(second, [("per_layer_token_embd.weight", [256, 64], 20)],
                   [("split.no", 2, u16_kv(1)), ("split.count", 2, u16_kv(2))])
        with contextlib.redirect_stdout(io.StringIO()):
            rc = model_compat_check.main(["--model-root", tmp])
        check(rc != 0, "malformed checkpoint fails without crashing")


def test_lora_budget_is_conservative():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "adapter.gguf")
        tensors = [
            ("blk.0.attn_output_b.weight.lora_a", [8192, 1], 0),
            ("blk.0.attn_output_b.weight.lora_b", [1, 5120], 0),
        ]
        write_gguf(path, tensors, [("adapter.type", 8, str_kv("lora"))])
        got = memory_budget.adapter_factor_bytes([path])
        info = gguf_inspect.inspect(path)
        full = sum(t["nbytes"] for t in info["tensors"])
        want = full + int(memory_budget.LORA_SCRATCH_GIB * memory_budget.GIB)
        check(got == want, "F32 adapter factors are budgeted at full size")


def test_memory_budget_explicit_small_cache():
    with tempfile.TemporaryDirectory() as tmp:
        first = os.path.join(tmp, "m-00001-of-00001.gguf")
        tensors = [
            ("token_embd.weight", [32, 32], 0),
            ("output.weight", [32, 32], 0),
            ("blk.0.ffn_gate_exps.weight", [32, 32, 1], 0),
            ("blk.0.ffn_up_exps.weight", [32, 32, 1], 0),
            ("blk.0.ffn_down_exps.weight", [32, 32, 1], 0),
        ]
        write_gguf(first, tensors, kv_spec(0, 1, 5))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = memory_budget.main([
                "--model-root", tmp, "--context", "1024", "--sessions", "1",
                "--prefill-batch", "16", "--cache-ram-bytes", "0",
                "--available-bytes", str(100 * memory_budget.GIB),
                "--expert-cache-bytes", "1", "--json"])
        check(rc is None or rc == 0, "explicit small cache accepted when it fits")
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                memory_budget.main([
                    "--model-root", tmp, "--context", "-1", "--json"])
            check(False, "negative context rejected")
        except SystemExit as exc:
            check(exc.code != 0, "negative context exits nonzero")


def test_bench_decode_requires_usage_counter():
    import bench as harness

    def fake_stream(_url, _payload, timeout=1200):
        return {"first_token_s": 0.1, "total_s": 0.2, "chunks": 7,
                "usage": {}, "text": "x", "reasoning_content": ""}

    original = harness.stream
    harness.stream = fake_stream
    try:
        args = types.SimpleNamespace(max_tokens=10)
        result = harness.one("http://example.invalid", "m", "decode", args)
    finally:
        harness.stream = original
    check(result["completion_tokens"] is None,
          "decode benchmark does not substitute SSE chunk count for tokens")
    check(result["decode_tok_s"] is None,
          "decode throughput is unavailable without completion_tokens")


def test_model_accounting():
    with tempfile.TemporaryDirectory() as tmp:
        # two shards: shard 1 has dense + experts, shard 2 is the Engram table
        first = os.path.join(tmp, "x-00001-of-00002.gguf")
        second = os.path.join(tmp, "x-00002-of-00002.gguf")
        backbone = [
            ("blk.0.ffn_gate_exps.weight", [5120, 2304, 384], 16),
            ("blk.0.ffn_up_exps.weight", [5120, 2304, 384], 16),
            ("blk.0.ffn_down_exps.weight", [2304, 5120, 384], 16),
            ("token_embd.weight", [5120, 129280], 13),
            ("output.weight", [5120, 129280], 13),
        ]
        write_gguf(first, backbone, kv_spec(0, 2, 6))
        write_gguf(second, [("per_layer_token_embd.weight", [256, 768022850], 20)],
                   kv_spec(1, 2, 6))
        acct = memory_budget.model_accounting(tmp)
        check(acct["engram_bytes"] == 768022850 * 144, "engram accounting")
        check(acct["token_embd_bytes"] > 0, "token embedding accounting")
        check(acct["routed_bytes"] > acct["token_embd_bytes"], "routed accounting")
        check(acct["resident_dense_bytes"] > 0, "resident accounting")
        check(acct["resident_dense_bytes"] + acct["routed_bytes"]
              + acct["token_embd_bytes"] == acct["backbone_bytes"],
              "accounting adds up")


def test_v05_budget_constants():
    check(abs(memory_budget.ENGRAM_ROW_CACHE_GIB - 0.25) < 1e-9,
          "Engram row cache 256 MiB reserved")
    check(memory_budget.WIDE_PREFILL_SCRATCH_GIB == 9.5,
          "16K wide prefill scratch reserved")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "adapter.gguf")
        tensors = [
            ("blk.0.attn_output_b.weight.lora_a", [8192, 1], 0),
            ("blk.0.attn_output_b.weight.lora_b", [1, 5120], 0),
            ("blk.0.ffn_down_exps.weight.lora_a", [2304, 1, 384], 0),
        ]
        write_gguf(path, tensors, [("adapter.type", 8, str_kv("lora"))])
        got = memory_budget.adapter_factor_bytes([path])
        full = sum(t["nbytes"] for t in gguf_inspect.inspect(path)["tensors"])
        want = full + int(memory_budget.LORA_SCRATCH_GIB * memory_budget.GIB)
        check(got == want, "LoRA adapter factor reservation")


def test_dspark_converter():
    """Converter fuses 128 per-expert tensors into the engine's 3-D layout and
    maps top-level shared tensors without prefixing blk.N."""
    import importlib.util
    import json as _json
    spec = importlib.util.spec_from_file_location(
        "dspark_conv", os.path.join(ROOT, "tools", "convert", "dspark_bin_to_gguf.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    check(mod.target_name("mtp.0.main_proj.weight") == "fc.weight",
          "converter top-level main_proj -> fc")
    check(mod.target_name("mtp.2.norm.weight") == "output_norm.weight",
          "converter top-level norm -> output_norm")
    check(mod.target_name("mtp.2.markov_head.embed.weight") == "markov_w1.weight",
          "converter markov embed -> markov_w1")
    check(mod.target_name("mtp.0.ffn.gate.weight") == "blk.0.ffn_gate_inp.weight",
          "converter stage gate -> blk gate_inp")
    with tempfile.TemporaryDirectory() as tmp:
        tensors = []
        blob = bytearray()
        def add(name, dtype, data, shape):
            off = len(blob)
            blob.extend(data)
            tensors.append([name, dtype, off, len(data), shape])
        # 128 experts x 3 projections, each 74 bytes (IQ2_XS row of 256 values)
        for e in range(128):
            for k, shape in (("w1", [1, 256]), ("w2", [1, 256]), ("w3", [1, 256])):
                add(f"mtp.0.ffn.experts.{e}.{k}.weight", "IQ2_XS",
                    bytes([e & 0xff]) * 74, shape)
        add("mtp.0.attn.attn_sink", "F32", bytes(16), [4])
        add("mtp.0.main_proj.weight", "Q8_0", bytes(34), [1, 32])
        add("mtp.0.main_norm.weight", "BF16", bytes(16), [8])
        add("mtp.2.norm.weight", "BF16", bytes(16), [8])
        add("mtp.2.markov_head.embed.weight", "BF16", bytes(16), [8])
        add("mtp.2.markov_head.head.weight", "BF16", bytes(16), [8])
        add("mtp.2.confidence_head.proj.weight", "BF16", bytes(32), [1, 16])
        binp = os.path.join(tmp, "dspark.bin")
        jsonp = os.path.join(tmp, "dspark.json")
        outp = os.path.join(tmp, "out.gguf")
        open(binp, "wb").write(bytes(blob))
        _json.dump({"experts": "IQ2_XS", "dense": "Q8_0", "tensors": tensors},
                   open(jsonp, "w"))
        rc = mod.main(["--bin", binp, "--json", jsonp, "--out", outp])
        check(rc == 0, "converter exit status")
        info = gguf_inspect.inspect(outp)
        names = [t["name"] for t in info["tensors"]]
        check(len(names) == len(set(names)), "converter tensor names unique")
        check(len(names) == 10, "converter fused 3 expert tensors + 7 dense")
        gate = [t for t in info["tensors"] if t["name"] == "blk.0.ffn_gate_exps.weight"]
        check(len(gate) == 1 and gate[0]["dims"] == [256, 1, 128],
              "converter fuses experts with [cols, rows, 128] dims")
        check("fc.weight" in names and "markov_w1.weight" in names
              and "output_norm.weight" in names,
              "converter maps top-level tensors")
        check(info["file_size"] < 4096 + 128 * 3 * 74 + 4096,
              "converter writes only header + payload (no offset blowup)")



def test_exl3_budget_formula():
    check(memory_budget.exl3_chunk_rows({}) == 9216,
          "EXL3 default chunk rows 9216")
    check(memory_budget.exl3_chunk_rows({"DS41_EXL3_CHUNK_ROWS": "16"}) == 16,
          "EXL3 chunk rows env 16")
    check(memory_budget.exl3_chunk_rows({"DS41_EXL3_CHUNK_ROWS": "1"}) == 16,
          "EXL3 chunk rows lower clamp 16")
    check(memory_budget.exl3_chunk_rows({"DS41_EXL3_CHUNK_ROWS": "99999"}) == 9216,
          "EXL3 chunk rows upper clamp 9216")
    for bad in ("bad", "2048junk", "-1", " 16"):
        try:
            memory_budget.exl3_chunk_rows({"DS41_EXL3_CHUNK_ROWS": bad})
            check(False, f"EXL3 invalid env {bad!r} rejected")
        except ValueError:
            pass
    check(memory_budget.exl3_tile_height({}) == 0, "EXL3 tile height default")
    check(memory_budget.exl3_tile_height({"DS41_EXL3_TILE_HEIGHT": "32"}) == 32,
          "EXL3 tile height 32")
    try:
        memory_budget.exl3_tile_height({"DS41_EXL3_TILE_HEIGHT": "64"})
        check(False, "EXL3 tile height invalid rejected")
    except ValueError:
        pass
    try:
        memory_budget.exl3_wide_cap_rows({"DS41_WIDE_PREFILL_ROWS": "9216junk"})
        check(False, "EXL3 wide cap trailing junk rejected")
    except ValueError:
        pass
    try:
        memory_budget.exl3_wide_split_enabled({"DS41_WIDE_SPLIT": "yes"})
        check(False, "EXL3 wide split invalid rejected")
    except ValueError:
        pass
    # At 16 rows: slots=96; xh=1,966,080, part_a=1,966,080,
    # part_b=max(221184,276480)*4=1,105,920, plus 384 bucket records and the
    # unique-count word (18,436), plus S7 task/order arrays (96 * 20 = 1,920)
    # -> 5,058,436 bytes.
    check(memory_budget.exl3_scratch_bytes(16, {}) == 5_058_436,
          "EXL3 16-row scratch matches C++ minimum split buffers")
    check(memory_budget.exl3_scratch_bytes(2048, {"DS41_EXL3_CHUNK_ROWS": "16"})
          == 5_058_436, "EXL3 chunk env overrides prefill batch")
    default_scratch = memory_budget.exl3_scratch_bytes(2048, {})
    check(memory_budget.exl3_scratch_row_limit(2048, {}) == 2048,
          "EXL3 non-wide scratch bounded by prefill batch")
    check(memory_budget.exl3_scratch_row_limit(
        2048, {"DS41_WIDE_SPLIT": "1", "DS41_WIDE_PREFILL_ROWS": "9216"})
          == 9216, "EXL3 split-wide default chunk rows 9216")
    check(memory_budget.exl3_scratch_row_limit(
        2048, {"DS41_WIDE_SPLIT": "1", "DS41_WIDE_PREFILL_ROWS": "4096"})
          == 4096, "EXL3 split-wide scratch bounded by wide cap")
    check(memory_budget.exl3_scratch_row_limit(
        2048, {"DS41_WIDE_SPLIT": "1", "DS41_WIDE_PREFILL_ROWS": "9216",
               "DS41_EXL3_CHUNK_ROWS": "2048"})
          == 2048, "EXL3 chunk env lowers split-wide scratch")
    slots = 2048 * 6
    want = (slots * memory_budget.N_EMBD * 4 + (
        slots * memory_budget.N_EMBD + slots * memory_budget.EXL3_N_FF) * 4 +
        memory_budget.EXL3_BUCKET_SCRATCH_BYTES +
        slots * (memory_budget.EXL3_WMMA_BUCKET_BYTES +
                 memory_budget.EXL3_GROUP_ORDER_BYTES))
    check(default_scratch == want,
          "EXL3 2048-row scratch matches C++ per-slot buffers")
    wide_scratch = memory_budget.exl3_scratch_bytes(
        2048, {"DS41_WIDE_SPLIT": "1", "DS41_WIDE_PREFILL_ROWS": "9216"})
    slots = 9216 * 6
    want = (slots * memory_budget.N_EMBD * 4 + (
        slots * memory_budget.N_EMBD + slots * memory_budget.EXL3_N_FF) * 4 +
        memory_budget.EXL3_BUCKET_SCRATCH_BYTES +
        slots * (memory_budget.EXL3_WMMA_BUCKET_BYTES +
                 memory_budget.EXL3_GROUP_ORDER_BYTES))
    check(wide_scratch == want,
          "EXL3 9216-row split-wide scratch matches C++ per-slot buffers")


def test_exl3_prefill_batch_and_splitwide_scratch():
    wide_env = {"DS41_WIDE_SPLIT": "1", "DS41_WIDE_PREFILL_ROWS": "9216"}
    check(memory_budget.exl3_scratch_row_limit(1024, wide_env) == 9216,
          "split-wide scratch covers the wide cap for a smaller prefill batch")
    check(memory_budget.exl3_scratch_bytes(1024, wide_env)
          == memory_budget.exl3_scratch_bytes(2048, wide_env),
          "split-wide scratch is independent of smaller prefill batch")
    check(memory_budget.exl3_scratch_row_limit(1024, {}) == 1024,
          "non-split scratch follows the engine prefill batch")
    check(memory_budget.exl3_scratch_bytes(1024, {})
          != memory_budget.exl3_scratch_bytes(2048, {}),
          "non-split scratch tracks a nondefault prefill batch")


def test_campaign_log_metrics_and_sanitize():
    import campaign
    with tempfile.NamedTemporaryFile("w", delete=False) as f:
        f.write("2026-12-23 [ds41] expert cache interval: 99.9% route hits, "
                "0.23 MiB read/token (0.0% prefetched), 0.64 ms host wait/token\n")
        name = f.name
    try:
        metrics = campaign.log_read_metrics(name, 0)
    finally:
        os.unlink(name)
    check(metrics.get("route_hits_pct") == 99.9,
          "campaign parses route hit percentage")
    check(metrics.get("read_mib_per_token") == 0.23,
          "campaign parses read MiB/token")
    check(campaign.sanitize("/" + "srv" + "/models/x") == "/opt/models/x",
          "campaign sanitizes private model paths")


def test_preflight_exl3_resolution():
    check(preflight.extra_arg_value(
        '--foo bar --exl3-expert-sidecar "/a b/sidecar"',
        "--exl3-expert-sidecar") == "/a b/sidecar",
        "EXTRA_ARGS quoted sidecar parsed")
    check(preflight.extra_arg_value(
        "--exl3-expert-sidecar=/x/sidecar --other 1",
        "--exl3-expert-sidecar") == "/x/sidecar",
        "EXTRA_ARGS equals form parsed")
    check(preflight.resolve_exl3_sidecar("/cli", "/extra", "/env") == "/cli",
          "preflight CLI sidecar wins")
    check(preflight.resolve_exl3_sidecar(None, "/extra", "/env") == "/extra",
          "preflight EXTRA_ARGS sidecar beats env/config")
    check(preflight.resolve_exl3_sidecar(None, None, " /env ") == "/env",
          "preflight exported/config sidecar fallback")
    check(preflight.extra_arg_option(
        '--exl3-expert-sidecar ""', "--exl3-expert-sidecar")
        == (True, "", False), "present-empty sidecar option detected")
    check(preflight.extra_arg_option(
        '--exl3-expert-sidecar', "--exl3-expert-sidecar")
        == (True, None, True), "missing sidecar value detected")
    import shell_args
    check(shell_args.split_extra_args(
        '--exl3-expert-sidecar "/a b/sidecar" --other ""')
        == ["--exl3-expert-sidecar", "/a b/sidecar", "--other", ""],
        "shell_args matches shlex quoting and empty tokens")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = preflight.main(["--exl3-expert-sidecar", "", "--json"])
    check(rc == preflight.EXIT_MODEL and
          "must not be empty" in buf.getvalue(),
          "preflight blocks a present-empty sidecar option")

    # EXL3_EXPERT_SIDECAR (config/site environment) wins over the engine's
    # DS41_EXL3_SIDECAR fallback, and a missing sidecar directory is blocked
    # before the model load.
    saved = {k: os.environ.get(k) for k in
             ("EXL3_EXPERT_SIDECAR", "DS41_EXL3_SIDECAR")}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = os.path.join(tmp, "deepriver.env")
            write_file(cfg, 'MODEL_ROOT="/nonexistent/model"\n')
            os.environ["EXL3_EXPERT_SIDECAR"] = "/env/exl3"
            os.environ["DS41_EXL3_SIDECAR"] = "/env/other"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = preflight.main(["--config", cfg, "--json"])
            doc = json.loads(buf.getvalue())
            check(doc["config"]["exl3_sidecar"] == "/env/exl3",
                  "preflight resolves EXL3_EXPERT_SIDECAR before DS41 fallback")
            check("EXL3 sidecar directory not found" in
                  " ".join(doc.get("problems", [])),
                  "preflight blocks a missing EXL3 sidecar directory")
            os.environ.pop("EXL3_EXPERT_SIDECAR")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = preflight.main(["--config", cfg, "--json"])
            doc = json.loads(buf.getvalue())
            check(doc["config"]["exl3_sidecar"] == "/env/other",
                  "preflight falls back to DS41_EXL3_SIDECAR")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_quality_panel_manifest_frozen():
    import hashlib
    path = os.path.join(ROOT, "benchmarks", "quality", "panel", "manifest.json")
    raw = open(path, "rb").read()
    check(hashlib.sha256(raw).hexdigest() ==
          "5a2ee21783c6cbe52c9c8328d57febe3fb89c8916fc033d4620476c8ddc7c6a7",
          "quality panel manifest frozen (immutable after first lane)")
    doc = json.loads(raw)
    check(doc["schema"] == "deepspire-exl3-quality-panel-v1",
          "quality panel schema")
    docs = doc["documents"]
    check(len(docs) == 32, "quality panel has 32 documents")
    domains = {}
    positions = 0
    base = os.path.dirname(path)
    for entry in docs:
        domains[entry["domain"]] = domains.get(entry["domain"], 0) + 1
        ids_path = os.path.join(base, entry["ids_file"])
        ids = [int(x) for x in open(ids_path).read().split(",")]
        check(len(ids) == 257, f"{entry['id']} has 257 token ids")
        check(all(0 <= t < 129280 for t in ids), f"{entry['id']} ids in vocab")
        check(hashlib.sha256(open(ids_path, "rb").read()).hexdigest() ==
              entry["ids_sha256"], f"{entry['id']} ids sha256 matches manifest")
        positions += len(ids) - 1
    check(domains == {"code": 8, "prose": 8, "reasoning": 8, "wiki": 8},
          "quality panel domain quotas")
    check(positions == 8192, "quality panel scored positions")



def _tiny_model_root(tmp):
    root = os.path.join(tmp, "IQ2_XXS")
    os.makedirs(root)
    shard = os.path.join(root, "fake-00001-of-00001.gguf")
    tensors = [
        ("token_embd.weight", [32, 32], 0),
        ("output.weight", [32, 32], 0),
        ("blk.0.ffn_gate_exps.weight", [32, 32, 384], 0),
        ("blk.0.ffn_up_exps.weight", [32, 32, 384], 0),
        ("blk.0.ffn_down_exps.weight", [32, 32, 384], 0),
    ]
    write_gguf(shard, tensors, kv_spec(0, 1, len(tensors)))
    return root, shard


def test_env_tunables_strict_and_stage_bytes():
    mb = memory_budget
    check(mb.exl3_chunk_rows({"DS41_EXL3_CHUNK_ROWS": "00016"}) == 16,
          "chunk rows leading zeros parse as decimal")
    check(mb.exl3_chunk_rows({"DS41_EXL3_CHUNK_ROWS": "9216"}) == 9216,
          "chunk rows max accepted")
    check(mb.exl3_chunk_rows({"DS41_EXL3_CHUNK_ROWS": "00001"}) == 16,
          "chunk rows below min clamps to 16")
    check(mb.exl3_chunk_rows({"DS41_EXL3_CHUNK_ROWS": "99999"}) == 9216,
          "chunk rows above max clamps to 9216")
    for bad in ("18446744073709551616", "9" * 30):
        try:
            mb.exl3_chunk_rows({"DS41_EXL3_CHUNK_ROWS": bad})
            check(False, f"chunk rows overflow {bad!r} rejected")
        except ValueError:
            pass
    check(mb.exl3_wide_cap_rows({"DS41_WIDE_PREFILL_ROWS": "0009216"}) == 9216,
          "wide cap leading zeros parse")
    try:
        mb.exl3_wide_cap_rows({"DS41_WIDE_PREFILL_ROWS": "18446744073709551616"})
        check(False, "wide cap overflow rejected")
    except ValueError:
        pass
    check(mb.demand_stage_rows({}) == 64, "demand stage default 64")
    check(mb.prefetch_stage_rows({}) == 96, "prefetch stage default 96")
    check(mb.demand_stage_rows({"DS41_DEMAND_STAGE_ROWS": "0008"}) == 8,
          "demand stage min with leading zeros")
    check(mb.demand_stage_rows({"DS41_DEMAND_STAGE_ROWS": "512"}) == 512,
          "demand stage max")
    check(mb.prefetch_stage_rows({"DS41_PREFETCH_STAGE_ROWS": "8"}) == 8,
          "prefetch stage min")
    check(mb.prefetch_stage_rows({"DS41_PREFETCH_STAGE_ROWS": "512"}) == 512,
          "prefetch stage max")
    for name, fn in (("DS41_DEMAND_STAGE_ROWS", mb.demand_stage_rows),
                     ("DS41_PREFETCH_STAGE_ROWS", mb.prefetch_stage_rows)):
        for bad in ("7", "513", "abc", "16junk", "-1", " 16",
                    "18446744073709551616"):
            try:
                fn({name: bad})
                check(False, f"{name} invalid {bad!r} rejected")
            except ValueError:
                pass
    check(mb.prefill_batch_value("00016") == 16,
          "prefill batch leading zeros normalized")
    check(mb.prefill_batch_value("4096") == 4096, "prefill batch max")
    for bad in ("8", "15", "2050", "4095", "0", "-16", "abc",
                "18446744073709551616"):
        try:
            mb.prefill_batch_value(bad)
            check(False, f"prefill batch {bad!r} rejected")
        except ValueError:
            pass
    acct = {"routed_piece_bytes": [100, 200, 300], "experts": 384}
    stage = mb.expert_stage_bytes(acct, {})
    check(stage["demand_rows"] == 64 and stage["prefetch_rows"] == 96,
          "stage rows mirror runtime defaults")
    check(stage["demand_bytes"] == 600 * 64,
          "GGUF demand stage bytes per piece/row")
    check(stage["prefetch_bytes"] == 600 * 96,
          "GGUF prefetch stage bytes per piece/row")
    stage_env = {"DS41_DEMAND_STAGE_ROWS": "512",
                 "DS41_PREFETCH_STAGE_ROWS": "8"}
    stage2 = mb.expert_stage_bytes(acct, stage_env)
    check(stage2["demand_bytes"] == 600 * 384,
          "demand stage rows capped by expert count")
    check(stage2["prefetch_bytes"] == 600 * 8,
          "prefetch stage env rows accounted")
    side = {"max_record_bytes": 1000, "experts_per_layer": 384}
    stage_exl3 = mb.expert_stage_bytes(acct, {}, side)
    stride = (1000 + 4095) // 4096 * 4096
    check(stage_exl3["demand_bytes"] == stride * 64,
          "EXL3 record stage stride rounds to 4 KiB")
    check(stage_exl3["prefetch_bytes"] == stride * 96,
          "EXL3 record prefetch stage accounted")


def test_pinned_and_ram_backing_formulas():
    mb = memory_budget
    pinned = mb.pinned_staging_accounting(2048, 16384)
    check(pinned["engram_bytes"] == 201_326_592,
          "Engram pinned staging matches v41_decode.cpp at 2048 rows")
    check(pinned["embd_bytes"] == 41_975_808,
          "embedding pinned staging includes pre-mix buffer")
    check(pinned["wave_bytes"] == 16 * 128 * 4,
          "wave pinned staging bytes")
    check(pinned["pred_bytes"] == 40 * 16384 * 6 * 4,
          "prediction pinned staging uses wide row capacity")
    check(pinned["total_bytes"] == sum(
        pinned[k] for k in ("engram_bytes", "embd_bytes", "wave_bytes",
                            "pred_bytes")),
        "pinned staging total sums its buffers")
    check(mb.full_context_backing_bytes(2048, False) == 20_025_344,
          "full-context RAM backing at 2048 tokens")
    check(mb.full_context_backing_bytes(2048, True)
          > mb.full_context_backing_bytes(2048, False),
          "DSpark drafter adds to full-context RAM backing")
    mi = {"MemAvailable": 100 * mb.GIB, "MemTotal": 125 * mb.GIB,
          "CmaFree": 0, "CmaTotal": 0,
          "Active(file)": 4 * mb.GIB, "Inactive(file)": 6 * mb.GIB}
    auto = mb.automatic_ram_cache_bytes(32768, 1, False, True, 100 * mb.GIB, mi)
    checkpoint = mb.full_context_backing_bytes(32768, False)
    check(auto == min(50 * mb.GIB, max(checkpoint, mb.RAM_FLOOR_BYTES)),
          "automatic RAM cache mirrors runtime checkpoint/share and half RAM")
    mi_cma = dict(mi)
    mi_cma["CmaFree"] = 2 * mb.GIB
    mi_cma["CmaTotal"] = 3 * mb.GIB
    mi_cma["Active(file)"] = 4 * mb.GIB
    mi_cma["Inactive(file)"] = 0
    expected_pinnable = 97 * mb.GIB
    expected = min(expected_pinnable // 2, auto)
    check(mb.automatic_ram_cache_bytes(32768, 1, False, True, 100 * mb.GIB,
                                       mi_cma) == expected,
          "automatic RAM cache subtracts CMA free and CMA page cache")
    auto_nodisk = mb.automatic_ram_cache_bytes(
        2048, 2, False, False, 100 * mb.GIB, mi)
    checkpoint = mb.full_context_backing_bytes(2048, False)
    check(auto_nodisk == min(50 * mb.GIB,
                             max(checkpoint * 2, mb.RAM_FLOOR_BYTES)),
          "no-disk automatic RAM cache uses one checkpoint per session")


def test_cache_ram_and_expert_cache_parsing():
    mb = memory_budget
    check(mb.parse_cache_ram_setting(None) == ("auto", None),
          "unset CACHE_RAM_BYTES is automatic")
    check(mb.parse_cache_ram_setting("") == ("auto", None),
          "empty CACHE_RAM_BYTES is automatic")
    for off in ("off", "none", "OFF", "0", "000", "no"):
        check(mb.parse_cache_ram_setting(off) == ("disabled", 0),
              f"CACHE_RAM_BYTES={off!r} disables the RAM cache")
    check(mb.parse_cache_ram_setting("0010") == ("explicit", 10),
          "CACHE_RAM_BYTES leading zeros normalize to decimal bytes")
    for bad in ("-1", "abc", "1.5", "10junk", "18446744073709551616"):
        try:
            mb.parse_cache_ram_setting(bad)
            check(False, f"invalid CACHE_RAM_BYTES {bad!r} rejected")
        except ValueError:
            pass
    check(mb.parse_expert_cache_setting("") is None,
          "empty EXPERT_CACHE_BYTES is automatic")
    check(mb.parse_expert_cache_setting("00016") == 16,
          "EXPERT_CACHE_BYTES leading zeros normalize")
    for bad in ("0", "000", "-1", "abc", "9223372036854775808"):
        try:
            mb.parse_expert_cache_setting(bad)
            check(False, f"invalid EXPERT_CACHE_BYTES {bad!r} rejected")
        except ValueError:
            pass


def test_dspark_f16_widening_accounting():
    mb = memory_budget
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "dspark.gguf")
        tensors = [
            ("blk.0.attn_q_a.weight", [256, 10], 1),
            ("blk.0.attn_norm.weight", [256, 10], 30),
            ("markov_w1.weight", [256, 10], 1),
            ("markov_w2.weight", [256, 129280], 1),
        ]
        write_gguf(path, tensors, [("general.architecture", 8, str_kv("dflash"))])
        got = mb.dspark_device_bytes(path)
        widened = ((256 * 10 * 4 + 255) // 256) * 256
        bf16 = ((256 * 10 * 2 + 255) // 256) * 256
        markov_w1 = ((256 * 10 * 2 + 255) // 256) * 256
        q4_w2 = (((129280 * 128 + 255) // 256) * 256 + 129280 * 16)
        q4_w2 = ((q4_w2 + 255) // 256) * 256
        want = widened + bf16 + markov_w1 + q4_w2
        check(got == want,
              "DSpark budget widens F16 tensors with Markov exceptions")
        raw = gguf_inspect.inspect(path)["tensor_bytes"]
        check(got != raw,
              "DSpark device accounting differs from raw GGUF tensor bytes")
        # Without the quantized Markov W2, F16 widening must exceed raw bytes.
        path2 = os.path.join(tmp, "dspark-widen.gguf")
        write_gguf(path2, [("blk.0.attn_q_a.weight", [256, 10], 1)], [])
        check(mb.dspark_device_bytes(path2)
              > gguf_inspect.inspect(path2)["tensor_bytes"],
              "DSpark F16 widening increases device bytes")


def test_prefill_batch_rejections():
    mb = memory_budget
    with tempfile.TemporaryDirectory() as tmp:
        _tiny_model_root(tmp)
        for bad in ("8", "15", "2050", "4095"):
            err = io.StringIO()
            try:
                with contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(err):
                    rc = mb.main([
                        "--model-root", tmp, "--context", "512",
                        "--sessions", "1", "--prefill-batch", bad,
                        "--cache-ram-bytes", "off", "--json"])
                check(rc != 0, f"memory_budget rejects prefill batch {bad}")
            except SystemExit as exc:
                check(exc.code != 0, f"memory_budget argparse rejects {bad}")
            check("multiple of 16" in err.getvalue(),
                  f"prefill batch {bad} error mentions multiple of 16")
        saved = os.environ.get("DS41_PREFILL_BATCH")
        try:
            os.environ["DS41_PREFILL_BATCH"] = "2050"
            rc = mb.main([
                "--model-root", tmp, "--context", "512", "--sessions", "1",
                "--cache-ram-bytes", "off", "--json"])
            check(rc != 0, "memory_budget rejects bad DS41_PREFILL_BATCH env")
        finally:
            if saved is None:
                os.environ.pop("DS41_PREFILL_BATCH", None)
            else:
                os.environ["DS41_PREFILL_BATCH"] = saved


def _save_env(names):
    return {k: os.environ.get(k) for k in names}


def _restore_env(saved):
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def test_preflight_real_resolution_and_disable():
    keys = ("EXL3_EXPERT_SIDECAR", "DS41_EXL3_SIDECAR",
            "DS41_NATIVE_BACKBONE", "EXTRA_ARGS", "MODEL_ROOT",
            "CACHE_RAM_BYTES", "EXPERT_CACHE_BYTES")
    saved = _save_env(keys)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for key in keys:
                os.environ.pop(key, None)
            side_a = os.path.join(tmp, "sidecar-a")
            side_b = os.path.join(tmp, "sidecar-b")
            for side in (side_a, side_b):
                os.makedirs(side)
                write_file(os.path.join(side, "manifest.tsv"), "fake\n")
            cfg = os.path.join(tmp, "deepriver.env")
            write_file(cfg, 'MODEL_ROOT="/nonexistent/model"\n')

            def run(extra_env=None, argv=()):
                env = dict(os.environ)
                if extra_env:
                    env.update(extra_env)
                old = dict(os.environ)
                try:
                    os.environ.clear()
                    os.environ.update(env)
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = preflight.main(["--config", cfg, "--json", *argv])
                    return rc, json.loads(buf.getvalue())
                finally:
                    os.environ.clear()
                    os.environ.update(old)

            rc, doc = run({"EXL3_EXPERT_SIDECAR": side_a})
            check(doc["config"]["exl3_sidecar"] == side_a,
                  "real preflight resolves EXL3_EXPERT_SIDECAR")
            rc, doc = run({"DS41_EXL3_SIDECAR": side_b})
            check(doc["config"]["exl3_sidecar"] == side_b,
                  "real preflight resolves DS41_EXL3_SIDECAR")
            rc, doc = run({"EXL3_EXPERT_SIDECAR": side_a,
                           "DS41_EXL3_SIDECAR": side_b})
            check(doc["config"]["exl3_sidecar"] == side_a,
                  "real preflight prefers EXL3_EXPERT_SIDECAR over DS41")
            rc, doc = run({"EXL3_EXPERT_SIDECAR": side_a,
                           "DS41_EXL3_SIDECAR": side_b},
                          ["--disable-exl3"])
            check(doc["config"]["exl3_sidecar"] == "",
                  "--disable-exl3 wins over both sidecar env vars")
            check("EXL3 sidecar directory not found" not in
                  " ".join(doc.get("problems", [])),
                  "--disable-exl3 skips sidecar checks")
            cfg_extra = os.path.join(tmp, "extra.env")
            write_file(cfg_extra, 'MODEL_ROOT="/nonexistent/model"\n'
                       f"EXTRA_ARGS='--exl3-expert-sidecar {side_a}'\n")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = preflight.main(["--config", cfg_extra, "--json",
                                     "--disable-exl3"])
            doc = json.loads(buf.getvalue())
            check(doc["config"]["exl3_sidecar"] == "",
                  "--disable-exl3 wins over EXTRA_ARGS sidecar")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = preflight.main(["--config", cfg, "--json", "--disable-exl3",
                                     "--exl3-expert-sidecar", side_a])
            doc = json.loads(buf.getvalue())
            check(rc != 0 and any("conflicts with --exl3-expert-sidecar" in p
                                  for p in doc.get("problems", [])),
                  "conflicting --disable-exl3 and explicit sidecar rejected")

            native_root = os.path.join(tmp, "native")
            os.makedirs(native_root)
            write_file(os.path.join(native_root, "native-manifest.json"),
                       '{"shards": []}\n')
            cfg_native = os.path.join(tmp, "native.env")
            write_file(cfg_native, f'MODEL_ROOT="{native_root}"\n')
            old = dict(os.environ)
            try:
                os.environ.clear()
                os.environ.update(old)
                os.environ["DS41_NATIVE_BACKBONE"] = "1"
                os.environ["EXL3_EXPERT_SIDECAR"] = side_a
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = preflight.main(["--config", cfg_native, "--json"])
                doc = json.loads(buf.getvalue())
            finally:
                os.environ.clear()
                os.environ.update(old)
            check(any("EXL3 sidecar requires the mixed GGUF backbone" in p
                      for p in doc.get("problems", [])),
                  "native profile rejects an explicit/global EXL3 sidecar")
            old = dict(os.environ)
            try:
                os.environ.clear()
                os.environ.update(old)
                os.environ["DS41_NATIVE_BACKBONE"] = "1"
                os.environ["EXL3_EXPERT_SIDECAR"] = side_a
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = preflight.main(["--config", cfg_native, "--json",
                                         "--disable-exl3"])
                doc = json.loads(buf.getvalue())
            finally:
                os.environ.clear()
                os.environ.update(old)
            check(not any("EXL3 sidecar requires" in p
                          for p in doc.get("problems", [])),
                  "suppressed EXL3 lane avoids native rejection")

            turbo_root = os.path.join(tmp, "turbo")
            os.makedirs(turbo_root)
            write_file(os.path.join(turbo_root, "turbo-manifest.json"), "{}\n")
            write_file(os.path.join(turbo_root, "x-00001-of-00001.gguf"), "fake")
            cfg_turbo = os.path.join(tmp, "turbo.env")
            write_file(cfg_turbo, f'MODEL_ROOT="{turbo_root}"\n')
            old = dict(os.environ)
            try:
                os.environ.clear()
                os.environ.update(old)
                os.environ["EXL3_EXPERT_SIDECAR"] = side_a
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = preflight.main(["--config", cfg_turbo, "--json"])
                doc = json.loads(buf.getvalue())
            finally:
                os.environ.clear()
                os.environ.update(old)
            check(any("EXL3 sidecar requires the mixed GGUF backbone" in p
                      for p in doc.get("problems", [])),
                  "Turbo profile rejects an explicit/global EXL3 sidecar")
            old = dict(os.environ)
            try:
                os.environ.clear()
                os.environ.update(old)
                os.environ["EXL3_EXPERT_SIDECAR"] = side_a
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = preflight.main(["--config", cfg_turbo, "--json",
                                         "--disable-exl3"])
                doc = json.loads(buf.getvalue())
            finally:
                os.environ.clear()
                os.environ.update(old)
            check(not any("EXL3 sidecar requires" in p
                          for p in doc.get("problems", [])),
                  "suppressed EXL3 lane avoids Turbo rejection")
    finally:
        _restore_env(saved)


def test_preflight_empty_overrides_and_invalid_caches():
    keys = ("CACHE_RAM_BYTES", "EXPERT_CACHE_BYTES", "EXTRA_ARGS",
            "MODEL_ROOT", "EXL3_EXPERT_SIDECAR", "DS41_EXL3_SIDECAR")
    saved = _save_env(keys)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            for key in keys:
                os.environ.pop(key, None)
            cfg = os.path.join(tmp, "deepriver.env")
            write_file(cfg, 'MODEL_ROOT="/nonexistent/model"\n'
                       'CACHE_RAM_BYTES=not-a-number\n')
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = preflight.main(["--config", cfg, "--json"])
            doc = json.loads(buf.getvalue())
            check(any("invalid CACHE_RAM_BYTES" in p
                      for p in doc.get("problems", [])),
                  "preflight rejects an invalid CACHE_RAM_BYTES")
            os.environ["CACHE_RAM_BYTES"] = ""
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = preflight.main(["--config", cfg, "--json"])
            doc = json.loads(buf.getvalue())
            check(doc["config"]["cache_ram_mode"] == "auto",
                  "explicit empty CACHE_RAM_BYTES override means automatic")
            check(not any("invalid CACHE_RAM_BYTES" in p
                          for p in doc.get("problems", [])),
                  "empty override does not fall back to invalid config value")
            for idx, bad in enumerate(("0", "000", "abc", "-5")):
                cfg_c = os.path.join(tmp, f"expert-{idx}.env")
                write_file(cfg_c, 'MODEL_ROOT="/nonexistent/model"\n'
                           f"EXPERT_CACHE_BYTES={bad}\n")
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = preflight.main(["--config", cfg_c, "--json"])
                doc = json.loads(buf.getvalue())
                check(any("EXPERT_CACHE_BYTES" in p
                          for p in doc.get("problems", [])),
                      f"preflight rejects explicit EXPERT_CACHE_BYTES={bad}")
            cfg_ok = os.path.join(tmp, "expert-empty.env")
            write_file(cfg_ok, 'MODEL_ROOT="/nonexistent/model"\n'
                       "EXPERT_CACHE_BYTES=\n")
            os.environ.pop("CACHE_RAM_BYTES", None)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = preflight.main(["--config", cfg_ok, "--json"])
            doc = json.loads(buf.getvalue())
            check(not any("EXPERT_CACHE_BYTES" in p
                          for p in doc.get("problems", [])),
                  "empty EXPERT_CACHE_BYTES remains automatic")
    finally:
        _restore_env(saved)


def test_memory_budget_stage_gtt_exl3_and_auto():
    mb = memory_budget
    acct = {
        "backbone_bytes": 100 * mb.GIB,
        "routed_bytes": 90 * mb.GIB,
        "routed_piece_bytes": [1000, 1000, 1000],
        "token_embd_bytes": 1 * mb.GIB,
        "resident_dense_bytes": 9 * mb.GIB,
        "engram_bytes": 0,
        "experts": 384,
        "layers": 40,
    }
    side_info = {
        "record_bytes": 90 * mb.GIB,
        "records": 40 * 384,
        "layers": 40,
        "experts_per_layer": 384,
        "size_classes": 1,
        "sidecar_id": "a" * 64,
        "fingerprint": mb.EXL3_EXPECTED_FINGERPRINT,
        "bin_bytes": 90 * mb.GIB,
        "max_record_bytes": 10000,
    }
    orig = (mb.model_accounting, mb.meminfo, mb.gtt,
            mb.exl3_sidecar_accounting)
    saved_env = _save_env(("DS41_DEMAND_STAGE_ROWS",
                           "DS41_PREFETCH_STAGE_ROWS", "CACHE_RAM_BYTES",
                           "EXPERT_CACHE_BYTES", "DS41_PREFILL_BATCH"))
    try:
        for key in ("DS41_DEMAND_STAGE_ROWS", "DS41_PREFETCH_STAGE_ROWS",
                    "CACHE_RAM_BYTES", "EXPERT_CACHE_BYTES",
                    "DS41_PREFILL_BATCH"):
            os.environ.pop(key, None)
        mb.model_accounting = lambda root: dict(acct)
        mb.meminfo = lambda: {"MemTotal": 400 * mb.GIB,
                              "MemAvailable": 400 * mb.GIB}
        mb.gtt = lambda: (200 * mb.GIB, 0)
        mb.exl3_sidecar_accounting = lambda path: dict(side_info)

        def run_mem(*extra):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = mb.main([
                    "--model-root", "/tmp", "--context", "4096",
                    "--sessions", "1", "--prefill-batch", "16",
                    "--cache-ram-bytes", "off", "--no-disk-cache",
                    "--available-bytes", str(400 * mb.GIB),
                    "--json", *extra])
            return rc, json.loads(buf.getvalue())

        rc, doc = run_mem()
        check(rc == 0, "memory budget with deterministic host succeeds")
        stage = doc["budget"]
        check(stage["stage_demand_bytes"] == 3000 * 64,
              "JSON budget reports demand stage bytes")
        check(stage["stage_prefetch_bytes"] == 3000 * 96,
              "JSON budget reports prefetch stage bytes")
        check(any("expert demand stage" in a["label"]
                  for a in doc["allocations"]),
              "stage allocations listed in JSON allocations")
        pinned_expected = mb.pinned_staging_accounting(16, 16384)
        check(abs(stage["engram_staging_gib"] * mb.GIB -
                  pinned_expected["engram_bytes"]) < 1,
              "JSON budget reports Engram pinned staging")
        check(stage["engram_staging_gib"] > 0
              and stage["embd_pinned_gib"] > 0
              and stage["pred_pinned_gib"] > 0,
              "JSON budget reports all pinned staging buffers")
        check(stage["ram_cache_mode"] == "disabled"
              and stage["ram_cache_bytes"] == 0,
              "off cache RAM is budgeted as disabled")

        rc, doc_ex = run_mem("--exl3-expert-sidecar", "/fake/sidecar")
        check(rc == 0, "memory budget with EXL3 sidecar succeeds")
        b_ex = doc_ex["budget"]
        expected_gtt_gib = (200.0 - b_ex["device_fixed_gib"] - 2.0 - 1.0)
        check(abs(b_ex["gtt_room_gib"] - expected_gtt_gib) < 1e-6,
              "GTT ceiling subtracts EXL3 serving headroom")
        rc_plain, doc_plain = run_mem()
        b_plain = doc_plain["budget"]
        check(b_ex["gtt_room_gib"] <= b_plain["gtt_room_gib"],
              "EXL3 GTT room is no larger than GGUF room")
        check(b_ex["exl3_headroom_gib"] == 1.0,
              "EXL3 headroom reported as 1 GiB")
        check(b_ex["exl3_scratch_gib"] > 0,
              "EXL3 scratch budgeted separately")
    finally:
        (mb.model_accounting, mb.meminfo, mb.gtt,
         mb.exl3_sidecar_accounting) = orig
        _restore_env(saved_env)


def test_memory_budget_auto_ram_budget():
    mb = memory_budget
    acct = {
        "backbone_bytes": 100 * mb.GIB,
        "routed_bytes": 90 * mb.GIB,
        "routed_piece_bytes": [1000, 1000, 1000],
        "token_embd_bytes": 1 * mb.GIB,
        "resident_dense_bytes": 9 * mb.GIB,
        "engram_bytes": 0,
        "experts": 384,
        "layers": 40,
    }
    mi = {"MemTotal": 400 * mb.GIB, "MemAvailable": 400 * mb.GIB,
          "CmaFree": 0, "CmaTotal": 0,
          "Active(file)": 0, "Inactive(file)": 0}
    orig = (mb.model_accounting, mb.meminfo, mb.gtt)
    saved_env = _save_env(("CACHE_RAM_BYTES", "DS41_DEMAND_STAGE_ROWS",
                           "DS41_PREFETCH_STAGE_ROWS", "DS41_PREFILL_BATCH",
                           "EXPERT_CACHE_BYTES"))
    try:
        for key in ("CACHE_RAM_BYTES", "DS41_DEMAND_STAGE_ROWS",
                    "DS41_PREFETCH_STAGE_ROWS", "DS41_PREFILL_BATCH",
                    "EXPERT_CACHE_BYTES"):
            os.environ.pop(key, None)
        mb.model_accounting = lambda root: dict(acct)
        mb.meminfo = lambda: dict(mi)
        mb.gtt = lambda: (400 * mb.GIB, 0)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = mb.main([
                "--model-root", "/tmp", "--context", "32768",
                "--sessions", "1", "--prefill-batch", "16",
                "--no-disk-cache", "--available-bytes", str(400 * mb.GIB),
                "--json"])
        doc = json.loads(buf.getvalue())
        want = mb.automatic_ram_cache_bytes(
            32768, 1, False, False, 400 * mb.GIB, mi)
        check(doc["budget"]["ram_cache_mode"] == "auto",
              "omitted CACHE_RAM_BYTES budgets automatic mode")
        check(doc["budget"]["ram_cache_bytes"] == want and want > 0,
              "automatic RAM cache budget mirrors runtime formula")
        check(any("RAM prompt cache (automatic)" in a["label"]
                  for a in doc["allocations"]),
              "automatic RAM cache listed in allocations")
        os.environ["EXPERT_CACHE_BYTES"] = "0"
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = mb.main([
                "--model-root", "/tmp", "--context", "4096",
                "--sessions", "1", "--prefill-batch", "16",
                "--cache-ram-bytes", "off", "--json"])
        check(rc != 0 and "EXPERT_CACHE_BYTES" in err.getvalue(),
              "memory_budget rejects EXPERT_CACHE_BYTES=0 from env")
    finally:
        (mb.model_accounting, mb.meminfo, mb.gtt) = orig
        _restore_env(saved_env)


def test_launcher_real_preflight_lane_selection():
    with tempfile.TemporaryDirectory() as tmp:
        proj = os.path.join(tmp, "proj")
        os.makedirs(os.path.join(proj, "config"))
        os.makedirs(os.path.join(proj, "scripts"))
        os.makedirs(os.path.join(proj, "tools"))
        shutil.copy2(os.path.join(ROOT, "start.sh"),
                     os.path.join(proj, "start.sh"))
        shutil.copy2(os.path.join(ROOT, "scripts", "load-config.sh"),
                     os.path.join(proj, "scripts", "load-config.sh"))
        shutil.copy2(os.path.join(ROOT, "config", "model-profiles.json"),
                     os.path.join(proj, "config", "model-profiles.json"))
        shutil.copy2(os.path.join(ROOT, "tools", "shell_args.py"),
                     os.path.join(proj, "tools", "shell_args.py"))
        shutil.copy2(os.path.join(ROOT, "tools", "preflight.py"),
                     os.path.join(proj, "tools", "preflight.py"))
        shutil.copy2(os.path.join(ROOT, "tools", "memory_budget.py"),
                     os.path.join(proj, "tools", "memory_budget.py"))
        shutil.copy2(os.path.join(ROOT, "tools", "gguf_inspect.py"),
                     os.path.join(proj, "tools", "gguf_inspect.py"))
        write_file(os.path.join(proj, "tools", "model_compat_check.py"),
                   "#!/usr/bin/env python3\nimport json\nprint('{}')\n", 0o755)
        models = os.path.join(tmp, "models")
        root, shard = _tiny_model_root(models)
        manifest = {"files": [{
            "path": "IQ2_XXS/fake-00001-of-00001.gguf",
            "role": "backbone", "size": os.path.getsize(shard),
            "sha256": None,
        }]}
        write_file(os.path.join(proj, "config", "model-manifest.json"),
                   json.dumps(manifest))
        stub_bin = os.path.join(tmp, "stubbin")
        os.makedirs(stub_bin)
        write_file(os.path.join(stub_bin, "rocminfo"),
                   "#!/bin/sh\necho 'gfx1151'\n", 0o755)
        fake_binary = os.path.join(tmp, "gufo")
        shutil.copy2(shutil.which("true") or "/usr/bin/true", fake_binary)
        import socket
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        cfg = os.path.join(proj, "config", "deepriver.env")
        write_file(cfg,
                   f'MODEL_HOME="{models}"\n'
                   f'MODEL_ROOT="{root}"\n'
                   f'FIRST_SHARD="{shard}"\n'
                   'DSPARK_ENABLED=0\nVISION_ENABLED=0\n'
                   f'HOST=127.0.0.1\nPORT={port}\n'
                   'SERVED_MODEL_NAME=test-model\n'
                   'CONTEXT=512\nSESSIONS=1\nPREFILL_BATCH=16\n'
                   'MEMORY_PROFILE=maximum\nEXPERT_CACHE_BYTES=\n'
                   'STREAM_EXPERTS=1\nALLOW_COEXIST=1\n'
                   'CACHE_DISK=off\nCACHE_RAM_BYTES=0\n'
                   f'SERVER_BINARY="{fake_binary}"\n'
                   f'LOG_DIR="{tmp}/logs"\nRUN_DIR="{tmp}/run"\n'
                   'LOG_LEVEL=info\nEXTRA_ARGS=\n')
        env = os.environ.copy()
        env["PATH"] = stub_bin + os.pathsep + env.get("PATH", "")
        for key in ("EXL3_EXPERT_SIDECAR", "DS41_EXL3_SIDECAR",
                    "CACHE_RAM_BYTES", "EXPERT_CACHE_BYTES", "EXTRA_ARGS",
                    "MODEL_ROOT", "MODEL_HOME", "FIRST_SHARD"):
            env.pop(key, None)
        sidecar_combos = [
            ("EXL3-only", {"EXL3_EXPERT_SIDECAR": "/nonexistent/exl3-a"}),
            ("DS41-only", {"DS41_EXL3_SIDECAR": "/nonexistent/exl3-b"}),
            ("both", {"EXL3_EXPERT_SIDECAR": "/nonexistent/exl3-a",
                      "DS41_EXL3_SIDECAR": "/nonexistent/exl3-b"}),
        ]
        result = subprocess.run(
            ["bash", os.path.join(proj, "start.sh"), "--config", cfg,
             "--print-config"],
            capture_output=True, text=True, timeout=60, env=env)
        check(result.returncode != 0 and
              "needs a verified EXL3 routed-expert sidecar" in result.stderr,
              "real preflight path fails closed for bare default without sidecar")
        for label, overrides in sidecar_combos:
            run_env = dict(env)
            run_env.update(overrides)
            result = subprocess.run(
                ["bash", os.path.join(proj, "start.sh"), "--config", cfg,
                 "--profile", "flash-iq2", "--print-config"],
                capture_output=True, text=True, timeout=60, env=run_env)
            check(result.returncode == 0,
                  f"named non-EXL3 fallback profile passes real preflight ({label})")
            check("GGUF (streamed IQ2_XXS)" in result.stdout,
                  f"named non-EXL3 fallback stays on the GGUF lane ({label})")
            check("EXL3 sidecar" not in result.stdout,
                  f"named non-EXL3 fallback print-config has no EXL3 lane ({label})")
            pre_json = os.path.join(tmp, "run", "preflight.json")
            if os.path.exists(pre_json):
                doc = json.load(open(pre_json, encoding="utf-8"))
                check(doc["config"]["exl3_sidecar"] == "",
                      f"real preflight resolved suppressed GGUF lane ({label})")


def test_launcher_numeric_duplicates_and_validation():
    with tempfile.TemporaryDirectory() as tmp:
        proj = os.path.join(tmp, "proj")
        os.makedirs(os.path.join(proj, "config"))
        os.makedirs(os.path.join(proj, "scripts"))
        os.makedirs(os.path.join(proj, "tools"))
        shutil.copy2(os.path.join(ROOT, "start.sh"),
                     os.path.join(proj, "start.sh"))
        shutil.copy2(os.path.join(ROOT, "scripts", "load-config.sh"),
                     os.path.join(proj, "scripts", "load-config.sh"))
        shutil.copy2(os.path.join(ROOT, "tools", "shell_args.py"),
                     os.path.join(proj, "tools", "shell_args.py"))
        args_file = os.path.join(tmp, "preflight-args.txt")
        env_file = os.path.join(tmp, "preflight-env.txt")
        stub = (
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "args = sys.argv[1:]\n"
            "for path, text in ((os.environ['STUB_ARGS_FILE'], '\\n'.join(args)),\n"
            "                   (os.environ['STUB_ENV_FILE'], '\\n'.join(\n"
            "                       f\"{k}={os.environ.get(k, '')}\" for k in\n"
            "                       ('CACHE_RAM_BYTES', 'DS41_PREFILL_BATCH',\n"
            "                        'EXL3_EXPERT_SIDECAR', 'DS41_EXL3_SIDECAR')))):\n"
            "    with open(path, 'w', encoding='utf-8') as f:\n"
            "        f.write(text)\n"
            "print(json.dumps({\n"
            "    'ok': True,\n"
            "    'config': {\n"
            "        'binary': 'bin/gufo', 'host': '127.0.0.1', 'port': 8091,\n"
            "        'context': 512, 'sessions': 1, 'profile': 'maximum',\n"
            "        'dspark': '', 'mmproj': '', 'lora': [], 'exl3_sidecar': '',\n"
            "    },\n"
            "    'budget': {\n"
            "        'budget': {\n"
            "            'mem_total_gib': 125.0, 'mem_available_gib': 100.0,\n"
            "            'host_room_gib': 80.0, 'headroom_gib': 4.0,\n"
            "            'gtt_total_gib': 112.0, 'gtt_foreign_gib': 0.0,\n"
            "            'gtt_room_gib': 90.0,\n"
            "        },\n"
            "        'model': {\n"
            "            'routed_experts_gib': 98.7, 'resident_dense_gib': 5.5,\n"
            "            'backbone_gib': 104.0, 'engram_on_disk_gib': 103.0,\n"
            "            'per_expert_bytes': 7000000,\n"
            "        },\n"
            "        'expert_cache': {\n"
            "            'bytes': 1000000000, 'gib': 0.93, 'limited_by': 'test',\n"
            "            'cap_gib': None, 'share_of_experts_pct': 1.0,\n"
            "        },\n"
            "        'allocations': [],\n"
            "    },\n"
            "    'warnings': [], 'notes': [],\n"
            "}))\n"
        )
        write_file(os.path.join(proj, "tools", "preflight.py"), stub, 0o755)
        shard = os.path.join(tmp, "fake-00001-of-00001.gguf")
        write_file(shard, "fake")
        cfg = os.path.join(proj, "config", "deepriver.env")
        write_file(cfg,
                   f'MODEL_ROOT="{tmp}"\nFIRST_SHARD="{shard}"\n'
                   'DEEPRIVER_DEFAULT_PROFILE=none\n'
                   'DSPARK_ENABLED=0\nVISION_ENABLED=0\n'
                   'MEMORY_PROFILE=maximum\n'
                   'CONTEXT=0512\nPREFILL_BATCH=0016\n'
                   'EXPERT_CACHE_BYTES=00016\n'
                   'CACHE_RAM_BYTES=0010\n'
                   'CACHE_DISK_BYTES=00010\n')
        env = os.environ.copy()
        env["STUB_ARGS_FILE"] = args_file
        env["STUB_ENV_FILE"] = env_file
        for key in ("EXL3_EXPERT_SIDECAR", "DS41_EXL3_SIDECAR"):
            env.pop(key, None)

        def run(*args, extra_env=None, cfg_path=cfg):
            run_env = dict(env)
            if extra_env:
                run_env.update(extra_env)
            for path in (args_file, env_file):
                if os.path.exists(path):
                    os.unlink(path)
            result = subprocess.run(
                ["bash", os.path.join(proj, "start.sh"), "--config", cfg_path,
                 "--print-config", *args],
                capture_output=True, text=True, timeout=20, env=run_env)
            recorded = []
            if os.path.exists(args_file):
                recorded = open(args_file, encoding="utf-8").read().splitlines()
            env_lines = []
            if os.path.exists(env_file):
                env_lines = open(env_file, encoding="utf-8").read().splitlines()
            return result, recorded, env_lines

        result, recorded, env_lines = run()
        check(result.returncode == 0,
              "leading-zero numeric config values start cleanly")
        check("octal" not in result.stderr.lower(),
              "leading-zero numeric config avoids octal errors")
        for opt, val in (("--context", "512"), ("--prefill-batch", "16"),
                         ("--expert-cache-bytes", "16")):
            check(opt in recorded and
                  recorded[recorded.index(opt) + 1] == val,
                  f"normalized decimal passed to preflight for {opt}")
        check("CACHE_RAM_BYTES=10" in env_lines,
              "CACHE_RAM_BYTES normalized to decimal for child env")
        check("DS41_PREFILL_BATCH=16" in env_lines,
              "DS41_PREFILL_BATCH exported normalized")

        for bad in ("8", "15", "2050", "4095", "08"):
            bad_cfg = os.path.join(tmp, f"bad-pre-{bad}.env")
            write_file(bad_cfg, f'MODEL_ROOT="{tmp}"\nFIRST_SHARD="{shard}"\n'
                       'DEEPRIVER_DEFAULT_PROFILE=none\n'
                       f'PREFILL_BATCH={bad}\n')
            result, recorded, _ = run(cfg_path=bad_cfg)
            check(result.returncode != 0 and not recorded and
                  "multiple of 16 in 16..4096" in result.stderr,
                  f"PREFILL_BATCH={bad} rejected before preflight")
        for bad in ("0", "000", "abc"):
            bad_cfg = os.path.join(tmp, f"bad-cache-{bad}.env")
            write_file(bad_cfg, f'MODEL_ROOT="{tmp}"\nFIRST_SHARD="{shard}"\n'
                       'DEEPRIVER_DEFAULT_PROFILE=none\n'
                       f'EXPERT_CACHE_BYTES={bad}\n')
            result, recorded, _ = run(cfg_path=bad_cfg)
            check(result.returncode != 0 and not recorded and
                  "EXPERT_CACHE_BYTES" in result.stderr,
                  f"EXPERT_CACHE_BYTES={bad} rejected before preflight")
        bad_cfg = os.path.join(tmp, "bad-ram.env")
        write_file(bad_cfg, f'MODEL_ROOT="{tmp}"\nFIRST_SHARD="{shard}"\n'
                   'DEEPRIVER_DEFAULT_PROFILE=none\n'
                   'CACHE_RAM_BYTES=bogus\n')
        result, recorded, _ = run(cfg_path=bad_cfg)
        check(result.returncode != 0 and not recorded and
              "CACHE_RAM_BYTES" in result.stderr,
              "invalid CACHE_RAM_BYTES rejected before preflight")
        for idx, disabled in enumerate(("off", "none", "0", "000")):
            dis_cfg = os.path.join(tmp, f"ram-{idx}.env")
            write_file(dis_cfg, f'MODEL_ROOT="{tmp}"\nFIRST_SHARD="{shard}"\n'
                       'DEEPRIVER_DEFAULT_PROFILE=none\n'
                       f'CACHE_RAM_BYTES={disabled}\n')
            result, recorded, env_lines = run(cfg_path=dis_cfg)
            check(result.returncode == 0 and
                  "CACHE_RAM_BYTES=off" in env_lines,
                  f"CACHE_RAM_BYTES={disabled} normalized to off")
        dup_cfg = os.path.join(tmp, "dup-context.env")
        write_file(dup_cfg, f'MODEL_ROOT="{tmp}"\nFIRST_SHARD="{shard}"\n'
                   'DEEPRIVER_DEFAULT_PROFILE=none\n'
                   "EXTRA_ARGS='--context 32768'\n")
        result, recorded, _ = run(cfg_path=dup_cfg)
        check(result.returncode != 0 and not recorded and
              "--context duplicates an option generated by start.sh"
              in result.stderr,
              "EXTRA_ARGS duplicate generated option rejected before preflight")
        dup2_cfg = os.path.join(tmp, "dup-extra.env")
        write_file(dup2_cfg, f'MODEL_ROOT="{tmp}"\nFIRST_SHARD="{shard}"\n'
                   'DEEPRIVER_DEFAULT_PROFILE=none\n'
                   "EXTRA_ARGS='--temperature 1 --temperature 2'\n")
        result, recorded, _ = run(cfg_path=dup2_cfg)
        check(result.returncode != 0 and not recorded and
              "EXTRA_ARGS repeats option --temperature" in result.stderr,
              "duplicate options within EXTRA_ARGS rejected before preflight")


def test_setup_models_script_help_dry_run_and_errors():
    script = os.path.join(ROOT, "scripts", "setup-models.sh")
    result = subprocess.run(["bash", script, "--help"],
                            capture_output=True, text=True, timeout=20)
    check(result.returncode == 0, "setup-models --help succeeds")
    for flag in ("--models-dir", "--download-only", "--skip-download",
                 "--skip-sidecar-build", "--keep-source", "--write-config",
                 "--dry-run"):
        check(flag in result.stdout, f"setup-models help documents {flag}")
    with tempfile.TemporaryDirectory() as tmp:
        models = os.path.join(tmp, "models")
        result = subprocess.run(
            ["bash", script, "--models-dir", models, "--dry-run"],
            capture_output=True, text=True, timeout=20)
        check(result.returncode == 0,
              "setup-models --dry-run succeeds on an empty models root")
        check(not os.path.exists(models),
              "setup-models --dry-run creates nothing")
        check("AtomicChat" in result.stdout and "MicaQuant" in result.stdout and
              "Mia-AiLab" in result.stdout,
              "setup-models plan names the pinned asset sources")
        check("EXL3_EXPERT_SIDECAR=" in result.stdout and
              "DSPARK_MODEL=" in result.stdout and
              "DSpark-MRE-IQ2_XXS.gguf" in result.stdout,
              "setup-models dry-run prints the raw-drafter overlay block")
        result = subprocess.run(
            ["bash", script, "--models-dir", models, "--skip-download",
             "--download-only"],
            capture_output=True, text=True, timeout=20)
        check(result.returncode != 0 and "missing" in result.stderr,
              "setup-models fails clearly when --skip-download has no assets")
        result = subprocess.run(
            ["bash", script, "--bogus-flag"],
            capture_output=True, text=True, timeout=20)
        check(result.returncode == 2, "setup-models rejects unknown options")


def test_default_profile_help_and_docs_contract():
    result = subprocess.run(
        ["bash", os.path.join(ROOT, "start.sh"), "--help"],
        capture_output=True, text=True, timeout=20)
    check(result.returncode == 0, "start.sh --help succeeds")
    check("Default profile: flash" in result.stdout and
          "--profile flash-iq2" in result.stdout,
          "start.sh help documents the default EXL3 lane and IQ2 fallback")
    doc = json.load(open(os.path.join(ROOT, "config", "model-profiles.json"),
                         encoding="utf-8"))
    check(doc.get("default") == "flash", "profile table default is flash")
    by_id = {p["id"]: p for p in doc["profiles"]}
    check(by_id["flash"].get("exl3") == "sidecar",
          "flash profile is the EXL3 sidecar lane")
    check(by_id["flash-iq2"].get("exl3") == "none",
          "flash-iq2 is the GGUF fallback lane")
    check(by_id["flash-exl3"].get("legacy") is True,
          "flash-exl3 is marked a legacy alias")
    for ident in ("flash", "flash-iq2", "flash-uncensored", "flash-iq2-uncensored"):
        aliases = by_id[ident].get("aliases", [])
        check("blackriver-deepriver-flash-1214" in aliases and
              "ds-v4.1-flash-1214" in aliases,
              f"{ident} keeps both legacy served aliases")
        check(by_id[ident]["name"].startswith("Deepspire-"),
              f"{ident} uses the Deepspire served name prefix")



def main():
    tests = [
        test_inspector,
        test_inspector_types_and_partial_blocks,
        test_dspark_converter,
        test_kv_accounting,
        test_profiles,
        test_env_parser,
        test_preflight_optional_files,
        test_stop_honors_base_config,
        test_build_watch_propagates_failure,
        test_list_profiles_no_spurious_errors,
        test_exl3_launcher_profile_and_sidecar,
        test_bench_stream_retains_reasoning,
        test_campaign_hashes_reasoning,
        test_prefill_payload_is_cache_busted,
        test_stats_parses_timestamps_and_labels,
        test_plan_recipe_normalizes_per_token_reads,
        test_regression_probe_uses_log_offset,
        test_native_manifest_sidecar_hash,
        test_model_compat_malformed_metadata_does_not_crash,
        test_lora_budget_is_conservative,
        test_memory_budget_explicit_small_cache,
        test_bench_decode_requires_usage_counter,
        test_model_accounting,
        test_v05_budget_constants,
        test_exl3_budget_formula,
        test_exl3_prefill_batch_and_splitwide_scratch,
        test_campaign_log_metrics_and_sanitize,
        test_preflight_exl3_resolution,
        test_env_tunables_strict_and_stage_bytes,
        test_pinned_and_ram_backing_formulas,
        test_cache_ram_and_expert_cache_parsing,
        test_dspark_f16_widening_accounting,
        test_prefill_batch_rejections,
        test_preflight_real_resolution_and_disable,
        test_preflight_empty_overrides_and_invalid_caches,
        test_memory_budget_stage_gtt_exl3_and_auto,
        test_memory_budget_auto_ram_budget,
        test_launcher_real_preflight_lane_selection,
        test_launcher_numeric_duplicates_and_validation,
        test_setup_models_script_help_dry_run_and_errors,
        test_default_profile_help_and_docs_contract,
        test_quality_panel_manifest_frozen,
    ]
    for test in tests:
        try:
            test()
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{test.__name__} raised {type(exc).__name__}: {exc}")
    if failures:
        for f in failures:
            print(f"FAIL  {f}")
        print(f"{len(failures)} failure(s)")
        return 1
    print("tools tests: all passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
