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
    check(memory_budget.kv_bytes_per_token() == 1162, "KV bytes/token")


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
              "--list-profiles includes the opt-in EXL3 profile")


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
                   'CACHE_DISK_BYTES=34359738368\n')
        env = os.environ.copy()
        env["STUB_PREFLIGHT_ARGS"] = args_file
        env.pop("DS41_EXL3_SIDECAR", None)
        env.pop("EXL3_EXPERT_SIDECAR", None)

        def run(*args, extra_env=None):
            run_env = dict(env)
            if extra_env:
                run_env.update(extra_env)
            if os.path.exists(args_file):
                os.unlink(args_file)
            result = subprocess.run(
                ["bash", os.path.join(proj, "start.sh"), "--config", config,
                 "--print-config", *args],
                capture_output=True, text=True, timeout=20, env=run_env)
            recorded = []
            if os.path.exists(args_file):
                recorded = open(args_file, encoding="utf-8").read().splitlines()
            return result, recorded

        result, _ = run("--profile", "flash-exl3")
        check(result.returncode != 0 and
              "needs the EXL3 routed-expert sidecar" in result.stderr,
              "flash-exl3 profile fails closed without a sidecar")

        result, recorded = run("--profile", "flash-exl3",
                               extra_env={"EXL3_EXPERT_SIDECAR": sidecar})
        check(result.returncode == 0, "flash-exl3 profile launches with sidecar")
        check(f"EXL3 sidecar {sidecar}" in result.stdout,
              "print-config reports the EXL3 lane")
        check("--exl3-expert-sidecar" in recorded and sidecar in recorded,
              "launcher forwards the resolved sidecar to preflight")

        result, recorded = run("--profile", "flash",
                               extra_env={"EXL3_EXPERT_SIDECAR": sidecar})
        check(result.returncode == 0, "non-EXL3 profile still starts")
        check("GGUF (streamed IQ2_XXS)" in result.stdout,
              "non-EXL3 profile ignores a global EXL3 sidecar setting")
        check("--exl3-expert-sidecar" not in recorded,
              "non-EXL3 profile omits the sidecar from preflight")

        result, recorded = run("--profile", "flash",
                               "--exl3-expert-sidecar", sidecar)
        check(result.returncode == 0,
              "explicit launcher flag opts into EXL3 on any mixed profile")
        check(sidecar in recorded,
              "explicit launcher flag reaches preflight")

        # EXTRA_ARGS is read from configuration, not from this environment.
        with open(config, "a", encoding="utf-8") as f:
            f.write(f'EXTRA_ARGS=\'--exl3-expert-sidecar "{sidecar}"\'\n')
        result, recorded = run("--profile", "flash-exl3",
                               extra_env={"EXL3_EXPERT_SIDECAR": sidecar})
        check(result.returncode == 0,
              "EXTRA_ARGS sidecar works with the EXL3 profile")
        check(sidecar in recorded,
              "EXTRA_ARGS sidecar reaches preflight")
        result, _ = run("--exl3-expert-sidecar", sidecar)
        check(result.returncode != 0,
              "duplicate CLI and EXTRA_ARGS sidecar paths are rejected")
        check("both on the start.sh command line and in EXTRA_ARGS" in result.stderr,
              "duplicate sidecar error explains the conflict")

        # --list-profiles marks flash-exl3 available only when the sidecar
        # manifest exists.
        env_with = dict(env)
        env_with["EXL3_EXPERT_SIDECAR"] = sidecar
        listed = subprocess.run(
            ["bash", os.path.join(proj, "start.sh"), "--list-profiles"],
            capture_output=True, text=True, timeout=20, env=env_with)
        row = [line for line in listed.stdout.splitlines()
               if line.startswith("flash-exl3 ")]
        check(listed.returncode == 0 and row and " sidecar " in row[0] and " yes " in row[0],
              "--list-profiles marks flash-exl3 available with a sidecar")
        listed = subprocess.run(
            ["bash", os.path.join(proj, "start.sh"), "--list-profiles"],
            capture_output=True, text=True, timeout=20, env=env)
        row = [line for line in listed.stdout.splitlines()
               if line.startswith("flash-exl3 ")]
        check(row and " NO " in row[0] and
              "needs EXL3_EXPERT_SIDECAR" in listed.stdout,
              "--list-profiles marks flash-exl3 unavailable without a sidecar")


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
                "--prefill-batch", "8", "--cache-ram-bytes", "0",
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
