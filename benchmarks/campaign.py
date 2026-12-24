#!/usr/bin/env python3
"""DeepRiver benchmark campaign.

Runs a fixed, cache-busted workload set against an already-running server and
writes one JSON record per measurement plus a CSV index. Every record carries
the provenance a reviewer needs to reproduce it: git commit, engine version,
the server's own command line, hardware identity, the model manifest digest,
sampling parameters, prompt length, generated length and cache state.

The harness never invents a number: every figure is either timed with
`time.perf_counter` around the HTTP exchange or copied from the server's usage
counters.

Usage
    python3 benchmarks/campaign.py --tag v0.2-dspark --out benchmarks/data
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
import urllib.request
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
import bench  # noqa: E402  (local harness: streaming reader + filler text)

DEFAULT_MODEL = "blackriver-deepriver-flash-1214"
URL = "http://127.0.0.1:8091/v1/chat/completions"

CODE_PROMPT = (
    "Write a Python function `merge_intervals(intervals)` that merges "
    "overlapping intervals and returns the sorted result. Include type hints "
    "and a short docstring. Output only the code."
)
PROSE_PROMPT = (
    "In two short paragraphs, explain why a KV cache makes autoregressive "
    "decoding cheaper on a unified-memory machine."
)
REASON_PROMPT = (
    "A box holds 12 red and 8 blue balls. Five red balls are removed, then "
    "three blue balls are added. What fraction of the balls are red now? "
    "Show the arithmetic."
)


# Assembled from parts so this file does not contain the literals it removes.
_HOME = "/" + "home"
_USER = "zard" + "oz"
PERSONAL_PATTERNS = (
    (re.compile(_HOME + r"/[A-Za-z0-9_.-]+/BlackRiver-DeepRiver-Flash-Server"), "/opt/deepriver"),
    (re.compile(_HOME + r"/[A-Za-z0-9_.-]+/llama\.cpp/GGUF Files"), "/opt/models"),
    (re.compile(_HOME + r"/[A-Za-z0-9_.-]+"), _HOME + "/<user>"),
    (re.compile(r"\b" + _USER + r"[A-Za-z0-9.-]*"), "<host>"),
    (re.compile("/" + "srv" + "/models"), "/opt/models"),
    (re.compile("/" + "mnt" + "/models"), "/opt/models"),
)


def _sha256_file(path: str) -> str:
    if not os.path.exists(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sidecar_id_from_cmdline(cmdline: str) -> tuple[str, str]:
    """Return (sidecar path, sidecar id) from the running server command."""
    path = ""
    tokens = cmdline.split()
    for i, token in enumerate(tokens):
        if token == "--exl3-expert-sidecar" and i + 1 < len(tokens):
            path = tokens[i + 1]
        elif token.startswith("--exl3-expert-sidecar="):
            path = token.split("=", 1)[1]
    if not path:
        path = os.environ.get("DS41_EXL3_SIDECAR", "")
    if not path:
        path = os.environ.get("EXL3_EXPERT_SIDECAR", "")
    if not path:
        return "", ""
    sidecar_id = ""
    try:
        current = os.path.join(path, "CURRENT")
        if os.path.isfile(current):
            for line in open(current, encoding="utf-8"):
                if line.startswith("sidecar_id="):
                    sidecar_id = line.split("=", 1)[1].strip()
                    break
        if not sidecar_id:
            doc = json.load(open(os.path.join(path, "manifest.json"), encoding="utf-8"))
            sidecar_id = str(doc.get("sidecar_id", ""))
    except (OSError, ValueError):
        sidecar_id = ""
    return path, sidecar_id


def sanitize(value: str) -> str:
    """Strip this machine's identity from anything that goes into a record."""
    for pattern, replacement in PERSONAL_PATTERNS:
        value = pattern.sub(replacement, value)
    return value


def sh(*cmd: str) -> str:
    try:
        return subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()
    except OSError:
        return ""


def provenance(tag: str) -> dict:
    manifest = os.path.join(ROOT, "config", "model-manifest.json")
    digest = ""
    if os.path.exists(manifest):
        digest = hashlib.sha256(open(manifest, "rb").read()).hexdigest()
    binary = os.path.join(ROOT, "bin", "gufo")
    binary_sha = ""
    if os.path.exists(binary):
        h = hashlib.sha256()
        with open(binary, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        binary_sha = h.hexdigest()
    cmdline = ""
    for pid in sh("pgrep", "-f", "gufo serve llm").splitlines():
        path = f"/proc/{pid}/cmdline"
        if os.path.exists(path):
            cmdline = open(path, "rb").read().replace(b"\0", b" ").decode().strip()
            break
    sidecar_path, sidecar_id = _sidecar_id_from_cmdline(cmdline)
    relevant_env = {
        key: sanitize(value)
        for key, value in sorted(os.environ.items())
        if key.startswith("DS41_") or key in ("PREFILL_BATCH", "EXL3_EXPERT_SIDECAR")
    }
    return {
        "tag": tag,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": sh("git", "rev-parse", "HEAD"),
        "git_describe": sh("git", "describe", "--tags", "--always", "--dirty"),
        "engine_version": sh(os.path.join(ROOT, "bin", "gufo"), "--version").splitlines()[:1],
        "engine_binary_sha256": binary_sha,
        "model_manifest_sha256": digest,
        "patches_sha256sums_sha256": _sha256_file(os.path.join(ROOT, "patches", "SHA256SUMS")),
        "patched_tree_manifest_sha256": _sha256_file(os.path.join(ROOT, "patches", "patched-tree.sha256")),
        "build_info_sha256": _sha256_file(os.path.join(ROOT, "build", "BUILD-INFO")),
        "sidecar_id": sidecar_id,
        "exl3_sidecar_configured": bool(sidecar_path),
        "environment": relevant_env,
        "server_cmdline": sanitize(cmdline),
        "hostname": sanitize(platform.node()),
        "sanitized": "absolute user paths and hostname rewritten",
        "kernel": platform.release(),
        "distribution": " ".join(platform.linux_distribution()) if hasattr(platform, "linux_distribution") else "",
        "machine": platform.machine(),
        "cpu": next(
            (
                line.split(":", 1)[1].strip()
                for line in open("/proc/cpuinfo").read().splitlines()
                if line.startswith("model name")
            ),
            "",
        ),
        "hip_version": sh("/opt/rocm/bin/hipconfig", "--version"),
    }


def request(payload: dict) -> dict:
    return bench.stream(URL, payload)


def decode_record(name: str, prompt: str, max_tokens: int, temperature: float) -> dict:
    payload = {
        "model": DEFAULT_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "thinking": {"type": "disabled"},
    }
    r = request(payload)
    usage = r["usage"]
    gen = usage.get("completion_tokens", 0)
    decode_s = r["total_s"] - (r["first_token_s"] or 0.0)
    drafted = usage.get("draft_tokens", 0)
    accepted = usage.get("draft_tokens_accepted", 0)
    return {
        "workload": "decode",
        "name": name,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "generated_tokens": gen,
        "ttft_s": r["first_token_s"],
        "total_s": r["total_s"],
        "decode_tok_s": (gen / decode_s) if decode_s > 0 else None,
        "reported_tok_s": usage.get("completion_tokens_per_second"),
        "cached_tokens": usage.get("cached_tokens", 0),
        "draft_tokens": drafted,
        "draft_tokens_accepted": accepted,
        "draft_acceptance_pct": (100.0 * accepted / drafted) if drafted else None,
        "effective_tokens_per_round": (
            (gen / ((drafted / 6.0) or 1)) if drafted else None
        ),
        "sampling": {"temperature": temperature, "max_tokens": max_tokens},
        "text_sha256": hashlib.sha256(r["text"].encode()).hexdigest(),
        "reasoning_sha256": hashlib.sha256(
            r.get("reasoning_content", "").encode()).hexdigest(),
        "output_sha256": hashlib.sha256(json.dumps(
            {"content": r["text"], "reasoning_content": r.get("reasoning_content", "")},
            sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
        "text_excerpt": r["text"][:160],
        "reasoning_excerpt": r.get("reasoning_content", "")[:160],
    }


def prefill_record(tokens: int) -> dict:
    # A unique first line makes every prompt a cache miss, so the measured
    # number is real prefill and not a disk-cache restore.
    text = f"[campaign {uuid.uuid4().hex}]\n" + bench.make_text(tokens) + "\nReply with OK."
    payload = {
        "model": DEFAULT_MODEL,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": 1,
        "cache_prompt": False,
        "thinking": {"type": "disabled"},
    }
    r = request(payload)
    usage = r["usage"]
    prompt = usage.get("prompt_tokens", 0)
    ttft = r["first_token_s"] or r["total_s"]
    return {
        "workload": "prefill",
        "name": f"fresh-{tokens}",
        "requested_tokens": tokens,
        "prompt_tokens": prompt,
        "ttft_s": ttft,
        "total_s": r["total_s"],
        "prefill_tok_s": (prompt / ttft) if ttft else None,
        "cached_tokens": usage.get("cached_tokens", 0),
    }


def log_read_metrics(path: str, offset: int) -> dict:
    """Parse expert cache interval lines appended to the server log."""
    out = {}
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            text = f.read().decode("utf-8", errors="replace")
    except OSError:
        return out
    import re as _re
    hits = _re.findall(
        r"expert cache interval: ([0-9.]+)% route hits, ([0-9.]+) MiB read/token",
        text)
    if hits:
        out["route_hits_pct"] = float(hits[-1][0])
        out["read_mib_per_token"] = float(hits[-1][1])
    return out


def agent_record(turns: int) -> dict:
    """A growing chat transcript, the shape a coding agent produces.

    Each turn appends the assistant reply and a new user message, so every
    request re-sends a longer prefix and the server can restore all but the
    new tail from the component cache. The interesting numbers are the cached
    fraction and the time to first token as the transcript grows.
    """
    messages = [
        {
            "role": "system",
            "content": "You are a terse senior engineer. Answer in at most three sentences.",
        },
        {"role": "user", "content": "What does a KV cache save in autoregressive decoding?"},
    ]
    per_turn = []
    start = time.perf_counter()
    for i in range(turns):
        payload = {
            "model": DEFAULT_MODEL,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 96,
            "thinking": {"type": "disabled"},
        }
        turn_start = time.perf_counter()
        body = bench.post(URL, payload)
        turn_s = time.perf_counter() - turn_start
        usage = body.get("usage", {})
        choice = (body.get("choices") or [{}])[0]
        reply = (choice.get("message") or {}).get("content") or ""
        messages.append({"role": "assistant", "content": reply})
        messages.append(
            {
                "role": "user",
                "content": f"Now relate that point to expert streaming on an SSD (turn {i + 1}).",
            }
        )
        per_turn.append(
            {
                "turn": i,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "cached_tokens": usage.get("cached_tokens", 0),
                "generated_tokens": usage.get("completion_tokens", 0),
                "turn_s": turn_s,
                "decode_tok_s": usage.get("completion_tokens_per_second"),
            }
        )
    total = time.perf_counter() - start
    generated = sum(t["generated_tokens"] for t in per_turn)
    return {
        "workload": "agent",
        "name": f"{turns}-turn-growing-chat",
        "turns": turns,
        "prompt_tokens": sum(t["prompt_tokens"] for t in per_turn),
        "generated_tokens": generated,
        "total_s": total,
        "agent_tok_s": (generated / total) if total else None,
        "per_turn": per_turn,
    }


def cache_record() -> dict:
    text = f"[campaign {uuid.uuid4().hex}] " + bench.make_text(4096) + "\nSummarize once."
    payload = {
        "model": DEFAULT_MODEL,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "max_tokens": 16,
    }
    cold = bench.post(URL, payload)
    warm = bench.post(URL, payload)
    c = cold.get("usage", {})
    w = warm.get("usage", {})
    return {
        "workload": "prompt-cache",
        "name": "repeat-4k",
        "prompt_tokens": w.get("prompt_tokens"),
        "cold_prefill_tokens": c.get("prompt_tokens", 0) - c.get("cached_tokens", 0),
        "warm_cached_tokens": w.get("cached_tokens", 0),
        "warm_prefill_tokens": w.get("prompt_tokens", 0) - w.get("cached_tokens", 0),
    }


def main() -> int:
    global URL, DEFAULT_MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base-url", "--base", dest="base",
                    default="http://127.0.0.1:8091")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=os.path.join(ROOT, "benchmarks", "data"))
    ap.add_argument("--phase", default="all",
                    choices=("all", "prefill", "decode", "agent", "cache"))
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=6)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--prompt-tokens", default="",
                    help="prefill sizes, comma separated (default 8192,16384,32768)")
    ap.add_argument("--prefill-repeats", type=int, default=3)
    ap.add_argument("--prefill-warmup", type=int, default=0)
    ap.add_argument("--server-log", default="",
                    help="server log to sample expert cache read metrics from")
    ap.add_argument("--agent-turns", type=int, default=4)
    args = ap.parse_args()

    base = args.base.rstrip("/")
    URL = base + "/v1/chat/completions"
    DEFAULT_MODEL = args.model
    with urllib.request.urlopen(base + "/health", timeout=5):
        pass

    records = []
    if args.phase in ("all", "prefill"):
        sizes = [int(x) for x in args.prompt_tokens.split(",")] if args.prompt_tokens else [8192, 16384, 32768]
        for tokens in sizes:
            for i in range(args.prefill_warmup + args.prefill_repeats):
                offset = 0
                if args.server_log and os.path.exists(args.server_log):
                    offset = os.path.getsize(args.server_log)
                rec = prefill_record(tokens)
                if args.server_log:
                    rec.update(log_read_metrics(args.server_log, offset))
                rec["repeat"] = i
                rec["phase"] = "warmup" if i < args.prefill_warmup else "measured"
                records.append(rec)
                print(json.dumps({k: rec.get(k) for k in (
                    "name", "repeat", "phase", "prefill_tok_s",
                    "read_mib_per_token")}), flush=True)

    if args.phase in ("all", "decode"):
        for name, prompt in (
            ("code-greedy", CODE_PROMPT),
            ("prose-greedy", PROSE_PROMPT),
            ("reasoning-greedy", REASON_PROMPT),
        ):
            # Expert-cache residency settles over the first few requests; those
            # are recorded but excluded from the warm median and reported
            # separately as the cold first pass.
            for i in range(args.warmup + args.repeats):
                rec = decode_record(name, prompt, args.decode_tokens, 0.0)
                rec["repeat"] = i
                rec["phase"] = "warmup" if i < args.warmup else "measured"
                records.append(rec)
                print(json.dumps({k: rec[k] for k in ("name", "repeat", "decode_tok_s", "draft_acceptance_pct")}), flush=True)

    if args.phase in ("all", "cache"):
        records.append(cache_record())
        print(json.dumps(records[-1]), flush=True)

    if args.phase in ("all", "agent"):
        records.append(agent_record(args.agent_turns))
        print(json.dumps(records[-1]), flush=True)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    os.makedirs(args.out, exist_ok=True)
    payload = {
        "provenance": provenance(args.tag),
        "measurement": {
            "phase": args.phase,
            "decode_tokens": args.decode_tokens,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "prefill_repeats": args.prefill_repeats,
            "prefill_warmup": args.prefill_warmup,
            "prefill_samples_per_size": args.prefill_repeats,
            "agent_turns": args.agent_turns,
            "sampling": {"temperature": 0.0, "top_p": 1.0},
            "thinking": "disabled",
            "cache_busting": "unique UUID prefix per prefill request",
        },
        "records": records,
    }
    # Summaries are computed from the records, never hand-entered.
    summary = {}
    def numeric(values):
        return [v for v in values if isinstance(v, (int, float))]

    for name in ("code-greedy", "prose-greedy", "reasoning-greedy"):
        warm = numeric(r["decode_tok_s"] for r in records
                       if r.get("workload") == "decode" and r["name"] == name
                       and r.get("phase") == "measured")
        cold = numeric(r["decode_tok_s"] for r in records
                       if r.get("workload") == "decode" and r["name"] == name
                       and r.get("phase") == "warmup")
        if warm:
            summary[name] = {
                "warm_median_tok_s": statistics.median(warm),
                "warm_min_tok_s": min(warm),
                "warm_max_tok_s": max(warm),
                "warm_n": len(warm),
                "cold_first_tok_s": cold[0] if cold else None,
            }
    pre_records = [r for r in records
                   if r.get("workload") == "prefill"
                   and r.get("phase", "measured") == "measured"]
    pre = numeric(r["prefill_tok_s"] for r in pre_records)
    if pre:
        summary["prefill"] = {"values": pre,
                              "median_tok_s": statistics.median(pre),
                              "min_tok_s": min(pre), "max_tok_s": max(pre),
                              "n": len(pre), "by_size": {}}
        sizes = sorted({r.get("requested_tokens") for r in pre_records
                        if isinstance(r.get("requested_tokens"), int)})
        for size in sizes:
            vals = numeric(r["prefill_tok_s"] for r in pre_records
                           if r.get("requested_tokens") == size)
            if vals:
                summary["prefill"]["by_size"][str(size)] = {
                    "values": vals, "n": len(vals),
                    "median_tok_s": statistics.median(vals),
                    "min_tok_s": min(vals), "max_tok_s": max(vals),
                }
    payload["summary"] = summary
    path = os.path.join(args.out, f"{stamp}-{args.tag}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"campaign: {path}")

    csv_path = os.path.join(args.out, "index.csv")
    fields = [
        "tag", "timestamp", "git_commit", "workload", "name", "prompt_tokens",
        "generated_tokens", "ttft_s", "total_s", "decode_tok_s", "prefill_tok_s",
        "cached_tokens", "draft_tokens", "draft_tokens_accepted",
        "draft_acceptance_pct", "source",
    ]
    new = not os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if new:
            writer.writeheader()
        for rec in records:
            row = {k: rec.get(k, "") for k in fields}
            row["tag"] = args.tag
            row["timestamp"] = payload["provenance"]["timestamp"]
            row["git_commit"] = payload["provenance"]["git_commit"]
            row["source"] = os.path.basename(path)
            writer.writerow(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
