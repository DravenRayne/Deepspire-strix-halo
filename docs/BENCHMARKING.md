# Benchmarking

> **Current fork benchmarks (v0.8.0, 2026-12-24).** The default EXL3 lane's
> frozen greedy results are in §0.1 below and in `README.md` §5. §0.2 retains
> the Session 14 frozen suite as the opt-in **IQ2_XXS GGUF fallback baseline**;
> the S9b matched-cache paired comparison is report 0030. The v0.5 note and the
> v0.2/v0.3 material that follow are historical upstream protocol/records, not
> current fork headline numbers.

## 0. Deepspire fork frozen greedy benchmarks

### 0.1 Default EXL3 lane frozen suite (v0.8.0, 2026-12-24)

**Protocol.** `temperature: 0`, `top_p: 1.0`, thinking disabled, fixed prompts
in `benchmarks/campaign.py`, **128 generated tokens**; decode uses 2 warm-up
runs discarded + **6 measured** runs per workload (median, min–max); fresh
prefill uses a unique UUID prefix and `cache_prompt: false` (cached tokens must
be 0), one warm sample per size; one cold-first request after `/ready`; prompt
cache `repeat-4k`; 4-turn growing agent. Measured on base commit `86cfc67`
plus the v0.8.0 default-shift working tree with the unchanged 25-patch binary
`d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`
(`gufo version 0.43.0-deepriver (b4ffa663…)`), server `127.0.0.1:13305`,
default `flash` EXL3 profile, served model
`Deepspire-V4.1-Flash-EXL3` (aliases `blackriver-deepriver-flash-1214`,
`ds-v4.1-flash-1214`).

**Environment.** `EXL3_EXPERT_SIDECAR` resolved to the Mia 1.55 bpw sidecar
(`sidecar_id=59d408df…`, 98.72 GiB / 15,360 records), raw MicaQuant MRE IQ2_XXS
DSpark enabled, context 1,048,576, one session, `maximum` memory profile,
automatic expert cache resolved to **91,097,635,952 B (84.84 GiB)**, 1 GiB RAM
prompt cache, 32 GiB disk-cache budget enabled, `DS41_WIDE_SPLIT=1`,
`DS41_WIDE_PREFILL_ROWS=9216`, `DS41_DS_EXPERT_TOPP=0.60`,
`DS41_DS_EXPERT_MIN_K=2`, `PREFILL_BATCH=2048`. `DEEPRIVER_CONSTRUCT` was
unset; persisted/blended hotness sidecar was active. Differences from S14 are
the EXL3 lane, 25-patch binary, automatic 84.84 vs explicit 88.79 GiB cache,
no construct block, and one warm prefill sample per size.

**Results (raw records `benchmarks/data/20261224-161513..161820-v0.8-default-exl3-*.json`
and summary `20261224-161842-v0.8-default-exl3-summary.json`, report 0031):**

| Workload | Median tok/s | Min–max | Acceptance | Median TTFT | Cold first tok/s | Text hashes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| code-greedy | **52.24** | 49.82–53.09 | 86.5% | 1.7 ms | 33.17 | 1 |
| prose-greedy | **27.86** | 26.63–27.95 | 53.3% | 1.6 ms | 22.07 | **2** |
| reasoning-greedy | **48.45** | 47.87–48.63 | 80.8% | 1.9 ms | 41.11 | 1 |

Greedy prose produced two distinct text hashes across six measured runs
(code/reasoning deterministic), consistent with the DR-18 S9b EXL3 DSpark-on
prose nondeterminism caveat.

| Fresh prefill (unique prompt, cached=0) | Actual prompt tokens | TTFT | Prefill tok/s |
| --- | ---: | ---: | ---: |
| Cold first request after `/ready`, requested 8,192 | 8,169 | 9.242 s | **883.91** |
| Warm fresh, requested 4,096 | 4,100 | 4.296 s | **954.40** |
| Warm fresh, requested 8,192 | 8,169 | 6.582 s | **1,241.05** |
| Warm fresh, requested 16,384 | 16,313 | 12.360 s | **1,319.83** |
| Warm fresh, requested 32,768 | 32,598 | 23.864 s | **1,366.01** |

Prompt cache `repeat-4k`: 4,127/4,127 warm cached tokens, 0 prefilled. 4-turn
growing agent: 737 prompt / 349 generated in 14.545 s = 23.99 tok/s overall
(per-turn decode 27.05 / 23.28 / 27.17 / 30.15 tok/s; cached 0/106/220/322).
Load: `load_completed` 22.31 s; seed 11,000 / 12,808 experts from 72.60 GiB in
15.67 s (`map=4.89 s`, `read=10.78 s`); host `MemAvailable` 8,938 MiB at load;
GTT used 103,872/119,883 MiB; final 98.7% route hits, 0.92 MiB read/token,
1.88 ms host wait/token.

**Reproduce** (server already running with the default EXL3 profile above):

```bash
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model Deepspire-V4.1-Flash-EXL3 --tag v0.8-default-exl3-decode --phase decode \
  --repeats 6 --warmup 2
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model Deepspire-V4.1-Flash-EXL3 --tag v0.8-default-exl3-prefill --phase prefill \
  --prompt-tokens 4096,8192,16384,32768 --prefill-repeats 1 --prefill-warmup 0
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model Deepspire-V4.1-Flash-EXL3 --tag v0.8-default-exl3-cache --phase cache
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model Deepspire-V4.1-Flash-EXL3 --tag v0.8-default-exl3-agent --phase agent --agent-turns 4
```

Cold-first prefill is one request on a fresh start:
`--phase prefill --prompt-tokens 8192 --prefill-repeats 1 --prefill-warmup 0`.

**Caveat.** This is a fresh default-config suite, not a paired A/B
replacement. Use report 0030 / `20261224-103114-s9b-summary.json` for matched
80.00 GiB paired EXL3 vs IQ2_XXS deltas (EXL3 −5.2% to −9.7% DSpark-on decode,
−8.3% to −9.4% DSpark-off decode, −10.6% to −23.9% prefill) and DR-18 for the
quality caveats.

### 0.2 Opt-in IQ2_XXS GGUF fallback baseline (Session 14, 2026-12-22; released as v0.6.0)

These are the historical Session 14 frozen records for the IQ2_XXS GGUF lane,
retained unchanged and relabelled as the opt-in `flash-iq2` fallback baseline
after v0.8.0 made EXL3 the default.

**Protocol.** `temperature: 0`, `top_p: 1.0`, thinking disabled, fixed prompts
in `benchmarks/campaign.py`, **128 generated tokens**; decode uses 2 warm-up
runs discarded + **6 measured** runs per workload (median, min–max); fresh
prefill uses a unique UUID prefix and `cache_prompt: false` (cached tokens must
be 0); warm cache with a **fixed hotness-sidecar snapshot**
(sha256 `1893020f8cd67a98e82dd14c5ccd661a017b7bcd570170b8111fa50c3ed2cbe0`),
DSpark on, GPU DPM `auto`. Measured on the Session 14 clean build
`fa06c444736f1df9a7754472fa5ef8491036d1a7ae2cc04e00961ffb62b01d87`
(14 patches, `gufo version 0.43.0-deepriver (b4ffa66…)`); the Session 15
release rebuild of the same source is
`9298d82045dd119f9048e3c0a68c2bfac4fdfe2fefe4f87002fd4641095ee730` and its
smoke matrix reproduced the same greedy output hashes. Pinned model revision
`253fc5128d161f8824a2f3a52f7335dfdf71685f`, at `http://127.0.0.1:13305` with
`SERVED_MODEL_NAME=ds-v4.1-flash-1214`.

**Environment.** `DS41_DS_EXPERT_TOPP=0.60`, `DS41_DS_EXPERT_MIN_K=2`,
`DS41_WIDE_SPLIT=1`, `DS41_WIDE_PREFILL_ROWS=9216`, `DS41_LOOKUP_SHADOWS` at
its default on for greedy, `DSPARK_ENABLED=1`, context 1,048,576, one session,
expert-cache argument `95340676601` (88.79 GiB allocated). The lab deployment
also enables the optional `DEEPRIVER_CONSTRUCT` working-protocol block (~393
prompt tokens); prompt-token counts below are actual counts with it enabled.
The hotness snapshot is a fixed local sidecar passed via
`DS41_EXPERT_HOTNESS=<snapshot copy>` for the frozen restarts.

**Results (this binary/config; the eight frozen raw JSONs are tracked in
`benchmarks/data/` and indexed in `benchmarks/data/index.csv`):**

| Workload | Median tok/s | Min–max | Acceptance | Median TTFT | Cold first tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| code-greedy | 51.62 | 49.81–51.76 | 88.0% | 1.9 ms | 37.96 |
| prose-greedy | 31.60 | 31.17–31.81 | 68.4% | 2.0 ms | 25.70 |
| reasoning-greedy | 44.23 | 42.50–44.98 | 84.1% | 2.2 ms | 35.90 |

Warm TTFT reflects component prompt-cache restore (`cached_tokens` 430/415/431);
the cold-first column is the first warm-up request of each workload in the same
process. Greedy output SHA-256 prefixes are `99f7730d509e…` (code),
`d9f6289a5834…` (prose), `44428c7eb02c…` (reasoning), identical across all
measured runs.

| Fresh prefill (unique prompt, cached=0) | Actual prompt tokens | Prefill tok/s |
| --- | ---: | ---: |
| cold first request after `/ready`, requested 8,192 | 8,563 | 1,249.44 |
| warm fresh, requested 4,096 | 4,490 | 1,172.94 |
| warm fresh, requested 8,192 | 8,557 | 1,326.37 |
| warm fresh, requested 16,384 | 16,701 | 1,558.01 |
| warm fresh, requested 32,768 | 32,982 | 1,594.13 |

Prompt cache `repeat-4k`: 4,518/4,518 warm cached tokens, 0 prefilled. 4-turn
growing agent: 1,998 prompt tokens / 143 generated in 7.95 s = 17.98 tok/s
overall (per-turn decode 27.34/30.07/24.13/23.03 tok/s; cached 0/450/510/562).

Load/seed on the frozen restart: `load_completed` 16.62 s; 11,234 of 11,254
experts from 88.60 GiB in 14.25 s (`map=1.05 s`, `read=13.20 s`); host
`MemAvailable` 11,135 MiB at load, ~11.2 GiB after the suite; GTT used
105,152/119,883 MiB; expert cache 88.79 GiB allocated; wide-prefill maps
0.85–2.23 GB transient with `released_bytes=0` and zero cache releases.

**Reproduce** (start the server with the environment above first):

```bash
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model ds-v4.1-flash-1214 --tag s14-frozen-decode --phase decode \
  --repeats 6 --warmup 2 --decode-tokens 128
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model ds-v4.1-flash-1214 --tag s14-frozen-prefill --phase prefill \
  --prompt-tokens 4096,8192,16384,32768
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model ds-v4.1-flash-1214 --tag s14-frozen-cache --phase cache
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model ds-v4.1-flash-1214 --tag s14-frozen-agent --phase agent --agent-turns 4
```

**Raw records:** `benchmarks/data/20261222-120645-s14-frozen-decode.json`,
`20261222-120727-s14-frozen-prefill.json`,
`20261222-120503-s14-cold-first-prefill.json`,
`20261222-120732-s14-frozen-cache.json`,
`20261222-120740-s14-frozen-agent.json`,
`20261222-120356-s14-fresh-install-probe.json`,
`20261222-120430-s14-sidecar-restart-probe.json`,
`20261222-120845-s14-frozen-summary.json`; appended rows in
`benchmarks/data/index.csv`. Fresh-install smoke without sidecar measured first
requests at 83.1% / 88.6% / 86.1% of warm; restart with the saved sidecar
measured 95.0% / 98.1% / 94.5% of warm with byte-identical greedy output.

---

> **v0.5 note (historical upstream).** The v0.5 migration used the same `benchmarks/profile_bench.py` workload set as the v0.4.1 comparison runs (code/prose/reasoning/ocean/agent/prefill at 32K context, greedy, thinking disabled, 85 GiB explicit expert cache) plus the long-context needle, multi-turn agent and cache-restoration probes recorded in `benchmarks/data/20261218-v05-*.json` and `reports/0028-v05-gufo-043-migration.md`. The v0.2/v0.3 protocol below remains the historical baseline protocol.

How the published numbers were produced, how to reproduce each one, and the
rules that keep them honest.

The harness is `benchmarks/campaign.py` (campaign records) and
`bench/bench.py` (single-mode checks). Neither starts, stops or reconfigures
the server; both refuse to run if it is not answering `/health`. Neither
invents a number: every figure is either timed with `time.perf_counter` around
the HTTP exchange or copied from the server's own `usage` counters.

---

## 1. Protocol

| Item | Value |
| --- | --- |
| Sampling | `temperature: 0` (greedy), `top_p: 1.0` |
| Thinking | disabled (`"thinking": {"type": "disabled"}`) |
| Output length | 128 generated tokens per decode measurement |
| Warm-up | 2 runs discarded before 6 measured runs |
| Repeats | 6 measured runs per decode workload |
| Workloads | code, prose, reasoning (fixed prompts, in the script) |
| Prefill sizes | 8,192 / 16,384 / 32,768 requested tokens |
| Cache busting | a unique UUID prefix per prefill request, plus `cache_prompt: false` |
| Report | median, plus min and max; never a single best run |
| Machine | as recorded in `provenance` (see [HARDWARE.md](HARDWARE.md)) |

Why each choice:

* **Greedy.** Decode throughput depends on draft acceptance, which depends on
  the text. Sampling would add variance that is not the thing being measured.
  Greedy also makes two runs comparable byte for byte.
* **Thinking disabled.** Reasoning tokens are generated tokens; leaving
  thinking on makes the effective workload different per prompt.
* **Fixed output length.** A run that stops early has a different amount of
  per-token work in its average.
* **Fixed prompts.** "code", "prose" and "reasoning" are the three constants at
  the top of `campaign.py`. Changing them changes the acceptance rate and
  therefore the throughput.
* **Unique prompt per prefill request.** Without it, a repeat is a cache restore
  and the number is a restore latency, not prefill.

---

## 2. Why warm-up matters

Decode throughput here is dominated by whether the routed experts for the
current text are resident. The cache holds 89.3 GiB of a 123.00 GiB expert set.
The first requests after a load, or after a long prefill, run while the cache
is settling.

Measured, same prompt, same binary:

| Workload | Cold first request | Warm median |
| --- | ---: | ---: |
| code, V0.2 with DSpark | 22.45 | 34.06 |
| prose, V0.2 with DSpark | 15.26 | 21.62 |
| reasoning, V0.2 with DSpark | 23.52 | 31.65 |
| code, V0.2 without DSpark | 18.99 | 19.75 |
| code, V0.1 | 14.90 | 19.07 |

The cold figures are not noise and they are not a bug: they are the same
machine doing more I/O. Reporting them as "decode throughput" without saying
which one it is would misrepresent the system by up to 2x. On the current lab
fork the persisted routing-hotness sidecar (`patches/zzzzzz-local-deepriver-hotness.patch`)
brings the first requests after a controlled restart within ~1–2% of warm
decode (2026-12-21: code 55.62 vs 55.78, prose 29.82 vs 30.20, reasoning
39.91 vs 39.54 tok/s); without the sidecar the cold-first-request caution below
still applies.

Consequences for any measurement:

1. Discard warm-up runs unless you are explicitly measuring cold behaviour.
2. Do not compare a warm number from one build with a cold number from another.
3. A long prefill on a settled server does not cause a decode cliff; the
   55–75% ramp is a process-start cache-settling effect and is mitigated in
   the lab fork by the persisted hotness sidecar.
4. Record the phase (`warmup` or `measured`) with every record. The campaign
   does this per record, and the summary separates `cold_first_tok_s` from the
   warm median.

---

## 3. Reproducing every published number

All commands assume the server is already running with the configuration being
measured, and `cd /opt/deepriver`.

### 3.1 Warm decode (the main table)

```sh
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase decode
```

Produces `benchmarks/data/<stamp>-v0.2-dspark-on.json` and appends to
`index.csv`. The `summary` block holds `warm_median_tok_s`, `warm_min_tok_s`,
`warm_max_tok_s`, `warm_n` and `cold_first_tok_s` per workload.

To reproduce the "no DSpark" column, restart with `DSPARK_ENABLED=0` and use a
different tag:

```sh
python3 benchmarks/campaign.py --tag v0.2-dspark-off --phase decode
```

To reproduce the V0.1 column, run the V0.1 binary
(`artifacts/v0.1/gufo`), which is the same engine with only patch 0001:

```sh
python3 benchmarks/campaign.py --tag v0.1-baseline-warm --phase decode
```

### 3.2 Cold first request

The `warmup` records are kept precisely so the cold number is reproducible
without a separate mode:

```sh
python3 - <<'PY'
import json, glob
for path in sorted(glob.glob("benchmarks/data/*-v0.2-dspark-on.json")):
    d = json.load(open(path))
    for name, s in d.get("summary", {}).items():
        if isinstance(s, dict) and "cold_first_tok_s" in s:
            print(name, "cold", round(s["cold_first_tok_s"] or 0, 2),
                  "warm", round(s["warm_median_tok_s"], 2))
PY
```

### 3.3 Fresh prefill

```sh
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase prefill \
  --prompt-tokens 8192,16384,32768
```

Each record reports `requested_tokens`, the actual `prompt_tokens` and
`prefill_tok_s = prompt_tokens / ttft_s`, with `cached_tokens` expected to be 0.

V0.1 has no campaign prefill record. Its only prefill evidence is
`artifacts/v0.1/deepriver-baseline.log` and the aggregate line in
`artifacts/v0.1/stats-after.txt`, which uses a different protocol and is not
comparable with the table in section 4.

### 3.4 Prompt cache

```sh
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase cache
```

Sends a 4,132-token prompt twice (`cache_record`) and reports
`cold_prefill_tokens`, `warm_cached_tokens` and `warm_prefill_tokens`.

### 3.5 Agentic transcript

```sh
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase agent --agent-turns 4
```

A system prompt plus a growing transcript, 96 generated tokens per turn. The
record carries `per_turn` entries with `prompt_tokens`, `cached_tokens`,
`generated_tokens`, `turn_s` and `decode_tok_s`, plus `agent_tok_s` for the
whole loop.

### 3.6 Greedy equality between DSpark and non-DSpark

Not a property the summary reports, and it needs two launches of the same
binary. Run the decode phase twice with different tags:

```sh
python3 benchmarks/campaign.py --tag greedy-dspark --phase decode      # DSPARK_ENABLED=1
# restart with DSPARK_ENABLED=0, then:
python3 benchmarks/campaign.py --tag greedy-nodspark --phase decode
```

Each measured record carries `text_sha256` (content only), `reasoning_sha256`
(reasoning content) and `output_sha256` (both fields in a structured
representation, added in the v0.6.1 bugfix). Compare `output_sha256` per
workload name so changes confined to reasoning are not missed; older records
predating `output_sha256` carry only `text_sha256`. The comparison script is in
[VALIDATION.md](VALIDATION.md) section 6.

The published evidence is the pair
`artifacts/v0.2/dspark-greedy-correct.json` and
`artifacts/v0.2/nodspark-greedy.json`: ad-hoc captures keyed by workload with
`prompt`, `content`, `usage` and `wall_s`, taken outside the campaign harness.
Their `content` fields match per workload.

### 3.7 Sampled behaviour

`bench/bench.py` always sends `temperature: 0`, so it cannot reproduce this. Send
the request yourself with sampling enabled:

```python
import json, urllib.request
body = {"model": "blackriver-deepriver-flash-1214",
        "messages": [{"role": "user", "content": "Describe the sea at dawn in one paragraph."}],
        "temperature": 0.8, "seed": 42, "max_tokens": 128}
req = urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions",
                             data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req))["choices"][0]["message"]["content"])
```

Run it once with `DSPARK_ENABLED=1` and once with `DSPARK_ENABLED=0`, same seed
and temperature. The recorded artifacts (`artifacts/v0.2/dspark-sampled.json`,
`artifacts/v0.2/nodspark-sampled.json`) are ad-hoc
`prompt`/`content`/`usage`/`wall_s` records of exactly that comparison at
temperature 0.8 with seed 42, captured outside the campaign harness.

Observed: the text differs between the two configurations. That is **not**
evidence of distributional equivalence and must not be reported as such. See
[KNOWN_ISSUES.md](KNOWN_ISSUES.md) DR-02.

### 3.8 Load, seed and expert-cache behaviour

Not measured by the campaign; read the server log.

```sh
grep 'load_completed'  logs/deepriver.log
grep 'expert seed'     logs/deepriver.log
grep 'Engram table in shard' logs/deepriver.log
grep 'wide_prefill'    logs/deepriver.log
grep 'expert cache total' logs/deepriver.log
tools/stats.py --from-log logs/deepriver.log
```

These produce the load elapsed time, the seed line, the wide-prefill
`map_ms`, and the only expert-cache summary the engine writes (at close).

### 3.9 Engram I/O

```sh
DS41_ENGRAM_STATS=1 ./start.sh --yes --wait
python3 benchmarks/campaign.py --tag v0.2-dspark-on --phase prefill \
  --prompt-tokens 16384
grep 'Engram' logs/deepriver.log
```

### 3.10 Live rates

```sh
tools/stats.py
tools/stats.py --watch 10
```

Aggregate prefill/decode rates, TTFT, inter-token latency, prefix-cache hit
rate, and GTT/host memory. These are windowed counters, not a benchmark: do not
mix a `stats.py` rate with a campaign median in the same table.

---

### 3.11 Profile benchmark and Turbo quality comparison (v0.4)

`benchmarks/profile_bench.py` runs one identical workload set against a
running profile: warm-up, three greedy 128-token decode prompts (code, prose,
reasoning, one warm-up plus three measured runs each), the ocean-128 prompt
used for the legacy Turbo evaluation, a four-turn growing agent chat (96 tokens
per turn), and a cold 4,096-token unique prefill. It records the server's own
`usage` counters (including draft tokens/accepted), text hashes and timings.

```sh
./start.sh --yes --wait --profile flash --context 32768
python3 benchmarks/profile_bench.py --model DeepRiver-V4.1-Flash --name flash \
  --out benchmarks/data/campaign-v-flash.json
./stop.sh
./start.sh --yes --wait --profile native --context 32768
python3 benchmarks/profile_bench.py --model DeepRiver-V4.1-Flash-Native --name native \
  --out benchmarks/data/campaign-v-native.json
./stop.sh
./start.sh --yes --wait --profile turbo --context 32768
python3 benchmarks/profile_bench.py --model DeepRiver-V4.1-Flash-Turbo --name turbo \
  --out benchmarks/data/campaign-v-turbo.json
./stop.sh
```

Teacher-forced quality uses `ds41_load_probe --decode IDS --batch --out DIR`
followed by `build/src/tools/models/deepseek41flash/compare_logits.py IDS
REF_DIR RUN_DIR...`; the v0.4 comparison uses the 320-token held-out set
`artifacts/v0.4-turbo/logits-compare-campaign-v.txt` with Native as reference
and Flash/High/Turbo as runs. Greedy executed coding tasks use
`benchmarks/turbo_eval.py --model <served-name> --out <json>`.

## 4. Published numbers and their source

| Claim | Source file |
| --- | --- |
| V0.2 warm decode (DSpark, no DSpark) | `benchmarks/data/*-v0.2-dspark-on.json`, `*-v0.2-dspark-off.json` |
| V0.1 warm decode | `benchmarks/data/20261215-031633-v0.1-baseline-warm.json` |
| Cold first request | the same files, `warmup` records |
| Fresh prefill | `benchmarks/data/20261215-032222-v0.2-dspark-on-prefill.json`, `*-v0.2-dspark-off.json` |
| Prompt-cache restore | `benchmarks/data/*-v0.2-dspark-on*.json` (`prompt-cache` record) |
| Agentic transcript | `benchmarks/data/20261215-032115-v0.2-dspark-on-agent.json` |
| Greedy equality | `artifacts/v0.2/dspark-greedy-correct.json`, `artifacts/v0.2/nodspark-greedy.json` |
| Sampled behaviour | `artifacts/v0.2/dspark-sampled.json`, `artifacts/v0.2/nodspark-sampled.json` |
| Engram I/O | server log of the instrumented run; `artifacts/v0.2-prefill32k-engram.json` for the request |
| Wide-prefill map latency | server log lines `event=wide_prefill_acquire` |
| Load and seed | server log lines `load_completed`, `expert seed` |
| Vision | `artifacts/v0.2-vision.json` |

Values as published:

| Workload | V0.1 | V0.2 no DSpark | V0.2 DSpark |
| --- | --- | --- | --- |
| code | 19.07 (16.997–19.157) | 19.75 (19.559–20.062) | 34.06 (28.115–34.146) |
| prose | 18.96 (18.858–19.198) | 19.69 (19.481–19.779) | 21.62 (21.077–21.765) |
| reasoning | 18.58 (18.516–18.669) | 19.42 (19.347–19.538) | 31.65 (30.916–31.823) |

(tokens/s, median of 6 measured runs, minimum–maximum in parentheses.)

Acceptance, greedy: code 89–96%, reasoning 79–87%, prose 44–61%.

---

## 5. Record schema

One JSON file per campaign run:

```jsonc
{
  "provenance": {
    "tag": "v0.2-dspark-on",
    "timestamp": "2026-12-15T03:02:22+0000",
    "git_commit": "<40 hex>",
    "git_describe": "<tag>-<n>-g<sha>[-dirty]",
    "engine_version": ["gufo version 0.43.0-deepriver (b4ffa66…)"],
    "engine_binary_sha256": "<64 hex of the selected server executable>",
    "engine_binary_source": "server_process|local_bin",
    "model_manifest_sha256": "<64 hex of config/model-manifest.json>",
    "patches_sha256sums_sha256": "<64 hex>",
    "patched_tree_manifest_sha256": "<64 hex>",
    "build_info_sha256": "<64 hex>",
    "sidecar_id": "<sidecar id | null>",
    "exl3_sidecar_configured": true,
    "environment": {"DS41_...": "...", "EXL3_...": "..."},
    "server_cmdline": "<selected server argv, sanitized>",
    "server_pid": 1234,
    "server_executable_sha256": "<64 hex | null>",
    "provenance_complete": true,
    "provenance_errors": [],
    "hostname": "<host>",
    "kernel": "<uname -r>",
    "distribution": "<platform string>",
    "machine": "<uname -m>",
    "cpu": "<model name from /proc/cpuinfo>",
    "hip_version": "<hipconfig --version>"
  },
  "run_manifest": {
    "schema": "deepriver-benchmark-run-manifest-v1",
    "provenance_complete": true,
    "provenance_errors": [],
    "server": {
      "pid": 1234,
      "argv": ["<sanitized argv>"],
      "cmdline": "<sanitized argv joined with shlex>",
      "cmdline_nul_sha256": "<sha256 of /proc/<pid>/cmdline bytes>",
      "environment": {"DS41_...": "..."},
      "environ_nul_sha256": "<sha256 of /proc/<pid>/environ bytes>",
      "executable_path": "<server /proc/<pid>/exe target>",
      "executable_sha256": "<64 hex>"
    },
    "model": {"path": "<sanitized --model path | null>"},
    "sidecar": {"configured": true, "path": "<path>",
                "sidecar_id": "<id>", "current_sha256": "<64 hex>",
                "manifest_json_sha256": "<64 hex>"},
    "artifacts": {"engine_binary_local_sha256": "...", "model_manifest_sha256": "...",
                  "patches_sha256sums_sha256": "...",
                  "patched_tree_manifest_sha256": "...", "build_info_sha256": "..."},
    "preflight": {"path": "run/preflight.json", "sha256": "...", "snapshot": {}},
    "git": {"commit": "<40 hex>", "describe": "<tag>"}
  },
  "measurement": {
    "phase": "all|prefill|decode|agent|cache",
    "decode_tokens": 128,
    "repeats": 6,
    "warmup": 2,
    "agent_turns": 4,
    "sampling": {"temperature": 0.0, "top_p": 1.0},
    "thinking": "disabled",
    "cache_busting": "unique UUID prefix per prefill request"
  },
  "records": [ ... ],
  "summary": { ... }
}
```

`campaign.py` binds provenance to the server that answered `--base-url`:
it selects the `gufo serve llm` process whose `--host`/`--port` match the URL,
reads its NUL-separated `/proc/<pid>/cmdline` and `/proc/<pid>/environ`, and
hashes its executable. Sidecar paths and IDs come only from that server's
command line/environment (never the campaign process environment); if the
server cannot be bound, or a configured sidecar has no readable ID,
`sidecar_id` is `null`, `provenance_complete` is `false`, and
`provenance_errors` says why. The relevant `DS41_*`/`EXL3_*` and model/config
environment variables are recorded under `environment`/`run_manifest`; no
arbitrary secrets are copied.

`server_cmdline`, `hostname` and paths are sanitized (`<host>`, `/home/<user>`,
`/opt/models`) before writing. This documentation uses `/opt/deepriver` and
`<host>` for that reason. Still inspect records before publishing.

### 5.1 Record types

**decode**

| Field | Meaning |
| --- | --- |
| `workload` | `"decode"` |
| `name` | `code-greedy` / `prose-greedy` / `reasoning-greedy` |
| `prompt_tokens` | from `usage.prompt_tokens` |
| `generated_tokens` | from `usage.completion_tokens` |
| `ttft_s` | wall time to the first content or reasoning delta |
| `total_s` | wall time for the whole exchange |
| `decode_tok_s` | `generated_tokens / (total_s - ttft_s)` |
| `reported_tok_s` | `usage.completion_tokens_per_second` (engine-side) |
| `cached_tokens` | `usage.cached_tokens` |
| `draft_tokens`, `draft_tokens_accepted` | DSpark counters |
| `draft_acceptance_pct` | `100 * accepted / drafted`, null when no drafts |
| `effective_tokens_per_round` | `generated / (drafted / 6)`, a rough rounds estimate |
| `sampling` | `{temperature, max_tokens}` |
| `text_sha256`, `text_excerpt` | content identity and a 160-character excerpt |
| `reasoning_sha256`, `reasoning_excerpt` | reasoning-content identity and excerpt |
| `output_sha256` | combined content + reasoning identity (use for equivalence checks) |
| `repeat`, `phase` | run index and `warmup` / `measured` |

**prefill**

`workload`, `name` (`fresh-<n>`), `requested_tokens`, `prompt_tokens`,
`ttft_s`, `total_s`, `prefill_tok_s`, `cached_tokens`.

**agent**

`workload`, `name`, `turns`, `prompt_tokens`, `generated_tokens`, `total_s`,
`agent_tok_s`, `per_turn[]` (each `turn`, `prompt_tokens`, `cached_tokens`,
`generated_tokens`, `turn_s`, `decode_tok_s`).

**prompt-cache**

`workload`, `name` (`repeat-4k`), `prompt_tokens`, `cold_prefill_tokens`,
`warm_cached_tokens`, `warm_prefill_tokens`.

### 5.2 CSV index

`benchmarks/data/index.csv` is append-only, one row per record:

```
tag,timestamp,git_commit,workload,name,prompt_tokens,generated_tokens,ttft_s,
total_s,decode_tok_s,prefill_tok_s,cached_tokens,draft_tokens,
draft_tokens_accepted,draft_acceptance_pct,source
```

`source` is the JSON file name, which is how a CSV row is traced back to its
provenance. Do not edit rows; add a new campaign instead.

---

## 6. Adding a new record

1. Run the campaign against the server you actually want to describe.
2. Choose a tag that states the configuration, not the result: `v0.2-dspark-on`
   is useful, `v0.2-fast` is not.
3. Let the script write the file. Do not hand-edit numbers into it.
4. Inspect before publishing: `campaign.py` rewrites known private paths and
   the hostname to `/opt/models`, `/home/<user>` and `<host>`, and emits a
   `run_manifest`; verify `provenance_complete` is true and no machine or user
   path remains.
5. Append a row to your reporting table with the source file name next to it.
6. If you add a new workload or phase, add it to `campaign.py` and to section
   5.1 here in the same change.

Minimal example of a one-off measurement that is still traceable:

```sh
python3 bench/bench.py --mode decode --max-tokens 256 --runs 3 \
  --label my-config --json-out artifacts/my-config-decode.json
```

`bench/bench.py` writes `config`, `results`, `summary` and `measured_at`, but
not provenance. It is suitable for a smoke test or an A/B check; publish
campaign records when you want a number other people can reproduce.

---

## 7. Rules for reporting results honestly

1. **State the warm or cold state.** A number without it is ambiguous.
2. **Report the median and the range**, with `n`. Never the best run.
3. **Never compare across cache states.** Cold versus warm is up to a 2x
   difference.
4. **Never compare across protocols.** `stats.py` windowed rates, a
   `bench.py` run and a campaign median are three different measurements.
5. **Record the configuration with the number**: context, sessions, profile,
   expert-cache GiB, DSpark on/off, vision on/off, acceptance, engine binary
   sha256, model manifest digest.
6. **Do not extrapolate.** A 128-token code run is not "coding throughput" in
   general, and a repetitive prompt that triggers prompt lookup inflates decode
   through copied n-grams. Prompt-lookup acceptance is counted separately
   (`gufo_spec_lookup_*`) for exactly this reason.
7. **Do not attribute a combined effect to one patch.** DSpark's gain is
   0002 + 0004 together; no per-patch share was isolated.
8. **An empty cell is unmeasured, not zero.** V0.1 prefill, thermal behaviour,
   1M retrieval and sampled equivalence are unmeasured; say so.
9. **Do not publish a hostname, username or absolute home path.** Sanitize
   `provenance` first.
10. **Do not describe sampled speculative decoding as exact.** Greedy equality
    is measured; sampled equivalence is not.

---

## 8. Reporting template

```
build:         gufo 0.43.0-deepriver (b4ffa66…) + patches 0001-0004
binary sha256: <64 hex>
profile/cache: maximum, <n> GiB (<n> % of the 123.00 GiB routed experts)
context:       1048576, sessions 1
DSpark:        on, acceptance <xx.x>% (code/prose/reasoning: <a>/<b>/<c>)
prefill:       <n> tok/s (32,596-token prompt, single fresh pass)
decode warm:   <n> tok/s (median of 6, 128 tokens, TTFT <n> s)
decode cold:   <n> tok/s (first request after load)
cache:         <n> of <n> prompt tokens restored, <n> ms
expert cache:  <n>% route hits, <n> MiB read/token at warm decode
source:        benchmarks/data/<file>.json
```
