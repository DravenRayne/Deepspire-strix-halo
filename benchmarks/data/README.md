# Benchmark data

Every file here is a raw record produced by `benchmarks/campaign.py` or
`benchmarks/verify_features.py` on the development machine. Nothing is edited
by hand except provenance cleanup (`hostname` rewritten to `<host>` where
machine identity needed removing; measurements are never edited). Each JSON carries a `provenance` block (git commit, engine version,
engine binary SHA-256, model manifest digest, the exact server command line,
kernel, CPU, HIP version) and a `measurement` block (phase, warm-up count,
repeats, sampling, thinking mode).

`index.csv` is an append-only index of the tracked records in this directory;
the JSON files are the source of truth. Session 1–13 exploratory optimization
records were archived locally and are not tracked. The current default-lane
headline suite is the v0.8.0 default EXL3 frozen suite below; the Session 14
frozen suite is retained as the opt-in IQ2_XXS GGUF fallback baseline and S9b
as the matched-cache paired comparison.

## Which file answers which question

| file | tag | phase | authoritative for |
| --- | --- | --- | --- |
| `20261215-031633-v0.1-baseline-warm.json` | `v0.1-baseline-warm` | decode | V0.1 warm greedy decode |
| `20261215-031146-v0.2-dspark-off-warm.json` | `v0.2-dspark-off-warm` | decode | V0.2 without DSpark, warm greedy decode |
| `20261215-032046-v0.2-dspark-on-warm.json` | `v0.2-dspark-on-warm` | decode | V0.2 with DSpark, warm greedy decode |
| `20261215-032222-v0.2-dspark-on-prefill.json` | `v0.2-dspark-on-prefill` | prefill | V0.2 fresh prefill at 8K/16K/32K |
| `20261215-032516-v0.1-baseline-prefill.json` | `v0.1-baseline-prefill` | prefill | V0.1 fresh prefill at 8K/16K/32K |
| `20261215-030900-v0.2-dspark-off.json` | `v0.2-dspark-off` | all | V0.2 without DSpark: prefill records only (its decode records were taken after a 32K prefill and are superseded by the `-warm` file) |
| `20261215-032115-v0.2-dspark-on-agent.json` | `v0.2-dspark-on-agent` | agent | 4-turn growing-chat agent workload |
| `20261215-032542-v0.1-baseline-agent.json` | `v0.1-baseline-agent` | agent | same agent workload on V0.1 |
| `20261215-032054-v0.2-dspark-on-session.json` | `v0.2-dspark-on-session` | cache | prompt-cache cold/warm restore |
| `features.json` | - | features | the capability verification matrix |
| `20261215-025726-v0.2-dspark-on.json`, `20261215-030013-v0.2-dspark-on.json` | `v0.2-dspark-on` | calibration | nothing: superseded calibration runs from before the phase split. They interleaved prefill and decode in one session, so their decode figures are cold. Kept for completeness, never cited. |

### Deepspire v0.8.0 default EXL3 frozen suite (2026-12-24)

Fresh frozen default-lane records on the unchanged 25-patch v0.7.1 binary
`d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`
(`gufo version 0.43.0-deepriver (b4ffa66…)`) on base `86cfc67` plus the
v0.8.0 default-shift working tree, default `flash` EXL3 profile, served
`Deepspire-V4.1-Flash-EXL3` (aliases `blackriver-deepriver-flash-1214` and
`ds-v4.1-flash-1214`), resolved automatic expert cache 84.84 GiB, disk cache
on, persisted/blended hotness, no construct block. Greedy protocol in
`docs/BENCHMARKING.md` §0 / `README.md` §5; report
`reports/0031-v0.8-default-exl3-frozen-benchmark.md`.

| file | tag | authoritative for |
| --- | --- | --- |
| `20261224-161513-v0.8-default-exl3-cold-first-prefill.json` | `v0.8-default-exl3-cold-first-prefill` | cold first 8,192-token request after `/ready` |
| `20261224-161711-v0.8-default-exl3-decode.json` | `v0.8-default-exl3-decode` | warm greedy decode code/prose/reasoning (2 warm-up + 6 measured × 128 tokens; medians, ranges, acceptance, TTFT, hashes) |
| `20261224-161759-v0.8-default-exl3-prefill.json` | `v0.8-default-exl3-prefill` | warm fresh prefill at 4,096 / 8,192 / 16,384 / 32,768 requested tokens (one sample/size, unique prompt, cached=0) |
| `20261224-161805-v0.8-default-exl3-cache.json` | `v0.8-default-exl3-cache` | prompt-cache restore (`repeat-4k`, 4,127 tokens) |
| `20261224-161820-v0.8-default-exl3-agent.json` | `v0.8-default-exl3-agent` | 4-turn growing agent chat probe |
| `20261224-161842-v0.8-default-exl3-summary.json` | summary | consolidated provenance/config/load/decode/prefill/cache/agent aggregates and validation |

All 31 rows were appended to `index.csv`; every raw record has server-bound
`run_manifest` provenance (`provenance_complete=true`).

### Session 14 frozen greedy records — opt-in IQ2_XXS GGUF fallback baseline (2026-12-22)

These are the retained **opt-in IQ2_XXS GGUF fallback baseline** records (they
were the default lane before v0.8.0) for the 14-patch clean build
`fa06c444736f1df9a7754472fa5ef8491036d1a7ae2cc04e00961ffb62b01d87`
(`gufo version 0.43.0-deepriver (b4ffa66…)`); the Session 15 release rebuild of
the same source is `9298d82045dd119f9048e3c0a68c2bfac4fdfe2fefe4f87002fd4641095ee730`
and reproduced the same greedy output hashes in smoke. Fixed hotness snapshot
`1893020f…`, greedy protocol in `docs/BENCHMARKING.md` §0 / `README.md` §5:

| file | tag | authoritative for |
| --- | --- | --- |
| `20261222-120645-s14-frozen-decode.json` | `s14-frozen-decode` | warm greedy decode code/prose/reasoning (2 warm-up + 6 measured × 128 tokens; medians, ranges, acceptance, TTFT, text hashes) |
| `20261222-120727-s14-frozen-prefill.json` | `s14-frozen-prefill` | warm fresh prefill at 4,096 / 8,192 / 16,384 / 32,768 requested tokens (unique prompt, cached=0) |
| `20261222-120503-s14-cold-first-prefill.json` | `s14-cold-first-prefill` | cold first request after `/ready` (fresh 8,192-token prompt) |
| `20261222-120732-s14-frozen-cache.json` | `s14-frozen-cache` | prompt-cache restore (`repeat-4k`, 4,518 tokens) |
| `20261222-120740-s14-frozen-agent.json` | `s14-frozen-agent` | 4-turn growing agent chat probe |
| `20261222-120356-s14-fresh-install-probe.json` | `s14-fresh-install-probe` | fresh install without hotness sidecar: first and warm greedy decode (DR-01 behavior) |
| `20261222-120430-s14-sidecar-restart-probe.json` | `s14-sidecar-restart-probe` | restart with the sidecar saved by that fresh smoke: first greedy decode |
| `20261222-120845-s14-frozen-summary.json` | summary | consolidated protocol, env flags, load/seed, fresh-install/sidecar ratios and validation record |

All 46 new rows were appended to `index.csv`; the raw campaign JSONs are
produced by `benchmarks/campaign.py`, and the two probe JSONs by the Session 14
probe script using the same prompts and greedy protocol.

### Session 9 EXL3 frozen evaluation records (2026-12-23)

Measured on clean commit `049fa68f6fcff420319aa01396861bd661c45acd`
(`v0.6.2-14-g049fa68`) with the same binary for both lanes (speed lanes used
different expert-cache budgets; see the S9 report and the limitations note
below):
`20261223-195459-s9-exl3-cold-first-prefill.json`,
`...-195737-s9-exl3-prefill.json`,
`...-195859-s9-exl3-decode-dspark.json`,
`...-195905-s9-exl3-cache.json`,
`...-195917-s9-exl3-agent.json`,
`...-200232-s9-exl3-decode-nodspark.json`,
`...-200432-s9-exl3-bf16-decode.json`,
`...-200445-s9-exl3-bf16-prefill-16k.json`,
`...-200602-s9-iq2-cold-first-prefill.json`,
`...-200817-s9-iq2-prefill.json`,
`...-200940-s9-iq2-decode-dspark.json`,
`...-200945-s9-iq2-cache.json`,
`...-201000-s9-iq2-agent.json`,
`...-201316-s9-iq2-decode-nodspark.json` (155 rows in `index.csv`). The
frozen quality panel is in `benchmarks/quality/panel/`; condensed reports:

| file | authoritative for |
| --- | --- |
| `20261223-201500-s9-summary.json` | all speed/quality metrics and log extracts |
| `20261223-201500-s9-quality-report.json` / `.txt` | 32-document held-out panel NLL/PPL, KL/top-1 vs IQ2_XXS, K slices |
| `20261223-201500-s9-quality-bf16-vs-fp32.json` / `.txt` | BF16-toggle A/B delta and determinism |
| `reports/0029-exl3-session9-evaluation.md` | full S9 report and keep/shelve decision (`KEEP` for S10 opt-in profile) |

Raw logits (~12.6 GiB) are retained locally outside this tracked tree (lab
workspace, not in the repository). S9 provenance/measurement limitations
(documented in the report, not repaired by editing raw records): the raw
records omit launcher-only `DS41_DS_EXPERT_TOPP` / `DS41_DS_EXPERT_MIN_K`, were
not bound to the selected server environment/executable, and the speed lanes
used differing `--expert-cache-bytes` (EXL3 86.81 GiB vs IQ2_XXS 91.20 GiB
DSpark-on). The tracked quality JSONs also lack per-lane commit/binary/model/
sidecar/env/probe provenance. New campaigns emit `run_manifest` and capture
server-only provenance. The matched-cache paired rerun is recorded under S9b
below (`reports/0030-exl3-matched-cache-speed.md`); it supersedes only the
historical speed-cache-budget caveat. The lane shipped as opt-in **v0.7.0**
(`flash-exl3` / `--exl3-expert-sidecar` / `EXL3_EXPERT_SIDECAR`); see
`docs/EXL3-PORT.md` §16 and
`docs/2026-12-23-deepriver-session-s10-exl3-release.md`.

### Session 9b matched-cache paired speed rerun (2026-12-24)

Measured on sanitized commit `e91c5beaf601025195f004b92b05955a1b732a67`
(`v0.7.1-1-ge91c5be`) with the v0.7.1 release binary SHA-256
`d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`.
Both lanes used the same explicit `--expert-cache-bytes 85899345920`
(80.00 GiB) and common server environment, with fresh server processes per
lane and DSpark arm, `CACHE_DISK=off`, `DS41_EXPERT_HOTNESS=0`, and
server-bound `run_manifest` (`provenance_complete=true`, selected server
cmdline/env/executable hash, sidecar hashes and artifact hashes) in every
record. 12 raw files (`benchmarks/data/20261224-*-s9b-*.json`; 130 rows
appended to `index.csv`):

| file | authoritative for |
| --- | --- |
| `20261224-103114-s9b-summary.json` | paired aggregates, cache-budget equality, provenance/env checks, sanitized log extracts and determinism note |
| raw `20261224-*-s9b-*.json` | one record per campaign phase/lane/arm with full `run_manifest` and raw per-request records |
| `reports/0030-exl3-matched-cache-speed.md` | full matched-cache protocol, tables and interpretation |

Key result: at matched 80.00 GiB cache EXL3 was 5.2–9.7% slower than IQ2_XXS
on DSpark-on decode, 8.3–9.4% slower on DSpark-off decode and 10.6–23.9%
slower on fresh prefill; it still clears the speed gates. This supersedes only
the historical S9 speed-cache-budget caveat, not the S9 quality-panel or
provenance caveats. Caveat: EXL3 DSpark-on prose produced four distinct greedy
text hashes across the six measured runs (all other arms deterministic); see
report 0030 §2/§5.

### Session 15 release-build smoke records (2026-12-22, v0.6.0)

| file | authoritative for |
| --- | --- |
| `20261222-123947-s15-fresh-install-probe.json` | release rebuild fresh-install (no sidecar) first + warm greedy decode; 83.0% / 89.3% / 86.5% of warm |
| `20261222-124035-s15-sidecar-restart-probe.json` | restart with the sidecar saved by that smoke; first greedy requests 94.3% / 99.6% / 93.5% of fresh warm, identical greedy hashes |
| `20261222-124035-s15-release-smoke.json` | `/health`, `/ready`, `/v1/models`, `/slots`, greedy chat, prompt-cache restore (2,506/2,506 cached), sampled request (secondary, DR-02) |

The two decode probes appended 15 rows to `index.csv`. These records were
produced by the Session 15 probe/smoke scripts on release binary
`9298d82045dd119f9048e3c0a68c2bfac4fdfe2fefe4f87002fd4641095ee730`.

### v0.5 migration records (2026-12-18)

| file | answers |
| --- | --- |
| `20261218-v05-flash.json`, `20261218-v05-native.json`, `20261218-v05-turbo.json` | final Gufo 0.43.0 candidate profile benchmarks (code/prose/reasoning/ocean128/agent/prefill4096; same flags/85 GiB cache as the v0.4.1 reruns) |
| `20261218-v05-needle-native-{32k,64k,128k-256k,1m}.json` | Native long-context single-fact retrieval (depths 0.1/0.5/0.9 where noted) |
| `20261218-v05-cache-restore-native.json` | Native 32K prompt disk-cache restoration before and after server restart |
| `20261218-v05-long-agent-native.json` | Native 256K 4-turn agent workload over a 32K shared document |
| `20261218-v05-spec-equivalence-native.json` | Native + LoRA greedy speculative vs serial equivalence (4 prompts, byte-identical) |
| `20261218-v05-features-{flash,native-lora,turbo,high-uncensored}.json` | v0.5 capability feature suites (Turbo 9/10 tool-format limitation) |
| `20261218-pr12-construct-hook.json` | PR #12 DEEPRIVER_CONSTRUCT validation summary (thinking on/off, tools, vision, cache isolation, failure modes) |

## Protocol

- Decode: 2 warm-up runs discarded, then 6 measured runs, 128 generated
  tokens, `temperature: 0`, `thinking: {"type": "disabled"}`, one prompt per
  workload (code, prose, arithmetic reasoning).
- Prefill: one request per size, a unique UUID prefix in the prompt so the
  request is a guaranteed cache miss, `cache_prompt: false`, one output token.
- Agent: four turns of a growing transcript, 96 tokens per turn, greedy.
- Warm decode figures are medians of the six measured runs; the cold first
  request of each workload is reported separately.

Why the warm-up exists: the expert cache starts empty on every process start
and converges on the workload's routing distribution over the first several
requests. Reporting the first request as "the" decode rate would understate
steady state by 20-35% depending on the workload; reporting only the warm
median would hide the cold cost a user actually sees. Both are published.

## Reproducing

```sh
./start.sh --yes --wait          # or --config config/deepriver.local.env
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model ds-v4.1-flash-1214 --tag my-run --phase decode --repeats 6 --warmup 2
python3 benchmarks/verify_features.py --json-out benchmarks/data/features.json
```

For the 2026-12-22 fork release protocol and exact environment, use
`docs/BENCHMARKING.md` §0; `--base`/`--model` select the lab port/model id.

The machine is otherwise idle: no ComfyUI, no other GPU workload. Within one
session the spread across the six measured runs is small (see `warm_min_tok_s`
and `warm_max_tok_s` in each record). Across sessions it is larger, because
expert-cache residency and host memory pressure differ; compare only records
taken with this protocol and treat cross-session differences under about 10%
as noise.
