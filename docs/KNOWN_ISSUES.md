# Known issues and limitations

Every item here is a real property of this build, measured or directly
observed. Nothing in this list is a placeholder, and nothing is listed as fixed
unless it was. "Tracking" is the local identifier used across this doc set; it
is not a bug number in an external tracker.

Severity: **high** = changes what the server is usable for; **medium** = affects
a workflow or a number; **low** = cosmetic or bounded.

| ID | Issue | Severity | Status |
| --- | --- | --- | --- |
| DR-01 | First requests run below steady state until the expert cache settles on the workload | high | mitigated in fork (persisted hotness), measured |
| DR-02 | Sampled decoding under speculation is not proven distributionally equivalent | high | open, by design |
| DR-03 | Vision verified on one synthetic image only | medium | open, measured |
| DR-04 | One session; no batching | high | open, by design |
| DR-05 | Disk prompt cache writes about 12 MB per short request | low | open, measured |
| DR-06 | Host RAM headroom depends on the memory profile (4 GiB maximum, 12% of RAM workspace) | medium | open, by profile |
| DR-07 | DSpark is useless, and can be slower, on low-acceptance prose | medium | open, measured |
| DR-08 | Long-context retrieval is single-fact only (validated 32K–1M, depth 0.5 at 1M in v0.5) | medium | validated-with-limits |
| DR-09 | First load is SSD-bound (17–18 s on device pages; historical 92–102 s) | low | mitigated in fork, measured |
| DR-10 | Wide prefill maps transient scratch (active aliased bounded layout cap 9216 rows ≈ 2.08 GiB; Session 7 layout 2.65 GiB; old layout cap 4096 ≈ 1.4 GiB; upstream 16K worst case 9.5 GiB) | low | mitigated in fork (aliased bounded wide layout), budgeted |
| DR-11 | Thermal/power measured (Session 9: ~140 W/2.66 GHz initially, ~119 W/2.5–2.6 GHz after ~4.5 min sustained; edge ≤87 °C max, 71–77 °C steady; no edge thermal throttle) | low | measured |
| DR-12 | A second GPU workload collapses the expert cache | medium | open, gated by preflight |
| DR-13 | Custom v0.4 LoRA attention guard | low | **superseded** in v0.5 by upstream request-scoped LoRA |
| DR-14 | Adapter and MXFP8 validation covers a fixed task battery, not a corpus | medium | open, measured |
| DR-15 | Decode throughput varies with cache warmth and draft acceptance | high | open, measured |
| DR-16 | Prefill of a long new prompt is SSD-bound at about 15 MiB of expert reads per token | high | open, measured |
| DR-17 | The launcher must provide the ROCm library path, or session creation fails | high | **fixed** in 0.3.2 |
| DR-18 | Default EXL3 lane is routed-experts only with a narrow/preliminary quality win, ~5–10% slower decode and ~10.6–23.9% slower prefill at matched cache; EXL3 DSpark-on prose greedy hashes were nondeterministic | medium | default with documented caveats; `flash-iq2` is the opt-in faster/lower-quality GGUF fallback; default fails closed without a sidecar |
| DR-19 | GPU/EXL3 integration tests are local asset-gated, not in hosted CI | medium | local validation required; opt-in `gpu-exl3` job |
| DR-21 | Default EXL3 setup needs ~445 GiB peak disk, a ~109 GiB Mia download and sidecar build/verify time | medium | plan ≥500 GiB free; `scripts/setup-models.sh` removes the source pack after verify (~335 GiB steady); use `flash-iq2` (~236 GiB) when disk is tight |
| DR-20 | Historical commit blobs contained pre-review hostname/private model paths; strict history scan failed | medium | **resolved**: history rewritten/sanitized; fork deleted and recreated as standalone repo; old SHAs no longer resolve |

---

## DR-01 — First requests run below steady state until the expert cache settles

**Symptom (without a persisted routing seed).** The first decode requests after
a process start decode at about 55–75% of the warm figures: measured 27.8 tok/s
code, 13.7 tok/s prose and 21.3 tok/s reasoning on the first request of a
session, against 36.0 / 21.2 / 30.3 warm
(`benchmarks/data/20261215-053434-v0.3-baseline.json`). Throughput recovers
within a few requests as the cache settles on the workload.

**Correction.** Earlier revisions of this page, and of the README, blamed a
long prefill. That was wrong. `benchmarks/regression_probe.py` runs ten decodes
immediately after a fresh 32K prefill and measures 35.7–38.4 tok/s with no
recovery ramp; see `reports/v03-investigation.md` §3. The effect is the process
start, not the prefill.

**Impact.** Without the hotness seed the first agent turn of a session is
25–45% slower than the rest. A benchmark that starts measuring immediately
after a load reports a number well below steady state, and two runs can differ
by more than the effect being tested.

**Why.** The cache is seeded at load from the built-in global expert ranking
(11,124 of 15,360 experts, 72%), not from this workload's routing. The first
requests admit the experts the workload actually uses; until that converges,
some routes miss and each miss reads a full expert (≈8.2 MB). At the production
cache size the steady state is 99.5% route hits and 4.2 MiB read per token;
shrinking the cache to 40 GiB takes the same workload to 87–91% hits and
270 MiB per token (`reports/v03-investigation.md` §5).

**Mitigation in this fork.** `patches/zzzzzz-local-deepriver-hotness.patch`
persists live routed `(layer,expert)` counts on graceful stop to a
fingerprint-keyed `<first-shard>.expert-hotness` sidecar and blends them into
the seed ranking on the next start (`DS41_EXPERT_HOTNESS=0` disables it).
Controlled-restart first requests measured code 55.62 / prose 29.82 /
reasoning 39.91 tok/s against warm medians 55.78 / 30.20 / 39.54 (−0.3% /
−1.3% / +0.9%), first-interval reads 4.35 MiB/token instead of 36.86, greedy
output byte-identical. A novel prompt stayed +2.0% with reads 39.8 → 34.0
MiB/token. Session 14 fresh-install smoke (2026-12-22, 14-patch binary, no
sidecar present) measured first greedy requests at code 44.20 / prose 28.45 /
reasoning 38.85 tok/s = 83.1% / 88.6% / 86.1% of warm (53.18 / 32.10 / 45.11);
after the graceful stop wrote the sidecar and the server restarted, first
requests were 50.50 / 31.47 / 42.64 tok/s = 95.0% / 98.1% / 94.5% of warm,
with byte-identical greedy output. Benchmarks should still discard warm-ups
(or report the phase) and report fresh-install/fresh-cache behaviour
separately.

**Tracking.** DR-01. A per-request residency reset (re-seeding after a large
prefill) would change eviction policy and needs its own measurement; it is not
implemented.

---

## DR-02 — Sampled decoding under speculation is not proven distributionally equivalent

**Symptom.** With `temperature > 0`, the same prompt and seed produce different
text with DSpark enabled and disabled. Coherence looks normal in both.

**Impact.** There is no evidence that the sampled distribution under
speculation matches the non-speculative distribution. Greedy output is
byte-identical (that is measured and recorded), but greedy is not sampling.

**Workaround.** For any result that must be reproducible, use `temperature: 0`.
For sampled use, treat the output as sampled from an unverified sampler.

**Status.** Open by design. The RNG streams differ between the two paths, so a
difference is expected and is not itself evidence of a defect; equally, no test
was run that could detect one. Do not describe sampled speculation in this
project as exact or equivalent. A real test needs many seeds plus a divergence
metric, or logit-level comparison.

**Tracking.** DR-02.

---

## DR-03 — Vision verified on one synthetic image only

**Symptom.** The image path accepts a base64 data URL, expands the placeholder
span, uploads the tower on first use (patch 0006) and returns HTTP 200. It was
exercised with one synthetic 64x64 image.

**Impact.** Image understanding quality is unknown. No photograph, no OCR, no
chart, no multi-image request, no comparison against another engine was run.

**Workaround.** None needed to use the feature; treat the output as unvalidated.
Set `VISION_ENABLED=0` if you only need text, which also returns 927 MiB
(1.41 GiB with scratch) to the expert cache.

**Tracking.** DR-03.

---

## DR-04 — One session; no batching

**Symptom.** `--sessions 1`. A second request waits until the first finishes.
`/metrics` shows `llamacpp:requests_deferred` climb; `/slots` shows one slot.

**Impact.** No concurrent users, no parallel agent subagents, no request
interleaving. The engine supports batched multi-token decode internally
(`batched_multi_token_decode_max_width = 8`) but that is draft verification, not
multi-client batching.

**Workaround.** Serialise clients through a queue in front of the server. Do not
raise `--sessions` without re-running the memory planner: KV is charged per
session, and a second 1M session costs another 1.14 GiB plus its own state.

**Tracking.** DR-04.

---

## DR-05 — Disk prompt cache writes about 12 MB per short request

**Symptom.** Each short request queues roughly 12 MB of prompt-cache writes
(the server log records `cache_disk_queued_bytes`, e.g. 12236404 on a 471-token
request).

**Impact.** A few thousand short requests write tens of GiB. On a shared drive
this competes with expert streaming, which is the throughput-critical path.

**Workaround.** The retained budget is capped at 32 GiB (`CACHE_DISK_BYTES`).
Set `CACHE_DISK=off` (or `none`/`no`/`0`) in `config/deepriver.env` to disable
persistence entirely; an empty value means the project cache, not disabled.
Sessions then only restore from RAM. There is no "write on idle only" switch.

**Tracking.** DR-05.

---

## DR-06 — Host RAM headroom is set by the memory profile

**Symptom (historical v0.2 maximum profile).** After load: RSS 96,678 MiB and
`MemAvailable` 4,872 MiB. Log lines during operation record
`host_available_mib` around 4,500–5,100. In v0.5 the planner also reserves
256 MiB `EngramRowCache`, up to 9.5 GiB 16K wide-prefill scratch and LoRA
factors; the workspace profile keeps 12% of RAM (at least 12 GiB).

**Impact.** The desktop, a browser or a build can push the machine into
reclaim, which slows prefill and can make the wide-prefill acquire fail (the
session then falls back to the narrow batch). It is not a crash, but a
different performance regime.

**Why.** The `maximum` profile deliberately leaves 4 GiB of host headroom and
2 GiB of GTT reserve, and the expert cache takes the rest. That is the design,
not an oversight.

**Workaround.** `MEMORY_PROFILE=performance` (6 GiB headroom, 85 GiB cap),
`balanced` (8 GiB, 64 GiB) or `safe` (16 GiB or 12% of RAM, 32 GiB). All are
one config line, and none changes the model. Close other heavy processes before
a long prefill.

**Current fork measurement (2026-12-22, device-page build, Session 14).**
Frozen restart `load_completed` reported `host_available_mib=11135`
(`MemAvailable` ≈ 11.2 GiB after the suite) and `gpu_device_used_mib=105152`
of `119883` (~14.7 GiB GTT free); expert cache 88.79 GiB allocated, seed
88.60 GiB. Wide prefill uses the active bounded aliased layout
(`DS41_WIDE_SPLIT=1`, `DS41_WIDE_PREFILL_ROWS=9216`): mapped 0.85–2.23 GB
transient for 4.5K–33K prompts, releases cleanly with zero cache releases;
`DS41_WIDE_SPLIT=0` remains the old 4096-row ~1.4 GiB path. Dense weight
uploads already use unbuffered reads; model-file page cache after load/requests
is ~3.69 GiB, of which 3.33 GiB is the Engram row cache in shard 3 and ~365 MiB
is metadata/router/token-embedding pages, so there is no large dense-mapped
page-cache second copy to drop.

**Tracking.** DR-06.

---

## DR-07 — DSpark is useless, and can be slower, on low-acceptance prose

**Symptom.** Prose acceptance is 44–61%, against 89–96% for code and 79–87% for
reasoning. Warm prose decode with DSpark is 21.62 tok/s versus 19.69 without —
a small gain. The cold prose first request was *slower* with DSpark: 15.26
tok/s against 19.43 without.

**Impact.** On prose-heavy work the drafter spends target cycles verifying
drafts that are rejected. On a cold cache the overhead is not recovered.

**Workaround.** Disable DSpark (`DSPARK_ENABLED=0`) for prose-only workloads;
it also returns 7.92 GiB of drafter weights to the expert cache. Keep it on for
code and reasoning.

**Tracking.** DR-07. v0.4/v0.5 add adaptive DSpark depth (learned confidence,
top1–top2 logit margin and target cache residency), which reduces but does not
eliminate low-acceptance prose cost; per-request acceptance is reported in
`usage.draft_tokens` and `usage.draft_tokens_accepted`. Session 14 frozen
greedy prose measured 31.60 tok/s median at 68.4% acceptance (two warm-ups +
six measured runs, 128 tokens); historical low-acceptance prose prompts still
reported 44–61%. Disable DSpark for prose-only workloads if the target prompt
is slower with it.

---

## DR-08 — Long-context retrieval is single-fact only (v0.5 validated through 1M)

**Status.** v0.5 Native passed single-fact needle retrieval at 32K (3/3 depths
0.1/0.5/0.9), 64K (3/3), 128K (1/1), 256K (1/1) and 1M (1/1 at depth 0.5;
1,042,076 tokens, TTFT 1,653.9 s = 630.1 tok/s), plus disk cache restore
(5.65 s for 31,830/31,833 tokens) and a 4-turn 32K-document agent workload.
Raw records: `benchmarks/data/20261218-v05-needle-native-*.json`,
`20261218-v05-cache-restore-native.json`,
`20261218-v05-long-agent-native.json`.

**Limit.** This is single-fact retrieval at tested depths, not general
long-context quality; multi-fact synthesis, ordering, position sensitivity and
other 1M depths remain unmeasured. The 1M prefill also took ~27.6 min and
read ~2.5 TB through the 64 GiB expert cache on Native.

**Tracking.** DR-08.

---

## DR-09 — First load is SSD-bound (17–18 s on device pages; historical 92–102 s)

**Symptom.** On the historical managed-memory path `load_completed` elapsed
91,687 ms and 101,981 ms in two runs; the seed phase alone was 79.51 s
(61.64 s mapping, 17.87 s reading 88.96 GiB). On the current fork's 2 MiB
device-page path, controlled restarts on 2026-12-21 measured **17.0–18.1 s**
total load: 5.17 GiB startup tensor spans in 0.83 s, DSpark 3.98 GiB resident,
expert seed 11,097 of 11,109 experts (88.67 GiB) in **14.70 s**
(`map=1.49s`, `read=13.22s`, ~6.71 GiB/s, 16-worker O_DIRECT), and
`host_available_mib=8266` at `load_completed`. Session 14's clean-tree
14-patch build measured `load_completed` 16.62 s on the frozen restart
(11,234 of 11,254 experts, 88.60 GiB in 14.25 s, `map=1.05 s`,
`read=13.20 s`, `host_available_mib=11135`). The remaining cost is the
NVMe-bound expert read; seed mapping is no longer the bottleneck.

**Impact.** A restart takes ~17–18 s on the lab NVMe before `/ready`; on the
managed fallback or a slower device it grows. `start.sh --wait` waits up to
`LOAD_TIMEOUT` (900 s).

**Workaround.** Use `--wait`, or poll `/ready`. Keep the model files on NVMe and
use the device-page path (current default; falls back to managed memory if the
explicit cache budget does not fit the GTT heap with the 4 GiB reserve).

**Tracking.** DR-09.

---

## DR-10 — Wide prefill maps transient scratch (aliased bounded layout cap 9216 rows ≈ 2.08 GiB; old layout cap 4096 ≈ 1.4 GiB)

**Symptom.** While a long prompt runs, the partial mapping maps the extra rows
up to `DS41_WIDE_PREFILL_ROWS` (upstream default 16,384 rows: about 2.1 GiB for
a 4K prompt, up to ~9.5 GiB for a >=16K prompt; measured 9358–9574 MiB at
32K–1M context). With `DS41_WIDE_SPLIT=0` (old monolithic layout) the lab
caps this at 4096 rows (~1.4 GiB transient). With the active bounded layout
(`DS41_WIDE_SPLIT=1`, `DS41_WIDE_PREFILL_ROWS=9216`) attention, Engram,
candidate and score scratch stay at 2048 rows, and only the group-wide streams
plus the exact-MoE buffers are mapped. Session 8 aliases non-overlapping tail
buffers by lifetime (`g6/u6/sg/su` and shared-expert `sm` inside the dead `h`
tail), so the log reports `split batch scratch 2048 rows, 9216 for long prompts
(2126 MiB while they run)`: **2.08 GiB** at the 9216-row prompt cap, **−21.7%**
from Session 7's 2.65 GiB (2716 MiB) and **0.297 MiB per extra row** (inside
the ~0.25–0.30 MiB/extra-row target's upper end). Minimum host available during
map is ≥5.4 GiB (Session 7 ≥4.5 GiB); the mapping is released when the prompt
ends; the v0.4 30-minute persistent retention is superseded.

**Impact.** A long prompt needs wide-row memory; BlackRiver's always-on wide
policy maps it even on cache-heavy models. `tools/memory_budget.py` honors
`DS41_WIDE_PREFILL_ROWS` and the small bounded-layout margin; upstream reserves
the 9.5 GiB worst case. Enlarging the cap in the old layout beyond 4096 was
rejected (8192/16384 caps cost 4.1–7.0 GiB scratch and regressed 4–8.5K prompts
2–11%). Session 7 kept the bounded layout (+5–12% on 4–33K fresh prefill at
≤2.65 GiB transient scratch); Session 8 kept the aliased layout (2.08 GiB,
bit-identical greedy/top-10 logprobs, zero cache release events, map ~24%
faster, decode/cold and fresh-prefill parity within ±1%). The remaining exact-MoE
`down6` buffer (120 KB/row, ~40% of the tail) still blocks the lower ~0.25
MiB/extra-row range.

**Workaround.** `DS41_WIDE_SPLIT=0` returns to the 4096-row monolithic layout;
`DS41_WIDE_PREFILL_ROWS` can be lowered for tighter host memory at a
prefill-speed cost.

**Tracking.** DR-10.

---

## DR-11 — Thermal and power data (measured Session 9)

**Previously.** No temperature, package power or clock measurement existed for
this machine.

**Measured (2026-12-21, Session 9, gfx1151).** amdgpu hwmon `power1_average`
(PPT), `temp1_input` (edge), `freq1_input` / `pp_dpm_*` clocks,
`gpu_busy_percent`, k10temp Tctl and cros_ec board sensors.

- **Decode** (code/prose/reasoning, 128 tokens): 140–147 W PPT, edge 72–79 °C,
  2885–2899 MHz sclk, 95–97% busy; `auto` and `high` DPM identical within
  noise.
- **Sustained fresh 32,984-token prefill** (28 back-to-back requests over
  10 min in both `auto` and `high`): holds ~140 W, ~2.66 GHz and
  ~1560–1570 tok/s for ~4.5 min, then steps to ~119 W, ~2.53–2.56 GHz and
  ~1495–1507 tok/s for the rest; edge temperature falls from ~77 °C to
  71–72 °C, CPU Tctl ~72 °C, board ~53–54 / 49 / 48 °C, GPU 100% busy. Max
  edge 85–87 °C transient. No kernel thermal-throttle or GPU-reset events.
  The step is a platform power/clock policy change, not edge thermal
  throttling, and appears at both DPM levels.
- **Idle:** `auto` 972 MHz / 16.1 W / 41 °C edge vs `high` 2900 MHz / 19.5 W /
  52 °C.
- **Memory note:** the sustained wide map (2.23 GB) leaves ~1.9 GiB host
  available with the dynamic 96.44 GiB seed; keep desktop wake/sleep inhibited
  during long loops (a lock/wake during the pre-reboot run hit an amdgpu
  order-3 `GFP_ATOMIC` display allocation failure under fragmented free pages).

**Workaround.** No thermal workaround needed; use `omarchy toggle idle
stay-awake` and `systemd-inhibit --what=sleep:idle --mode=block` for long
unattended runs, and prefer `auto` DPM.

**Tracking.** DR-11. Raw records:
`benchmarks/data/20261221-203747-s9-sustained-high-300.json`,
`benchmarks/data/20261221-204833-s9-sustained-auto-600.json`,
`benchmarks/data/20261221-210025-s9-sustained-high-600.json`.

---

## DR-12 — A second GPU workload collapses the expert cache

**Symptom.** With ComfyUI resident, the preflight computes a much smaller cache
and, without `--allow-coexist`, refuses to start (exit 6). With coexistence
forced, the resolved cache can fall to a few GiB and decode drops toward
SSD-bound rates.

**Impact.** The machine is effectively single-workload at the `maximum`
profile.

**Workaround.** Stop the other workload yourself, or start with
`--allow-coexist` and a smaller profile and accept the throughput loss. The
launcher never stops or reconfigures the other process.

**Tracking.** DR-12.

---

## Not issues, but often mistaken for them

| Observation | Explanation |
| --- | --- |
| `usage.draft_tokens` is 0 | DSpark is off, or the prompt is too short to draft |
| Disk cache is not reused after a config change | Intentional: incompatible state is invalidated, not restored |
| `expert cache total` only appears at shutdown | The summary is written when the store closes; `/metrics` has no live family for it |
| Load prints `expert seed …` before `load_completed` | The seed runs before the loader finishes; it is part of load time |
| `stop.sh` refuses to kill a pid | The identity check failed; the printed command line belongs to another process |

---

## DR-13 — Historical v0.4 custom-LoRA wide-batch attention guard (superseded)

**Was.** The v0.4 custom LoRA runtime had an FP16 attention output projection
branch that could skip a dense adapter delta on wide batches; v0.4 guarded it
with `lora_wants_attn`.

**v0.5 status.** The custom LoRA runtime (`DS41_LORA`, patches 0008–0013/0015)
is retired. Upstream Gufo 0.43.0 request-scoped LoRA supplies its own fused
attention/dense paths and cache identity; the shipped rank-1 adapter was
validated on native prefill/decode at scales 0/0.5/1 and subsets/combined with
no nonfinite logits.

## DR-14 — Adapter and MXFP8 validation coverage

**Property.** Native-adapter inference is validated on six prompts (coding,
reasoning, prose, calculus, structured output, constrained instruction) with
byte-identical speculative and serial output across three processes, and the
MXFP8 Engram table on the same six. Neither has been run through the benchmark
corpus or a scored quality comparison.

**Consequence.** The features are usable and the arithmetic is verified, but
"validated" here means "no divergence on a fixed task battery", not "qualified on
a representative workload". `docs/VALIDATION.md` lists every task and
`reports/v03-lora-status.md` and `reports/v03-mxfp8-engram.md` state which prompts
were used.

## DR-15 — Decode throughput moves run to run

**Property.** Five consecutive 256-token generations on one prompt give 13.5 to
19.7 tok/s on an otherwise idle machine. The spread tracks speculative
acceptance (214/358 against 135/280 between two profiles) rather than the Engram
table or the adapter.

**Consequence.** Single-request decode figures are not comparable. Report
medians with ranges, as `docs/BENCHMARKS.md` now does, and do not read a 2 t/s
difference between two runs as an effect.

## DR-16 — A long new prompt is I/O bound, not compute bound

**Symptom.** A 1,485-token prompt that the expert cache has not seen took **49 s** to
its first token while the engine's own `prefill_ms` reported 4.2 s: the rest was
time spent waiting for expert reads. The same prompt sent again was answered in
0.7 s with `cached_tokens = 1485`.

**Cause.** Prefill reads the routed experts each new token needs, and this build
reads about **15 MiB per token** (99.3% route hits, 24 routes and 9.6 reads per
token). A 1.5k-token prompt therefore pulls roughly 22 GB through the SSD. Short
prompts do not show it: a 15-26 token prompt returns its first token in 0.5-0.8 s,
which is why a footer can read "7 tok/s prefill" for seven new tokens.

**Consequence.** Earlier figures of 584-869 tok/s prefill in these reports were
measured on prompts whose expert set was already resident; they describe the
cached regime, not a cold long prompt. Both numbers are real, and quoting only
the first was misleading. Treat first-token latency as a function of prompt
length and cache residency, not as a single throughput figure.

**Next.** The lever is the read volume per token: fewer bytes per expert
(cheaper quantisation of the routed experts is excluded by policy), better reuse
across tokens in a batch, or prefetch that actually overlaps the reads. Warm
cache-resident prefill measured 1,272–1,488 tok/s (≈41–48 TFLOP/s, compute-bound)
on the lab build; Session 14 frozen fresh prefill measured 1,172.94 /
1,326.37 / 1,558.01 / 1,594.13 tok/s at 4.5K / 8.6K / 16.7K / 33.0K prompt
tokens, with a cold first 8,563-token request at 1,249.44 tok/s. Session 7 kept
the bounded wide-pass layout (`DS41_WIDE_SPLIT=1`, cap 9216), which raises the
wide pass from 4096 to 9216 rows at 2.65 GiB transient scratch and measured
+5–12% on 4–33K fresh prefill with bit-identical outputs; larger groups in the
monolithic layout were rejected (see DR-10). Session 8 aliases the wide tail
buffers by lifetime, shrinking the cap-9216 scratch to 2.08 GiB (0.297 MiB/extra
row) with bit-identical outputs, faster map, and parity prefill/decode/cold
first request. Session 13's expert-kernel profile found warm expert kernels at
190.3 GB/s (gate/up 200.7, down 171.5) with sparse groups near the practical
bandwidth ceiling and miss waves separated by SSD read gaps; no kernel change
was kept. The remaining follow-up would be expert-major MoE waves that shrink
the exact-MoE `down6` buffer further (~0.297 → ~0.25 MiB/extra row). Nothing in
this release changes the cold-read volume per token beyond the wider pass.

## DR-17 — A launcher without the ROCm library path cannot create a session

**Symptom.** Starting the engine from an application that does not inherit a
login shell's `LD_LIBRARY_PATH` fails during session creation with
`ds41: decoder allocation failed`, roughly 13 s after the model begins loading,
while the identical command typed into a terminal succeeds. The log stops one
line earlier than a successful start: the `batch scratch …` allocation
never happens.

**Cause.** The 1.4 GiB batch scratch is a shared allocation that only succeeds
when the process resolves the ROCm runtime libraries through the search path a
login shell provides. The binary links ROCm by rpath, so it starts either way;
without the path, the large allocation fails.

**Fixed.** `start.sh` now prepends the discovered ROCm library directories
(`$ROCM_PATH/lib`, `/opt/rocm/core-*/lib`, `/opt/rocm/core-*/lib/llvm/lib`, or
`ROCM_LIB_PATHS`) to `LD_LIBRARY_PATH` when they are missing, so the launcher no
longer depends on who started it. Verified by starting with `env -i` and a
minimal environment: the scratch allocation now happens and the model loads.

## DR-18 — Default EXL3 routed-expert lane scope and trade-offs

**Property.** Since v0.8.0 the default profile `flash` uses the
`--exl3-expert-sidecar` lane (legacy alias `flash-exl3`). It replaces only the
40 × 384 routed experts with the Mia 1.55 bpw `mul1` sidecar. Dense attention,
shared expert, router, head, embedded IQ4_NL Engram and DSpark remain the GGUF
files (no EXL3 dense/MTP, no `.bias` packs, no TP2, no tails files, no routing
trace, no sub-expert overlap). Held-out 32-document / 8,192-transition panel
quality beats IQ2_XXS narrowly on the point estimate (0.76145 / 2.141 vs
0.77617 / 2.173; −0.01472 ± 0.01266 document-preserving block SE; document SE
0.01661, paired document bootstrap 95% CI [−0.04357, +0.01878]), but this is
preliminary: only ~1.16 SE and the 95% intervals include zero. Corrected
scoring keeps blocks inside documents, includes the final partial block and
checks all logits rows; wiki-domain (+0.0845 NLL), low-K-heavy (+0.07303) and
overlap-boundary (+0.28810) tokens regress. K-slice bins are
FP32-route-conditioned; the 37 boundary positions where both 75%/25%
thresholds hold are an explicit disjoint `overlap` bin. Historical S9
speed lanes used uncontrolled tuned-maximum cache budgets that
differed (EXL3 86.81 GiB vs IQ2 91.20 GiB DSpark-on, 4.39 GiB difference), so
that comparison was confounded. The S9b matched-cache paired rerun
(`reports/0030-exl3-matched-cache-speed.md`, commit `e91c5be`) used the same
explicit 80.00 GiB cache on both lanes and measured EXL3 5.2–9.7% slower
decode with DSpark on, 8.3–9.4% slower with DSpark off, and 10.6–23.9% slower
fresh prefill (16K cold 1,226.96 / warm 1,330.41 tok/s, still >2.4× the
500 tok/s gate). That rerun supersedes only the S9 speed-cache-budget caveat;
the quality caveats and historical S9 provenance omissions remain. The rerun
also observed four distinct greedy prose text hashes for EXL3 DSpark-on
across six measured runs (all other arms deterministic); greedy byte-
determinism for that arm needs follow-up investigation. S9 provenance is
incomplete:
raw records omit launcher-only `DS41_DS_EXPERT_TOPP` / `DS41_DS_EXPERT_MIN_K`,
were not bound to the selected server env/executable, and the tracked quality
JSON lacks per-lane commit/binary/model/sidecar/env/probe provenance; the
current campaign harness fixes server binding and emits a `run_manifest`, and
future quality runs must do the same.

**Consequence.** EXL3 is the default lane because its narrow quality win is
preferred for the project target, with these trade-offs made explicit; it is
not a claim of a broad quality win. The launcher fails closed when the sidecar
is missing, unreadable or invalid and prints setup/fallback instructions; there
is no silent GGUF fallback. `flash-iq2` / `flash-iq2-uncensored` are the
explicit opt-in faster/lower-quality IQ2_XXS GGUF fallbacks (no Mia pack or
sidecar; global EXL3 env suppressed by the named profile). The planner accounts
for the 98.72 GiB record set, 2.585 GiB split-wide chunk scratch, 1 GiB serving
headroom and 512 MiB wide margin, and the sidecar is not hashed per record on
the hot load path (use `tools/verify_exl3_sidecar.py` offline; full verification
is still required during setup). Before expanding quality claims, expand the
quality panel with document-level confidence intervals, capture per-lane route
traces, use a same-panel higher-precision reference if available, and
investigate the S9b EXL3 DSpark-on prose determinism observation. Details:
`docs/EXL3-PORT.md` §15–19, `reports/0029-exl3-session9-evaluation.md` and
`reports/0030-exl3-matched-cache-speed.md`.

## DR-19 — GPU/EXL3 integration tests are local asset-gated, not in hosted CI

**Property.** Hosted CI runs the CPU/static suites (Python tools, EXL3 host
oracle, sidecar builder/verifier, loader discovery, synthetic CPU C++ tests and
the publication gate). The ROCm/gfx1151 GPU tests (`deepseek41flash.exl3_moe`,
`exl3_store`, `expert_store`, `expert_stream_test`) and asset-gated CPU tests
(`exl3_format`, `text_lora`) need a gfx1151/ROCm runner and/or the local Mia /
GGUF assets, so they are validated locally. `.github/workflows/checks.yml`
includes an opt-in `gpu-exl3` job that runs only on manual dispatch on a
self-hosted gfx1151 runner when the repository variable `DR_GPU_CI=true` is
set; it is disabled on hosted CI so CPU CI stays green without assets.

**Consequence.** A passing hosted CI run proves the CPU/static contracts only.
Release validation must still run the asset-gated CPU tests and full GPU CTest
suite on the target host, and record that evidence (see `docs/VALIDATION.md`
§22). Engine-level GPU integration coverage for chunk boundaries, split-wide
layout, LoRA, callbacks, dropped routes, last-layer dropped rows, shared
experts and imatrix capture remains a local validation requirement.

## DR-20 — Sanitized history rewrite and old GitHub object purge

**Property (historical).** Before the v0.7.2 follow-up, the strengthened
`scripts/check-publication.sh` scanned the current tracked tree for hostnames
and private model paths, but earlier commits still contained the old lab
hostname and private model-root paths in historical benchmark/docs blobs, so
`--history` failed. The gate also matched its own pattern-list source lines in
historical diffs.

**Mitigated in the v0.7.2 follow-up (2026-12-24).** All local branches and tags
were rewritten with `git filter-repo` using generic replacements for the lab
hostname and private model roots (all 117 commits preserved, same HEAD tree);
annotated tags were rewritten against the rewritten commits; the fork was
force-pushed and old remote-tracking refs refreshed. The history gate now
excludes `scripts/check-publication.sh` itself from the diff scan (the
current-tree secret scan already excluded it). Commit
`e91c5beaf601025195f004b92b05955a1b732a67` carries that gate fix;
`scripts/check-publication.sh` and `--history` both pass, and
`scripts/prepare-source.sh` + patch manifests verify. The old mirror remains
only as a private local rollback copy.

**Resolved by standalone repository migration (2026-12-24).** After the
rewrite, the owner confirmed deleting the fork and recreating it as a
standalone public repository (`DravenRayne/Deepspire-strix-halo`;
`isFork=false`, `parent=null`) from the sanitized local repository, with all
branches, tags and six releases restored. Exact-SHA requests for the old
pre-sanitize fork commit (`39cb6cd…`) no longer resolve on the new repository,
and the private pre-sanitize backup mirror was removed after verification. The
README now explicitly credits Gufo (MIT), BlackRiver DeepRiver Flash Server
(MIT) and Crucible (Apache-2.0) as the project's upstream foundations.

## DR-21 — Default EXL3 provisioning disk/time cost

**Property.** A fresh default EXL3 setup needs the ~232 GiB AtomicChat GGUF
base, the ~4 GiB MicaQuant MRE drafter, the ~109 GiB Mia EXL3 source pack, and
the locally built ~99 GiB sidecar: ~445 GiB peak (~500 GiB recommended plus
build/cache headroom). The Mia download, sidecar build and full verification
(~15,360 records plus source hashing) take materially more time than the
GGUF-only path.

**Consequence.** Provisioning requirements are stated up front in README §3
and the helper checks free disk before downloading. `scripts/setup-models.sh`
is idempotent, verifies the drafter and sidecar, and removes the Mia source
pack after successful verification unless `--keep-source` is passed (~335 GiB
steady state for base + drafter + sidecar). `--skip-sidecar-build` prepares
only the shared GGUF base/drafter (~236 GiB) for the opt-in `flash-iq2`
fallback. Users who skip the sidecar get a clear fail-closed message pointing
to setup or fallback rather than a broken default start.
