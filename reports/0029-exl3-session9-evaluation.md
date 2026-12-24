# Session 9 (M4a) — EXL3 end-to-end evaluation and quality panel

Date: 2026-12-23
Branch/commit measured: `exl3-port` at `049fa68f6fcff420319aa01396861bd661c45acd`
(`v0.6.2-14-g049fa68`, clean)
Decision: **KEEP** — EXL3 clears the speed gates and narrowly beats IQ2_XXS on
the frozen quality panel; proceed to S10 with an opt-in launcher profile while
leaving the default GGUF lane untouched.

## 1. Frozen provenance

Every lane was measured on the same clean commit/binary/config after a clean
rebuild (`scripts/prepare-source.sh`, `BUILD_TESTS=1 JOBS=8 scripts/build.sh`,
24/24 ctest passed):

- `git rev-parse HEAD`: `049fa68f6fcff420319aa01396861bd661c45acd`
- `git describe --tags --always --dirty`: `v0.6.2-14-g049fa68` (no `-dirty`
  in any campaign record)
- `bin/gufo` SHA-256:
  `67212b484d94d7fa08ec86d873c84ed85afdde1e5b9f92e3c685e17a1bc41938`
- `patches/SHA256SUMS` SHA-256:
  `ae727463e0505a751e461a11561e2b3e38a9dd56e81df3a22c8ed52e35714633`
- `patches/patched-tree.sha256` SHA-256:
  `b5d33a799ce3c1dde325a3fee41c41e92812d6facd9bd643cee4b06e6d1f3c29`
- `config/model-manifest.json` SHA-256:
  `43aea569de615e7eba3504c0da8a257a177a982e3851488714c7d21f6d8e4138`
- `build/BUILD-INFO` SHA-256:
  `d202cd75b3b153af2a9d51d459189ce2e19cad8e11dc0de465080b96bf37c197`
  (built 2026-12-23T19:30:37-06:00, tests=1)
- EXL3 sidecar `sidecar_id`:
  `59d408dfc97775936949c5aaefb2028366b0263d05ab71f202312f14c49f1b71`;
  checkpoint fingerprint:
  `a889b310042153ea540ad4b1a5a6f3376a2f5b33574ee9716aa453b38ad1d368`;
  GGUF identity `0xb9be1bfb1fc6ae45`.
- Frozen quality panel manifest SHA-256:
  `5a2ee21783c6cbe52c9c8328d57febe3fb89c8916fc033d4620476c8ddc7c6a7`.

Common environment for every lane (`DS41_*` recorded in campaign provenance):

- `DS41_WIDE_SPLIT=1`, `DS41_WIDE_PREFILL_ROWS=9216`,
  `DS41_EXL3_CHUNK_ROWS=9216`, `DS41_EXL3_GROUPED=1`,
  `DS41_EXL3_TILE_HEIGHT` unset, `DS41_EXL3_MULTI` unset,
  `DS41_EXPERT_HOTNESS=0` (built-in V4.1 ranking; no mutable/stale hotness
  sidecar), `DS41_EXPERT_TOPP` / `DS41_EXPERT_MIN_K` unset;
  `DS41_DS_EXPERT_TOPP=0.60`, `DS41_DS_EXPERT_MIN_K=2` from the launcher
  config; EXL3 lanes also set `DS41_EXL3_SIDECAR` and
  `DS41_EXL3_ROUND_BF16=0` except the BF16 arm (`=1`).
- Server: 1,048,576 context, 1 session, `maximum` profile, DSpark and vision
  enabled; EXL3 sidecar loaded only when selected (GGUF IQ2_XXS lane has it
  unset).

## 2. Frozen speed protocol results

All numbers are `benchmarks/campaign.py` records under
`benchmarks/data/20261223-19*` / `20261223-20*`, indexed in
`benchmarks/data/index.csv`. Decode = greedy, `temperature=0`, `top_p=1.0`,
thinking disabled, 128 generated tokens, 2 warm-up + 6 measured runs,
median (min–max).

### 2.1 Decode (DSpark on)

| Lane | code-greedy | prose-greedy | reasoning-greedy |
| --- | ---: | ---: | ---: |
| EXL3 default | **55.53** (54.28–55.86) | **30.98** (30.89–31.42) | **48.35** (47.81–48.65) |
| IQ2_XXS baseline | 54.61 (54.29–54.92) | 30.99 (30.28–31.26) | 50.41 (50.32–50.63) |
| EXL3 BF16 arm | 51.67 (51.10–52.81) | 27.62 (27.30–28.29) | 48.41 (48.22–48.76) |

- EXL3 draft acceptance: 90.2% code / 62.6% prose / 81.4% reasoning
  (IQ2: 83.2 / 55.9 / 79.3%).
- Cold-first warm-up decode (EXL3): 36.71 code / 22.45 prose / 40.86
  reasoning tok/s; text hashes identical across measured runs.
- EXL3 vs Session 14 baseline (51.62 / 31.60 / 44.23): code **+7.6%**,
  prose −2.0% (noise/acceptance), reasoning **+9.3%**. Both kill lines
  (20 code / 12 prose with DSpark) cleared by >2.5×.
- DSpark off (fresh restarts): EXL3 **22.78 / 22.79 / 22.60** tok/s vs IQ2
  **24.72 / 24.72 / 24.72** tok/s.

### 2.2 Fresh prefill (unique UUID prompts, `cache_prompt=false`, cached=0)

| Lane / phase | 4,096 | 16,384 | 32,768 |
| --- | ---: | ---: | ---: |
| EXL3 cold-first (one per size after `/ready`) | 907.3 | **1,295.3** | 1,360.6 |
| EXL3 warm (1 warm-up + 3 measured, median) | 1,083.2 | **1,352.8** | 1,382.2 |
| IQ2_XXS cold-first | 1,036.5 | 1,539.5 | 1,557.6 |
| IQ2_XXS warm | 1,397.8 | 1,567.0 | 1,605.5 |
| EXL3 BF16 16K spot check | — | 1,280.6 | — |

- EXL3 16K clears the 500 tok/s prefill gate by ~2.6×; EXL3 is ~14–16%
  slower than IQ2_XXS on prefill, as expected from trellis decode.
- Wide prefill on EXL3: every request logged `mapped=1`, `released_bytes=0`
  (map 0.02–0.82 s), no cache releases/restores triggered.

### 2.3 Load/seed, cache and agent

- EXL3 load `load_completed` 20.50 s; seed cached **11,414 of 13,082**
  ranked experts from 75.48 GiB in 14.29 s (map 3.08 s / read 11.21 s);
  expert cache grant 86.67 GiB. Route hits median 99.9%, read median
  0.52 MiB/token, host wait median 15.21 ms/token over 87 intervals.
- IQ2_XXS load 20.96 s; seed 11,369 of 11,393 from 90.97 GiB in 17.16 s;
  route hits median 99.9%, read 0.34 MiB/token, host wait 13.93 ms/token.
- Prompt-cache `repeat-4k`: EXL3 4,126/4,129 warm cached tokens (IQ2
  4,126/4,130); 4-turn agent: EXL3 26.13 tok/s overall / 711 prompt /
  321 generated (IQ2 26.15 tok/s).
- DSpark-off EXL3 server load/seed metrics are in
  `benchmarks/data/20261223-201500-s9-summary.json`.

### 2.4 Correctness smoke

- Greedy "The capital of France is" -> `The capital of France is **Paris**.`
  repeated request bit-identical (SHA-256 `359ff433…`).
- Rows 17–63 prompts (28/48/60 prompt tokens) returned HTTP 200 coherent
  completions through the grouped short-batch path.
- Feature matrix: EXL3 and IQ2_XXS both 10/10 (`verify_features.py`:
  health/ready/models, chat/stream, reasoning, tools, vision, Anthropic
  messages, cache reuse); vision "Blue" on both.
- LoRA check on EXL3 with `flash-uncensored` adapter + sidecar: HTTP 200
  coherent replies on both prompts (DSpark drafts accepted).
- GGUF lane with sidecar unset loaded normally (no EXL3 log lines; same
  binary/config).

## 3. Frozen quality panel results

Panel: **32 held-out documents × 257 token IDs = 8,192 scored next-token
transitions** (code/prose/reasoning/wiki × 8 docs × 256 transitions),
frozen in `benchmarks/quality/panel/` before the first lane. Sources are
public-domain Gutenberg excerpts, current Wikipedia article renderings, and
Python 3.14 standard-library source files, with per-source/document SHA-256s
in the manifest; no document is a calibration-set member, tool prompt or
fixed benchmark prompt. Tokenization used `ds41_load_probe --tokenize-raw`
(plain token IDs, no chat wrapper); each document is scored from an
independent decoder state (decoder reset between documents, rows 0..255 vs
tokens 1..256). The FP32 lane also ran a route-trace pass used for the width
slices. Lanes were separate fresh `ds41_load_probe --upload --stream-experts
--expert-cache-bytes 96636764160` processes (90 GiB expert cache, identical
env, no DSpark in the probe).

| Lane | All 8,192 NLL | PPL | code NLL/PPL | prose | reasoning | wiki | finite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| IQ2_XXS baseline | 0.77617 | 2.173 | 0.53884 / 1.714 | 0.58182 / 1.789 | 0.80697 / 2.241 | 1.17706 / 3.245 | yes |
| EXL3 FP32 (`ROUND_BF16=0`) | **0.76145** | **2.141** | 0.47996 / 1.616 | 0.56682 / 1.763 | 0.73747 / 2.091 | 1.26154 / 3.531 | yes |
| EXL3 BF16 (`ROUND_BF16=1`) | **0.75836** | **2.135** | 0.45780 / 1.581 | 0.57279 / 1.773 | 0.73734 / 2.090 | 1.26552 / 3.545 | yes |

Comparison against IQ2_XXS (dNLL with 100-token block SE, KL both directions
mean/p99/max, top-1 agreement):

| Run | dNLL (block SE) | KL(IQ2‖run) mean/p99/max | KL(run‖IQ2) mean/p99/max | top-1 |
| --- | ---: | ---: | ---: | ---: |
| EXL3 FP32 | **−0.01472** (0.01413) | 0.3294 / 4.0798 / 12.532 | 0.3186 / 3.9814 / 15.981 | 87.23% |
| EXL3 BF16 | **−0.01781** (0.01491) | 0.3280 / 4.0717 / 12.862 | 0.3174 / 3.9209 / 9.446 | 87.22% |

- EXL3 FP32 is better on point estimate by 1.04 block SE (quality gate
  accepted: mean NLL/PPL beats IQ2_XXS within the reported block SE).
  Per-domain: code −0.0589, prose −0.0150, reasoning −0.0695, wiki
  **+0.0845** NLL; the wiki regression and low-K-bin regression below are
  recorded caveats for S10.
- BF16 A/B (predeclared no winner): finite, deterministic — a second fresh
  BF16 scoring pass reproduced bit-identical per-document logits (combined
  per-document SHA-256 `a320af5b9ac225030ecb05d13a0abe9a3d3fc66f5487e030e06388a9fbef911e`);
  vs EXL3 FP32 dNLL −0.00308 (block SE 0.00391), KL means 0.0309/0.0305,
  top-1 96.40%. Documented difference only; not a predeclared winner.
- No local higher-quality full source/FP8 reference exists; Mia README's
  123-conversation INT8 panel numbers are not directly comparable and were
  not used.

### 3.1 Per-K / per-projection slices

Route trace: EXL3 FP32 lane, all 40 layers × 6 routed slots × 8,192 positions
(1,966,080 routed expert slots; resolved fraction 1.0; all 8,192 positions
have all 40 layers). Projection slots count each routed expert's
`w1,w2,w3` (`w1`/`w3` gate/up, `w2` down).

Width histogram (projection slots):

| Projection | K=1 | K=1.5 | K=2 | K=2.5 |
| --- | ---: | ---: | ---: | ---: |
| gate+up (`w1`/`w3`) | 312,724 | 2,595,384 | 775,762 | 248,290 |
| down (`w2`) | 89,836 | 785,146 | 492,409 | 598,689 |
| all | 402,560 | 3,380,530 | 1,268,171 | 846,979 |

Token bins (low-K: K∈{1,1.5} ≥75% of routed projection slots; high-K:
K∈{2,2.5} ≥25%; mixed otherwise): **low-K 1,177 positions (14.4%), high-K
7,015 (85.6%), mixed 0** (thresholds are complementary on this panel).

| Run | Bin | Positions | NLL | PPL | dNLL vs IQ2 | top-1 vs IQ2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| EXL3 FP32 | low-K | 1,177 | 0.96993 | 2.638 | **+0.07979** | 85.22% |
| EXL3 FP32 | high-K | 7,015 | 0.72647 | 2.068 | **−0.03058** | 87.57% |
| EXL3 BF16 | low-K | 1,177 | 0.97449 | 2.650 | +0.08435 | 84.79% |
| EXL3 BF16 | high-K | 7,015 | 0.72210 | 2.059 | −0.03495 | 87.63% |

The overall EXL3 gain comes from high-K/mixed-width routed slots; tokens that
route almost exclusively to the lowest-K experts are slightly worse than
IQ2_XXS on this panel. Kernel/host parity tests remain the per-projection
correctness evidence.

## 4. Gates and keep/shelve decision

| Gate | Threshold | EXL3 result | Status |
| --- | --- | --- | :---: |
| Fresh 16K prefill | ≥ 500 tok/s | 1,295 cold / 1,353 warm tok/s | PASS (>2.6×) |
| Warm decode code (DSpark) | ≥ 20 tok/s | 55.53 tok/s | PASS |
| Warm decode prose (DSpark) | ≥ 12 tok/s | 30.98 tok/s | PASS |
| Quality NLL/PPL vs IQ2_XXS | beat within block SE | −0.01472 ± 0.01413 (1.04 SE), PPL 2.141 vs 2.173 | PASS (narrow) |
| Smoke/correctness | coherent, deterministic, features | all pass (greedy repeat, rows 17–63, sampled, vision, LoRA, 10/10 features, GGUF lane unchanged) | PASS |

**Decision: KEEP** the EXL3 lane for S10 as an opt-in launcher profile
(`EXL3_EXPERT_SIDECAR` / profile flag), with the default GGUF lane unchanged.
Caveats to carry into S10: quality win is narrow (~1 block SE), wiki-domain
and low-K-bin NLL regressions exist, EXL3 prefill is ~14–16% slower than IQ2,
and no local high-precision reference was available. Raw logits
(~12.6 GiB) and logs are retained locally at `$HOME/Work/s9-quality/`; the
tracked condensed reports are:

- `benchmarks/data/20261223-201500-s9-summary.json` (all speed/quality
  metrics + log extract)
- `benchmarks/data/20261223-201500-s9-quality-report.json` / `.txt`
- `benchmarks/data/20261223-201500-s9-quality-bf16-vs-fp32.json` / `.txt`
- raw campaign records `benchmarks/data/20261223-19*` / `20261223-20*`
  (`s9-*` tags), indexed in `benchmarks/data/index.csv`.
