# Project status

Always-current summary for Deepspire, a standalone Strix Halo project built on
Gufo (MIT), BlackRiver DeepRiver Flash Server (MIT) and Crucible (Apache-2.0).
Measurements are from
the single supported 128 GB `gfx1151` target unless stated; unmeasured items
say so. Nothing here is a promise.

## Current state (2026-12-24)

- **Repository:** <https://github.com/DravenRayne/Deepspire-strix-halo>
  (standalone project; upstream credits: <https://github.com/gufo-org/gufo>,
  <https://github.com/BlackRiver-AI/DeepRiver-Flash-Server>,
  <https://github.com/jaedync/crucible-strix-halo>).
- **Release:** **v0.8.0** — default EXL3 lane shift: `flash` is now the EXL3
  routed-expert lane and fails closed without a verified sidecar; `flash-iq2`
  is the explicit opt-in faster/lower-quality IQ2_XXS GGUF fallback
  (`flash-exl3` kept as a legacy alias); one-command `scripts/setup-models.sh`
  and README Getting Started flow; new Deepspire served names with legacy
  aliases; engine binary/25-patch series unchanged from v0.7.2, 2026-12-24:
  <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.8.0>
  (prior: cleanup `v0.7.2`; bugfix `v0.7.1`; feature `v0.7.0`; bugfix
  `v0.6.2`; first release `v0.6.0`).
- **Supported target (default EXL3 lane + opt-in GGUF fallback, one hardware target):**
  DeepSeek V4.1 Flash 1214 with the pinned AtomicChat IQ2_XXS backbone +
  embedded IQ4_NL Engram (revision `253fc5128d161f8824a2f3a52f7335dfdf71685f`),
  raw MicaQuant MRE IQ2_XXS DSpark (3.86 GiB file, ~3.98 GiB resident) and BF16
  vision, on a 128 GB unified-memory AMD Strix Halo (`gfx1151`) host. Default
  `flash` uses the Mia 1.55 bpw EXL3 routed-expert sidecar (98.72 GiB, 15,360
  records) on the same GGUF dense/Engram/DSpark/vision weights and **requires**
  `EXL3_EXPERT_SIDECAR` / `--exl3-expert-sidecar` (fails closed without it; no
  silent GGUF fallback; legacy id `flash-exl3` remains an alias). `flash-iq2`
  (and `flash-iq2-uncensored`) are the explicit **opt-in** faster/lower-quality
  IQ2_XXS GGUF fallbacks and need no Mia pack or sidecar. Other non-default
  profiles (`high`, `native`, `turbo`) are **not** part of this fork's
  validated target.
- **Engine:** upstream Gufo v0.43.0
  (`b4ffa663343bc76d565d554a91a4985e8fe005e7`), `bin/gufo` reports
  `gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)`.
- **Patch series:** **25 patches** applied by `scripts/prepare-source.sh`
  — `0001`–`0005` base DeepRiver patches plus 20 local patches (perf/telemetry,
  optional lossy pruning controls, Q3_K kernels, selected upstream v0.44 fixes,
  Strix Halo device pages, persisted routing hotness, bounded wide prefill,
  aliased wide scratch, greedy prompt-lookup shadow views, review fixes, nine
  EXL3 patches, and the v0.7.1 review-fixes patch). See `STRIX-HALO.md`,
  `docs/EXL3-PORT.md` and `patches/SHA256SUMS`.
- **Release binary (v0.7.1 clean build, unchanged in v0.7.2/v0.8.0):** SHA-256
  `d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`. Fresh clean `prepare-source.sh` (25 patches) +
  `BUILD_TESTS=1 JOBS=8 scripts/build.sh`; ctest clean run 22 passed + 2
  asset-gated skipped (`exl3_format` and `text_lora`, both pass with local
  assets) + real-model LoRA runtime test pass; `scripts/check-static.sh` OK;
  `scripts/check-publication.sh` and `--history` pass on the rewritten history;
  v0.8.0 launcher/default-EXL3/fail-closed/`flash-iq2`/legacy-alias/history
  matrix passes; v0.8.0 release record:
  `docs/2026-12-24-deepriver-v0.8.0-default-exl3-release.md`.
- **Session 13 outcome:** expert-GEMV profile produced; all bounded
  occupancy/register/tiling/hoist/U-sweep/IQ1 activation-sum variants failed
  the ≥2% paired-decode gate; **no engine change kept** (14 patches unchanged).
- **Session 14 outcome:** frozen greedy benchmark suite, full release
  validation, fresh-install/sidecar smoke and README/documentation rework
  complete. The eight frozen raw JSON records are tracked under
  `benchmarks/data/` and indexed in `benchmarks/data/index.csv`; protocol in
  `docs/BENCHMARKING.md`.
- **Session 15 outcome:** first release prepared and published: `v0.6.0` on
  the Deepspire fork; clean-tree rebuild/tests/gates, smoke matrix, tag, push,
  release notes and clean-checkout verification complete. Session report:
  `docs/2026-12-22-deepriver-session15-release.md`.
- **Session 9 EXL3 outcome (branch `exl3-port`):** frozen speed protocol and
  held-out quality panel measured on clean commit
  `049fa68f6fcff420319aa01396861bd661c45acd`; **KEEP** as an experimental
  opt-in S10 launcher profile (default GGUF lane unchanged). EXL3 decode
  55.53/30.98/48.35 tok/s code/prose/reasoning, cold 16K prefill 1,295 tok/s,
  panel NLL 0.76145 vs IQ2_XXS 0.77617 (PPL 2.141 vs 2.173; preliminary, 1.16
  document-preserving block SE; document bootstrap 95% CI includes zero)).
  Historical S9 speed lanes used unmatched cache budgets (EXL3 86.81 GiB vs
  IQ2 91.20 GiB); the S9b matched-cache paired rerun at 80.00 GiB explicit
  cache (report `reports/0030-exl3-matched-cache-speed.md`) measured EXL3
  5.2–9.7% slower DSpark-on decode, 8.3–9.4% slower DSpark-off decode and
  10.6–23.9% slower fresh prefill, and flagged EXL3 DSpark-on prose hash
  nondeterminism (4 hashes across 6 measured runs). S9 raw provenance is
  incomplete (launcher-only `DS41_DS_*` vars and server env not recorded), and
  quality JSON lacks per-lane provenance. Reports:
  `reports/0029-exl3-session9-evaluation.md` and
  `reports/0030-exl3-matched-cache-speed.md`.
- **Session 10 EXL3 outcome:** opt-in launcher profile `flash-exl3`,
  `--exl3-expert-sidecar`/`EXL3_EXPERT_SIDECAR` selection, preflight/budget/
  campaign support, README/PROJECT_STATUS/CHANGELOG/EXL3-PORT/OPERATIONS/
  MEMORY-BUDGET docs, 24-patch series finalized and v0.7.0 tagged/published;
  default GGUF lane unchanged. Session record:
  `docs/2026-12-23-deepriver-session-s10-exl3-release.md`.
- **v0.7.1 review-fixes outcome (2026-12-24):** validated and fixed the v0.7.0
  review findings: launcher/native/profile EXL3 suppression + preflight
  `--disable-exl3`, strict parsers and prefill/cache/stage/GTT accounting,
  sidecar publication rollback and JSON/binary digest enforcement, EXL3
  rebatched logits/argmax, snapshot `comp_layer` validation, kernel bounds and
  chunk-tail parity, physical-grant store accounting/async upload/release-0,
  quality-panel validation and corrected S9 re-score, server-bound campaign
  provenance, publication-gate hardening and docs cleanup. 25-patch series,
  clean build/tests pass; DR-20 notes historical blobs still need filtering
  before a public push; record:
  `docs/2026-12-24-deepriver-v0.7.1-review-fixes-release.md`.
- **v0.7.2 cleanup outcome (2026-12-24):** sanitized git history rewrite across
  all 117 commits/branches/tags, then deletion of the fork and recreation as a
  standalone public repository with no fork parent, restoring all sanitized
  branches/tags/releases and explicit README credits for Gufo (MIT), BlackRiver
  DeepRiver Flash Server (MIT) and Crucible (Apache-2.0); the history gate
  passes after the self-exclusion fix in `e91c5be` and old SHAs no longer
  resolve (DR-20 resolved); rebuilt
  generation-layout EXL3 sidecar with unchanged identity and full verifier +
  `DS41_EXL3_VERIFY_BIN=1` live smoke (`Paris`); S9b matched-cache paired rerun
  (`reports/0030-exl3-matched-cache-speed.md`, 12 raw records / 130 index rows,
  server-bound `run_manifest`, 80.00 GiB explicit cache both lanes); engine
  binary unchanged; release record:
  `docs/2026-12-24-deepriver-v0.7.2-cleanup-release.md`.
- **v0.8.0 default EXL3 shift outcome (2026-12-24):** profile table/config
  default moved to EXL3 (`flash`, fail-closed without sidecar; legacy
  `flash-exl3` alias), explicit opt-in `flash-iq2`/`flash-iq2-uncensored` GGUF
  fallbacks, `DEEPRIVER_DEFAULT_PROFILE` resolution/opt-out, multi-alias served
  names (`Deepspire-V4.1-Flash-EXL3` / `Deepspire-V4.1-Flash-IQ2XXS` plus both
  legacy aliases), `scripts/setup-models.sh` + README Getting Started, raw
  MicaQuant MRE drafter manifest/overlay (padding no longer required), updated
  tests/docs/benchmark framing; 25-patch engine binary unchanged; final gates,
  live default EXL3 smoke (`Paris` via primary and legacy alias), raw-drafter
  load and helper verification recorded in `docs/VALIDATION.md` §25 and
  `docs/2026-12-24-deepriver-v0.8.0-default-exl3-release.md`.

## Frozen greedy benchmarks (v0.8.0 default EXL3, 2026-12-24)

Protocol: `temperature: 0`, `top_p: 1.0`, thinking disabled, fixed prompts in
`benchmarks/campaign.py`, 128 generated tokens, 2 warm-up + 6 measured runs
(medians with min–max), DSpark on, `DS41_WIDE_SPLIT=1`,
`DS41_WIDE_PREFILL_ROWS=9216`, `DS41_DS_EXPERT_TOPP=0.60`,
`DS41_DS_EXPERT_MIN_K=2`, DPM `auto`, server-bound `run_manifest`
(`provenance_complete=true`). Default `flash` EXL3 profile, served
`Deepspire-V4.1-Flash-EXL3` (legacy aliases too), raw MicaQuant MRE IQ2_XXS
drafter, sidecar `59d408df…`, automatic expert cache **84.84 GiB**, disk cache
on, no construct block, persisted/blended hotness. Raw records:
`benchmarks/data/20261224-161513..161820-v0.8-default-exl3-*.json`, summary
`20261224-161842-v0.8-default-exl3-summary.json`, report
`reports/0031-v0.8-default-exl3-frozen-benchmark.md`.

### Warm greedy decode (2 warm-up + 6 measured × 128 tokens)

| Workload | Median tok/s | Min–max | Acceptance | Median TTFT | Cold first tok/s | Text hash count |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| code | **52.24** | 49.82–53.09 | 86.5% | 1.7 ms | 33.17 | 1 |
| prose | **27.86** | 26.63–27.95 | 53.3% | 1.6 ms | 22.07 | **2** |
| reasoning | **48.45** | 47.87–48.63 | 80.8% | 1.9 ms | 41.11 | 1 |

Code/reasoning greedy hashes are identical across measured runs; prose shows
the documented DR-18 EXL3 DSpark-on nondeterminism (2 distinct hashes across 6).

### Fresh prefill (unique UUID prompt, `cache_prompt: false`, cached_tokens 0)

| Phase / requested content tokens | Actual prompt tokens | Prefill tok/s |
| --- | ---: | ---: |
| Cold first request after `/ready` — 8,192 | 8,169 | **883.91** |
| Warm fresh — 4,096 | 4,100 | **954.40** |
| Warm fresh — 8,192 | 8,169 | **1,241.05** |
| Warm fresh — 16,384 | 16,313 | **1,319.83** |
| Warm fresh — 32,768 | 32,598 | **1,366.01** |

Other probes: prompt-cache `repeat-4k` restored all 4,127 tokens (0 prefilled
warm); 4-turn growing agent 737 prompt / 349 generated tokens in 14.545 s =
23.99 tok/s overall (per-turn decode 27.05 / 23.28 / 27.17 / 30.15 tok/s).
Load: `load_completed` 22.31 s; expert seed 11,000 of 12,808 from 72.60 GiB in
15.67 s; host `MemAvailable` 8,938 MiB at load; GTT 103,872/119,883 MiB;
final 98.7% route hits / 0.92 MiB read per token / 1.88 ms host wait/token.

### Paired matched-cache comparison and IQ2_XXS fallback baseline

The S9b paired rerun (`reports/0030-exl3-matched-cache-speed.md`, explicit
80.00 GiB cache both lanes) measured EXL3 5.2–9.7% slower DSpark-on decode,
8.3–9.4% slower DSpark-off decode and 10.6–23.9% slower fresh prefill than
IQ2_XXS; all speed gates still clear. The historical Session 14 frozen records
(`benchmarks/data/20261222-*-s14-*`) are retained as the **opt-in IQ2_XXS GGUF
fallback baseline**: code 51.62 / prose 31.60 / reasoning 44.23 tok/s decode;
cold/warm prefill 1,249.44 / 1,172.94–1,594.13 tok/s; 88.79 GiB cache; 14-patch
build `fa06c444…` (Session 15 rebuild reproduced hashes).

## Architecture in five lines

1. Upstream Gufo v0.43.0 at a pinned commit plus the 25-patch fork series; the
   engine kernels and model architecture are upstream work, with local policy,
   tooling and EXL3 routed-expert patches (default lane since v0.8.0) in
   `patches/`.
2. DeepSeek V4.1 Flash 1214: 40 layers, 384 routed experts per layer (all
   preserved, 6 routed + 1 shared per token), 1,048,576-token context.
3. Embedded IQ4_NL Engram (103.00 GiB, 768,022,850 rows × 144 B) streams from
   the SSD through a persistent worker pool, 256 MiB row cache and read-ahead;
   the external MXFP8 Engram table is only for the non-default `high` profile.
4. Routed experts stream through a bounded gfx1151 device-page cache (~84–88
   GiB typical at 1M context with the EXL3 record set; host-dependent) from the
   default Mia EXL3 sidecar (or GGUF on opt-in `flash-iq2`), seeded by the
   built-in ranking blended with the persisted routing-hotness sidecar, with
   16-worker O_DIRECT burst reads, sub-expert gate/up/down waves and
   deterministic/router-predicted lookahead.
5. One HTTP process serves OpenAI and Anthropic compatible APIs on loopback
   with one session, optional DSpark (raw MicaQuant MRE IQ2_XXS), bounded
   aliased wide prefill, component prompt cache, request-scoped LoRA and greedy
   lookup shadow views.

## Optimization campaign outcome (Sessions 1–13)

All sessions against the local `inference-optimization` library are closed.
Kept in the fork (part of the current 25-patch series):

- persisted routing hotness seed (`zzzzzz-local-deepriver-hotness.patch`);
- bounded wide prefill (`zzzzzzz-...`, cap 9216);
- aliased wide scratch (`zzzzzzzz-...`, 2,126 MiB transient, 0.297 MiB/extra
  row);
- greedy prompt-lookup shadow views (`zzzzzzzzz-...`);
- review fixes (`zzzzzzzzzz-...`, see CHANGELOG v0.6.2);
- EXL3 routed-expert lane, default since v0.8.0 (nine patches: format,
  manifest, store, kernels, MoE wiring, grouped prefill, tuning, review fixes,
  quality harness; see `docs/EXL3-PORT.md` and CHANGELOG v0.7.0/v0.8.0).

Rejected after bounded measurement (no engine change kept): tail-balanced
prefill chunks; Engram dedup; bare wide-cap increases; HC Q8 weight-only;
LM-head screening; DSpark confidence calibration/ratio-of-sums governor;
DSpark in-row branch/tree verification; DPM `high` vs `auto`; decode
router-wait micro-fusion; and all Session 13 expert-GEMV occupancy/tiling/
fold variants (warm expert kernels 190.3 GB/s overall: gate/up 200.7, down
171.5; sparse groups near the 225–250 GB/s practical ceiling; remaining gap is
SSD/miss wait and shared-group arithmetic).

## Known issues summary

Details and workarounds: `docs/KNOWN_ISSUES.md`.

- **DR-01** first requests cold until cache settles: mitigated by persisted
  hotness sidecar (fresh install 83–89% of warm; sidecar restart 95–98%).
- **DR-02** sampled decoding under speculation is not proven distributionally
  equivalent: use `temperature: 0`; no sampled figures published as headline.
- **DR-03** vision validated on one synthetic image only.
- **DR-04** single session; no batching.
- **DR-06** tight host headroom under `maximum` (wide prefill maps transient
  scratch); use lower memory profiles / close other workloads.
- **DR-07** DSpark can be weak or slower on low-acceptance prose.
- **DR-10** wide prefill maps transient scratch (bounded aliased layout cap
  9216 ≈ 2.08 GiB).
- **DR-11** sustained prefill derates after ~4.5 min (~140→119 W, ~2.66→2.53
  GHz; no edge thermal throttle); prefer DPM `auto`.
- **DR-16** cold fresh prefill is SSD-bound (~15 MiB expert reads/token).

Also: DR-05 disk prompt cache writes ~12 MB/short request; DR-08 long-context
retrieval is single-fact validated only; DR-09 load is SSD-bound (17–18 s
historical managed path 92–102 s; current device pages 16.6–18.1 s); DR-15
decode varies with cache warmth and acceptance.

## Non-default profiles

`flash` is the default EXL3 routed-expert lane on the standard backbone/host
and requires `EXL3_EXPERT_SIDECAR` or `--exl3-expert-sidecar` (fails closed
without a verified sidecar); `flash-exl3` is its legacy alias. `flash-iq2`
(and `flash-iq2-uncensored`) are the explicit opt-in faster/lower-quality
IQ2_XXS GGUF fallbacks with no Mia pack/sidecar requirement.
`flash-uncensored` adds the optional rank-1 LoRA adapter to the default EXL3
lane (runtime LoRA test passes; not headline-benchmarked). `high`/
`high-uncensored` require the external MXFP8 Engram and are lab/upstream-only.
`native*` require a separate lossless Native checkpoint and are not validated
in this fork release. `turbo` is an upstream experimental quantized candidate
and is not supported here.

## Repository infrastructure

- Clean build: `scripts/prepare-source.sh` applies all 25 patches to
  `vendor/gufo` (pinned v0.43.0) and writes `build/src/.deepriver-source.json`;
  `BUILD_TESTS=1 scripts/build.sh` builds and installs `bin/gufo` plus tests.
- Gates: `scripts/check-static.sh`, `scripts/check-publication.sh` (patch
  series, `patches/SHA256SUMS`, `patches/patched-tree.sha256`, no personal
  paths/credentials/compiled artefacts, Python/shell/JSON parse).
- Validation record: `docs/VALIDATION.md` (upstream history plus Sessions
  14–15 and S10 sections), `docs/EXL3-PORT.md` (§15–16 S9/S10), `docs/BENCHMARKING.md`,
  `benchmarks/data/README.md`,
  tracked frozen JSONs in `benchmarks/data/`, `benchmarks/data/index.csv`
  append-only. Session 1–13 exploratory optimization records are archived
  locally and not tracked.

## Historical upstream record

The fork is based on upstream DeepRiver Flash Server v0.5.0 (Gufo 0.43.0
migration, 2026-12-18) and its earlier v0.1–v0.4 campaigns. Historical
upstream details, earlier benchmark numbers and release notes remain in
`CHANGELOG.md` and in git history; they are not current fork claims. Report
index: `reports/README.md`.
