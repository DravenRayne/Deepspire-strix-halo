# Changelog

All notable changes to BlackRiver DeepRiver Flash Server are recorded here.

The format follows Keep a Changelog 1.1.0. Versions follow Semantic
Versioning 2.0.0. Every measurement below was taken on the reference machine
described in `PROJECT_STATUS.md`; a figure that does not exist is written as
"not measured yet" rather than estimated.

Scope note: the inference engine is upstream Gufo (MIT), pinned at commit
`b4ffa663343bc76d565d554a91a4985e8fe005e7` (version 0.43.0). BlackRiver
contributes the launcher, preflight, benchmark and validation tooling and the
base four-patch series; the Deepspire fork adds patch `0005` (optional construct
hook), the local Strix Halo optimization/tooling patches, the EXL3
routed-expert lane (default since v0.8.0) and the v0.7.1 review fixes for
**25 patches total** in `patches/`. The checkpoint is AtomicChat's quantization
of DeepSeek's model; the EXL3 sidecar is built offline from the Mia EXL3 pack
and is not redistributed. Entries below v0.8.0 are historical release records
and describe the opt-in/default semantics of their release.

## [0.8.0] - 2026-12-24 (default EXL3 lane; opt-in IQ2_XXS GGUF fallback)

Release: <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.8.0>

Project focus and default configuration moved to the higher-quality Mia EXL3
routed-expert lane after the Deepspire/DeepRiver split. The 25-patch engine
series and `bin/gufo` binary are unchanged
(`d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`).

### Changed
- **Default profile is EXL3 (`flash`):** `config/model-profiles.json` has
  top-level `"default": "flash"` and `flash` now uses `exl3: "sidecar"`,
  primary served name `Deepspire-V4.1-Flash-EXL3` with legacy aliases
  `blackriver-deepriver-flash-1214` and `ds-v4.1-flash-1214`. `flash-exl3`
  remains a hidden legacy compatibility alias. Default EXL3 fails closed with
  actionable setup/fallback instructions when the sidecar is missing,
  unreadable or invalid; there is no silent GGUF fallback.
- **Opt-in GGUF fallback:** `flash-iq2` (`Deepspire-V4.1-Flash-IQ2XXS`, same
  two legacy aliases, `exl3: "none"`) and `flash-iq2-uncensored` replace the
  old IQ2_XXS primary role. `flash-uncensored` is now the EXL3 lane + LoRA.
  Named `flash-iq2` profiles suppress global `EXL3_EXPERT_SIDECAR` /
  `DS41_EXL3_SIDECAR` and pass preflight `--disable-exl3`; explicit
  `--exl3-expert-sidecar` / `EXTRA_ARGS` still opts in.
- **Deterministic default profile resolution:** bare `./start.sh` applies
  `DEEPRIVER_DEFAULT_PROFILE` (tracked default `flash`, built-in fallback
  `flash`); `none`/`off` disables implicit profile application for custom
  configs; `--profile ID` always wins. `--list-profiles` adds a `default`
  column; `--print-config` prints served aliases and the routed-expert lane.
- **Served names/aliases:** profiles support multiple aliases; both target
  profiles retain `blackriver-deepriver-flash-1214` and `ds-v4.1-flash-1214`.
- **Getting Started / provisioning:** new `scripts/setup-models.sh` (pinned
  AtomicChat IQ2_XXS base + vision, pinned raw MicaQuant MRE IQ2_XXS DSpark
  drafter, Mia EXL3 source pack, local sidecar build + full verify, disk check,
  idempotent skip, `--download-only`, `--skip-download`, `--skip-sidecar-build`,
  `--keep-source`, `--write-config`, `--dry-run`); README §3 documents the
  one-command and exact manual flows, overlay block, smoke test, disk plan
  (~445 GiB peak / ~335 GiB steady / ~236 GiB fallback-only), and fallback.
  README Getting Started is the node-zero entry point; INSTALLATION links to it.
- **Drafter assets:** `config/model-manifest.json` pins the raw MicaQuant MRE
  IQ2_XXS drafter (`DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf`,
  4,139,505,728 B, SHA-256 `7e530a85…`) and records EXL3 source/sidecar
  identity. The standalone engine needs no sparse padding (the old
  8,506,279,680-byte padded copy was only for a retired external launcher size
  guard). `config/deepriver.local.env.example` is EXL3-primary.
- **Docs/tests:** README, OPERATIONS, INSTALLATION, MEMORY-BUDGET,
  KNOWN_ISSUES (DR-18 rewrite + DR-21 provisioning), VALIDATION §25,
  BENCHMARKING §0, EXL3-PORT §19, ARCHITECTURE, BUILD, STRIX-HALO,
  PROJECT_STATUS, CHANGELOG, `benchmarks/data/README.md` reframed for default
  EXL3 + opt-in IQ2_XXS; `tests/test_tools.py` adds default/explicit EXL3
  fail-closed, default profile resolution/opt-out, served names/aliases,
  `flash-iq2` suppression, legacy alias, `--list-profiles` marker and setup
  helper tests. Historical S14 frozen records are relabelled as the opt-in
  IQ2_XXS baseline; a fresh frozen default EXL3 suite/report was recorded at
  the default resolved cache (see Measured and
  `docs/2026-12-24-deepriver-v0.8.0-default-exl3-release.md`).

### Measured (fresh default EXL3 frozen suite, 2026-12-24)
- Default `flash` EXL3 lane on unchanged 25-patch binary `d85c720f…`, automatic
  84.84 GiB cache, served `Deepspire-V4.1-Flash-EXL3`, no construct block:
  warm DSpark decode medians **52.24 / 27.86 / 48.45 tok/s** code/prose/
  reasoning (min–max 49.82–53.09 / 26.63–27.95 / 47.87–48.63; acceptance
  86.5 / 53.3 / 80.8%); cold-first decode 33.17 / 22.07 / 41.11 tok/s.
- Fresh prefill cold-first/warm: **883.91 / 954.40 / 1,241.05 / 1,319.83 /
  1,366.01 tok/s** at 8K cold and 4K/8K/16K/32K warm (all cached=0).
- Prompt cache `repeat-4k`: 4,127/4,127 warm cached; 4-turn agent 737 prompt /
  349 generated in 14.545 s = 23.99 tok/s; load 22.31 s, seed 11,000/12,808
  experts from 72.60 GiB in 15.67 s; 84.84 GiB allocated; 98.7% route hits.
- Code/reasoning greedy hashes deterministic; prose produced 2 distinct greedy
  text hashes across 6 measured runs (DR-18 EXL3 DSpark-on nondeterminism
  remains; S9b saw 4). Raw records/summary in `benchmarks/data/20261224-*v0.8-default-exl3-*.json`;
  report `reports/0031-v0.8-default-exl3-frozen-benchmark.md`.
- Benchmark framing: Session 14 frozen records relabelled as the **opt-in
  IQ2_XXS GGUF fallback baseline**; S9b matched-cache paired study remains the
  paired speed comparison (EXL3 5.2–9.7% slower DSpark-on decode, 8.3–9.4%
  slower DSpark-off, 10.6–23.9% slower prefill; all speed gates clear).

### Validation
- `scripts/check-static.sh`, `scripts/check-publication.sh`,
  `scripts/check-publication.sh --history`; all Python/loader suites
  (`tests/test_tools.py`, `test_benchmarks.py`, `test_reports.py`,
  `test_exl3_ref.py`, `test_exl3_sidecar.py`, `test_quality_tools.py`).
- Launcher matrix: default EXL3 dry-run/print-config -> `routed experts EXL3
  sidecar ...`, served primary/aliases; missing/invalid sidecar fail-closed
  with setup/fallback hint; `flash-iq2` dry-run GGUF with global EXL3 env
  suppressed; legacy `flash-exl3`; default resolution via
  `DEEPRIVER_DEFAULT_PROFILE` and `none` opt-out.
- Live default EXL3 smoke on the lab host with raw MicaQuant drafter:
  `/ready`, `/v1/models` lists `Deepspire-V4.1-Flash-EXL3` plus both aliases,
  greedy `Paris` via primary and `ds-v4.1-flash-1214` alias, clean `./stop.sh`.
- Setup helper run against lab assets (`--skip-download --keep-source`):
  base/vision/drafter manifest sizes, drafter SHA-256, `model_compat_check.py`
  and full 15,360-record sidecar verify passed; existing sidecar skipped build.
- Release record: `docs/2026-12-24-deepriver-v0.8.0-default-exl3-release.md`.

## [0.7.2] - 2026-12-24 (cleanup: sanitized history, rebuilt sidecar, matched-cache S9b rerun)

Release: <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.7.2>

Cleanup update for the v0.7.1 release; engine binary and 25-patch series are
unchanged (`bin/gufo` SHA-256
`d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`). The default GGUF lane and opt-in `flash-exl3` semantics are unchanged.

### Changed
- **Sanitized git history / standalone repository:** all 117 commits, branches
  and annotated tags were rewritten with `git filter-repo` to replace the old
  lab hostname and private model-root paths in historical blobs (same HEAD
  tree). The fork was deleted and recreated as a standalone public repository
  with no fork parent, restoring all sanitized branches, tags and six releases;
  old pre-sanitize SHAs no longer resolve (see `docs/KNOWN_ISSUES.md` DR-20).
- **Upstream credits:** README now explicitly credits Gufo (MIT), BlackRiver
  DeepRiver Flash Server (MIT) and Crucible (Apache-2.0), with pins and licence
  details in `THIRD_PARTY_NOTICES.md`.
- **Publication history gate:** `scripts/check-publication.sh --history` now
  excludes the gate script's own pattern-list source lines from the diff scan
  (commit `e91c5be`); both current-tree and `--history` gates pass on the
  rewritten history and patch manifests.
- **Rebuilt EXL3 sidecar:** current builder produced the generation layout
  (`CURRENT`, immutable `generations/<id>/`, top-level hardlinks) with
  unchanged deterministic identity (`sidecar_id=59d408df…`,
  `bin_sha256=2e0b6f91…`, 106,005,135,360 bytes, 15,360 records). Full offline
  verifier passed all records + source fingerprint/bias scan; `DS41_EXL3_VERIFY_BIN=1`
  live smoke loaded and returned `Paris`; default startup keeps whole-bin
  verification opt-in; local untracked overlay switched.
- **Docs/evidence:** S9b matched-cache paired speed rerun records, summary,
  consistency tests and report `reports/0030-exl3-matched-cache-speed.md`;
  README, PROJECT_STATUS, EXL3-PORT, VALIDATION, KNOWN_ISSUES, benchmark data
  index and this changelog updated.

### Measured (S9b matched-cache paired rerun, commit `e91c5be`)
- Both lanes used the same explicit `--expert-cache-bytes 85899345920`
  (80.00 GiB; the planned 86.81 GiB exceeded that run's 84.0 GiB preflight host
  room), fresh server processes per lane/arm, `CACHE_DISK=off`,
  `DS41_EXPERT_HOTNESS=0`, explicit `DS41_DS_EXPERT_TOPP=0.60` /
  `DS41_DS_EXPERT_MIN_K=2`, and server-bound `run_manifest`
  (`provenance_complete=true`) in every raw record.
- Warm DSpark decode median (min–max, n=6): EXL3 51.92 / 26.90 / 49.25 tok/s
  code/prose/reasoning vs IQ2_XXS 57.48 / 28.37 / 52.12 (−9.7% / −5.2% / −5.5%);
  DSpark off 22.36 / 22.62 / 22.47 vs 24.69 / 24.67 / 24.58 (−9.4% / −8.3% /
  −8.6%).
- Fresh prefill cold-first/warm: EXL3 4K 796.20 / 1,033.91, 16K 1,226.96 /
  1,330.41, 32K 1,366.99 / 1,369.11 tok/s vs IQ2_XXS 1,046.17 / 1,288.54,
  1,469.71 / 1,550.32, 1,587.69 / 1,531.10 (10.6–23.9% slower).
- Load/seed: EXL3 21.48 s load, 10,395/11,895 experts from 69.72 GiB in 15.10 s;
  IQ2_XXS 18.80 s load, 9,980/9,993 from 79.87 GiB in 15.00 s; both 80.00 GiB
  allocated cache; wide prefill acquires all `mapped=1`/`released_bytes=0`.
- Caveat: EXL3 DSpark-on prose produced four distinct greedy text hashes across
  six measured runs (all other arms deterministic); flagged for follow-up. This
  rerun supersedes only the historical S9 speed-cache-budget caveat, not the S9
  quality-panel or provenance caveats.

### Validation
- `scripts/prepare-source.sh` 25 patches no rejects; patch manifests verify;
  `bin/gufo` unchanged from v0.7.1.
- `scripts/check-static.sh`, `scripts/check-publication.sh`,
  `scripts/check-publication.sh --history`, Python suites (including new
  `S9bMatchedCacheTests`) and `scripts/test-loader.sh` pass.
- Release record: `docs/2026-12-24-deepriver-v0.7.2-cleanup-release.md`.

## [0.7.1] - 2026-12-24 (v0.7.0 review-fixes bugfix update)

Release: <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.7.1>

Bugfix and hardening update addressing the v0.7.0 final review. The default
`flash` / IQ2_XXS GGUF lane and opt-in `flash-exl3` semantics are unchanged.
The fork patch series grows from 24 to **25 patches**
(`patches/zzzzzzzzzzzzzzzzzzzzz-local-deepriver-v0.7.1-review-fixes.patch`).

### Fixed
- **Launcher/planner:** named non-EXL3 profiles now scrub both sidecar env
  variables and pass preflight `--disable-exl3`; real-preflight integration
  tests cover EXL3-only/DS41-only/both env and native/Turbo; duplicate
  `EXTRA_ARGS` rejected before preflight; base-10 normalization and strict
  shared 64-bit parsing (overflow rejected); `PREFILL_BATCH` enforced as a
  multiple of 16 in 16..4096; explicit `EXPERT_CACHE_BYTES=0` rejected;
  `CACHE_RAM_BYTES` automatic/off/explicit handled distinctly; demand/prefetch
  stage rows, geometry-based Engram pinned staging, DSpark F16→F32 widening
  and KV/index rows mirrored in the planner; EXL3 serving headroom included in
  the GTT ceiling.
- **Sidecar:** builder rolls back `CURRENT` on post-commit fsync failure
  (preserving new generation if rollback fails) and commits pointer before
  legacy links; verifier requires `manifest.json["bin_sha256"]` for full/flat
  layouts, compares with `CURRENT`, rechecks manifest/JSON/CURRENT mutation and
  retries concurrent first publication; runtime re-reads `manifest.tsv` and
  adds opt-in `DS41_EXL3_VERIFY_BIN=1` whole-bin verification.
- **Engine/kernels:** rebatched `eval_rows` fixes `argmax_offset`, shared logits
  placement and resident metadata; snapshot `comp_layer` validated; padded
  GEMM raw-buffer/padded-row bounds, tile-column resource checks and public API
  bounds hardened; out-of-range expert IDs >=384 dropped/zeroed consistently;
  independent up/down width masks; split-wide routed-plan budget accounted;
  verify supports cap-8 buckets; `pack_up` requires `drop_out`; output scaling
  matches host `(v*kHadNorm)*svh`; `UseGrouped` matches runtime; chunk tails
  use grouped WMMA for every chunk; `NeedsThirdWord`/documented width scope
  updated; grouped height header contract corrected.
- **Expert store:** grant bounds actual physical allocations (margins,
  alignment, page rounding); failed async uploads synchronize before
  destination reuse; `Release(0)` holds cache; OOM-safe handle ownership;
  eligible-only victim lists; exact-budget/release-0 tests added.
- **Quality harness:** `compare_logits.py` validates panel schema/counts and
  all per-document `ids_sha256`, checks all logits rows including final
  unscored row, uses explicit disjoint `overlap` K bin, document-preserving
  100-token blocks + final partial blocks and document SE/bootstrap CI; CPU
  tests added. S9 tracked JSON/text/report re-scored and corrected: EXL3 FP32
  dNLL −0.01472, block SE 0.01266 (1.16 SE), document SE 0.01661, bootstrap
  95% CI [−0.04357, +0.01878]; BF16 dNLL −0.00308 block SE 0.00344; low-K
  1,140 / high-K 7,015 / overlap 37.
- **Provenance/publication:** campaign records bind to server by base URL with
  NUL cmdline/env/exe hash, shlex parsing, no client-env sidecar fallback and a
  `run_manifest`; hostnames/private paths sanitized; publication gate scans
  private model roots, hostnames and history output files, fails on
  missing checksum manifests; `BUILD-INFO` includes binary hash/version;
  opt-in self-hosted `gpu-exl3` CI job added; docs/whitespace cleaned.

### Validation
- Clean-tree `scripts/prepare-source.sh` (25 patches, no rejects) +
  `BUILD_TESTS=1 JOBS=8 scripts/build.sh` pass; `bin/gufo` SHA-256
  `d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`.
- CTest clean run 22 passed + 2 asset-gated skipped; with local assets
  `exl3_format`, `exl3_manifest`, `exl3_store`, `exl3_moe`, `expert_store`,
  `expert_stream_test` pass; `text_lora` standalone passes with real first
  shard. Python suites (`test_tools`, `test_exl3_ref`, `test_exl3_sidecar`,
  `test_benchmarks`, `test_reports`, `test_quality_tools`) and
  `scripts/check-static.sh` pass.
- `scripts/check-publication.sh` current-tree gate passes; `--history` flags
  pre-existing historical hostname/private-path blobs (DR-20, documented;
  history filtering required before a public mirror push).
- Launcher dry-runs pass for default GGUF, named non-EXL3 suppression and
  `flash-exl3` (2.59 GiB chunk scratch; 86.15 GiB cache). Session record:
  `docs/2026-12-24-deepriver-v0.7.1-review-fixes-release.md`.

## [0.7.0] - 2026-12-23 (opt-in EXL3 routed-expert lane)

Release: <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.7.0>

Feature release adding an **opt-in** EXL3 (`mul1`) routed-expert lane on the
standard DeepSeek V4.1 Flash 1214 Strix Halo target. The default `flash` /
IQ2_XXS GGUF lane is unchanged when the sidecar is unset. The engine pin stays
at Gufo v0.43.0; the fork patch series grows from 15 to **24 patches**
(`patches/zzzzzzzzzzzzzzzzzzzz-local-deepriver-exl3-quality.patch` is the last
EXL3 patch; `patches/SHA256SUMS` and `patches/patched-tree.sha256` verify the
complete set).

### Added
- **EXL3 format/manifest/store (S1–S3):** `tools/exl3_ref.py` NumPy/C++
  host oracles (`runtime/exl3_format.h`), sidecar v3 builder
  `tools/build_dsv41_expert_sidecar.py` and offline full verifier
  `tools/verify_exl3_sidecar.py`, pure-host manifest validator
  (`runtime/exl3_manifest.{h,cpp}`, pinned Mia checkpoint fingerprint and
  optional `sidecar_id`, immutable `generations/`/`CURRENT`, fail-closed
  `.bias`/marker/alignment/bounds checks), and a variable-record
  `gufo::expert_stream::Store` mode with expert-aware size classes, 4 KiB
  alignment, eager demand stride and no adjacent-record coalescing.
- **EXL3 kernels and wiring (S4–S8):** `kernels/rocm/exl3_common.h` and
  `ds41_exl3_moe.hip.cpp` (decode GEMV for width codes {1,15,2,25}, exact
  generic GEMV, multi-row cap-8 kernel, verify cap-6 path, fused SwiGLU/down
  input transform, FP32 epilogues plus `DS41_EXL3_ROUND_BF16=1` toggle) and
  `ds41_exl3_routed.hip.cpp` (grouped WMMA prefill with height 32/128 tiles,
  mixed-K per-workgroup dispatch, pack up/down, route grouping). `exl3_moe()`
  is wired into `v41_decode.cpp` for single-row decode, n=2..16 verify, and
  chunked grouped prefill (default `DS41_EXL3_CHUNK_ROWS=9216`, split-wide
  chunk scratch accounted in the planner); GPU tests `exl3_store_test`,
  `exl3_moe_test` (synthetic widths + real Mia layer-0 sidecar parity) and
  CPU tests `exl3_format_test`, `exl3_manifest_test` pass with no kernel spills.
- **Opt-in launcher and configuration (S10):** new `flash-exl3` profile in
  `config/model-profiles.json` (`DeepRiver-V4.1-Flash-EXL3`), launcher flag
  `start.sh --exl3-expert-sidecar PATH`, `EXL3_EXPERT_SIDECAR` config/env
  (with `DS41_EXL3_SIDECAR` fallback), `--list-profiles` EXL3 availability
  column, and `--print-config` routed-expert lane line. Named non-EXL3
  profiles stay on GGUF when `EXL3_EXPERT_SIDECAR` is set globally; the
  `flash-exl3` profile fails closed without a readable sidecar; native/Turbo
  backbones reject it. `tools/preflight.py`, `tools/memory_budget.py` and
  `benchmarks/campaign.py` recognize the sidecar; the planner validates the
  sidecar manifest/bin and accounts for the 98.72 GiB record set, 2.585 GiB
  split-wide chunk scratch, 1 GiB serving headroom (3 GiB non-serving reserve)
  and 512 MiB wide-prefill margin. `docs/OPERATIONS.md`,
  `docs/MEMORY-BUDGET.md`, `docs/EXL3-PORT.md` §16 and
  `config/deepriver.local.env.example` document build/selection/memory/known
  limitations.
- **Quality harness and evaluation (S9):** `ds41_load_probe --tokenize-raw
  --documents DIR [--routes]` per-document reset logits/routes and
  `compare_logits.py --panel` (per-domain/per-document NLL/PPL, 100-token
  block-SE dNLL, both-direction KL, top-1, K/projection slices); frozen
  32-document / 8,192-transition held-out panel in
  `benchmarks/quality/panel/` (manifest SHA-256 `5a2ee217…`), report
  `reports/0029-exl3-session9-evaluation.md`.

### Measured (same binary; speed-lane cache budgets differed — see S9 report; clean S9 commit `049fa68`)
- Held-out panel NLL/PPL: EXL3 FP32 **0.76145 / 2.141** vs IQ2_XXS
  0.77617 / 2.173 (re-scored with document-preserving blocks: dNLL −0.01472,
  block SE 0.01266 = 1.16 SE; document SE 0.01661, document bootstrap 95% CI
  includes zero; preliminary; KL top-1 87.23%); per-domain caveats:
  code/prose/reasoning better, wiki +0.0845 NLL; low-K-heavy tokens +0.07303,
  overlap-boundary +0.28810, high-K-heavy −0.03058. BF16 arm 0.75836 / 2.135
  (finite, deterministic, vs FP32 dNLL −0.00308 SE 0.00344, top-1 96.40%). Speed lanes used uncontrolled
  tuned-maximum cache budgets that differed (EXL3 86.81 GiB vs IQ2 91.20 GiB
  DSpark-on); S9 provenance limitations are recorded in the report.
- Warm decode DSpark on (median code/prose/reasoning): EXL3 **55.53 / 30.98 /
  48.35** tok/s vs IQ2_XXS 54.61 / 30.99 / 50.41 (kill line 20/12 cleared);
  DSpark off 22.78 / 22.79 / 22.60 vs 24.72 / 24.72 / 24.72.
- Fresh prefill cold 4K/16K/32K **907.3 / 1,295.3 / 1,360.6** tok/s, warm
  1,083.2 / 1,352.8 / 1,382.2 (16K gate 500 tok/s cleared ~2.6×; ~14–16%
  slower than IQ2_XXS).
- Load/seed: EXL3 20.50 s load; 11,414/13,082 experts (75.48 GiB) in 14.29 s,
  86.81 GiB cache, 99.9% route hits, 0.52 MiB/token, 15.21 ms host wait/token.
- Correctness: greedy "The capital of France is" → `Paris` (repeat identical);
  rows 17–63 coherent; feature suite 10/10 both lanes; EXL3 + LoRA coherent;
  sidecar-unset GGUF lane unchanged.

### Fixed
- `tools/verify_exl3_sidecar.py`: a concurrent sidecar generation rebuild can
  rename/unlink legacy top-level hardlinks before/after the `CURRENT` switch,
  changing only ctime/nlink on the old immutable generation; the verifier now
  retries that metadata-only change (or a moved `CURRENT`) instead of
  reporting tamper, while active-generation size/mtime/content mutation still
  fails closed. `tests/test_exl3_sidecar.py` passes repeatedly (8/8 runs).

### Validation
- Clean-tree `scripts/prepare-source.sh` (24 patches, no rejects) +
  `BUILD_TESTS=1 JOBS=8 scripts/build.sh` → pass; 24 ctest targets (22 passed
  clean; `exl3_format` and `text_lora` skip without local asset env and pass
  when asset env is set) including EXL3 format/manifest/store/moe plus
  `expert_stream_test`; `bin/gufo` SHA-256
  `a21afc3b7094f478daac3c8c5a7b323711ad0fcdbf9fdd8c418fff3f4cd04885`.
- `python3 tests/test_tools.py`, `tests/test_exl3_ref.py`,
  `tests/test_exl3_sidecar.py`, `scripts/test-loader.sh` pass; new launcher
  profile/preflight/sidecar tests cover missing/global/explicit/duplicate
  sidecar selection; concurrent-generation verifier retry fix passes 8/8 runs.
- `scripts/check-static.sh` and `scripts/check-publication.sh` (including
  `--history`) pass.
- `start.sh --dry-run --profile flash-exl3 --exl3-expert-sidecar <sidecar>`
  passes with EXL3 budget; live launcher smoke through `flash-exl3` reaches
  ready with the full sidecar and returns coherent greedy output; server
  stopped cleanly. Full S10 record:
  [`docs/2026-12-23-deepriver-session-s10-exl3-release.md`](docs/2026-12-23-deepriver-session-s10-exl3-release.md).

### Known limitations
- Routed experts only (dense/shared/router/head/Engram/DSpark remain GGUF; no
  EXL3 MTP); no `.bias` support (secondary packs fail closed); no TP2, expert
  tails, routing trace or sub-expert overlap; quality win is narrow (~1 block
  SE) with wiki-domain and low-K regressions; prefill ~14–16% slower than
  IQ2_XXS; default lane with sidecar unset is unchanged.

## [0.6.2] - 2026-12-22 (bugfix update: engine review fixes)

Release: <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.6.2>

Bugfix release for the engine patch series, analysis tools, benchmark harness
and tests. Adds `patches/zzzzzzzzzz-local-deepriver-review-fixes.patch` (15
patches total) and fixes the remaining findings from the second review. No new
model or GPU benchmark numbers are claimed.

### Fixed
- **Engine patch series (`zzzzzzzzzz-local-deepriver-review-fixes.patch`):**
  - bounded wide-prefill replay uses the wide `h2` scratch for the `pre[0]`
    move instead of the narrow `pre[1]` buffer, so `kept > S` cannot overflow;
  - `split_engram_layer` drains every submitted Engram ticket on all exits
    before its input vector or pinned host rows can be destroyed;
  - shard discovery uses a separate bound for skipped metadata strings, so
    valid GGUFs with >64 KiB metadata strings are accepted;
  - Engram row-type allowlists agree across discovery, startup and host row
    decoding (`Q8_0`, `Q5_K`, `Q6_K`, `IQ4_NL`, `MXFP8`);
  - `DEEPRIVER_CONSTRUCT` content digest is part of prompt-cache identity;
  - routing-hotness fingerprint includes shard identity/header content and the
    selected Engram file identity/header;
  - MXFP8 dense scale conversion handles subnormal and wide E8M0 scales via
    FP32 products instead of dropping or clamping them silently;
  - GEMM statistics validate arguments before reading the plan trailing array
    and use the correct trailing-array offset;
  - adaptive draft `best_width` applies `verify_scale` to the plain-step
    baseline as well as candidate widths.
- **Tools:** Turbo planner normalizes per-layer reads using
  `layer_token_rows`/`top_k`; GGUF inspector uses 36-byte Q8_1 blocks, rounds
  partial blocks up and names type 43 `MXFP8`; compatibility checking enforces
  dense/routed type policies, validates gate/up/down independently and guards
  malformed split/Engram metadata; LoRA budgets use full factor size
  (conservative) instead of assuming FP16 conversion; native-manifest sidecar
  parsing accepts two-field `sha256sum` lines, hashes Engram with `--hash`,
  rejects duplicate tensors and checks split counts across all shards;
  preflight guards missing Engram files, failed `ldd`/`rocminfo` checks and
  timeouts, verifies recorded Engram digests when available and documents its
  non-pinned optional-file policy; memory-budget validates CLI values and
  separates explicit-cache validity from the automatic 8 GiB floor.
- **Benchmarks and tests:** regression probe uses log byte offsets and
  correlates all requests in order; `bench.py` no longer substitutes SSE chunk
  counts for missing `completion_tokens`; Turbo eval catches timeouts/failures
  and returns nonzero on failed tasks; unused native-repro `--greedy` removed;
  JSON output paths use `abspath`; summaries filter missing metrics and profile
  readiness fails explicitly; trace histogram rejects out-of-range expert IDs;
  Prometheus parsing handles labels and optional timestamps; benchmark scripts
  accept `--base-url`/`--model`; `verify_features` reports skipped checks
  separately; `needle` returns nonzero on retrieval misses; the test runner
  isolates exceptions and adds CPU-only synthetic coverage.

### Validation
- `python3 tests/test_tools.py`: all passed (new GGUF, compatibility, memory,
  planner, stats, probe, native-manifest and benchmark regressions).
- `scripts/test-loader.sh`: all patches apply cleanly; `shard_layout` synthetic
  tests pass, including large skipped metadata strings and type allowlists.
- Engine compile check on the reference host (`cmake --build build/out --target
  gufo` with `zzzzzzzzzz-local-deepriver-review-fixes.patch` applied): passed.
- `scripts/check-publication.sh --history`: publication gate OK.
- No GPU/model workloads or new benchmark measurements were run.

## [0.6.1] - 2026-12-22 (bugfix update)

Release: <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.6.1>

Bugfix release for the launcher, preflight, benchmark harness and test/CI
tooling; the engine, 14-patch series, model manifest and release binary are
unchanged. Addresses the Deepspire review findings (no engine change; no new
model measurements).

### Fixed
- **Preflight:** validate the enabled `DSPARK_MODEL` / `MMPROJ_MODEL` paths
  instead of always checking the manifest's optional dspark/mmproj entries;
  skip disabled optional roles and report empty enabled paths.
- **Launcher configuration:** shared `scripts/load-config.sh` used by both
  `start.sh` and `stop.sh`, so `DEEPRIVER_BASE_CONFIG` and the local overlay
  are honored by `stop.sh`; `stop.sh --force` now sends SIGKILL immediately.
- **build-watch:** propagate Ninja's non-zero exit status instead of exiting 0.
- **CI and build:** GitHub checks now run `tests/test_tools.py` and
  `scripts/test-loader.sh`; `BUILD_TESTS=1 scripts/build.sh` no longer
  discards test-target build failures and runs the CTest tests; `build.sh`
  honors `CMAKE_HIP_ARCHITECTURES` (default `gfx1151`).
- **Benchmarks:** `bench/bench.py` retains streamed `reasoning_content`;
  `benchmarks/campaign.py` records `reasoning_sha256` and `output_sha256`
  covering both content and reasoning (existing `text_sha256` remains
  content-only); standalone prefill benchmarks use a unique prefix and
  `cache_prompt: false`.
- **Smaller fixes:** `start.sh --list-profiles` no longer emits spurious
  ERR-trap messages for missing optional model directories;
  `scripts/validate-native-smoke.sh` has an EXIT/INT/TERM cleanup trap;
  `scripts/convert-native.sh` creates and checks the output directory's
  filesystem.

### Changed
- Documentation drift corrected: `ROADMAP.md` and `docs/BUILD.md` reference the
  current 14-patch series; `docs/HARDWARE.md` includes the Session 9
  thermal/power measurements (DR-11); `docs/OPERATIONS.md` and
  `docs/KNOWN_ISSUES.md` document that an empty `CACHE_DISK` means the project
  cache while `off`/`none`/`no`/`0` disables persistence, and clarify
  configuration precedence.

### Validation
- `python3 tests/test_tools.py`: all passed, including new regressions for
  preflight optional paths, base-config stopping, build-watch exit propagation,
  quiet `--list-profiles`, reasoning retention/hash and cache-busted prefill.
- `scripts/test-loader.sh`: loader tests OK.
- `scripts/check-publication.sh --history`: publication gate OK.
- No engine binary or patch changes; no benchmark numbers changed.

## [0.6.0] - 2026-12-22 (first Deepspire Strix Halo release)

Release: <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.6.0>

First published release of the Deepspire Strix Halo fork. Scope is one supported
target: DeepSeek V4.1 Flash 1214 (pinned AtomicChat IQ2_XXS backbone + embedded
IQ4_NL Engram, MRE IQ2_XXS padded DSpark, BF16 vision) on a 128 GB unified-memory
`gfx1151` host. Historical upstream v0.2–v0.5 entries follow.

- **Supported configuration / non-goals:** single-session local inference server
  for the pinned IQ2_XXS + IQ4_NL target only; not multi-user batched serving, a
  generic ROCm engine for other GPUs/models/quants, or a conversion/quantization
  tool. Requirements and model acquisition: `README.md` §2 and
  `config/model-manifest.json` (model weights are separate and are not
  redistributed in this repository or attached to the release).
- **Known limitations:** concise summary in `README.md` §7 and full details in
  `docs/KNOWN_ISSUES.md` (DR-01 first-request warm-up, DR-02 sampled speculative
  equivalence unproven, DR-03 vision synthetic-only validation, DR-04 no
  batching, DR-06 host headroom, DR-07 weak prose acceptance, DR-10 wide-prefill
  scratch, DR-11 sustained-prefill derate, DR-16 SSD-bound cold prefill).
  Sampled decoding is secondary only and no sampled throughput is a headline
  number.
- **Checksums/validation:** release binary `bin/gufo` SHA-256
  `9298d82045dd119f9048e3c0a68c2bfac4fdfe2fefe4f87002fd4641095ee730`;
  upstream Gufo pin `b4ffa663343bc76d565d554a91a4985e8fe005e7`; patch-manifest
  gates in `patches/SHA256SUMS` and `patches/patched-tree.sha256`; frozen
  benchmark records and reproduction steps in `benchmarks/data/` and
  `docs/BENCHMARKING.md` §0.

### Added
- **Release-validation tooling:** `scripts/prepare-source.sh` + `BUILD_TESTS=1
  scripts/build.sh` now also builds `expert_stream_test` in test mode; Session
  15 release notes record the clean-tree build, full test set, gates, smoke
  matrix and published tag.
- **14-patch fork series** on upstream Gufo 0.43.0 (`b4ffa66`): five base
  DeepRiver patches plus nine local patches — performance/telemetry, optional
  lossy pruning controls, Q3_K kernels, selected upstream v0.44 fixes,
  Strix Halo device pages, persisted routing hotness, bounded wide prefill,
  aliased wide scratch and greedy prompt-lookup shadow views.
- **Persisted routing hotness** (`zzzzzz-local-deepriver-hotness.patch`):
  fingerprint-keyed `<first-shard>.expert-hotness` sidecar blended into the
  cache seed; `DS41_EXPERT_HOTNESS=0` disables or an explicit path overrides.
- **Bounded/aliased wide prefill** (`DS41_WIDE_SPLIT=1`,
  `DS41_WIDE_PREFILL_ROWS=9216`): 2,126 MiB transient scratch (0.297 MiB per
  extra row), zero cache releases, bit-identical greedy/top-10 outputs.
- **Greedy prompt-lookup shadow views**
  (`zzzzzzzzz-local-deepriver-shadow-lookup.patch`): JSON-escaped, `+`-prefixed
  and space-prefixed prompt views verified on the existing 16-row path; sampled
  paths unchanged.
- **Frozen reproducible greedy benchmark suite (Session 14):** protocol,
  commands and raw records in `benchmarks/data/` (decode, fresh prefill,
  prompt cache, agent, fresh-install/sidecar probes and summary).

### Changed
- Rewrote `README.md` around the single supported model/hardware target,
  non-goals, model acquisition, architecture, frozen greedy benchmarks,
  sampled-decoding caveat, known limitations, non-default profile status,
  patch table and release validation.
- `benchmarks/campaign.py` accepts `--base` and `--model` for the lab port and
  model id; `scripts/check-static.sh` honors `DSPARK_MODEL` and `MMPROJ_MODEL`
  from the local overlay.
- Updated `STRIX-HALO.md`, `PROJECT_STATUS.md`, `docs/KNOWN_ISSUES.md`,
  `docs/BENCHMARKING.md`, `docs/VALIDATION.md` and `benchmarks/data/README.md`
  for the current 14-patch state and Session 13 outcome.

### Validation and measurements
- Session 15 release rebuild from a fresh `build/out` (`scripts/prepare-source.sh`
  + `BUILD_TESTS=1 JOBS=8 scripts/build.sh`): `bin/gufo` SHA-256
  `9298d82045dd119f9048e3c0a68c2bfac4fdfe2fefe4f87002fd4641095ee730`,
  `gufo version 0.43.0-deepriver (b4ffa66…)`. The frozen numbers below were
  measured on the identical-source Session 14 clean build
  `fa06c444736f1df9a7754472fa5ef8491036d1a7ae2cc04e00961ffb62b01d87`; the
  release rebuild reproduced the same greedy output hashes in smoke.
- All 10 engine tests plus the real-model LoRA runtime test pass;
  `scripts/check-static.sh` and `scripts/check-publication.sh` pass.
- Session 15 smoke matrix on the release binary: fresh-install without sidecar
  first requests 44.87 / 29.26 / 40.20 tok/s vs warm 54.06 / 32.75 / 46.45
  (83.0% / 89.3% / 86.5% of warm); restart with saved sidecar first requests
  50.97 / 32.63 / 43.45 tok/s (94.3% / 99.6% / 93.5% of fresh warm, 98.7% /
  103.3% / 98.2% of frozen), identical greedy hashes. `/health`, `/ready`,
  `/v1/models`, `/slots`, greedy chat (`Paris`), prompt-cache restore
  (2,506/2,506 warm cached tokens, 0 prefilled), and one sampled request all
  returned HTTP 200; live `flash-uncensored` LoRA profile listed the adapter on
  `/lora-adapters` and returned HTTP 200; final state ready via
  `deepriver-run flash` launcher.
- Frozen greedy decode (warm 2+6 × 128 tokens): code **51.62** (49.81–51.76)
  tok/s at 88.0% acceptance, prose **31.60** (31.17–31.81) at 68.4%, reasoning
  **44.23** (42.50–44.98) at 84.1%; greedy hashes `99f7730d509e…` /
  `d9f6289a5834…` / `44428c7eb02c…`.
- Fresh prefill: cold first 8,192-token request **1,249.44** tok/s; warm fresh
  4,096 / 8,192 / 16,384 / 32,768 content tokens → **1,172.94 / 1,326.37 /
  1,558.01 / 1,594.13** tok/s; load 16.62 s (11,234/11,254 experts, 88.60 GiB
  seed).
- Fresh-install smoke without sidecar: first requests at 83.1% / 88.6% / 86.1%
  of warm; after graceful sidecar save and restart: 95.0% / 98.1% / 94.5% of
  warm; byte-identical greedy output.
- Session 13 expert-GEMV profile: warm expert kernels sustain 190.3 GB/s
  (gate/up 200.7, down 171.5) over 381.5 GB; bounded occupancy/tile/fold
  variants failed the ≥2% paired gate, so no kernel change was kept.

### Upstream `[Unreleased]` (PR #12)

### Added
- **Optional `DEEPRIVER_CONSTRUCT` prompt hook (PR #12, contributed by
  @DravenRayne).** `patches/0005-deepseek-construct-hook.patch` reads a text
  file named by the `DEEPRIVER_CONSTRUCT` environment variable once per process
  and prepends its contents to the initial system block: after the Reasoning
  Effort line when thinking is enabled, or as the initial system block when
  thinking is off. Unset keeps the stock render unchanged; a set but
  unreadable or empty file fails loudly with HTTP 400 `invalid_prompt`.
  Validated on v0.5.0 with thinking on/off, tool calling, vision, cache
  isolation across default/construct-A/construct-B restarts and the existing
  chat-template/unit suite.

## [0.5.0] - 2026-12-18 (Gufo 0.43.0 migration)

### Changed
- Rebased the engine from Gufo 0.42.0 (`adb90a3`) to Gufo 0.43.0 (`b4ffa66`,
  51 upstream commits). Upstream now provides request-scoped text LoRA (#2092),
  16K-row partial-mapped wide prefill and burst expert reads (#2047), pinned
  DeepSeek V4.1 templates/tokenizer v2 (#2053/#2072/#2073/#2104), router/prefill
  attention/indexer speedups (#2126), Q2_K_XL/IQ2_XXS improvements (#2116),
  decode size-class eviction retention (#2017) and image scratch admission
  fixes (#2102).
- Replaced the 27-patch v0.4 series with a clean four-patch BlackRiver series
  on v0.43.0: `0001` MXFP8 dense GEMV/matrix-core/indexer + logit margin;
  `0002` native Engram/shard layout, external Engram, F32 routers, store
  readiness; `0003` sub-expert streaming waves, deterministic 8 MiB lookahead,
  Engram I/O stats, activation imatrix, 16-worker burst store; `0004` DSpark
  BF16/adaptive margin/residency, external Engram SHA-256 cache identity, lazy
  vision upload and always-on wide-prefill policy.
- Retired the custom BlackRiver LoRA runtime (`DS41_LORA`, custom factors) in
  favour of upstream `--lora`/`--lora-scaled`, request `lora` selections and
  `/lora-adapters`. `start.sh` translates `adapter: uncensored` profiles to
  `--lora` (or `--lora-scaled` with `DS41_LORA_SCALE`) and passes `--lora` to
  preflight. Adapter factors are stored as F16 (about 0.22 GiB resident for the
  shipped 439 MiB AtomicChat rank-1 adapter).
- `tools/memory_budget.py`, `tools/preflight.py` and `config/deepriver.env`
  now reserve the 256 MiB upstream `EngramRowCache`, 9.5 GiB worst-case 16K-row
  wide prefill scratch (9358–9574 MiB measured at 32K–1M context) and LoRA
  adapter factors; the resolved production caches are therefore smaller than
  the v0.4 estimates.
- Memory-budget and launcher tests cover the new reservations; `start.sh`
  `--list-profiles` keeps all eight standard profiles and the experimental
  Turbo profile; Workspace 6.13.135's `start.sh --profile` contract and
  RuntimeAdmission estimate format are preserved.

### Fixed
- Restored the native BF16 embedding/head `dequant_row` case lost in the merge
  (all native prefill requests failed with `ROCm evaluation failed` before).
- Reverted the merged expert-store read worker count from upstream 32 to
  BlackRiver's 16 while retaining upstream burst tasks: 32 workers regressed
  streamed Native 4K prefill from ~294 to ~142 tok/s and speculative
  verification by roughly 30% on the reference host.
- Removed upstream's `Worthwhile` wide-prefill skip for this cache-heavy host:
  mixed Flash 4K prefill was 527 tok/s with the gate vs 696 tok/s with the wide
  pass (v0.4.1 measured 781 tok/s). The wide pass is mapped on demand with
  upstream partial mapping; the expert store returns memory when tight.
- Kept the v0.4.1 sub-expert wave readiness rescan (`DemandDone()` followed by
  a readiness rescan) inside patch 0003.

### Verification and measurements
- Clean patch apply, clean `BUILD_TESTS=1 scripts/build.sh`, engine unit tests,
  static checks and the publication gate pass; `bin/gufo` reports
  `gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)`.
- Features: Flash 10/10, Native + LoRA 10/10; Turbo 9/10 (tool-call formatting
  fails on the experimental zero-1-bit model; other surfaces pass).
- Request-scoped/multi-adapter LoRA validated on Native (two registered IDs,
  scales 0/0.5/1, subsets, combined adapters, streaming, per-selection cache
  identity, concurrency, HTTP 400 validation).
- Long context (Native, external Engram + compact DSpark): needle retrieval
  32K 3/3, 64K 3/3, 128K 1/1 (130,273 tokens, 137.9 s = 944 tok/s), 256K 1/1
  (260,529 tokens, 297.2 s = 876.5 tok/s), 1M `1/1 (1,042,076 tokens, TTFT 1,653.9 s = 630.1 tok/s, 1,656.3 s total, answer found)`. Disk prompt
  cache restored 31,830/31,833 tokens (40.3 MB) in 5.65 s after restart; 4-turn
  32K-document agent workload reused 31,857–31,963 live cached tokens per turn.
- Final profile benchmarks (same host/flags, 32K context, 85 GiB explicit
  cache, vs v0.4.1 re-measured): `Flash code 32.38 / prose 23.37 / reasoning 36.13 / ocean 30.93 / agent 16.40 / prefill 378 cold (767.5 warm repeat); Native 10.74 / 5.98 / 7.58 / 5.64 / 4.14 / 258.7; Turbo 25.61 / 14.49 / 17.60 / 15.44 / 10.44 / 534.4 tok/s (v0.4.0 published baselines: Flash 30.82, Turbo 23.25, Native 10.42 code tok/s). Flash's single prefill record paid a 2.48 s cold wide-map; repeated warm prefill reached 767.5 tok/s. Production preflight caches after new reservations: 73.76 GiB maximum (Flash, 1M), 63.01 GiB workspace (flash-uncensored, 1M), 64.80 GiB workspace (native-256k), 67.78 GiB workspace (high-uncensored, 1M).`.
- Known limits: development throughput targets remain targets (Turbo stays
  experimental; Flash/Turbo/Native target figures not all reached), 1M retrieval
  is a single depth-0.5 needle, sampled speculative distributional equivalence
  remains unproven, and vision validation remains synthetic.

## [0.4.1] - 2026-12-17 (sub-expert wave readiness race fix)

### Fixed
- **Intermittent `failed to stage experts or run overlapped work` /
  `DSpark verification failed`** during decode and short prefill on all
  profiles (Flash, High, Native, Turbo). In the sub-expert streaming overlap
  callback (patch 0025), the wave loop checked expert piece readiness, then
  checked `DemandDone()` and failed when no work had been ready in that scan.
  A worker could publish the last piece bit between those two checks, leaving
  a finished phase classified as stuck and aborting the request with HTTP 500
  (or a stream error). Patch 0027 rescans the readiness bits after
  `DemandDone()` returns true and only fails if no piece is ready, closing the
  check/complete race. No checkpoint, profile, model output or cache layout
  changed.

### Verification
- Reproduced reliably on Flash with a 60 GB expert cache: request 2 failed on
  the pre-0027 binary at layer 8 (`wave demand done without progress`,
  `ready=0x7`, `tasks=9`). The fixed binary passed the same seed and a
  24-request stress run at that reduced cache with ~87% route hits.
- Clean `scripts/prepare-source.sh` (patches 0001–0004), `BUILD_TESTS=1
  scripts/build.sh`, engine unit tests (`expert_stream_test`, native GEMV,
  draft sampling) and `scripts/check-publication.sh` pass.

## [0.4.0] - 2026-12-17 (campaign V: zero-1-bit Turbo rebuilt and measured)

### Zero-1-bit Turbo rebuild
- Preserved the legacy Turbo manifest, recipe, evaluation results and native
  dense hardlink proof in `reports/legacy-turbo-20261217/`, then deleted only
  the authorized old `DeepSeek-V4.1-Flash-1214-Turbo` directory. Native inode
  and sha256 unchanged; all other checkpoints and BlackRiver Workspace intact.
- Built the new experimental Turbo from the native checkpoint with
  `plan-zero1bit-140.json` + `activation-imatrix.json` (139.91 GiB experts,
  zero IQ1 types, 80 brquant + 37 mixed-copy + 3 native-copy tensors, all 384
  experts/layer, dense shard hardlinked, external MXFP8 Engram shared).
- Quality (320 held-out tokens vs Native 7.763 PPL): Turbo PPL 8.556, dNLL
  +0.0973 ± 0.0828, KL mean 0.210, top-1 83.7% (legacy: 8.703/0.256/79.3%);
  Flash/High PPL 8.307, dNLL +0.0678, top-1 80.3%.
- Sustained performance at 32K context and production ~92 GiB caches
  (performance platform profile): Turbo code 23.3, reasoning 18.1, ocean 16.9,
  prose 14.8, agent 9.2 tok/s; Flash 30.8/31.8/24.1/20.4/13.9; Native
  10.4/8.8/6.1/6.2/4.0. Coding tasks 9/13 on all three. Turbo stays
  experimental: 30–40 tok/s target not reached.

### Engine (patch 0026)
- MXFP8 dense GEMV: exact bit-built E4M3 decode and nine-word coalesced loads;
  unit test passes, dense GEMV 1.4–1.8× faster; Native decode improves from
  7.75 to 10.42 tok/s code, Turbo from 14.64 to 23.25 tok/s code.
- Deterministic stall-time lookahead threshold retuned to 8 MiB so one cold
  compressed expert triggers next-layer lookahead while remaining timing-free.
- Adaptive DSpark depth coefficients softened (margin/residency/cost remain in
  the policy) so learned drafting stays active on Native/Turbo; greedy output
  unchanged by width policy.
- Added `benchmarks/profile_bench.py`, tracked campaign V benchmark records,
  coding-task results and quality comparison; updated README, PROJECT_STATUS,
  ARCHITECTURE, NATIVE, STREAMING, TURBO, VALIDATION, BENCHMARKING, OPERATIONS
  and model profiles.

## [0.4.0] - 2026-12-17 (campaign IV: streaming waves, MXFP8 dense, adaptive DSpark)

### Engine
- **MXFP8 dense matrix-core path** (GGUF type 43): native MXFP8 dense weights
  now run the shared FP16 WMMA GEMM (`ds41_dense_f16`), replacing the 16-row
  chunked GEMV fallback for prefill. Unit-tested against the CPU decode;
  native N=4/8 batch decode remains bit-identical to serial.
- **Sub-expert streaming**: the expert store tracks per-task piece readiness
  (`PartsReady`, `DemandDone`, `DemandFailed`) and the decoder overlap callback
  launches gate+up waves as pieces 0/1 complete, then down rows as piece 2
  lands, for small batches (<= 128 route rows).
- **Deterministic stall-time lookahead**: cold-demand byte threshold (16 MiB,
  no timing input) triggers next-layer router lookahead on small batches.
- **Adaptive DSpark depth**: new `ds41_v41_logit_margin` top1-top2 margin
  kernel, expert-cache residency fraction, and verification-cost scaling feed
  the learned draft-width policy; greedy outputs are unchanged.
- **Expert-cache allocation**: smaller-class experts reuse the smallest free
  larger-class slot before growing a new chunk.
- Tests: MXFP8 dense and logit-margin kernels, sub-expert piece readiness,
  prefetch target isolation/cancellation accounting, larger-class slot reuse.

### Turbo revisit
- Added activation imatrix capture (`DS41_IMATRIX_DUMP`), `brquant --imatrix`
  support, and `plan_recipe.py --zero-one-bit --imatrix`.
- Generated zero-1-bit plan/report (no IQ1 types; 139.91 GiB experts at the
  140 GiB budget). No checkpoint written: disk capacity is insufficient beside
  existing checkpoints; Turbo stays experimental CLI-only.

## [0.4.0] - 2026-12-17 (campaign III + Turbo candidate)

### Native finalization

- **Wide MXFP4 prefill (patch 0024)**: `Format<39>` added to the FP16
  matrix-core `routed_f16` kernel; the native prefill cap is removed (default
  2,048-token passes). A 2,355-token cold prompt prefilled in 25.77 s
  (**91.4 tok/s**, 37% route hits, 64 GiB cache); a 10,348-token 1M-context
  needle prefilled in 80.37 s (**128.7 tok/s**) and answered correctly.
- **Compact IQ2_XS DSpark drafter**: downloaded `mrsirg97-rgb/osmos-evo-1214`
  @`b10d2d0c` (4.68 GB) and fixed `tools/convert/dspark_bin_to_gguf.py` to fuse
  the 128 per-expert tensors into `[cols, rows, 128]` 3-D tensors, map
  top-level shared tensors, and write the correct file size (81 tensors,
  4.68 GB; 4.31 GiB resident vs 7.87 GiB). At 80 GiB cache, greedy outputs
  hash-identical to serial on two 64-token prompts; compact DSpark gave
  20.88 s / 12.80 s vs 25.82 s / 18.34 s without (2.48/3.49 tok/s) and old
  18.22 s / 13.91 s. Regression test added to `tests/test_tools.py`.
- **Native functionality**: adapter (122 sites; all 122 executed through
  `native-uncensored`, tests PASS), native vision (answers `Blue`), native 1M
  context (10.3K needle), Workspace profile/availability/resident estimate,
  and libosmos benchmark-condition analysis (12 tok/s = 8x256 resumed DSpark
  session; 528.9 tok/s = incremental warm prefill; cold T1 162.3 tok/s vs our
  128.7 tok/s 10.3K cold).

### DeepRiver-V4.1-Flash-Turbo candidate

- Added `tools/turbo/brquant.cpp` (staged native-reference `measure`, pure
  `build`, and `assemble`), `plan_recipe.py` (numerical sensitivity x
  activation-frequency cache model x measured gfx1151 kernel cost),
  `trace_histogram.py`, calibration prompts and coding tasks.
- Stage 1 measured all seven candidate types on representative native layers;
  native hidden-state sensitivity, a native `DS41_EXPERT_TRACE` activation
  table (175,560 routed uses), and `ds41_gemv_bench` / `ds41_f16_bench` costs
  produced `plan-120.json`.
- Assembled the complete **Turbo candidate** in `DeepSeek-V4.1-Flash-1214-Turbo`:
  native lossless dense shard hardlinked, 384/384 experts preserved, 126.60 GiB
  experts (116 reused GSQ-RCO mixed tensors, native MXFP4 layer 39, brquant
  IQ3_XXS layer 38 down), calibration histogram sidecar, new gated `turbo`
  profile and preflight support.
- Evaluation: 320-token PPL 8.70 vs native 7.95 / mixed 8.31 (dNLL +0.091,
  SE 0.049; KL 0.256; top-1 79.3%); coding eval 9/13 same as native;
  12.47 tok/s ocean / 11.91 tok/s code with compact DSpark at 92 GiB cache
  (95.6% hits, 84 MiB/token, 51.6 ms host wait). **40+ tok/s target not
  reached**; limits identified (cache misses/ranking, no MXFP8 dense GEMM,
  DSpark verification compute).

## [0.4.0] - 2026-12-17 (unreleased)

Native-precision development campaign. Nothing below is a release claim; the
native profiles stay unavailable until their runtime capabilities pass the
validation in `docs/VALIDATION.md`.

### Added

- **Lossless native backbone conversion**: libosmos v0.31.0's MIT converter is
  vendored unchanged (`tools/convert/`) and wrapped by
  `scripts/convert-native.sh`. It streams bounded HF ranges into a 9-shard GGUF
  (MXFP4 routed experts, MXFP8 dense, BF16 embed/head) without a second copy of
  the source checkpoint, and resumes per shard.
- **Native manifest** (`tools/native_manifest.py`): validates the lossless
  layout, hashes every shard on request, records the external MXFP8 Engram
  identity, and writes `native-manifest.json`.
- **Native model profiles** `native` and `native-uncensored` in
  `config/model-profiles.json`, gated by `config/native-capabilities.json` and
  the presence of the backbone, manifest, Engram and adapter. `--list-profiles`
  prints the reason a profile is unavailable; an unavailable profile refuses to
  start instead of falling back.
- **BF16 host row decode** for the native token embedding (the host decoder had no BF16 case).
- **Native decode kernels**: MXFP4 routed-expert decode in the single-slot,
  grouped and streamed-table expert GEMV, and MXFP8 dense GEMV with a 16-row
  chunked fallback above the decode width. Loader type validation accepts the
  native types. `DS41_F32_ROUTERS=1` keeps the checkpoint's F32 routers.
  Validated synthetically: MXFP4 single-row vs grouped is bit-exact at widths
  1-8 for gate/up and down, and both MXFP4 and MXFP8 GEMV match an independent
  CPU decode. A converted tensor sample (expert MXFP4, dense MXFP8, BF16
  embedding) is byte-identical to the publisher's safetensors.
- **Workspace integration**: the managed DeepRiver runtime reads availability
  from the launcher, lists native profiles, and refuses an unavailable profile
  with its missing files/capabilities before spawning anything.
- **Streaming tunables**: `DS41_READ_CHUNK_KIB` (256 KiB-8 MiB read tasks,
  default 1 MiB), `DS41_DEMAND_STAGE_ROWS` and `DS41_PREFETCH_STAGE_ROWS`
  (8-512 rows) expose the bounded read stages without changing eviction.
- **Native prefill pass width**: `DS41_PREFILL_BATCH` (8-4096) lets a native
  profile use the grouped MXFP4 kernel for prompts; the native profile sets 16
  until a batched prefill kernel exists.
- Docs: `docs/NATIVE.md`.

### Known limits

- The native backbone loads, prefills and decodes correctly (first smoke:
  `Paris`, finish stop) with the grouped 16-row MXFP4 path and the external
  MXFP8 Engram. The batched MXFP4 prefill kernel is not implemented, so native
  prefill is slow; the native profiles are available for validation but not
  advertised as production-speed. Measured with a 97.49 GiB cache: 83.5% route
  hits, 722.83 MiB read/token, 3.89 tok/s decode; a 32 GiB cold run gave 32.4%
  hits and 1.5 tok/s. Native DSpark is a measured regression at this cache
  size (3.32 vs 3.89 tok/s), so the native performance config keeps it off
  until the MXFP4 compute kernels improve.
- Native adapter equivalence, full-model native correctness and native
  performance are unmeasured.

## [0.4.0] - 2026-12-17 (campaign II)

- Branchless E2M1 decode in the MXFP4 expert kernels (nibble LUT + float sign
  bit): 4.9x faster single-row gate/up, 3.6x down, still bit-exact. Native
  16-token prefill 2.65x faster.
- Native traffic study: 557 MiB/token at 87.7% hits gives 4.19 tok/s; 12 tok/s
  needs <=273 MiB/token. Native DSpark remains a measured loss and stays off.
- libosmos IQ2_XS drafter mapped and a bin-to-GGUF converter written and
  validated on a synthetic pair; not integrated because speculation is
  traffic-negative at this cache size.

## [0.3.2] - 2026-12-15

- `start.sh` provides the ROCm runtime library path itself. Started from an
  application that does not inherit a login shell's `LD_LIBRARY_PATH`, session
  creation failed with `decoder allocation failed` and the 1.4 GiB batch scratch
  was never allocated; the same command from a terminal worked. The launcher now
  prepends the discovered ROCm library directories (or `ROCM_LIB_PATHS`), so it no
  longer depends on the caller. See `docs/KNOWN_ISSUES.md` DR-17.
- An empty `CACHE_DISK` is the project cache again, as documented; the 0.3.1 fix
  had made it mean "disabled", which silently turned the prompt cache off.

## [0.3.1] - 2026-12-15

- `start.sh --context N` starts the engine with a smaller context than the
  configuration for that run only (512..2097152), applied after the config so it
  always wins and validated before the preflight sizes the KV budget. The
  configured maximum stays the default; the flag exists for a session that does
  not need the whole window.

## [0.3.0] - 2026-12-15

Three capabilities on the unchanged backbone, one adapter defect fixed, and two
earlier measurements withdrawn. Tag `v0.3.0`.

### Added

- **Four model profiles**, selected at startup from
  `config/model-profiles.json`: `flash`, `flash-uncensored`, `high`,
  `high-uncensored`. One backbone, no weight duplication. The profile name is
  the primary served identifier and `blackriver-deepriver-flash-1214` remains an
  alias. `./start.sh --list-profiles` prints availability.
- **Native GGUF adapters**: validation against the bound backbone, dense and
  per-expert HIP low-rank kernels (bit-exact against a scalar reference),
  runtime ownership, four integrated call sites, memory reserved from the expert
  cache, SHA-256 and exact strength in the cache identity.
- **External MXFP8 Engram** via `DS41_ENGRAM_PATH`, byte-verified against the
  publisher's LFS SHA-256. Measured to carry information the embedded IQ4_NL
  table lost: 14.6% of its values fall in the IQ4_NL codebook gap.
- Full-content SHA-256 Engram identity, cached in a sidecar record keyed on the
  file's size and modification time (426 s first start, 106 s cached).

### Fixed

- The routed adapter contribution read `mid6`, which the FP16 routed path never
  writes: every prefill wider than 16 tokens used uninitialised device memory.
  Speculative and serial output are now byte-identical on the validation suite.
- The FP16 attention-output shortcut can no longer skip the attention delta.
- `CACHE_DISK=off` created and used a cache named `off`; it now disables the
  disk tier.

### Changed

- Adapter strength in the cache identity is keyed on its IEEE-754 bit pattern.

### Measurement corrections

- Prefill: 584 tok/s at 1,762 tokens and 846 tok/s at 7,012 on an unseen prompt
  in a fresh process. A previously reported 9,892 tok/s was a warmed-cache
  artifact and is withdrawn; the corrected figure agrees with the v0.2 baseline.
- The MXFP8 table is not 2x slower at prefill; the two tables are within 1-3%.
- Expert projections are mixed (IQ1_M, IQ2_XXS, IQ2_XS), not uniformly IQ1_M.

### Known limits

The task battery saturates, so it does not rank the Engram tables; no scored
quality comparison or long-context comparison exists. Profile switching is at
startup only. See `docs/KNOWN_ISSUES.md`.

## [0.2.0] - 2026-12-15

Five changes on top of the 0.1.0 baseline, one patch each. Tag `v0.2.0`; the
figures below are the measurements recorded for this release.

### Measured results for this line

Warm decode (median of six runs, 128 generated tokens, greedy, temperature 0,
thinking disabled, expert cache settled):

| Workload | 0.1.0 baseline | 0.2.0 without DSpark | 0.2.0 with DSpark |
| --- | --- | --- | --- |
| code | 19.07 tok/s | 19.75 tok/s | 34.06 tok/s |
| prose | 18.96 tok/s | 19.69 tok/s | 21.62 tok/s |
| reasoning | 18.58 tok/s | 19.42 tok/s | 31.65 tok/s |

Fresh prefill (unique prompt, no cache) with DSpark: 8,171 prompt tokens at
863.7 tok/s; 16,314 at 917.4 tok/s; 32,596 at 930.9 tok/s. Without DSpark:
8,166 at 885.1 tok/s; 16,312 at 943.9 tok/s; 32,593 at 950.7 tok/s.

Load completed in 91,687 ms and 101,981 ms in two measured runs. The expert
seed cached 11,124 of 11,161 experts (99.7%) from 88.96 GiB in 79.51 s, of
which 61.64 s was mapping and 17.87 s reading. After load: RSS 96,678 MiB,
host MemAvailable 4,872 MiB, GPU device used 107,494 MiB of 114,688 MiB.

### Added

- Support BF16 DSpark grouped attention output projection
  (`patches/0002-dspark-bf16-grouped-projection.patch`). The drafter's
  grouped attention output projection runs as one batched kernel that reads
  each BF16 weight row once for all drafted tokens, while preserving the
  single-token kernel's per-token summation order. Measured effect of the
  release line, not of this patch in isolation: warm code 34.06 tok/s with
  DSpark versus 19.75 without; prose 21.62 versus 19.69; reasoning 31.65
  versus 19.42. Greedy output with DSpark is byte-identical to the same
  binary with speculation disabled.
- Engram row-read instrumentation
  (`patches/0005-engram-io-instrumentation.patch`), enabled with
  `DS41_ENGRAM_STATS=1`. A 17.7K-token prompt read 783,264 rows (107.6 MiB)
  at 7.32-7.50 us/row of read CPU and 0.63 us/row of dequantization, with
  0.00 ms host wait. This is observable instrumentation; no throughput
  change is claimed.
- Lazy vision upload
  (`patches/0006-lazy-vision-upload.patch`). The 972,208,064 B (927 MiB) BF16
  vision tower is uploaded on the first image request instead of during
  startup. The load-time saving is not measured yet.

### Changed

- Persist and prewarm the wide prefill workspace
  (`patches/0003-wide-prefill-persistent-mapping.patch`). The workspace is
  mapped during `make_activations`, before the expert cache is seeded, and is
  retained across consecutive agent turns. First-acquire map time fell from
  124,731.021964 ms in 0.1.0 to 0.055 ms in 0.2.0. The 0.1.0 engine unmapped
  the rows after every prefill (23-120 ms per unmap); 0.2.0 keeps the mapping
  until idle expiry or memory pressure. End-to-end prefill effect is not
  isolated.
- Quantize the BF16 Markov drafter W2 to Q4 at load
  (`patches/0004-markov-drafter-bf16-q4.patch`). The loader now distinguishes
  BF16 from FP16 before quantizing. Isolated throughput and memory effect:
  not measured yet.

### Fixed

- The BF16 grouped attention output projection of the DSpark drafter is
  accepted and executed; the 0.1.0 engine had no batched BF16 path for that
  layout.
- The wide prefill workspace is no longer unmapped and remapped between long
  agent turns; it is released on explicit idle expiry or when a later acquire
  needs the memory.
- The Markov drafter W2 is read with the correct BF16 interpretation instead
  of being reinterpreted as FP16.
- Vision is uploaded at most once, on first use, through `std::call_once`.
- Engram row reads can be counted and timed without changing the decode path
  when `DS41_ENGRAM_STATS` is unset.

### Known issues

- The 1,048,576-token context is allocated and accepted, but retrieval quality
  beyond 32K tokens has not been validated.
- Decode throughput depends strongly on expert-cache residency. After a 32K
  prefill the next several requests run at about 15-16 tok/s until the cache
  settles; the warm figures above are post-settlement.
- Sampled decoding (for example temperature 0.8, seed 42) produces different
  text with and without speculation because the RNG streams differ. It is not
  proven distributionally equivalent.
- Vision was verified with a synthetic 64x64 image only.
- The server runs a single session (`--sessions 1`); there is no batching.
- The disk prompt cache writes about 12 MB per short request.

## [0.1.0] - 2026-12-14

The baseline: the checkpoint loads and serves on one `gfx1151` machine.

### Added

- Initial server on the pinned Gufo engine: `BlackRiver DeepRiver Flash
  Server: 1214 on gfx1151`.
- Content-based Engram discovery in the loader
  (`patches/0001-loader-content-based-engram-discovery.patch`). The patched
  engine reads GGUF headers, finds the single table-only shard holding
  `per_layer_token_embd.weight`, and supports both the upstream layout (table
  last) and the AtomicChat layout (table in shard 3 of 7).
- Pinned upstream record and submodule: `Record vendor/gufo as a pinned
  submodule`.
- Isolated build dependencies and a reproducible patch application:
  `Prepare isolated deps, fix patch series, verify CMake configure`.
- Memory profiles `safe`, `balanced`, `performance` and `maximum`, plus the
  conservative validation configuration: `Add balanced/performance/maximum
  profiles and the initial validation config`.
- Verified `gfx1151` build installed as `bin/gufo`, reporting
  `gufo version 0.43.0-deepriver
  (b4ffa663343bc76d565d554a91a4985e8fe005e7)`:
  `Build gfx1151 engine and record the verified binary`.
- Full-stack default: native 1,048,576-token context, DSpark, BF16 vision,
  streamed experts and a cache calculated from live memory:
  `Default to the full stack at calculated maximum memory`.
- Analysis and statistics tools made executable: `Make the analysis and stats
  tools executable`.
- Preflight, budget, start/stop and benchmark tooling.

### Fixed

- Replaced upstream's assumption that the Engram table is the last shard with
  content-based discovery; ambiguous or inconsistent splits are rejected.
- The coexistence refusal now explains itself with live numbers and next
  steps: `Explain the coexistence refusal with live numbers and next steps`.

### Measured baseline

Warm decode (median of six runs, 128 generated tokens, greedy, temperature 0):
code 19.07 tok/s, prose 18.96 tok/s, reasoning 18.58 tok/s.
