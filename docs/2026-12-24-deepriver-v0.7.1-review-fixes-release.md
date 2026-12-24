# Deepspire v0.7.1 — bugfix and hardening update for v0.7.0

Date: 2026-12-24
Scope: address the v0.7.0 final review (the v0.7.0 final review report);
keep the default GGUF lane and EXL3 opt-in profile semantics unchanged.

## 1. Outcome

| Gate | Result |
| --- | --- |
| Release | **v0.7.1** — bugfix/hardening release; 25-patch series; default GGUF lane unchanged |
| Patch series | 25 patches (24 previous + `patches/zzzzzzzzzzzzzzzzzzzzz-local-deepriver-v0.7.1-review-fixes.patch`); `patches/SHA256SUMS` and `patches/patched-tree.sha256` verify against pinned Gufo v0.43.0 (`b4ffa663…`) |
| Clean build | `scripts/prepare-source.sh` applied 25 patches with no rejects; `BUILD_TESTS=1 JOBS=8 scripts/build.sh` pass; `bin/gufo` SHA-256 `d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`; `build/BUILD-INFO` now records `binary_sha256` and `binary_version` |
| CTest | clean build 22 passed + 2 asset-gated skipped (`exl3_format`, `text_lora`); re-run with local assets passed `exl3_format`, `exl3_manifest`, `exl3_store`, `exl3_moe`, `expert_store`, `expert_stream_test`; `text_lora` standalone with real first shard → `DeepSeek V4.1 Flash text LoRA: ok` |
| Python/tools | `tests/test_tools.py`, `tests/test_exl3_ref.py` (real Mia assets), `tests/test_exl3_sidecar.py` (real layer-0 assets), `tests/test_benchmarks.py`, `tests/test_reports.py`, `tests/test_quality_tools.py`, `scripts/test-loader.sh` pass; `scripts/check-static.sh` OK |
| Publication | `scripts/check-publication.sh` current-tree gate OK; `--history` now correctly flags pre-existing historical blobs (old hostname/private model roots) — see `docs/KNOWN_ISSUES.md` DR-20 (filter history before a public mirror push) |
| Launcher | default dry-run → GGUF; `--profile flash` with both sidecar env vars set → GGUF (suppressed); `--profile flash-exl3 --exl3-expert-sidecar <full sidecar>` dry-run → EXL3 sidecar, 2.59 GiB chunk scratch, 86.15 GiB cache (87.3% of 98.72 GiB records) |
| S9 quality | Re-scored with corrected `compare_logits.py`: EXL3 FP32 dNLL −0.01472, block SE 0.01266 (1.16 SE), document SE 0.01661, bootstrap 95% CI [−0.04357, +0.01878]; BF16 dNLL −0.00308 block SE 0.00344; K bins low 1,140 / high 7,015 / overlap 37 |

## 2. Review findings addressed

### High priority
1. **Named non-EXL3 profile lane suppression:** `start.sh` scrubs both
   `EXL3_EXPERT_SIDECAR` and `DS41_EXL3_SIDECAR` for named non-EXL3 profiles
   without explicit opt-in and passes preflight `--disable-exl3`; preflight
   explicit disable wins over env/`EXTRA_ARGS`; real-preflight integration
   tests cover EXL3-only, DS41-only, both, native/Turbo and named profiles.
2. **Sidecar `CURRENT` rollback:** builder captures previous `CURRENT` bytes
   before commit and restores it atomically when a post-commit fsync fails
   (removing the new generation only after successful rollback; preserving the
   new generation/pointer if rollback itself fails); publishes pointer before
   legacy links. Fault-injection tests cover post-`CURRENT` fsync failure,
   first-publication rollback and rollback failure.
3. **Benchmark provenance:** `benchmarks/campaign.py` selects the server by
   requested base URL, reads NUL-separated cmdline/environ and executable hash,
   parses quoted sidecar arguments with `shlex`, never falls back to client env
   for sidecar identity, and writes a machine-readable `run_manifest` with
   resolved config, server env, artifact hashes, sidecar hashes and completeness
   flags. S9 report documents the historical provenance omissions.

### Medium priority
4. **Sidecar binary digest enforcement:** verifier requires and compares
   `manifest.json["bin_sha256"]` for flat and generation layouts during full
   verification, compares it with `CURRENT`, re-reads/rechecks manifest/JSON/
   CURRENT mutations, and retries concurrent first-publication races; runtime
   re-reads `manifest.tsv` and supports explicit whole-bin verification with
   `DS41_EXL3_VERIFY_BIN=1` (default remains trusted immutable generation;
   offline full verifier always hashes records and bin). Tests cover stale/
   missing/malformed digest, same-size bit flip, manifest/CURRENT mutation and
   concurrent publication.
5. **Quality panel validation/scoring:** `compare_logits.py` validates panel
   schema, document/domain/token counts, every `ids_sha256`, checks all logits
   rows (including unscored final row) for finiteness, makes K bins disjoint
   with an explicit `overlap` bin, computes document-preserving 100-token
   blocks (including final partial blocks) and adds document SE / paired
   document bootstrap CI; tests cover hash drift, malformed counts, NaN in
   unscored rows, NLL/KL, block/document statistics and the 75/25 boundary.
6. **Expert-cache grant physical accounting:** store charges read margins,
   managed alignment overhead and device-page rounding against the Fit grant
   (plus exact-budget tests on managed and device-page paths).
7. **Failed asynchronous uploads:** `RunTask` synchronizes the worker stream
   on every post-memcpy failure before returning so destinations are not reused
   while a copy is in flight.
8. **Planner/runtime environment drift:** shared strict 64-bit decimal parsing
   (overflow rejected, leading zeros base-10 normalized), prefill batch must be
   a multiple of 16 in 16..4096, stage-row tunables parsed/accounted, explicit
   zero expert cache rejected, RAM cache automatic/off/explicit modes mirrored,
   Engram pinned staging, DSpark F16→F32 widening and KV/index rows mirrored,
   EXL3 headroom included in GTT ceiling, duplicate generated options rejected
   before preflight.
9. **Victim list eligibility:** rebuild excludes smaller classes explicitly and
   tests include mixed-size cases.
10. **S9 report/artifacts:** corrected headline prefill/agent/cache numbers,
    labelled differing cache budgets uncontrolled, added provenance caveats,
    corrected K-slice claims and re-scored quality artifacts with the corrected
    harness; consistency tests added.

### Engine/kernel and store fixes (in review-fixes patch)
- Rebacthed evaluation uses `argmax_offset`, writes each slice's logits into
  the global shared row offset, and sets resident metadata once after the outer
  loop; multi-slice sampling/logits preserved.
- Decoder snapshot loading validates `comp_layer` (`-1` only at position 0;
  otherwise a valid KV-source layer) before mutating decoder state.
- Padded GEMM store offsets are bounded to raw-buffer signed 32-bit limits;
  tile-column resource sizes are checked for generic/grouped paths; public
  MoE/GEMM/transform bounds (`topk`, `max_rows<=8`, zero-fill overflow, tile
  limit) are fail-closed; large signed offsets use checked unsigned/64-bit
  arithmetic; pack kernels use size_t work indices.
- Expert IDs at/above 384 are consistently dropped/zeroed across transforms,
  grouping and verify; width masks are independent up/down; split-wide routed
  plan allocation is included in the fixed budget; verify supports cap-8
  buckets; `pack_up` requires `drop_out`; output scaling order matches host
  `(v*kHadNorm)*svh`; `UseGrouped` matches runtime (`>16` rows);
  `NeedsThirdWord` covers wider half-integer widths while device routed
  dispatch remains restricted to {1,15,2,25}; grouped height contract docs
  updated.
- Chunk tails use grouped WMMA for every chunk when the layer is grouped
  (chunk size no longer changes arithmetic path); partial-final-row regression
  covered by existing rows=17 GEMM test.

### Store fixes
- Physical grant accounting includes margins/alignment/page rounding.
- Async upload failure drains worker stream before destination reuse.
- `Release(0)` still holds the cache at its current size until `Restore`.
- OOM-safe file-handle ownership; victim selection only eligible classes.

### Lower-priority/tooling
- Publication gate scans current tree and history for hostnames, private model roots,
  credentials; history scan inspects output files instead of
  pipeline status; missing checksum manifests fail explicitly.
- Campaign records and tracked data sanitize hostname to `<host>`.
- `BUILD-INFO` includes binary SHA-256/version.
- Docs updated for 25 patches, ctest clean-run wording (22 passed + 2
  asset-gated skipped), memory/stage/quality corrections, and DR-19/DR-20.
- Opt-in self-hosted `gpu-exl3` CI job documented/added; hosted CI remains
  CPU/static/synthetic C++ only.
- Removed trailing whitespace from the EXL3 quality patch.

## 3. Known limitations / follow-ups

- `scripts/check-publication.sh --history` fails on pre-existing historical
  blobs containing the lab hostname/private model paths (DR-20). The current
  tree is clean; a history filter is required before publishing a new mirror.
- S9 speed comparisons still used unmatched cache budgets (EXL3 86.81 GiB vs
  IQ2 91.20 GiB DSpark-on); a paired identical-budget rerun remains recommended.
- S9 provenance is still incomplete for historical raw records/quality JSON;
  future runs emit the new server-bound `run_manifest` and quality provenance
  should follow.
- GPU/EXL3 integration coverage is local asset-gated or manual self-hosted CI.
- Runtime EXL3 whole-bin hashing is opt-in (`DS41_EXL3_VERIFY_BIN=1`); default
  startup keeps the trusted immutable-generation policy documented in
  `docs/EXL3-PORT.md` and `docs/KNOWN_ISSUES.md`.
