# Deepspire v0.7.2 — cleanup update: sanitized history, rebuilt sidecar and matched-cache S9b rerun

Date: 2026-12-24  
Release: **v0.7.2**  
Branch: `main` / `exl3-port`  
Measured commit: `e91c5beaf601025195f004b92b05955a1b732a67`
(`v0.7.1-1-ge91c5be`; engine binary unchanged from v0.7.1, 25 patches)

## 1. Outcome

| Gate | Result |
| --- | --- |
| History sanitization | **pass**: `git filter-repo` rewrote all 117 commits and all branches/annotated tags with generic replacements for the old lab hostname and private model roots; same HEAD tree. `scripts/check-publication.sh` and `--history` pass after excluding the gate script's own pattern list from the history scan (commit `e91c5be`). The fork was then deleted and recreated as a standalone public repository (`isFork=false`, `parent=null`), all branches/tags and six releases restored, README credits Gufo/DeepRiver/Crucible, and old pre-sanitize SHA `39cb6cd…` no longer resolves (DR-20 resolved) |
| Patch series / build | **pass**: `scripts/prepare-source.sh` applies 25 patches with no rejects; `patches/SHA256SUMS` and `patched-tree.sha256` verify; engine binary unchanged (`bin/gufo` SHA-256 `d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`) |
| Sidecar rebuild | **pass**: current builder produced the generation layout (`CURRENT` + `generations/59d408dfc9777593-1798128248513063065/` + top-level hardlinks) with deterministic identity unchanged (`sidecar_id=59d408df…`, `bin_sha256=2e0b6f91…`, 106,005,135,360 B, 15,360 records); full offline verifier passed all records and source fingerprint/bias scan; `DS41_EXL3_VERIFY_BIN=1` live smoke loaded and returned `Paris`; default remains opt-in; local overlay switched; old sidecar removed after verification |
| S9b matched cache | **pass**: 12 raw records (`benchmarks/data/20261224-*-s9b-*.json`, 130 index rows), summary `20261224-103114-s9b-summary.json`, all server-bound `run_manifest` with `provenance_complete=true`; identical `--expert-cache-bytes 85899345920` (80.00 GiB) both lanes; report `reports/0030-exl3-matched-cache-speed.md`; consistency tests in `tests/test_reports.py` pass |
| Final gates | **pass**: `scripts/prepare-source.sh`, `scripts/check-static.sh`, `scripts/check-publication.sh`, `scripts/check-publication.sh --history`, Python suites and `scripts/test-loader.sh`; replay fixtures in `benchmarks/data/index.csv` appended; release tag `v0.7.2` cut from the final docs/tests commit |

## 2. Item 1 — sanitized history and fork update

- Backed up the pre-rewrite repository to a private mirror, then ran
  `git filter-repo` with generic replacements for the lab hostname and private
  model-root paths across all historical blobs. All 117 commits were preserved
  with the same HEAD tree (`37fc81b0892c510702e4d0a13e52f594a0e502ef` before the
  gate fix); annotated tag objects were rewritten to point at rewritten
  commits.
- Rewrote all 9 fork branches and all tags (including `v0.7.1` → rewritten
  commit `557fa22f1e787c459b8298698f0d1730e7d36a26`, tag object
  `1484d58d543ae4276edb02e5a55ba2c1c03b75db`), force-pushed to the fork and
  refreshed local tracking refs. Removed stale local references from the
  working repository's history scope.
- Fixed `scripts/check-publication.sh --history` to exclude
  `scripts/check-publication.sh` itself from the diff scan, since its pattern
  list necessarily contains the literal scan terms; commit
  `e91c5beaf601025195f004b92b05955a1b732a67` carries that fix (tree
  `70891ca0b745b40c2ce213739c8afc81aabeb211`).
- Verified `git log --all -p` contains none of the private patterns,
  `scripts/check-publication.sh` and `--history` pass, and
  `scripts/prepare-source.sh` / patch manifests still verify. GitHub release
  bodies contain no old commit SHAs; all releases remain attached to their tags.
- Standalone migration/purge: after owner confirmation, the fork was deleted
  and recreated as a standalone public repository with no fork parent, pushing
  all sanitized branches/tags and restoring all six GitHub releases. Exact-SHA
  requests for the old pre-sanitize commit (`39cb6cd…`) no longer resolve on
  the new repository; the private pre-sanitize backup mirror was removed after
  verification. The README credits Gufo (MIT), BlackRiver DeepRiver Flash
  Server (MIT) and Crucible (Apache-2.0); `docs/KNOWN_ISSUES.md` DR-20 is
  resolved.

## 3. Item 3 — rebuilt EXL3 sidecar with current builder

- Built to a new path from the pinned Mia source pack while keeping the old
  sidecar intact; output has `manifest.tsv`, `manifest.json`, `experts.bin`
  (15,360 records, 106,005,135,360 bytes / 98.72 GiB), `CURRENT`, and
  `generations/<id>/` with top-level hardlinks to the active generation.
- Deterministic identity matched the old sidecar: `sidecar_id`
  `59d408dfc97775936949c5aaefb2028366b0263d05ab71f202312f14c49f1b71`,
  `bin_sha256` `2e0b6f91a83cba266875381513884d850ba65ccab6412cccfbc484b1429a7f0c`,
  `bin_bytes` 106,005,135,360, checkpoint fingerprint
  `a889b310042153ea540ad4b1a5a6f3376a2f5b33574ee9716aa453b38ad1d368`,
  `manifest.json` SHA-256
  `82712ce78ecb0b6b1ca5051f1fe78b82ca6227ba47cc8fc6102b8f2de5dd1a8b`,
  `CURRENT` SHA-256
  `e7135af5d87c5699218312563b23d989a27bdb18d6fa76a8be1550d9ec54dab2`.
- Full offline verifier (`tools/verify_exl3_sidecar.py --sidecar <new> --root
  <pack> --workers 8`) passed all records plus source fingerprint/bias scan.
  Planner/preflight dry-runs accepted the new path for both lanes with explicit
  80.00 GiB cache; a live smoke with `DS41_EXL3_VERIFY_BIN=1` loaded the new
  sidecar and returned `Paris` for the greedy capital-of-France prompt. Default
  startup keeps runtime whole-bin verification opt-in.
- Switched the untracked local overlay to the new sidecar. The old sidecar was
  kept until verification and live smoke passed, then removed/archived to
  reclaim ~98.7 GiB.

## 4. Item 2 — matched-cache paired S9b speed rerun

Full protocol, tables and caveats are in
[`reports/0030-exl3-matched-cache-speed.md`](../reports/0030-exl3-matched-cache-speed.md);
condensed data is `benchmarks/data/20261224-103114-s9b-summary.json`.

- Both lanes ran the unchanged v0.7.1 binary at commit `e91c5be` with an
  explicit **85,899,345,920-byte (80.00 GiB)** expert cache (the planned
  86.81 GiB exceeded that run's 84.0 GiB preflight host room), fresh server
  processes per lane/DSpark arm, `CACHE_DISK=off`, `DS41_EXPERT_HOTNESS=0`,
  `DS41_WIDE_SPLIT=1`, `DS41_WIDE_PREFILL_ROWS=9216`,
  `DS41_DS_EXPERT_TOPP=0.60`, `DS41_DS_EXPERT_MIN_K=2`,
  `DS41_PREFILL_BATCH=2048`, vision enabled, embedded Engram, no LoRA/trace;
  EXL3 flags only on that lane. Every raw record carries server-bound
  `run_manifest` provenance (`provenance_complete=true`, selected server
  cmdline/env/executable hash, sidecar hashes, artifact hashes).
- Warm DSpark decode median (min–max, n=6): EXL3 51.92 / 26.90 / 49.25 tok/s
  code/prose/reasoning vs IQ2_XXS 57.48 / 28.37 / 52.12 (−9.7% / −5.2% / −5.5%).
  DSpark off: EXL3 22.36 / 22.62 / 22.47 vs IQ2_XXS 24.69 / 24.67 / 24.58
  (−9.4% / −8.3% / −8.6%).
- Fresh prefill cold-first/warm: EXL3 4K 796.20 / 1,033.91, 16K 1,226.96 /
  1,330.41, 32K 1,366.99 / 1,369.11 tok/s vs IQ2_XXS 1,046.17 / 1,288.54,
  1,469.71 / 1,550.32, 1,587.69 / 1,531.10 (10.6–23.9% slower); all records
  `cached_tokens=0`; wide acquires all `mapped=1`/`released_bytes=0`.
- Load/seed: EXL3 21.48 s load, 10,395/11,895 experts from 69.72 GiB in 15.10 s;
  IQ2_XXS 18.80 s load, 9,980/9,993 from 79.87 GiB in 15.00 s; both 80.00 GiB
  allocated cache.
- Caveat: EXL3 DSpark-on prose produced four distinct greedy text hashes across
  the six measured runs (all other arms deterministic); flagged for follow-up.
  This rerun supersedes only the historical S9 speed-cache-budget caveat, not
  the S9 quality-panel or provenance caveats.
- Raw records `benchmarks/data/20261224-*-s9b-*.json` (12 files) appended 130
  rows to `index.csv`; consistency tests were added to `tests/test_reports.py`
  (`S9bMatchedCacheTests`). README, PROJECT_STATUS, CHANGELOG, EXL3-PORT,
  VALIDATION, KNOWN_ISSUES (DR-18/DR-20) and benchmark data README updated.

## 5. Final state

- Repository: standalone `DravenRayne/Deepspire-strix-halo` (`isFork=false`,
  `parent=null`); `main` and `exl3-port` on the v0.7.2 release commit; annotated
  tag `v0.7.2` and GitHub release notes point to it; all sanitized branches/tags
  and release records restored; default `flash` GGUF lane unchanged; opt-in
  `flash-exl3` unchanged; README credits Gufo, DeepRiver and Crucible.
- Canonical binary: `bin/gufo` SHA-256
  `d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`
  (`gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)`),
  25 patches unchanged.
- Sidecar: rebuilt generation-layout sidecar active in local untracked config;
  old sidecar removed/archived; no sidecar binaries tracked in git.
- Backup: old pre-rewrite mirror and old-sidecar metadata archive removed after
  the standalone repository was verified; temporary work mirrors removed.
