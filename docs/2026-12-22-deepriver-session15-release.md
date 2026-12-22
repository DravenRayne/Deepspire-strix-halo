# DeepRiver/Deepspire — Session 15: first release preparation and publication

Date: 2026-12-22
Scope: Session 15 of the local DeepRiver/Deepspire optimization outline (release
preparation and publication; no engine change).
Status: **complete — Deepspire v0.6.0 prepared, validated, tagged and published;
14-patch engine unchanged; clean tree.**

## 1. Outcome

| Gate | Result |
| --- | --- |
| Release | **v0.6.0** — first Deepspire Strix Halo release: <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.6.0> |
| Tree hygiene | Session 14 archived doc edits restored; eight Session 14 frozen records, Session 14 report, and Session 15 smoke records tracked; local lab updater scripts moved to the gitignored archive; `scripts/build.sh` now builds `expert_stream_test` in `BUILD_TESTS=1` mode; clean `git status`; patch manifests verified by the publication gate |
| Final clean build | `scripts/prepare-source.sh` applied 14 patches to pinned `vendor/gufo` (`b4ffa663…`); fresh `build/out`; `BUILD_TESTS=1 JOBS=8 scripts/build.sh` built `bin/gufo` SHA-256 `9298d82045dd119f9048e3c0a68c2bfac4fdfe2fefe4f87002fd4641095ee730` (`gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)`) |
| Tests / gates | All 10 engine release tests + real-model LoRA runtime test pass; `scripts/check-static.sh` OK; `scripts/check-publication.sh` OK |
| Smoke matrix | Fresh-install (no sidecar), sidecar restart, health/ready/models/slots, greedy chat, prompt-cache restore, sampled request, live `flash-uncensored` LoRA profile, launcher path — all pass |
| Publish | Commit pushed to `fork/main` (`DravenRayne/Deepspire-strix-halo`); tag `v0.6.0`; GitHub release with notes created; links verified; no model weights or local paths uploaded |
| Engine change | None. 14 patches unchanged; binary rebuilt clean from the same source (new build bytes `9298d820…`; frozen benchmark suite was measured on the same-source Session 14 clean build `fa06c444…`; release smoke reproduced the same greedy hashes) |

## 2. Tree hygiene and release evidence

- Restored Session 14 tracked edits from the local archive
  (`session-archive/repo-session-changes.patch`): `CHANGELOG.md`,
  `PROJECT_STATUS.md`, `STRIX-HALO.md`, `benchmarks/campaign.py`,
  `benchmarks/data/README.md`, `docs/BENCHMARKING.md`, `docs/KNOWN_ISSUES.md`,
  `docs/VALIDATION.md`, `scripts/check-static.sh`.
- Tracked the eight Session 14 frozen greedy records under `benchmarks/data/`
  (`20261222-120356-s14-fresh-install-probe.json`,
  `20261222-120430-s14-sidecar-restart-probe.json`,
  `20261222-120503-s14-cold-first-prefill.json`,
  `20261222-120645-s14-frozen-decode.json`,
  `20261222-120727-s14-frozen-prefill.json`,
  `20261222-120732-s14-frozen-cache.json`,
  `20261222-120740-s14-frozen-agent.json`,
  `20261222-120845-s14-frozen-summary.json`) plus the Session 14 report
  `docs/2026-12-22-deepriver-session14-readme-benchmarks.md`.
- Tracked Session 15 release-build smoke records:
  `benchmarks/data/20261222-123947-s15-fresh-install-probe.json`,
  `20261222-124035-s15-sidecar-restart-probe.json`,
  `20261222-124035-s15-release-smoke.json`; appended 15 decode probe rows and
  the 46 Session 14 frozen rows to `benchmarks/data/index.csv`. Session 1–13
  exploratory optimization records remain archived locally and untracked.
- Moved untracked local lab updater scripts (`update-deepriver.sh` and its
  backup) to `session-archive/misc/`; removed no tracked files.
- `scripts/build.sh`: when `BUILD_TESTS=1`, also build the `expert_stream_test`
  target so a clean `build/out` includes the full release test set.
- Release docs updated for v0.6.0: `CHANGELOG.md` release entry with scope,
  supported target, benchmark summary, sampled caveat, limitations, checksums
  and model-acquisition links; `README.md` release row/binary/provenance/smoke;
  `PROJECT_STATUS.md`, `STRIX-HALO.md`, `docs/BENCHMARKING.md`,
  `docs/VALIDATION.md` §21 and `benchmarks/data/README.md`.
- `scripts/check-publication.sh`: gate OK (no personal paths, credentials or
  compiled artefacts in tracked files; patch series applies; `patches/SHA256SUMS`
  and `patches/patched-tree.sha256` verified; Python/shell/JSON valid). JSON
  records were already sanitized (`/home/<user>`) and contain no personal
  paths.

## 3. Final clean build and test record

- Logs are in the local Session 15 workspace `logs/` (`prepare_source.log`,
  `build_tests.log`, `tests_release.log`, `tests_summary.log`,
  `check_publication.log`, `check_static.log`).
- `scripts/prepare-source.sh`: 14 patches applied with no rejects to pinned
  `vendor/gufo` at `b4ffa663343bc76d565d554a91a4985e8fe005e7`.
- `rm -rf build/src build/out` then `BUILD_TESTS=1 JOBS=8 scripts/build.sh`
  (TheRock ROCm SDK, `gfx1151`): pass. `bin/gufo` SHA-256
  `9298d82045dd119f9048e3c0a68c2bfac4fdfe2fefe4f87002fd4641095ee730`,
  `bin/gufo --version`:
  `gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)`.
- Engine tests (all exit 0): `expert_stream_test`,
  `deepseek41flash_expert_store_test`, `deepseek41flash_hc_state_pass_test`,
  `deepseek41flash_attention_test`, `deepseek41flash_tp_dspark_test`,
  `deepseek41flash_candidate_mask_test`, `deepseek41flash_gguf_loader_test`,
  `deepseek41flash_text_contract_test`, `deepseek41flash_tokenizer_test`,
  `deepseek41flash_mmq_typed_test`.
- Real-model LoRA runtime: `deepseek41flash_text_lora_test` with
  `GUFO_DS41_MODEL` set to the pinned first shard →
  `DeepSeek V4.1 Flash text LoRA: ok`.
- `scripts/check-static.sh`: OK on the idle host lane before the smoke server
  was started (projected cache 90.72 GiB host-limited); it reads live host
  memory, so it must be run with the engine stopped.
- `scripts/check-publication.sh`: OK (also OK with `--history`).

## 4. Release smoke matrix (binary `9298d820…`)

Protocol: direct manual server config matching the frozen suite
(`DS41_DS_EXPERT_TOPP=0.60`, `DS41_DS_EXPERT_MIN_K=2`, `DS41_WIDE_SPLIT=1`,
`DS41_WIDE_PREFILL_ROWS=9216`, explicit expert-cache argument 95340676601,
DSpark, vision, construct block, DPM `auto`), model
`ds-v4.1-flash-1214`, greedy thinking disabled, fixed Session 14 prompts,
128 tokens.

- **Fresh install without sidecar:** first greedy code / prose / reasoning
  **44.87 / 29.26 / 40.20** tok/s vs warm medians (1 warm-up + 3 measured)
  **54.06 / 32.75 / 46.45** = **83.0% / 89.3% / 86.5%** of warm. Graceful stop
  wrote a 112,501-byte sidecar (SHA-256
  `8bf52b557be94ba5a18203863a2aa51902099e9ca114b27cf076f604b49eec62`).
- **Restart with that sidecar:** first greedy requests **50.97 / 32.63 /
  43.45** tok/s = **94.3% / 99.6% / 93.5%** of fresh warm (98.7% / 103.3% /
  98.2% of the frozen warm medians). Greedy output SHA-256 prefixes identical
  to frozen: `99f7730d509e…` / `d9f6289a5834…` / `44428c7eb02c…`.
- **Health/greedy/cache/sampled:** `/health` `{"status":"ok"}`, `/ready`
  `{"status":"ready","model":"ds-v4.1-flash-1214"}`, `/v1/models` and `/slots`
  HTTP 200; greedy chat returned `Paris` (HTTP 200); prompt cache repeat
  restored **2,506 / 2,506** tokens (0 prefilled, 0.36 ms restore, identical
  text; first request prefilled 2,115 after a 391-token prefix restore); one
  sampled request (temperature 0.8, top_p 0.95) returned HTTP 200, 32 tokens
  (secondary only, DR-02 caveat).
- **Live LoRA profile via launcher:** `deepriver-run flash-uncensored` reached
  ready (`load_completed` 19.0 s; adapter factors 0.22 GiB, dynamic cache grant
  93.76 GiB); `/lora-adapters` listed the AtomicChat rank-1 adapter; greedy
  chat returned `OK` (HTTP 200).
- **Final state:** production hotness snapshot restored (`1893020f8cd67a98e82
  dd14c5ccd661a017b7bcd570170b8111fa50c3ed2cbe0`); `deepriver-run flash`
  started and reached ready on `127.0.0.1:13305` (`load_completed` 18.25 s,
  11,964/11,987 experts seeded from 94.66 GiB, construct block enabled,
  `DS41_WIDE_SPLIT=1`, `DS41_WIDE_PREFILL_ROWS=9216`, DPM `auto`), with a
  warm-up request completed by the launcher. The server is left ready.

Raw smoke records/probe results are in the local Session 15 workspace
`results/`, and the three tracked JSON records are under `benchmarks/data/`.

## 5. Release notes and publication

- Version/tag: **v0.6.0** (first Deepspire Strix-Halo release, on the upstream
  DeepRiver v0.5.0 / Gufo 0.43.0 line; fork's previous tags stop at v0.4.1).
- Release URL: <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.6.0>.
- Release notes/CHANGELOG state: single supported target (DeepSeek V4.1 Flash
  1214 IQ2_XXS + embedded IQ4_NL Engram + MRE IQ2_XXS DSpark + BF16 vision on
  128 GB gfx1151), non-goals, frozen greedy benchmark table, sampled caveat,
  DR limitations, checksums, validation record, and links to requirements/model
  acquisition. Model weights are separate and not redistributed; no model
  weights or binaries are attached to the release.
- Publication target: `fork` remote `DravenRayne/Deepspire-strix-halo`; `main`
  pushed and tag/release created there.
- Clean-checkout verification: a fresh local clone of the release commit
  (`5b77e99`) with the pinned submodule initialized passed
  `scripts/check-publication.sh --history` (gate and history clean),
  `scripts/prepare-source.sh` (14 patches, no rejects), a fresh
  `BUILD_TESTS=1 JOBS=8 scripts/build.sh` (clean-clone binary bytes differ from
  the working-tree build because of the build path, as in earlier sessions),
  and all ten engine release tests. The clean clone's
  `deepseek41flash_text_lora_test` refused only because the final release
  server held the DeepSeek single-instance lock; the LoRA runtime test had
  already passed in the release tree and the live `flash-uncensored` profile
  passed. Verification logs are in the local Session 15 workspace `logs/`
  (`clean_checkout_*.log`).

## 6. Final machine state

- Repository `deepriver` (local working tree): clean `main` at the release commit,
  tagged `v0.6.0`, in sync with `fork/main`; 14 patches unchanged.
- Engine binary: `bin/gufo` SHA-256
  `9298d82045dd119f9048e3c0a68c2bfac4fdfe2fefe4f87002fd4641095ee730`.
- Hotness sidecar: production snapshot `1893020f…` restored at the default
  path.
- Server: ready on `127.0.0.1:13305` via the `deepriver-run flash` launcher
  path (construct working protocol enabled, DSpark + vision on, wide split/cap
  9216, DPM `auto`).
- Workspace (local session archive `session15/`): logs, results, probe/smoke
  scripts, launcher logs, sidecar backups and clean-checkout verification logs
  (no large test binaries).
