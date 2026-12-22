# DeepRiver/Deepspire optimization — Session 14: benchmarking/testing freeze and README rework

Date: 2026-12-22
Scope: Session 14 of `docs/deepriver-inference-optimization-outline.md`.
Status: **complete — clean-tree release build validated, greedy benchmark suite
frozen on raw records, fresh-install/sidecar smoke measured, README and release
docs reconciled, publication/static gates green; no engine change (remains 14
patches).**

## 1. Outcome

| Gate | Result |
| --- | --- |
| Clean-tree validation | `scripts/prepare-source.sh` applied all 14 patches; `BUILD_TESTS=1 JOBS=8 scripts/build.sh` built `bin/gufo` SHA-256 `fa06c444736f1df9a7754472fa5ef8491036d1a7ae2cc04e00961ffb62b01d87`; all 10 release tests and real-model `deepseek41flash_text_lora_test` passed; `check-static.sh` and `check-publication.sh` passed. |
| Frozen greedy benchmarks | Warm decode (2 warm-up + 6 measured × 128 tokens): code **51.62** (49.81–51.76) tok/s at 88.0% acceptance, prose **31.60** (31.17–31.81) at 68.4%, reasoning **44.23** (42.50–44.98) at 84.1%. Fresh prefill cold first 8,192-token prompt **1,249.44** tok/s; warm fresh 4,096 / 8,192 / 16,384 / 32,768 requested tokens **1,172.94 / 1,326.37 / 1,558.01 / 1,594.13** tok/s. Raw JSONs and index rows recorded. |
| Fresh-install DR-01 smoke | Without sidecar, first greedy requests were 44.20 / 28.45 / 38.85 tok/s = 83.1% / 88.6% / 86.1% of warm; graceful stop wrote a 112,379-byte sidecar; restart first requests were 50.50 / 31.47 / 42.64 tok/s = 95.0% / 98.1% / 94.5% of warm, byte-identical greedy output. |
| README / docs rework | `README.md` rewritten around single model/hardware target, non-goals, model acquisition, architecture, frozen benchmarks, sampled caveat, DR limitations, non-default profile status, 14-patch table, validation; `CHANGELOG.md`, `STRIX-HALO.md`, `PROJECT_STATUS.md`, `KNOWN_ISSUES.md`, `BENCHMARKING.md`, `VALIDATION.md`, `benchmarks/data/README.md` reconciled with 14-patch state and Session 13 outcome. |
| Engine/binary change | None. 14 patches unchanged; `bin/gufo` rebuilt from clean tree (SHA-256 `fa06c444…`). Only tooling fix: `scripts/check-static.sh` now honors `DSPARK_MODEL`/`MMPROJ_MODEL` from the local overlay. |

## 2. Build and test record

- `scripts/prepare-source.sh`: 14 patches (`0001`–`0005` base + 9 local) applied
  to pinned `vendor/gufo` at `b4ffa663343bc76d565d554a91a4985e8fe005e7`, no
  rejects. `build/src/.deepriver-source.json` refreshed.
- `BUILD_TESTS=1 JOBS=8 scripts/build.sh`: pass with TheRock ROCm SDK prefix;
  `bin/gufo --version` → `gufo version 0.43.0-deepriver
  (b4ffa663343bc76d565d554a91a4985e8fe005e7)`. New binary SHA-256
  `fa06c444736f1df9a7754472fa5ef8491036d1a7ae2cc04e00961ffb62b01d87`
  (non-identical bytes to the previous Session 13 restore build; greedy output
  hashes match all prior sessions on the fixed prompts).
- Tests (all exit 0): `expert_stream_test`,
  `deepseek41flash_expert_store_test`, `deepseek41flash_hc_state_pass_test`,
  `deepseek41flash_attention_test`, `deepseek41flash_tp_dspark_test`,
  `deepseek41flash_candidate_mask_test`, `deepseek41flash_gguf_loader_test`,
  `deepseek41flash_text_contract_test`, `deepseek41flash_tokenizer_test`,
  `deepseek41flash_mmq_typed_test`.
- LoRA runtime: `deepseek41flash_text_lora_test` run with
  `GUFO_DS41_MODEL=<first shard>` → `DeepSeek V4.1 Flash text LoRA: ok`.
- `scripts/check-publication.sh`: **publication gate OK**.
- `scripts/check-static.sh`: initially failed in the memory-budget check because
  the script hardcoded the old `DeepSeek-V4.1-Flash-1214-DSpark.gguf` filename
  instead of the local overlay's `DSPARK_MODEL` (MRE IQ2_XXS padded). Fixed the
  script to use `DSPARK_MODEL`/`MMPROJ_MODEL` when set; rerun → **static checks:
  OK** (cache 90.72 GiB projected, host-limited).
- Logs: `session14/logs/{prepare_source,build_tests,tests_release,check_publication,check_static}.log`.

## 3. Frozen benchmark protocol and records

Protocol: `temperature: 0`, `top_p: 1.0`, thinking disabled, fixed prompts from
`benchmarks/campaign.py` (code/prose/reasoning), 128 generated tokens, 2
warm-up discarded + 6 measured medians, warm cache with fixed hotness snapshot
`1893020f8cd67a98e82dd14c5ccd661a017b7bcd570170b8111fa50c3ed2cbe0`,
DSpark on, GPU DPM `auto`, server `127.0.0.1:13305`, model
`ds-v4.1-flash-1214`. Environment: `DS41_DS_EXPERT_TOPP=0.60`,
`DS41_DS_EXPERT_MIN_K=2`, `DS41_WIDE_SPLIT=1`, `DS41_WIDE_PREFILL_ROWS=9216`,
default greedy lookup shadows, `DSPARK_ENABLED=1`, context 1,048,576, one
session, expert-cache argument 95,340,676,601 B (88.79 GiB allocated). The lab
deployment enabled the optional `DEEPRIVER_CONSTRUCT` working-protocol block
(~393 prompt tokens); actual prompt counts are in the records.

### 3.1 Warm greedy decode

| Workload | Median tok/s | Min–max | Acceptance (median) | Median TTFT | Cold first tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | **51.62** | 49.81–51.76 | 88.0% | 1.9 ms | 37.96 |
| prose | **31.60** | 31.17–31.81 | 68.4% | 2.0 ms | 25.70 |
| reasoning | **44.23** | 42.50–44.98 | 84.1% | 2.2 ms | 35.90 |

Warm TTFT is small because the repeated prompt is restored from the component
prompt cache (cached 430/415/431); the cold-first column is the first warm-up
request of each workload in the same process. Greedy hashes across all runs:
`99f7730d509e…` / `d9f6289a5834…` / `44428c7eb02c…`.

### 3.2 Fresh prefill (cold vs warm separated)

| Phase / requested content tokens | Actual prompt tokens | TTFT | Prefill tok/s |
| --- | ---: | ---: | ---: |
| Cold first request after `/ready` — 8,192 | 8,563 | 6.853 s | **1,249.44** |
| Warm fresh — 4,096 | 4,490 | 3.828 s | **1,172.94** |
| Warm fresh — 8,192 | 8,557 | 6.451 s | **1,326.37** |
| Warm fresh — 16,384 | 16,701 | 10.719 s | **1,558.01** |
| Warm fresh — 32,768 | 32,982 | 20.690 s | **1,594.13** |

Cold-first was the first request on a fresh start (restart 1); warm rows were
measured on a separate start (restart 2) after the decode suite settled the
cache. Unique UUID prompt + `cache_prompt=false`, cached tokens 0; wide-prefill
maps 0.85–2.23 GB transient, `released_bytes=0`, zero cache releases.

### 3.3 Other probes

- Prompt cache `repeat-4k`: 4,518/4,518 warm cached tokens, 0 prefilled.
- 4-turn growing agent: 1,998 prompt tokens / 143 generated in 7.95 s = 17.98
  tok/s overall; per-turn decode 27.34 / 30.07 / 24.13 / 23.03 tok/s; cached
  0 / 450 / 510 / 562.

### 3.4 Load, memory and fresh-install smoke

- Frozen restart: `load_completed` **16.62 s**; expert seed 11,234 of 11,254
  experts from 88.60 GiB in 14.25 s (map 1.05 s, read 13.20 s); host
  `MemAvailable` 11,135 MiB at load (~11.2 GiB after suite); GTT used
  105,152/119,883 MiB (~14.7 GiB free); expert cache 88.79 GiB allocated;
  final 98.9% route hits, 1.45 MiB/token, 1.62 ms host wait/token.
- Fresh-install without sidecar: first code/prose/reasoning 44.20/28.45/38.85
  tok/s vs warm medians (3 measured, cache_prompt false) 53.18/32.10/45.11 =
  83.1%/88.6%/86.1%. Graceful stop wrote sidecar (112,379 B, SHA-256
  `4e9671bc9971…`). Restart with sidecar first requests 50.50/31.47/42.64
  tok/s = 95.0%/98.1%/94.5% of fresh warm (97.8%/99.6%/96.4% of frozen warm),
  byte-identical output.

### 3.5 Raw records and index

`benchmarks/data/`:
- `20261222-120645-s14-frozen-decode.json`
- `20261222-120727-s14-frozen-prefill.json`
- `20261222-120503-s14-cold-first-prefill.json`
- `20261222-120732-s14-frozen-cache.json`
- `20261222-120740-s14-frozen-agent.json`
- `20261222-120356-s14-fresh-install-probe.json`
- `20261222-120430-s14-sidecar-restart-probe.json`
- `20261222-120845-s14-frozen-summary.json`

Frozen campaign records appended 31 rows to `benchmarks/data/index.csv`; probe
records appended 15 rows. Workspace `session14/` holds logs, scripts
(`start_server.sh`, `stop_server.sh`, `probe.py`, `run_tests.sh`,
`finalize_session14.py`), raw probe results, hotness snapshot/backups and
validation logs.

## 4. Documentation reconciliation

- `README.md`: rewritten per release structure — what this is/not, single
  supported target, hardware, requirements/model acquisition, quick start,
  exact env flags, architecture, frozen benchmark tables, fresh-install/sidecar
  smoke, reproduction commands, sampled decoding caveat, known limitations
  (DR-02/03/04/06/07/10/11/16), non-default profile status, 14-patch table,
  validation run, layout, licensing/weights note.
- `CHANGELOG.md`: added top `Deepspire fork — unreleased` entry with kept
  patches, Session 13/14 outcomes and frozen numbers; removed stale four-patch
  scope wording.
- `STRIX-HALO.md`: added optimization campaign record (Sessions 1–13, Session
  13 rejection) and Session 14 validation/frozen benchmarks.
- `PROJECT_STATUS.md`: rewritten around current fork state (14 patches, release
  binary, frozen benchmarks, load/first-run, known issues, non-default profile
  status); historical upstream v0.5.0/v0.2 material retained only as a labelled
  history pointer, not headline numbers.
- `docs/KNOWN_ISSUES.md`: DR-01 fresh/sidecar 2026-12-22 numbers, DR-06 active
  aliased 9216 layout (removed stale 4096 cap sentence), DR-07 frozen prose
  acceptance, DR-09 16.62 s load, DR-16 Session 13 expert profile and Session 14
  prefill numbers.
- `docs/BENCHMARKING.md`: added §0 current fork frozen protocol/results/raw
  files; marked v0.5/v0.2/v0.3 material historical.
- `docs/VALIDATION.md`: added §20 Session 14 clean-tree validation and frozen
  benchmark record.
- `benchmarks/data/README.md`: added Session 14 record table and updated
  reproduction commands.

## 5. Final machine state

- Repository state: 14 patches unchanged; tracked edits from Session 14:
  `README.md`, `CHANGELOG.md`, `STRIX-HALO.md`, `PROJECT_STATUS.md`,
  `docs/KNOWN_ISSUES.md`, `docs/BENCHMARKING.md`, `docs/VALIDATION.md`,
  `benchmarks/data/README.md`, `benchmarks/campaign.py` (prior `--base`/`--model`
  change), `benchmarks/data/index.csv`, `scripts/check-static.sh`; new raw JSONs
  under `benchmarks/data/`. No commit/tag yet (Session 15).
- Engine binary: `bin/gufo` rebuilt clean from 14 patches, SHA-256
  `fa06c444736f1df9a7754472fa5ef8491036d1a7ae2cc04e00961ffb62b01d87`.
- Hotness sidecar: production default path restored to the pre-session snapshot
  `1893020f…` after smoke/frozen runs; fixed frozen snapshot copy kept in the
  session workspace. Server left ready on `127.0.0.1:13305` with the real
  sidecar and `DS41_WIDE_SPLIT=1`, `DS41_WIDE_PREFILL_ROWS=9216`, DPM `auto`.
- Session 15 (first release preparation/publication) is next.
