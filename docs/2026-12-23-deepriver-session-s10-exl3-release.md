# Deepspire — Session 10 (M4b): opt-in EXL3 launcher profile, finalization and release

Date: 2026-12-23
Branch/commit: `exl3-port` at `1172d7c` (code) + release docs commit
Scope: S10 — opt-in launcher profile, documentation, 24-patch series
finalization, clean build/tests/gates, launcher smoke and v0.7.0 release.

## 1. Outcome

| Gate | Result |
| --- | --- |
| Release | **v0.7.0** — opt-in EXL3 routed-expert lane; tag/release notes at <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.7.0> |
| Default lane | **unchanged**: `flash` / IQ2_XXS GGUF lane with sidecar unset; `EXL3_EXPERT_SIDECAR` empty in tracked config; no engine kernel changes in S10 |
| Patch series | 24 patches (15 previous + 9 EXL3 patches); `patches/SHA256SUMS` and `patches/patched-tree.sha256` verify against pinned Gufo v0.43.0 (`b4ffa663…`) |
| Clean build | `scripts/prepare-source.sh` applied 24 patches with no rejects; `BUILD_TESTS=1 JOBS=8 scripts/build.sh` pass; `bin/gufo` SHA-256 `a21afc3b7094f478daac3c8c5a7b323711ad0fcdbf9fdd8c418fff3f4cd04885`; `gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)` |
| Tests | 22 ctest targets passed in clean build + 2 asset-gated skipped (ctest 0 failures out of 24; `exl3_format` and `text_lora` skipped without local asset env, both re-run with local assets and passed); `tests/test_tools.py`, `tests/test_exl3_ref.py` (with Mia layer-0), `tests/test_exl3_sidecar.py` (8 consecutive passes), `scripts/test-loader.sh` pass; real-model `deepseek41flash_text_lora_test` pass |
| Static/publication gates | `scripts/check-static.sh` OK; `scripts/check-publication.sh --history` OK |
| Launcher | `--list-profiles` shows `flash-exl3` with EXL3 availability; `--dry-run --profile flash-exl3` resolves the EXL3 sidecar and 98.72 GiB record budget; live full-sidecar smoke reached ready and returned coherent greedy output; default lane dry-run/smoke unchanged |
| Docs | README, PROJECT_STATUS, CHANGELOG, STRIX-HALO, OPERATIONS, MEMORY-BUDGET, ARCHITECTURE, KNOWN_ISSUES and EXL3-PORT §16 updated; session report tracked here |

## 2. Launcher and configuration changes

- `config/model-profiles.json`: new opt-in `flash-exl3` profile
  (`DeepRiver-V4.1-Flash-EXL3`, `blackriver-deepriver-flash-1214`, mixed
  backbone, embedded IQ4_NL Engram, no adapter, `exl3: "sidecar"`, opt-in
  group). It fails closed if no readable sidecar manifest is available.
- `start.sh`: new `--exl3-expert-sidecar PATH`; sidecar precedence is
  `start.sh --exl3-expert-sidecar` > `EXTRA_ARGS` >
  `EXL3_EXPERT_SIDECAR` > `DS41_EXL3_SIDECAR`. Duplicate command-line +
  `EXTRA_ARGS` sidecar options and empty values are rejected; named non-EXL3
  profiles ignore a global `EXL3_EXPERT_SIDECAR` (explicit flag/EXTRA_ARGS
  still opts in); native/Turbo backbones reject EXL3. The sidecar is forwarded
  once to preflight, memory budget and the server command line.
  `--list-profiles` adds the `exl3` column and availability reason;
  `--print-config` prints the routed-expert lane.
- `tools/preflight.py`, `tools/memory_budget.py`, `benchmarks/campaign.py`:
  recognize `EXL3_EXPERT_SIDECAR` with `DS41_EXL3_SIDECAR` fallback; preflight
  validates the sidecar directory/manifest and rejects native/Turbo, and
  records the sidecar in campaign provenance.
- `config/deepriver.env` documents the optional variable as a comment (not
  assigned, so an exported value is not clobbered); the local overlay example
  shows the sidecar setting; `tests/test_tools.py` adds launcher/profile/
  preflight/availability/conflict coverage.

## 3. Sidecar build and usage

The opt-in lane reuses the same pinned IQ2_XXS GGUF dense/shared/router/head,
embedded IQ4_NL Engram, MRE IQ2_XXS padded DSpark and BF16 vision, replacing
only the 40 × 384 routed experts with the Mia 1.55 bpw `mul1` EXL3 sidecar:

```bash
python3 tools/build_dsv41_expert_sidecar.py \
  --root <mia-1214-exl3-pack> --out <exl3-sidecar-dir> --layers 40
python3 tools/verify_exl3_sidecar.py --sidecar <exl3-sidecar-dir> \
  --root <mia-1214-exl3-pack>

EXL3_EXPERT_SIDECAR=<exl3-sidecar-dir> ./start.sh --profile flash-exl3 --dry-run
./start.sh --profile flash-exl3 --exl3-expert-sidecar <exl3-sidecar-dir> --yes --wait
```

Memory impact and limits are documented in `docs/MEMORY-BUDGET.md` §2.2 and
`docs/EXL3-PORT.md` §16.3: 98.72 GiB record set (15,360 records, 10 size
classes), 2.585 GiB split-wide chunk scratch, 1 GiB serving headroom / 3 GiB
non-serving reserve, 512 MiB wide-prefill margin, ~86–88 GiB resolved expert
cache on the measured host. Limitations: no EXL3 dense/MTP/head, no `.bias`
packs, no TP2/tails/trace/overlap; narrow quality win with wiki and low-K
regressions; prefill ~14–16% slower than IQ2_XXS.

## 4. Frozen S9 results carried into v0.7.0

From `reports/0029-exl3-session9-evaluation.md` (clean commit `049fa68`,
same binary; speed lanes used different cache budgets and S9 provenance has
known limitations — see that report):

- Held-out panel (32 docs / 8,192 transitions): IQ2_XXS NLL/PPL 0.77617 /
  2.173; EXL3 FP32 **0.76145 / 2.141** (re-scored with corrected
  document-preserving blocks: dNLL −0.01472 ± 0.01266 block SE, 1.16 SE;
  document SE 0.01661, paired bootstrap 95% CI includes zero; preliminary;
  KL both directions, top-1 87.23%); EXL3 BF16 0.75836 / 2.135 (dNLL −0.01781
  ± 0.01339; finite, deterministic repeat). Tracked quality JSON lacks per-lane
  commit/binary/model/sidecar/env/probe provenance.
- Decode DSpark on (median code/prose/reasoning): EXL3 **55.53 / 30.98 /
  48.35** tok/s vs IQ2 54.61 / 30.99 / 50.41; BF16 arm 51.67 / 27.62 / 48.41;
  DSpark off 22.78 / 22.79 / 22.60 vs 24.72 / 24.72 / 24.72. Cache budgets
  were uncontrolled tuned maxima and differed (EXL3 86.81 GiB vs IQ2 91.20
  GiB DSpark-on, 4.39 GiB difference).
- Fresh prefill cold 4K/16K/32K: EXL3 907.3 / **1,295.3** / 1,360.6 tok/s
  (warm 1,083.2 / 1,352.8 / 1,382.2); IQ2 1,036.5 / 1,539.5 / 1,557.6 (warm
  1,397.8 / 1,570.7 / 1,605.5); wide acquires mapped=1, released_bytes=0.
- Load/seed: EXL3 load 20.50 s, 11,414/13,082 experts (75.48 GiB) in 14.29 s,
  86.81 GiB allocated cache, 99.9% route hits, 0.52 MiB/token, 15.21 ms host
  wait/token. Raw S9 records omit launcher-only `DS41_DS_EXPERT_TOPP` /
  `DS41_DS_EXPERT_MIN_K`.
- Correctness: greedy "The capital of France is" → `Paris` (repeat identical);
  rows 17–63 coherent; feature suite 10/10 both lanes; EXL3 + LoRA coherent;
  sidecar-unset GGUF lane unchanged.

## 5. S10 clean build and validation record

- `scripts/prepare-source.sh`: 24 patches applied with no rejects to pinned
  `vendor/gufo` (`b4ffa663343bc76d565d554a91a4985e8fe005e7`); writes
  `build/src/.deepriver-source.json`.
- `BUILD_TESTS=1 JOBS=8 scripts/build.sh` from fresh `build/src`/`build/out`:
  pass; `bin/gufo` SHA-256 `a21afc3b7094f478daac3c8c5a7b323711ad0fcdbf9fdd8c418fff3f4cd04885`,
  `bin/gufo --version`:
  `gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)`.
- CTest: 22 passed + 2 asset-gated skipped in the clean build (ctest reports
  0 failures out of 24; `deepseek41flash.exl3_format` and
  `deepseek41flash.text_lora` skipped because the local asset env vars were
  unset). Re-run with local assets:
  `DS41_EXL3_MIA_ROOT=<mia-pack> ctest -R '^deepseek41flash\.exl3_format$'`
  passed (real layer-0 host hashes `w1 5ebd53835ef2b67f`,
  `w2 f9637041398eeb1d`, `w3 13497446f115f0d3`) and standalone
  `deepseek41flash_text_lora_test` with `GUFO_DS41_MODEL=<first shard>` passed.
- Python/tool tests: `tools tests: all passed`; `tests/test_exl3_ref.py` with
  `DS41_EXL3_MIA_ROOT=<mia-pack>` all passed; `tests/test_exl3_sidecar.py`
  with layer-0 sidecar/source all passed and then 8/8 repeat passes after the
  concurrent-generation retry fix; `scripts/test-loader.sh` OK. The S10 fix
  in `tools/verify_exl3_sidecar.py` retries when a concurrent rebuild unlinks
  legacy top-level hardlinks before/after the `CURRENT` switch (ctime/nlink
  only) while active-generation mutation still fails closed.
- Real-model LoRA runtime: `deepseek41flash_text_lora_test` with
  `GUFO_DS41_MODEL=<first shard>` → `DeepSeek V4.1 Flash text LoRA: ok`.
- Gates: `check-static.sh` OK; `check-publication.sh --history` OK.
- Launcher smoke: default `--dry-run --context 32768` reports
  `routed experts GGUF (streamed IQ2_XXS)` (92.39 GiB cache);
  `--profile flash-exl3 --exl3-expert-sidecar <full sidecar>` dry-run reports
  the EXL3 lane (88.27 GiB cache = 89.4% of 98.72 GiB). Live launcher smoke
  `./start.sh --yes --wait --profile flash-exl3 --context 32768
  --exl3-expert-sidecar <full sidecar>` with `DS41_EXPERT_HOTNESS=0` and
  `DS41_EXL3_SIDECAR_ID=59d408df…` loaded `DeepRiver-V4.1-Flash-EXL3`:
  log confirmed 40 layers × 384 experts / 98.72 GiB / sidecar ID, GGUF
  identity `b9be1bfb1fc6ae45`, seed 11,501/13,340 experts (75.92 GiB) in
  18.54 s, `load_completed` 24,929 ms; `/ready` and `/v1/models` returned the
  EXL3-model name; two cache-disabled greedy requests with
  "What is the capital of France? Give only the city name." both returned
  `Paris` (`sha256 5dd272b4…`, identical); `./stop.sh` exited 0 and released
  the cache/mappings.

## 6. Final machine state

- Repository `deepriver`: final release commit/tag `v0.7.0` on `main` and
  `exl3-port`, pushed to `fork` with GitHub release notes; clean working tree.
- Engine binary: `bin/gufo` SHA-256
  `a21afc3b7094f478daac3c8c5a7b323711ad0fcdbf9fdd8c418fff3f4cd04885`; 24 patches unchanged from the S1–S9 series.
- Default lane: `flash` / IQ2_XXS GGUF with sidecar unset; opt-in lane:
  `flash-exl3` with `EXL3_EXPERT_SIDECAR` or `--exl3-expert-sidecar`.
- Session artifacts: full log of clean build/tests and smoke in the local
  session workspace; tracked report is this file.
