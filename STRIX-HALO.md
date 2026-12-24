# Deepspire Strix Halo fork

Fork of [BlackRiver-AI/DeepRiver-Flash-Server](https://github.com/BlackRiver-AI/DeepRiver-Flash-Server)
carrying the local modifications used to run DeepSeek V4.1 Flash 1214 on the AMD Strix Halo
(gfx1151) lab machine.

## Patches

The fork keeps its local engine changes as patches applied by `scripts/prepare-source.sh`
on top of the pinned Gufo submodule (`vendor/gufo`, v0.43.0):

- `patches/local-deepriver-perf.patch` — local performance work and telemetry
  (`DS41_GEMM_STATS`, multi-token BF16 tile path, expert-stream/decode scheduling changes).
- `patches/zz-local-deepriver-mia.patch` — optional lossy expert tail pruning
  (`DS41_EXPERT_TOPP`, `DS41_DS_EXPERT_TOPP`, minimum-k controls), the
  `DS41_WIDE_PREFILL_ROWS` wide-prefill capacity cap, and proposal-only DSpark pruning.
- `patches/zzz-local-deepriver-iq2xs-q3k.patch` — Q3_K routed down-projection support:
  tensor-type admission, `Format<11>` kernels in `ds41_expert_gemv.hip.cpp` and
  `ds41_routed_f16.hip.cpp`, Q3_K in the typed MMQ fallback, and weight-layout/kernel tests.
- `patches/zzzz-local-deepriver-upstream-v044.patch` — selected upstream Gufo v0.44.0
  changes ported onto the v0.43.0 base, adapted to the local routing/streaming patches:
  tokenizer pre-tokenization like `tokenizer.json` (`a999e639`), LDS activation-chunk
  permutation (`481dc4ab`), host-cache GTT budget fix (`14f0789a`), expert-store ClassLRU
  cycle shift and ranked near-miss recency (`f62f7edc`), and chained decode launches plus
  Engram/embedding read-ahead (`c8c2f019`). TP=2-only and refactor-only upstream changes
  are intentionally left out.
- `patches/zzzzz-local-deepriver-strix-device-pages.patch` — allows the expert cache to use
  2 MiB device pages on this Strix Halo (117 GiB GTT heap vs 125 GiB host RAM) when the
  explicit expert-cache budget fits in the heap with a 4 GiB reserve. Restores fast startup
  mapping and keeps the cache non-swappable; falls back to managed memory otherwise.
- `patches/zzzzzz-local-deepriver-hotness.patch` — counts live routed `(layer,expert)`
  pairs during a session, saves them on graceful stop to a fingerprint-keyed
  `<first-shard>.expert-hotness` sidecar (merging earlier matching counts), verifies the
  fingerprint on the next start and blends the hotness into the cache seed ranking.
  `DS41_EXPERT_HOTNESS=0` disables it; `DS41_EXPERT_HOTNESS=<path>` selects another path.
  Controlled-restart first requests reached 55.62 / 29.82 / 39.91 tok/s (code/prose/
  reasoning) against warm medians 55.78 / 30.20 / 39.54, with greedy output byte-identical.
- `patches/zzzzzzz-local-deepriver-bounded-wide-prefill.patch` — bounded wide-prefill
  layout (`DS41_WIDE_SPLIT=1`, `DS41_WIDE_PREFILL_ROWS=9216`): attention, Engram,
  candidate and score scratch stay at the 2048-row narrow batch and run in row slices;
  the group-wide residual streams and exact slot-ordered MoE buffers (x16, mid16,
  down6, shared expert/router) are VMM-mapped for the wide rows (2.65 GiB transient
  at the 9216-row cap, ~0.38 MiB per extra row vs 0.7–0.85 MiB at the old cap-4096
  layout). Per-row math stays bit-identical to an unsliced pass (greedy text and
  top-10 logprobs match); LoRA/exact-prefill/trace prompts fall back to narrow passes.
- `patches/zzzzzzzz-local-deepriver-aliased-wide-scratch.patch` — Session 8 aliased
  wide scratch: packs VMM tail pages by lifetime (`g6/u6/sg/su` and shared-expert
  `sm` inside the dead `h` tail with an offset that keeps future close slices'
  `sm` rows safe; `router` stays separate). Shared-expert gate/up/swiglu remains
  whole-group in the read overlap writing wide `sm`; its down projection runs per
  close slice into narrow `sd`. Scratch drops 2716 → **2126 MiB** at cap 9216
  (−21.7%, **0.297 MiB/extra row**, inside the ≤0.30 target), host available during
  map is ≥5.4 GiB, map is ~24% faster, outputs are bit-identical, decode/cold are
  neutral-to-positive, and cache releases stay zero.
- `patches/zzzzzzzzz-local-deepriver-shadow-lookup.patch` — Session 11 greedy
  prompt-lookup shadow views: lazily re-tokenizes the prompt (last ≤32,768 tokens)
  as JSON-escaped, `+`-prefixed and space-prefixed diff views, matches the output
  suffix with a 12-token minimum and verifies point-mass proposals on the existing
  16-row path; sampled paths untouched, raw resume cursor unchanged, default on for
  greedy (`DS41_LOOKUP_SHADOWS=0` disables). Paired greedy: JSON-content edit
  +58.1% decode / −34.4% wall, diff edit +10.5% / −7.0%, raw/native/greenfield
  within ±0.6%, all outputs bit-identical.

- `patches/zzzzzzzzzzzzzzzzzzzz-local-deepriver-exl3-quality.patch` — Session 9 quality harness:
  `ds41_load_probe --tokenize-raw --documents/--routes` per-document reset
  logits/routes plus `compare_logits.py --panel` per-domain/per-doc NLL/PPL,
  block-SE dNLL, both-direction KL, top-1 and K/projection slices (panel
  manifest frozen under `benchmarks/quality/panel/`).
- **EXL3 routed-expert lane (default since v0.8.0, 9 patches):** `exl3-format` (mul1 format
  oracle/descriptors/host reference), `exl3-manifest` (v3 sidecar manifest
  validator and pinned Mia fingerprint), `exl3-store` (Gufo variable-record
  store, EXL3 wrapper/options/load plumbing), `exl3-kernels` (`exl3_common.h`
  + decode/verify/group-small-rows kernels and GPU parity test),
  `exl3-moe` (`exl3_moe()` wiring, scratch/headroom, SwiGLU/verify paths),
  `exl3-prefill` (grouped WMMA prefill + grouped task/order scratch),
  `exl3-tuning` (chunk/height/headroom tuning), `sessions1-8-review-fixes`
  and `exl3-quality` (Session 9 harness). See `docs/EXL3-PORT.md` and
  `reports/0029-exl3-session9-evaluation.md`; the launcher selects it by default
  through the `flash` profile (legacy alias `flash-exl3`),
  `--exl3-expert-sidecar PATH` or `EXL3_EXPERT_SIDECAR`, and fails closed
  without a verified sidecar. The explicit GGUF fallback is `--profile
  flash-iq2`.

Supporting changes outside the engine tree:

- `config/model-manifest.json` pins the AtomicChat 1214 GSQ-RCO IQ2_XXS pack
  (`253fc5128d161f8824a2f3a52f7335dfdf71685f`), the raw MicaQuant MRE IQ2_XXS
  DSpark drafter (`c9247319…`, SHA-256 `7e530a85…`), and the EXL3 source/sidecar
  identity. The standalone engine does not need the old sparse-padded drafter.
- `tools/memory_budget.py` honors `DS41_WIDE_PREFILL_ROWS` when estimating the expert cache and, with `DS41_WIDE_SPLIT=1`, uses the bounded layout's small static margin (`SPLIT_WIDE_PREFILL_SCRATCH_GIB`) because its VMM tail is mapped on demand within live available memory. The active overlay sets `DS41_WIDE_PREFILL_ROWS=9216`, `DS41_WIDE_SPLIT=1` and leaves `EXPERT_CACHE_BYTES` empty so the default EXL3 lane resolves its host-dependent cache (~84–88 GiB typical; the S9b matched-cache study used an explicit 80.00 GiB cap).
- `tools/model_compat_check.py` accepts the Lucebox/MRE `deepseek41-dflash-draft` DSpark layout.

## Build

```bash
git submodule update --init --recursive
export ROCM_PREFIX=/path/to/rocm-sdk-devel   # TheRock ROCm SDK for gfx1151
export ROCM_PATH="$ROCM_PREFIX"
export PATH="$ROCM_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PREFIX/lib:$ROCM_PREFIX/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
scripts/prepare-source.sh
scripts/build.sh
```

`scripts/check-publication.sh` verifies the patch series, SHA-256 manifests, syntax and
JSON validity. `deepseek41flash_mmq_typed_test` covers the added Q3_K decode, grouped,
MMoE and FP16 routed-prefill kernels. The current fork series is 25 patches
(`0001`–`0005` base DeepRiver plus twenty local patches: the Strix Halo
optimization/launcher fixes, the EXL3 lane patches including the
v0.6.2 review-fixes, grouped prefill, tuning and Session 9 quality patches,
and the v0.7.1 review-fixes patch);
see `patches/SHA256SUMS`, `patches/patched-tree.sha256` and
[`docs/EXL3-PORT.md`](docs/EXL3-PORT.md).

## Optimization campaign record (Sessions 1–13)

Bounded experiments against the local `inference-optimization` library kept
the changes listed above (hotness seed, bounded/aliased wide prefill, greedy
lookup shadow views) and rejected the rest after measurement:

- **Rejected:** tail-balanced prefill chunks; Engram per-chunk dedup; bare
  wide-prefill cap increases (static/large caps regressed short prompts and
  cold first request); HC Q8 weight-only; LM-head screening; DSpark confidence
  calibration/ratio-of-sums governor; DSpark in-row branch/tree verification
  (adaptive widths on prose are 0–3 where the oracle gain is ≤1.4% or
  negative; paired prototype −0.65% median); amdgpu DPM `high` vs `auto`
  (−0.23%/−0.30% median decode, reasoning variance; DR-11 measured); decode
  router-wait micro-fusion (+0.33/−0.05/−0.29% paired); and all bounded
  expert-GEMV occupancy/tiling/fold variants in Session 13 (warm expert
  kernels sustain 190.3 GB/s: gate/up 200.7, down 171.5; sparse groups are
  near the 225–250 GB/s practical ceiling; remaining misses are SSD read wait).
- **Kept:** persisted routing hotness (`zzzzzz-local-deepriver-hotness.patch`),
  bounded wide prefill (`zzzzzzz-...`), aliased wide scratch (`zzzzzzzz-...`,
  2,126 MiB at cap 9216) and greedy lookup shadow views (`zzzzzzzzz-...`).

## Release validation and frozen benchmarks (Sessions 14–15, 2026-12-22)

**Release v0.6.0** (first Deepspire Strix Halo release):
<https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.6.0>.
**Bugfix v0.6.1** (launcher, preflight, benchmark and CI fixes; engine
unchanged): <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.6.1>.
**Bugfix v0.6.2** (engine review fixes in a 15th patch + tooling/benchmark
fixes): <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.6.2>.

A fresh Session 15 clean-tree rebuild (`scripts/prepare-source.sh` →
`BUILD_TESTS=1 JOBS=8 scripts/build.sh`, fresh `build/out`) produced `bin/gufo`
SHA-256 `9298d82045dd119f9048e3c0a68c2bfac4fdfe2fefe4f87002fd4641095ee730`
(`gufo version 0.43.0-deepriver (b4ffa66…)`). All ten engine release tests plus
the real-model `deepseek41flash_text_lora_test` pass; `scripts/check-static.sh`
and `scripts/check-publication.sh` pass. Session 15 also passed the release
smoke matrix on this binary: fresh-install without sidecar first greedy
44.87/29.26/40.20 tok/s vs warm 54.06/32.75/46.45 (83.0/89.3/86.5%); restart
with saved sidecar 50.97/32.63/43.45 (94.3/99.6/93.5% of fresh warm, identical
greedy hashes); health/ready/models/slots, greedy chat, prompt-cache restore
(2,506/2,506 cached, 0 prefilled) and one sampled request (HTTP 200); live
`flash-uncensored` LoRA profile (`/lora-adapters`, HTTP 200) and final
`deepriver-run flash` launcher state ready.

The frozen benchmark suite below was measured on the Session 14 clean build
`fa06c444736f1df9a7754472fa5ef8491036d1a7ae2cc04e00961ffb62b01d87` of the same
14-patch source; the Session 15 release rebuild reproduced the same greedy
output hashes.

Frozen greedy protocol (temperature 0, thinking disabled, 128 output tokens,
2 warm-up + 6 measured, fixed hotness snapshot `1893020f…`, DSpark on,
`DS41_WIDE_SPLIT=1`, `DS41_WIDE_PREFILL_ROWS=9216`, lab construct block on):
warm decode **code 51.62 / prose 31.60 / reasoning 44.23 tok/s** (acceptance
88.0 / 68.4 / 84.1%, greedy hashes `99f7730d509e…` / `d9f6289a5834…` /
`44428c7eb02c…`). Fresh prefill cold first 8,192-token request **1,249.44
tok/s**; warm fresh 4,096 / 8,192 / 16,384 / 32,768 content tokens **1,172.94 /
1,326.37 / 1,558.01 / 1,594.13 tok/s**; load **16.62 s** (88.60 GiB seed).
Without the hotness sidecar, first requests were 83.1 / 88.6 / 86.1% of warm;
after graceful sidecar save and restart they were 95.0 / 98.1 / 94.5% of warm
with byte-identical output. Protocol, raw records and commands are in
`docs/BENCHMARKING.md`, `benchmarks/data/` and `README.md` §5.

## IQ2_XS notes

IQ2_XS was tested on 2026-12-20/21 and reverted: the pack has all routed down projections in
Q3_K while gate/up are IQ2_XXS/IQ2_XS/IQ2_S. It measured roughly 20-24 tok/s decode
(story/code, DSpark low effort) and 0.8-1.1k tok/s prefill at 8k-27k tokens, versus about
27-31 tok/s decode and 0.9-1.3k tok/s prefill for IQ2_XXS, and the wall-clock drop outweighed
the quality gain. The Q3_K kernels stay in the patch series for later, and the manifest is
back on the pinned AtomicChat IQ2_XXS pack by default.
