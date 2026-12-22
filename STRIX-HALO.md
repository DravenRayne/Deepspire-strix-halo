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

Supporting changes outside the engine tree:

- `config/model-manifest.json` pins the AtomicChat 1214 GSQ-RCO IQ2_XXS pack
  (`253fc5128d161f8824a2f3a52f7335dfdf71685f`) and the local MRE IQ2_XXS padded DSpark drafter.
- `tools/memory_budget.py` honors `DS41_WIDE_PREFILL_ROWS` when estimating the expert cache and, with `DS41_WIDE_SPLIT=1`, uses the bounded layout's small static margin (`SPLIT_WIDE_PREFILL_SCRATCH_GIB`) because its VMM tail is mapped on demand within live available memory. The active overlay sets `DS41_WIDE_PREFILL_ROWS=9216`, `DS41_WIDE_SPLIT=1` and leaves `EXPERT_CACHE_BYTES` empty so the planner grants the ~88 GiB baseline cache.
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
MMoE and FP16 routed-prefill kernels. The current fork series is 14 patches
(`0001`–`0005` base DeepRiver plus the nine local patches above); see
`patches/SHA256SUMS` and `patches/patched-tree.sha256`.

## IQ2_XS notes

IQ2_XS was tested on 2026-12-20/21 and reverted: the pack has all routed down projections in
Q3_K while gate/up are IQ2_XXS/IQ2_XS/IQ2_S. It measured roughly 20-24 tok/s decode
(story/code, DSpark low effort) and 0.8-1.1k tok/s prefill at 8k-27k tokens, versus about
27-31 tok/s decode and 0.9-1.3k tok/s prefill for IQ2_XXS, and the wall-clock drop outweighed
the quality gain. The Q3_K kernels stay in the patch series for later, and the manifest is
back on the pinned AtomicChat IQ2_XXS pack by default.
