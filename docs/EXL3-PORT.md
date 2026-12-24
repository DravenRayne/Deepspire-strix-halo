# EXL3 routed-expert port — format oracle and parity contract (S1 / M0)

Date: 2026-12-23 (Sessions 1–10; v0.7.1 review fixes 2026-12-24)
Status: S1–S10 complete plus v0.7.1 review-fixes bugfix release (25-patch
series) —
host oracle, sidecar builder/verifier, manifest
loader, variable-record Gufo store, EXL3 option/load plumbing, device
helpers/decode kernels, wired `exl3_moe()` path, the S6 multi-row
verify/multi-row GEMV paths with tuned 1-row decode splits and warm decode
benchmarks, the S7 grouped WMMA prefill kernels/pipeline with cold/warm
4K/16K prefill measurements, the S8 chunk-row/route-height/wide-prefill
tuning, the S9 clean-commit end-to-end speed protocol and frozen
held-out teacher-forced quality panel against IQ2_XXS (§15), and the S10
opt-in launcher profile/config/flag and release finalization (§16), and the
v0.7.1 review-fixes hardening release (§17), and the v0.7.2 cleanup/S9b
matched-cache rerun (§18). Since **v0.8.0** the EXL3 lane is the **default**
(`flash` profile, fails closed without a verified sidecar; §19); the former
default IQ2_XXS GGUF lane is the explicit opt-in fallback `flash-iq2`. Sections
15–18 are the historical opt-in development record and retain their original
context; §19 documents the default shift.

## 1. Scope and provenance

The first pass adds EXL3 `mul1` routed-expert support for the Mia 1214 pack
(40 layers × 384 experts, hidden 5120, intermediate 2304, expert widths
`K ∈ {1, 1.5, 2, 2.5}` = codes `{1, 15, 2, 25}`). S1 establishes the format
oracle before any kernel port:

- `tools/exl3_ref.py` — NumPy reference adapted from Crucible
  `ref/exl3_ref.py` plus DeepRiver host-oracle helpers (activation/output
  transforms, FP32/BF16 rounding, split-K/dispatch policy).
- `tests/test_exl3_ref.py` — CPU tests, including the real Mia layer-0
  expert-0 `w1`/`w2`/`w3` check when the source pack is present.
- `runtime/exl3_format.h` (patch series) — host/device-safe `mul1` constants,
  width codes, `LaneWindow`/`LaneStates`, record descriptor structs, routed-MoE
  host dispatch policy and host reference functions.
- `tests/exl3_format_test.cpp` (patch series) — CPU test target
  `deepseek41flash_exl3_format_test`, ctest name
  `deepseek41flash.exl3_format`.

Source pin: Crucible v0.53.0, annotated tag object
`2e75d5f5456f7478cf4490b5112f0e341ae3e555`, peeled release commit
`10260e8024e3aec8eb0b386f51f3f64fc2481694`. Ported definitions come from
`engine/exl3/kernels/{codebook.h,lane_window.h}`, `engine/exl3/host_exl3.h`,
`engine/exl3/exl3.h`, `engine/model/flashnext/geometry.h` (`kHadNorm`) and
`engine/model/deepseekv41/{device_layout.h,expert_stripe.h,moe_widths.h,
prefill_policy.h}`. Crucible is Apache-2.0; see `THIRD_PARTY_NOTICES.md`.
The EXL3 format itself follows ExLlamaV3 commit
`d3739fd393337b1ff4d6c2a342b12f0c87a9592f` as documented by Crucible
`docs/EXL3_FORMAT.md`.

## 2. Format rules pinned by the oracle

- Stored linear prefix: `.trellis` I16 `[I/16, O/16, 16*K]`, `.suh`/`.svh`
  F16 `[I]`/`[O]`, `.mul1` I32 scalar marker `0x83DCD12D`. Other codebook
  markers (including `mul24` `0x00DCD12D`) are fail-closed in the first pass.
- Tile order: stored `(a,b)` is input-row tile `a`, output-column tile `b`.
  Sidecar repacking is column-block-major `[B, A, TileDwords(K)]` U32, where
  `TileDwords(1)=8`, `TileDwords(15)=12`, `TileDwords(2)=16`,
  `TileDwords(25)=20`.
- Stream positions are tensor-core fragment order; a state is the 16-bit
  window ending at its symbol end, wrapping inside the same 256-weight tile.
  Half-integer widths alternate `floor(K)` and `floor(K)+1` new bits
  (`0xAAAA` mask).
- `mul1` codebook: `p = uint32(state * 0x83DCD12D)`, byte sum
  `b = sum(p bytes)`, `value = fp16_fma(fp16(1024+b), fp16(0x1eee),
  fp16(0xc931))` (one half rounding). All 65,536 states are checked
  bit-exact in both Python and C++.
- Activation transform: `round_h(round_h(x) * suh)`, natural-order 128-point
  WHT (F32 butterfly), `* 0.088388347648f`, cast to half once. The first
  DeepRiver pass keeps this EXL3 activation rounding contract and keeps
  routed intermediates in FP32 (`round_bf16 = 0` equivalent).
- Output transform: sum split-K partials in increasing split order, WHT128,
  multiply by `svh` after the transform, optional bias after that. `suh`/`svh`
  are signed magnitudes, not sign-only vectors.
- No per-tensor global scale is stored or applied; the builder/sidecar has no
  `.bias` support, and validation rejects `.bias` in the first pass.

## 3. Host-dispatch and split-K policy

`runtime/exl3_format.h` and `tools/exl3_ref.py` mirror the same rules for
tests:

- Generic decode GEMV splits: `Exl3DecodeSplits(in, out, rows, cap)` with
  candidates `{20,16,10,8,5,4,2}`, `out_blocks < 160`, split candidates
  keeping at least two chunks, and `out_blocks * splits <= 360`. `cap` is
  float-element capacity, **not** bytes (Crucible `exl3_part_a_cap`
  convention); `Exl3SplitElements`/`Exl3SplitBytes` give both sizes.
  For the 1214 expert shapes: gate/up (`5120 -> 2304`) supports up to 20
  splits (scratch 20 × rows × 2304 floats); down (`2304 -> 5120`) supports up
  to 2 splits (2 × rows × 5120 floats).
- Verify kernel split layout: input span must be a multiple of eight 16-row
  tiles. For the 1214 shapes, gate/up verify uses fixed 4-way splits and
  down uses 2-way; invalid choices such as up split 3/16 and down split 4 are
  rejected by `Exl3SplitValid`.
- Non-verify MoE chunk loops use up candidates `{4,2,1}` and down `{2,1}`
  with at least two chunks per split and the same float-element cap.
- Verify bucket cap is 6 (`R_MAX=6`); the multi-row kernel bucket cap is 8.
  Never pass 7–8 routes to the verify path.
- `Dsv41MoeWidths::Detect` builds independent per-layer gate/up and down
  width masks for mixed-K layers (`w1`/`w3` share K in Mia, `w2` may differ).
- Wide-MoE policy is the Crucible v0.53 9–63-row window
  (`Dsv41UseWideMoe`, 512 experts / 384-slot capacity); route tile height
  switches between 32 and 128 rows with `Dsv41RouteHeightFor`.
- Record descriptor layout: `Dsv41Exl3RecordDesc` is 3 × 16-byte
  `Dsv41Exl3ProjectionDesc` (`tiles_off`, `in_scale_off`, `out_scale_off`,
  `width_code`, reserved), 48 bytes total. Offsets are relative to the expert
  record base; mapping is `p[Gate]=w1`, `p[Up]=w3`, `p[Down]=w2`.

## 4. Parity contract and documented tolerances

Bit-exact (0 ULP, enforced in both CPU tests):

- `mul1` codebook over all 65,536 states (Python scalar oracle ↔
  `tools/exl3_ref.py` ↔ `runtime/exl3_format.h`, shared FNV hash
  `0xd2f0598df9b1f4f1`).
- `LaneWindow`/`LaneStates` state extraction for every lane/window position
  and K code `{1,15,2,25}` against a literal bit-ring reader, including
  all-ones/all-zero tiles and wrap-around.
- Tile permutation bijectivity, tile repack round-trip, and host matrix-vector
  accumulation between Python and C++ (fixed tile → lane → state order,
  explicit non-FMA multiply/add).
- FP32/BF16 rounding helpers (`Dsv41RoundBf16` bit pattern, ties-to-even,
  NaN quieting) and the FP32/BF16 output-epilogue toggle.
- Real Mia layer-0 expert-0 `w1`/`w2`/`w3` host matvec hashes and first
  output bits, cross-checked between Python and C++:
  - `w1` K=15: `0x5ebd53835ef2b67f`
  - `w2` K=25: `0xf9637041398eeb1d`
  - `w3` K=15: `0x13497446f115f0d3`

Device arithmetic is path-dependent (EXL3 dot products use F16/F32
accumulators with different summation order than the host reference). For
future GPU parity tests (S4+), use these tolerances, not bit-exact equality:

| Stage | Reference | Documented tolerance |
| --- | --- | --- |
| Decoded tile weights / codebook | host oracle | bit-exact (0 ULP, half bit pattern) |
| Activation input transform (`xh`) | `HostActivationTransform` | exact or ≤ 1 half ULP per element |
| Output transform / epilogue (`suh`/`svh`, bias-free) | `HostOutputTransformRow` | max abs ≤ `1e-3 * max(1, max\|ref\|)` (FP32 lane); ≤ 1 BF16 ULP when BF16 toggle is on |
| Decode GEMV / verify GEMV / grouped prefill projection vs host | `HostMul1MatVec` + output transform | relative L2 error ≤ `1e-3`; max abs ≤ `1e-3 * max(1, max\|ref\|)` |
| Device-vs-device exact GEMV vs WMMA grouped path | same weights/inputs | relative L2 ≤ `5e-4` (FP32 lane) after the same transform rounding |
| SwiGLU / mixed-route and split-K reductions | `swiglu_oracle` / `output_epilogue` | relative ≤ `1e-5`; BF16 toggle matches BF16 rounding of the FP32 result within 1 BF16 ULP |

These match Crucible's end-to-end `max_abs <= 1e-3` parity gate on real-model
synthetic tests and leave headroom for gfx1151 WMMA reduction order; tighten
per-stage once S4/S5 measurements land.

## 5. Sidecar builder, manifest loader and full sidecar (S2 / M1)

- `tools/build_dsv41_expert_sidecar.py` — adapted from Crucible v0.53.0
  `tools/build_dsv41_expert_sidecar.py` (Apache-2.0, provenance in header).
  Adds fail-closed rejection of source `layers.*.ffn.experts.*.w[123].bias`
  tensors and records `sidecar_id` = SHA-256 of the exact `manifest.tsv` bytes
  in `manifest.json`. `manifest.tsv` and `experts.bin` stay byte-compatible
  with Crucible's builder (v3, 4 KiB records, 256-byte sections, per-record
  SHA-256).
- `tools/verify_exl3_sidecar.py` — offline one-time full verifier:
  `manifest.tsv` metadata/columns/geometry/alignment/section bounds and
  overlap/record spans/duplicates/missing experts, `manifest.json` cross-check
  and `sidecar_id`, full per-record SHA-256 pass over `experts.bin`, optional
  `--root` source fingerprint re-hash and `.bias` scan.
- `runtime/exl3_manifest.{h,cpp}` (patch series) — pure-host parser/validator
  mirroring Crucible's `Dsv41ExpertStore::LoadManifest` plus DeepRiver
  additions: pinned `kMia1214Exl3Fingerprint`, optional pinned `sidecar_id`,
  routed width set `{1, 15, 2, 25}`, strict `experts.bin` span checks, and
  `Dsv41Exl3RecordDesc` construction mapping manifest `w1` → Gate,
  `w3` → Up, `w2` → Down. No source re-hash or record SHA pass at load.
- Built sidecars (local paths as planned):
  - layer-0 bring-up:
    `/opt/models/deepriver/mia-1214-exl3-155-expert-sidecar-layer0`
    (384 records, 2,650,128,384 bytes, 6 size classes, 2.8 s build).
  - full 40-layer sidecar:
    `/opt/models/deepriver/mia-1214-exl3-155-expert-sidecar`
    (15,360 records, 106,005,135,360 bytes = 98.72498 GiB, 10 record size
    classes from 4,468,736 to 11,104,256 bytes; `sidecar_id`
    `59d408dfc97775936949c5aaefb2028366b0263d05ab71f202312f14c49f1b71`).
  - pinned checkpoint fingerprint:
    `a889b310042153ea540ad4b1a5a6f3376a2f5b33574ee9716aa453b38ad1d368`.
  - full per-record verification passed in 15.2 s (6.48 GiB/s); K histogram
    matches the S0 audit exactly (26,761 × 15, 9,200 × 1, 6,438 × 2, 3,681 × 25).
- Tests:
  - `tests/test_exl3_sidecar.py` — synthetic builder/verifier round-trip,
    mixed width/size classes, `.bias` and unsupported marker rejection,
    truncated-scale fail-closed behavior, fingerprint change, temp symlink
    safety, verifier corruption/truncation/tamper/`sidecar_id` pin checks, and
    real Mia layer-0 expert-0 record parity: sidecar tiles/scales equal the
    source safetensors bit-for-bit, unpack/repack round-trip, and host matvec
    hashes match S1 (`w1 0x5ebd53835ef2b67f`, `w2 0xf9637041398eeb1d`,
    `w3 0x13497446f115f0d3`).
  - `tests/exl3_manifest_test.cpp` (patch series) — CPU test target
    `deepseek41flash_exl3_manifest_test`, ctest
    `deepseek41flash.exl3_manifest`, labels `cpu;exl3`: valid synthetic mixed-K
    manifest, descriptor mapping, malformed metadata/columns/rows/width
    codes/section sizes/bounds/overlap/alignment/record spans/truncated
    files/pins, plus real layer-0 manifest validation and descriptor fields.

## 6. Variable-record store and load plumbing (S3 / M2a)

- `gufo::expert_stream::Store` (`vendor/gufo/src/runtime/hip/expert_stream/
  store.{hpp,cpp}`, patch series) gains an explicit `Layout::record_mode`
  discriminator and per-layer/per-expert `Layout::records` table (absolute
  file offsets, 4 KiB aligned, nonzero lengths, span/overlap/bounds
  validation). `pieces` must be 1 and `Piece.offset` must be 0; the file
  handle still comes from `Piece`.
- Record mode reads each record at its absolute offset without adjacent-expert
  coalescing, sizes cache slots from record size classes (4 KiB rounded, with
  slot-base alignment checks on both device-page and managed allocations),
  looks size classes up per `(layer, expert)` everywhere (`acquire`, victims,
  seeding, shrink/release/restore), sets the demand/prefetch row stride eagerly
  to the maximum record size, and keeps one base-pointer table (`table[0]`).
  Fixed-piece mode is unchanged. Tails attachment and routing traces are
  rejected early in record mode.
- `runtime/expert_store.{h,cpp}` creates the EXL3 store from the validated
  manifest (`LoadExl3Manifest` with the pinned Mia fingerprint and optional
  `DS41_EXL3_SIDECAR_ID` pin), uploads the constant
  `Dsv41Exl3RecordDesc[40][384]` table once, exposes
  `ds41_expert_store_is_exl3`,
  `ds41_expert_store_exl3_descriptors` and
  `ds41_expert_store_prepare_exl3` (per-layer base table; descriptor mapping
  `w1`→Gate, `w3`→Up, `w2`→Down), and rejects tails. Extra EXL3 runtime
  headroom (+1 GiB probe reserve, +1 GiB serving headroom, +512 MiB wide
  prefill margin) accounts for larger record strides and upcoming transform
  scratch.
- Option/load plumbing: `--exl3-expert-sidecar PATH` in `extension.json` /
  `provider_options.hpp` / `ModelOptions` / `ds41_engine_options`, optional
  `DS41_EXL3_SIDECAR` env fallback, `--exl3-expert-sidecar` in `load_probe`.
  The option implies streaming, is rejected with TP2, and fails closed at
  startup on `DS41_EXPERT_TRACE` or a present GGUF `.expert-tails` file.
  GGUF `ds41_expert_store_prepare` refuses an EXL3 store with a clear message
  until S5 wires `exl3_moe()`.
- Validation on this host:
  - new GPU test `tests/exl3_store_test.cpp` (`deepseek41flash.exl3_store`):
    malformed record tables/overlap/alignment/bounds/truncation, multi-size
    classes within a layer, same-layer eviction/victim scoring, >64 demand
    misses before Fit, prefetch before Fit and wrap/adoption/parity-half reuse,
    seed/release/restore with record classes, and slot alignment on managed
    and device-page paths;
  - existing `expert_stream_test` and `deepseek41flash.expert_store` pass
    unchanged;
  - `ds41_load_probe --upload --stream-experts --exl3-expert-sidecar <full
    sidecar>` validates the Mia sidecar, uploads descriptors and seeds the
    cache (4,629 experts / 32.36 GiB read in 12.95 s with the available
    47.3 GiB grant; cache-rate target measured in later sessions);
  - `--decode` with the sidecar fails closed with an explicit diagnostic
    while the GGUF prepare path rejects the EXL3 store (S5 and later wire the
    EXL3 prepare path).

## 7. EXL3 device helpers and decode kernels (S4 / M2b)

- `kernels/rocm/exl3_common.h` (patch series) — adapted Crucible v0.53.0
  device helpers for gfx1151: raw-buffer cache hints/loads (`StreamRsrc`,
  `LoadB128`, `kStreamOnceAux`), `Dot2`/`DualDot2`, `Wht128`/`Wht128Dpp`/
  `Wht128Lane`, `RoundH`/`RoundBf16Bits`, `LinScaleLane`/`LinInLane`/
  `LinOutLane`, mul1 `Mul1Product`/`Mul1Pair`/`DecodeLane`, `Dsv41ExpertColumn`
  (unstriped `striped=0` path), descriptor lookup helpers (`Exl3Proj`),
  `Exl3GemmJob`/`Item`/`Exl3GemmBody`/`Exl3GemmKernel`, and `NeedsThirdWord`.
  Crucible's `GemmPairBody` is intentionally excluded (its `T = 8*K` two-column
  decode is wrong for half-K codes 15/25; routed widths never use the paired
  dense path). `DecodeLane`, `Exl3GemmBody` and the GEMVs also avoid reading a
  third dword for half-K widths.
- `kernels/rocm/ds41_exl3_moe.hip.cpp` (patch series) — `Dsv41MoeExl3InTransformKernel`
  (gate/up and down), `Dsv41MoeExl3OutTransformKernel` (split reduction + WHT128
  + `svh`, explicit FP32 or BF16 rounding epilogue), `Dsv41MoeFastGemvR1Kernel`
  for width codes `{1, 15, 2, 25}` (staggered K-split decode and `Ascending`
  exact order), `Dsv41MoeExactGemvKernel` fallback, `Dsv41MoeGroupSmallRowsKernel`
  with the 48-byte `Dsv41MoeSmallBucket` (cap 6 verify / cap 8 multi-row), and a
  single-projection `Exl3GemmBody` WMMA kernel. Expert lookup is
  `base_table[e] + descs[e].p[mat]` (record-relative offsets plus width code),
  mapping descriptor `p[Gate]`/`p[Up]`/`p[Down]` to manifest `w1`/`w3`/`w2`;
  no per-prepare descriptor updates. Dropped routes (`ids[slot] < 0`) are
  skipped by GEMVs/transforms and zeroed by the output transform.
- Host dispatch in `ds41_v41.h` / `ds41_exl3_moe.hip.cpp`: C API
  `ds41_v41_exl3_moe_in_transform`, `..._out_transform`, `..._fast_gemv_r1`,
  `..._exact_gemv` (Crucible `CoalescedExact` dispatch to ascending R1, else
  generic exact), `..._exact_gemv_generic`, `..._group_small_rows`, and
  `ds41_v41_exl3_gemm`. Split-K policy and scratch sizing use the S1
  `Exl3DecodeSplits`/`Exl3SplitElements`/`Exl3SplitBytes` rules: real 1214
  shapes select 20 splits for gate/up and 2 for down; synthetic 512->256 /
  256->512 check 4 / 2.
- `tests/exl3_moe_test.cpp` (patch series, `deepseek41flash_exl3_moe_test`,
  ctest `deepseek41flash.exl3_moe`, labels `hip;gpu;rdna35;exl3;linux`):
  - synthetic parity for all width codes `{1,15,2,25}` and both projection
    shapes: input transform vs `HostActivationTransform` (≤1 half ULP), split
    GEMV + output transform vs `HostMul1MatVec` (relative L2 ≤1e-3, max abs
    ≤1e-3·max(1,|ref|)), FP32 and BF16 epilogues, exact dispatch and generic
    fallback cross-check, and `Exl3GemmBody` WMMA rows=17 padding vs host and
    vs exact GEMV (relative L2 ≤5e-4);
  - mixed-width batch across projections with `topk=2` input sharing, a
    dropped route, mixed-K host dispatch loops, and route bucket cap 6/8 checks;
  - real Mia layer-0 sidecar experts covering every projection/width present
    (gate/up `{1,2,15}`, down `{1,2,15,25}`; representative experts 0,1,2,3,6)
    with splits 20/2, dropped route, real expert-0 WMMA vs host, and real
    expert-0 exact dispatch (mixed K=15/25 gate/up/down) vs host.
  - Measured worst errors: max abs ratio 2.14e-5 of `max(1,|ref|)`, relative
    L2 2.04e-5 (well inside the documented tolerance).
- Metadata/register check (`kernel_regs.py check-spills` on the built
  `ds41_exl3_moe.hip.cpp.o`): 19 kernels, 0 scratch bytes, 0 VGPR/SGPR spills
  (Fast R1 38–43 VGPR, exact GEMV 28 VGPR, transforms 35–36 VGPR, WMMA 47 VGPR;
  static LDS 0–20228 bytes).
- Validation on this host: `scripts/build.sh` with `BUILD_TESTS=1` passes;
  `deepseek41flash.exl3_moe` passes; existing `exl3_format`, `exl3_manifest`,
  `exl3_store` and `expert_store` tests pass unchanged. No `moe()` wiring yet
  (S5); GGUF lane untouched.

## 8. Wired EXL3 MoE path (S5 / M2c)

- `runtime/expert_store.{h,cpp}`: `ds41_expert_store_exl3_layer_widths()`
  returns each layer's `Dsv41MoeWidths` (independent gate/up and down masks
  built from the manifest descriptors at load; `Detect()` failure fails the
  store). The constant device descriptor table stays `[40][384]`; the decode
  path passes the layer slice `descriptors + layer * DS41_MAX_EXPERT` to the
  S4 kernels.
- `runtime/v41_decode.cpp`: `moe()` branches to `exl3_moe()` before the GGUF
  three-table prepare/overlap block. Router, image-bias rerouting, last-layer
  dropped rows, shared-expert logic, output sum, LoRA sites and DSpark drafting
  are unchanged.
  - Shared expert runs on the null stream before the blocking prepare; in a
    split wide pass `split_shared_gate_up()` fills `sm` and
    `split_moe_layer()` runs the shared down projection per close slice.
    Otherwise `shared_moe()` runs normally. `routes_ready` is used for the
    side-router or recorded after routing so route reads overlap the shared
    expert.
  - `ds41_expert_store_prepare_exl3()` takes an EXL3 overlap callback that
    restores the normal next-layer router-prediction cascade from Prepare's
    miss statistics, and forwards `ranked`/ranks to `Store::Prepare` so
    ranked-route age/admission updates match the GGUF lane. The returned base
    table plus the layer descriptors drive every chunk.
  - New FFN-phase scratch in `Activations`: F16 `exl3_xh_a`/`exl3_xh_b` and
    F32 `exl3_part_a`/`exl3_part_b`, sized for `min(2048, capacity)` token
    rows x 6 route slots (588 MiB at the 2048-row default). Prefill chunks rows
    at `DS41_EXL3_CHUNK_ROWS` (default 2048, clamped 16..2048) to bound
    scratch; decode/verify batches fit one chunk. Split wide passes use
    `part_a` as the chunk SwiGLU/down-input buffer when `d->mid6` is narrow;
    non-split passes keep SwiGLU output in `d->mid6` for imatrix/LoRA.
  - Compute order per chunk: input transform (`gate/up` or `down`) -> gate/up
    projection -> output transform (in-place on `part_a`/`part_b` for FP32) ->
    `ds41_v41_swiglu` with `route_w` and `kSwigluLimit` -> down input transform
    -> down projection -> output transform into `down6`. Dropped routes (`-1`)
    are skipped and zeroed.
  - Row dispatch: `n == 1` uses `ds41_v41_exl3_moe_fast_gemv_r1` with the S1
    split policy (`Exl3DecodeSplits`; real 1214 shapes choose 20 up / 2 down)
    over each width in the layer's masks. `n > 1` uses per-slot exact
    ascending GEMV (`ds41_v41_exl3_moe_exact_gemv`, splits = 1) over the width
    masks; this is the S5 correctness-first fallback for 2..16 and prefill
    until S6/S7 add the multi-row/verify/WMMA kernels.
  - Output epilogues default to FP32; `DS41_EXL3_ROUND_BF16=1` selects the
    BF16 rounding epilogue for A/B parity (SwiGLU stays FP32 in the first
    pass).
  - Runtime headroom: S3's extra `kExl3Reserve`/`kExl3ExpertHeadroomBytes`
    (1 GiB) covers the 588 MiB scratch plus slack; `kExl3WidePrefillMarginBytes`
    (512 MiB) remains the transient wide-pass margin.
- `tools/memory_budget.py`: `--exl3-expert-sidecar` (or `DS41_EXL3_SIDECAR`)
  parses and validates the sidecar manifest (fail-closed), uses its record
  bytes for expert-share/per-expert reporting, mirrors the runtime scratch
  formula (`min(DS41_EXL3_CHUNK_ROWS, prefill_batch)` with the 20-row minimum
  split partial buffers), and reserves the 1 GiB EXL3 runtime headroom plus
  the 512 MiB wide-prefill margin separately from scratch. `preflight.py` and
  `start.sh` resolve the sidecar once from CLI/`EXTRA_ARGS`/env/config and
  forward it to the planner.
- `tests/exl3_moe_test.cpp`: added an in-place gate/up output-transform
  parity check (production reuses partial buffers) and an env-gated
  `DS41_EXL3_BENCH=1` microbench for the 1214 expert shapes (6 distinct expert
  slots, fast R1 split GEMV).
- Validation on this host (full Mia sidecar + GGUF IQ2_XXS dense, scratch
  and shipped gfx1151 binary rebuilt):
  - `BUILD_TESTS=1 scripts/build.sh`; ctest clean run: 22 passed, 2
    asset-gated skipped (`exl3_format`, `text_lora`; both pass with local
    assets), including `deepseek41flash.exl3_moe` with the new in-place/BF16
    checks and real layer-0 experts.
  - Smoke decode prompt "The capital of France is" greedily produced
    ` Paris. The population of Paris is about 2 million. Paris is the capital of`
    (coherent; differs from the IQ2_XXS lane as expected for different routed
    weights). Two repeated runs produced bit-identical logits. The BF16
    epilogue toggle produced finite logits and the same greedy tokens.
  - Batch prefill of a 58-token prompt with `DS41_EXL3_CHUNK_ROWS=16` vs
    `2048` produced bit-identical logits for all 58 rows (max abs diff 0.0),
    exercising the multi-chunk loop, exact multi-row path, and shared expert.
  - Load/seed stats (`DS41_EXPERT_HOTNESS=0`, default fit grant):
    sidecar 15,360 records / 98.72 GiB validated; 5,685 of 6,407 ranked
    experts (40.86 GiB) seeded in 40.62 s (map 34.44 s, read 6.18 s) with a
    46.12 GiB cache; a 13-step decode had 76.2% route hits, 389.1 MiB
    read/token, 109.3 ms host wait/token and 77–306 ms/step while ~half the
    sidecar was cached (early S5 numbers, pre-overlap/S6/S8 tuning; not a
    kill-line measurement). A 16 GiB explicit cache seeded 1,821 experts from
    14.36 GiB in 2.32 s and decoded coherently.
  - Early microbench (`DS41_EXL3_BENCH=1`, 5120<->2304, 6 distinct slots,
    fast R1; tile bytes, no scale bytes): width 1 gate+up 30.4 us/expert
    (97.0 GB/s), down 15.0 us (98.2 GB/s); width 15 30.7 us (144.1 GB/s),
    15.6 us (141.6 GB/s); width 2 35.5 us (166.2 GB/s), 15.4 us (191.4 GB/s);
    width 25 34.3 us (214.7 GB/s), 18.5 us (199.7 GB/s). Session 13 IQ2_XXS
    sparse baseline is gate/up 212–219 GB/s, down 211–256 GB/s, so low-K
    decode arithmetic is the expected Section 8 risk; S6 will tune multi-row,
    splits and overlap before judging speed.

## 9. Multi-row verify, tuned decode splits and warm decode (S6 / M2d)

- `kernels/rocm/ds41_exl3_moe.hip.cpp` / `ds41_v41.h` (patch series):
  - `Dsv41MoeFastGemvMultiKernel` — ported from Crucible v0.53.0 with
    descriptor/base-table expert lookup, unstriped column layout,
    half-K-safe `DecodeLane` (no third dword) and `{1,15,2,25}` width dispatch.
    It loads/decodes each deduplicated expert bucket once for up to 8 route
    slots (duplicate buckets cover repeated experts) and writes split partials
    `[S][slots][out_dim]` for the existing output transform; exposed as
    `ds41_v41_exl3_moe_fast_gemv_multi`.
  - `Dsv41VerifyExpertKernel` — non-split Crucible verify kernel with
    `R_MAX=6`, grouper cap 6, fused output WHT128/`svh` epilogue and a
    runtime FP32/BF16 rounding switch (S6 F32 variant), plus
    `ds41_v41_exl3_moe_verify` and `ds41_v41_exl3_moe_zero_f32` (missing ranks
    and dropped routes stay zero; the caller zeroes outputs once before the
    per-width launches). The Crucible `Split=true`/paired `sub2_mul1` path is
    not ported: n=1 keeps the faster R1 path, and S6 measurements did not
    need the paired decode optimization.
  - `Dsv41VerifySwiGluKernel` — fused clamped SwiGLU (route weight, optional
    BF16 rounding) + down-projection input transform using the down
    descriptor's `in_scale`; optional `mid_out` writes the unrounded FP32
    SwiGLU rows for LoRA/imatrix consumers, and dropped routes write zeros.
    Exposed as `ds41_v41_exl3_moe_verify_swiglu`.
  - Kernel metadata: 28 kernels in the object, 0 scratch, 0 VGPR/SGPR spills;
    verify 65–70 VGPR / 15–17 KiB LDS, multi-row 55–63 VGPR / 18–21 KiB LDS,
    fused SwiGLU 32 VGPR.
- `runtime/v41_decode.cpp` (patch series):
  - `Activations` gains dedicated cap-384 bucket storage plus a unique-count
    word (18,436 bytes; mirrored in `tools/memory_budget.py`). `exl3_moe()`
    dispatches n=1 to fast R1, n=2..16 (single chunk, `used <= 6`, cap-6
    slots <= 384) to deduplicated verify + fused SwiGLU + verify down, and
    keeps the chunked exact fallback for n>16 until S7 grouped WMMA.
    `DS41_EXL3_MULTI=1` selects the cap-8 multi-row GEMV + output-transform/
    SwiGLU variant for A/B. Split-wide shared batches keep the non-verify
    chunk path; dropped routes are zeroed; `mid6` keeps the FP32 SwiGLU rows
    for LoRA.
  - The 1-row gate/up K-split count is tuned per S6 microbench: `S=5`
    (candidates {5,10,8,4,2,1} with the same cap/scratch checks) replaces
    S=20 in production, keeping down at S=2. The S1 oracle
    `Exl3DecodeSplits` and its 20/2 contract tests stay unchanged. Sweep
    (5120<->2304, 6 distinct slots, tile GB/s): width 1 gate+up S20 96.0 vs
    S8 99.4; width 15 139.2 vs S10 144.4; width 2 165.6 vs S5 191.5; width
    25 212.0 vs S5 212.4; down S2 was best or within noise for widths 1/15/2
    (width 25 S6 209.1 vs S2 199.9, not selected to keep one split count per
    layer).
  - `DS41_EXL3_BENCH=1` microbench now checks every launch return code and
    `DS41_EXL3_BENCH_SWEEP=1` sweeps split counts; the test `DeviceLayer`
    release path is idempotent.
- Tests (`tests/exl3_moe_test.cpp`, patch series):
  - `RunMultiRowParity`: all widths/mixed projections, cap-8 buckets with an
    expert repeated >8 (duplicate bucket) and a dropped route, up splits 4/1
    and down splits 2/1 against the host oracle, plus invalid split/slot
    rejection.
  - `RunVerifyParity`: rows 1–16 with topk=6, mixed widths, experts repeated
    >6 (cap-6 duplicate buckets), `-1` routes, zeroed dropped rows, FP32 and
    BF16 verify epilogues (BF16 equals exact rounding of the FP32 result),
    fused SwiGLU FP32/BF16 vs `HostSwiGluValue` and the down input transform
    vs `HostActivationTransform`, and down verify vs `HostMul1MatVec`.
  - Real Mia layer-0 tests unchanged and passing; worst synthetic errors
    2.2e-4 max-abs ratio / 1.8e-4 relative L2 (documented limits 1e-3).
- Overlap/prefetch: the S5 prediction callback stays; no hit-row compute
  overlap was added because the warm server measured 100% route hits / 0.00
  MiB read per token and the cold first request was only ~7% below warm
  (51.1 vs 55.3 tok/s DSpark), so read-wait overlap is not justified yet.
  Record-mode prefetch/predict/hotness behavior remains covered by the S3
  store tests and the warm server run (seeded 11,359 of 12,999 ranked experts
  / 75.25 GiB in 22.85 s with DSpark, 13.31 s without).
- Validation on this host (full Mia sidecar + GGUF IQ2_XXS dense, rebuilt
  shipped gfx1151 binary): `BUILD_TESTS=1 scripts/build.sh`, ctest clean run
  22 passed + 2 asset-gated skipped (both pass with local assets; `exl3_moe`,
  `exl3_store`, `exl3_format`, `exl3_manifest`, `expert_store`,
  `expert_stream_test`).
- Warm decode benchmark (server, 128 tokens, greedy, context 1M, 86.36 GiB
  expert cache, 100% route hits, built-in V4.1 ranking seed):
  - DSpark on (6 measured + 2 warmup): code **55.34** tok/s (51.10 cold),
    prose **31.23** (31.55 cold), reasoning **48.69** (47.29 cold), median
    draft acceptance ~89% / 60% / 79.5%. Host wait 15 ms/token.
  - DSpark off (3 measured + 1 warmup, same cache): code **22.55** tok/s,
    prose **22.73**, reasoning **22.55**; host wait ~38 ms/token.
  - Both clear the provisional kill line (20 code / 12 prose) and the DSpark
    lane is comparable to the Session 14 IQ2_XXS baseline
    (51.62 / 31.60 / 44.23) on warm decode without the S7 prefill work yet.
  - Batch n>1 arithmetic differs from n=1 by ~1e-5 relative at layer 0
    (verify/multi vs split R1); as expected for MoE routing, rare near-tie
    expert selections can diverge later, so batch-vs-single-token comparisons
    are validated at the host-parity level (and per-layer smoke) rather than
    bit-identical logits.

## 10. Follow-ups

- S9 (M4a, done): end-to-end evaluation and quality panel (protocol
  predeclared in §14; results and keep decision in §15).
- S10 (M4b, done): opt-in launcher profile/config/flag, docs, patch series
  finalization and v0.7.0 release (§16).


## 11. Post-S5 review fixes

- **Base-checkpoint binding:** the store hashes the full content of every
  GGUF tensor the hybrid actually uses (dense, shared expert, router, head,
  token embedding; routed experts are replaced by the sidecar and the Engram
  table has its own identity) and requires it to match the pinned IQ2_XXS
  base (`0xb9be1bfb1fc6ae45`, versioned `DS41GV2` digest). Read/span failures
  fail closed; another validated same-geometry base must set
  `DS41_EXL3_GGUF_FINGERPRINT`. The same versioned identity keys persisted
  routing hotness, so stale hotness files are ignored. `validate_only`
  performs the full EXL3 option, manifest/bin and base-identity checks before
  returning.
- **Validated handle revalidation and generations:** the sidecar builder
  publishes an immutable `generations/<id>/` directory and atomically replaces
  the `CURRENT` generation pointer (with legacy top-level hardlinks for older
  readers); `CURRENT` carries the generation, `sidecar_id`, full experts.bin
  SHA-256 and byte count. `LoadExl3Manifest` resolves and binds that
  generation, rechecks the bin identity/size/change time after validation and
  retries if the generation changes concurrently; `OpenValidatedExl3Bin()`
  rechecks device/inode/size/change time on reopen. The verifier does the
  same identity/pointer rechecks after hashing and rejects a mutation during
  verification. The builder fingerprints every shard listed in
  `model.safetensors.index.json` (missing/unreadable/index-only shards fail
  closed).
- **Launcher/engine configuration:** the launcher resolves one effective
  `PREFILL_BATCH` and exports it as `DS41_PREFILL_BATCH`; `Model::Load`
  applies the strict override before creating the engine so engine scratch,
  runner scheduling and preflight agree. Launcher `EXTRA_ARGS` use
  `shlex.split` in both start.sh and preflight; explicitly empty sidecar
  options are rejected consistently. `DS41_EXL3_CHUNK_ROWS`,
  `DS41_EXL3_TILE_HEIGHT`, `DS41_WIDE_PREFILL_ROWS` and `DS41_WIDE_SPLIT` use
  strict shared parsing (malformed/trailing-junk values fail closed). The
  planner validates the pinned Mia geometry, checkpoint fingerprint, and
  optional sidecar ID like the runtime.
- **Rebatch, BF16 and API hardening:** rebatched wide evaluations invoke the
  layer callback only for the slice containing the batch's last token and
  offset multi-row argmax results correctly. All non-grouped EXL3 dispatch
  paths use the same fused BF16-aware SwiGLU/down-transform kernel, so the
  BF16 toggle is invariant across row counts. Expert descriptor lookup is
  bounds-checked (<384 experts), public grouped/kernel APIs validate grid and
  64-bit byte sizes, and grouped projection instantiates both tile heights so
  a height mismatch cannot skip 33–128-row buckets. Fixed-mode store
  tails/handle/state/overflow paths use RAII and checked sizes; the EXL3
  wrapper destructor is non-throwing.
- **Split-wide safety:** EXL3 shared-down deferral happens only from the split
  driver; ordinary `block()` runs the complete shared expert. Any split-layout
  batch that `eval_rows_split()` cannot represent (LoRA, layer callbacks,
  tracing, spec, exact prefill, or decoder rows wider than narrow capacity) is
  rebatched into narrow chunks, so wide `sd`/`mid6` cannot overflow and LoRA
  reads the actual SwiGLU rows.
- **Store hardening:** managed cache chunks over-allocate and align to 4 KiB
  while freeing the raw pointer; record stage strides round to 4 KiB for
  padded record lengths; size-query failure rejects record layouts;
  `ReadPool` releases streams on thread-construction failure and includes
  parked jobs in `PrefetchIdle()`; EXL3 wrapper cleanup is RAII through the
  store destructor.
- **Kernels/tests:** multi-slot generic exact GEMV uses F16 row strides; the
  group-small-rows wrapper rejects >384 slots instead of returning an empty
  plan; width detector checks support before the uniform fast path; generic
  half-K mappings cover 4.5/5.5/6.5; tests cover the new boundaries and fault
  paths.

## 12. Grouped WMMA prefill (S7 / M3a)

- `kernels/rocm/exl3_common.h`: ported Crucible
  `engine/exl3/prefill_linear.h`'s `PackedIndex`, `kFusedWaves`/`kFusedPad`
  and `PrefillWideBody<K, RM, NB, EARLY_A, SKIP, ORDER>` for the unstriped
  sidecar column layout (`[B][A][TileDwords]`), including the half-K-safe
  `DecodeLane` path and `K >= 5` third-dword load matching Crucible. No
  `FRONT`/`HALF_OUT`/packet-order variants are needed for the routed lane.
- New `kernels/rocm/ds41_exl3_routed.hip.cpp` (patch 21):
  - `Dsv41GroupRoutesKernel` (Crucible `prefill_wmma.h`): per-layer expert
    task buckets of up to `height` rows (32/128) and packed-row order with
    dropped routes complemented at the end.
  - `Dsv41PackUpKernel`: gate/up input transforms into column-block-major
    packed F16 `[I/16][slots][16]`, reading FP32 FFN input rows; dropped
    slots zero their `down6` row (Crucible `PackRoutes<false>` behavior).
  - `Dsv41PackDownKernel`: fused clamped SwiGLU (route weight, optional BF16
    rounding) + down input transform reading FP32 gate/up rows; optionally
    writes unrounded FP32 SwiGLU rows at the original slot index for LoRA
    (`mid_out`), with dropped rows zeroed.
  - `Dsv41RouteProjectKernel<K, Height>` + `Dsv41PackedProject<K, RM>`:
    grouped WMMA `PrefillWideBody` projection with fused output WHT128/`svh`
    epilogue, writing F32 (or BF16-rounded F32) per-slot rows back at
    `order[packed_row]`. `Height=32` processes 1..32-row buckets; `Height=128`
    processes 33..128-row buckets and is launched beside the 32-row tile when
    the slot count crosses `32 * experts` (Crucible `Dsv41RouteHeightFor`).
    Uniform-width kernels are instantiated for `{1,15,2,25}` and `K=0`
    switches per workgroup on the task expert's width code for mixed-K
    layers.
  - C API in `ds41_v41.h`: `ds41_v41_exl3_moe_group_routes`,
    `ds41_v41_exl3_moe_pack_up`, `ds41_v41_exl3_moe_pack_down`,
    `ds41_v41_exl3_moe_grouped_project`, plus the 16-byte
    `ds41_v41_exl3_wmma_bucket` task ABI.
  - Kernel metadata (device ELF): 12 kernels, 0 scratch, 0 VGPR/SGPR spills;
    group routes 20 VGPR, pack up 38 VGPR, pack down 32 VGPR, route project
    71–75 VGPR (Height 32) and 221–225 VGPR (Height 128), 8448 B LDS for the
    project kernels.
- `runtime/v41_decode.cpp`: `Activations` gains `exl3_group_tasks` and
  `exl3_group_order`, sized for the chunk's `slots = exl3_chunk_rows * 6`
  (<= slots because `Dsv41RouteTileCapacity <= slots`); `part_a` also covers
  `slots * inter` for general shapes. `exl3_moe()` dispatches chunks with
  `rc > 16` (`n > 16` layers) to the grouped pipeline when the layer widths
  are supported and shapes are 128-aligned (`DS41_EXL3_GROUPED=0` forces the
  exact-GEMV fallback for A/B). Rows 17–63 take the 32-row tile height (or
  128 with small synthetic expert counts), rows 9–16 keep the S6 fused verify
  path, and n=1 keeps fast R1. Dropped routes are zeroed by `pack_up`;
  per-slot down outputs feed the existing `block()` / LoRA / split-wide
  reductions unchanged, so Crucible's `PackedReduce`/`PackedReduceMixedKernel`
  are not needed (Deepspire uses a constant top-k per batch; no per-row mixed
  top-k model).
- `runtime/exl3_format.h`: `DS41_EXL3_HD` now includes `inline` so multiple
  HIP translation units can include `AlignBit`/helpers without duplicate host
  symbols.
- `tools/memory_budget.py` / `docs/MEMORY-BUDGET.md`: mirror the extra
  `slots * (16 + 4)` grouped task/order scratch and `max(slots*hidden,
  slots*inter, min_up_split)` part-A sizing (tests updated).
- `tests/exl3_moe_test.cpp`: added `RunGroupedPrefillParity` covering all
  widths, mixed/uniform dispatch, tile heights 32/128, rows 17/33/63, bucket
  splitting above the tile height, repeated experts, dropped routes and
  mid_out zeroing, FP32/BF16 epilogues (BF16 representability + 1.5% max /
  0.5% rel-L2 path tolerance for rounding-boundary differences), no-mid split
  wide variant, and API validation failures. Real Mia layer-0: 17 rows x 6
  routes through the mixed-K grouped pipeline vs the exact fallback pipeline
  (rel_l2 2.24e-4, within the 5e-4 device-vs-device contract), host oracle on
  each chosen expert, and BF16 representability. Worst synthetic grouped
  errors: 4.5e-4 max-abs ratio / 4.13e-4 relative L2 (documented 1e-3).
- Validation on this host (full Mia sidecar + GGUF IQ2_XXS dense, rebuilt
  shipped gfx1151 binary):
  - `BUILD_TESTS=1 scripts/build.sh`; ctest clean run: 22 passed, 2
    asset-gated skipped (`exl3_format`, `text_lora`; pass with local assets),
    including `deepseek41flash.exl3_moe` (1.7 s) and `expert_stream_test`.
  - 17-token prompt (`The capital of France is Paris...`) batch eval:
    grouped vs exact fallback per-slot layer-0 parity is within tolerance;
    end-to-end 17-row logits differ (ppl 12.906 vs 12.115, argmax 15/16)
    because WMMA vs GEMV summation order is a ~2e-4 per-layer perturbation and
    MoE routing is near-tie sensitive over 40 layers; repeated grouped runs
    are bit-identical. This is the same arithmetic path-dependence documented
    for S6 batch-vs-single-token routing (host parity is checked per layer).
  - Server smoke with full sidecar (greedy chat "The capital of France is" ->
    "The capital of France is **Paris**.").
  - Fresh prefill benchmark, server with full 98.72 GiB sidecar, 87.54 GiB
    expert cache, DSpark/vision enabled, `cache_prompt` miss (0 cached
    tokens), unique UUID prompts (`benchmarks/campaign.py --phase prefill
    --prompt-tokens 4096,16384`):
    - Cold first campaign (first requests after `/ready`): 4K 4,101 prompt
      tokens 838.2 tok/s TTFT 4.893 s; 16K 16,313 tokens **1,224.2 tok/s**
      TTFT 13.326 s.
    - Warm campaign (same server after cache settling): 4K 1,067.8 tok/s
      TTFT 3.841 s; 16K **1,235.7 tok/s** TTFT 13.200 s.
    - Both 16K numbers clear the provisional 500 tok/s prefill kill line.
      Records stored as `benchmarks/data/20261223-134958-s7-exl3-prefill-cold.json`
      and `...-135021-s7-exl3-prefill-warm.json` (indexed in `index.csv`).
- Deferred to S8: chunk-size/height tuning (`DS41_EXL3_CHUNK_ROWS`,
  wide-prefill interaction, 32K/long-context), streaming overlap tuning and
  final docs/budget polish.

## 13. Prefill/streaming tuning and memory budget (S8 / M3b)

### 13.1 Tuning results (exploratory)

All numbers are fresh-prefill tok/s (`campaign.py --phase prefill`,
`cache_prompt=false`, unique UUID prompts) on the full Mia sidecar + GGUF
IQ2_XXS dense base, DSpark/vision enabled, `DS41_WIDE_SPLIT=1`,
`DS41_WIDE_PREFILL_ROWS=9216`, 1M context, 1 session, `maximum` profile.
These S7/S8 arms were recorded before frozen provenance (single prefill
sample per arm, no sidecar ID or `DS41_*` environment in the JSON, and
dirty/prior-commit builds); treat the table as exploratory tuning evidence
until S9 reruns the frozen protocol. The 16384-row arm predates the committed
9216-row clamp and is not reproducible from the committed configuration.

| Config | 4K | 16K | 32K | Expert cache |
| --- | ---: | ---: | ---: | ---: |
| 2048 chunk, height 128 (S7 default) | 861 | 1203 | 1285 | 88.39 GiB |
| 1024 chunk (height 32) | 857 | 1094 | 1116 | ~88.39 GiB |
| 2048 chunk, `DS41_EXL3_TILE_HEIGHT=32` | 835 | 1122 | 1150 | 88.39 GiB |
| 4096 chunk | 888 | 1257 | 1321 | ~87.8 GiB |
| 8192 chunk | 974 | 1313 | 1349 | 87.22 GiB |
| **9216 chunk (chosen)** | **994** | **1339** | **1387** | **86.36 GiB** |
| 16384 chunk + `DS41_WIDE_PREFILL_ROWS=16384` | 963 | 1350 | 1406 | 84.72 GiB |

- **Chunk rows:** `DS41_EXL3_CHUNK_ROWS` default is now **9216** (clamped
  16..9216). In split-wide mode the scratch rows are
  `min(chunk_rows, max(prefill_batch, wide_cap))`; in non-split mode they are
  bounded by `prefill_batch` as before. Matching one chunk to the 9216-row
  wide pass cut the logged 16K expert read/token from about 0.34 to 0.23 MiB
  (about 32% fewer reads) compared with the S7 2048-row default, at a scratch
  cost of 2.585 GiB instead of 0.574 GiB. The exploratory 16384/16384 variant
  gained only ~1% more while losing another ~1.6 GiB of cache; it was rejected
  and is outside the committed clamp. `DS41_EXL3_CHUNK_ROWS` still lowers the
  chunk size for cache-constrained runs; malformed values are rejected.
- **Route tile height:** the Crucible 32/128 policy is kept (128 when slots
  >= 32 * experts). Forcing height 32 at 2048 rows cost 7–11% across the
  matrix; `DS41_EXL3_TILE_HEIGHT=32|128` is left as an A/B tuning override.
- **Wide prefill / streaming:** the 9216-row wide cap is kept. Every 4K/16K/32K
  request mapped `wide_prefill_acquire mapped=1` with `released_bytes=0`
  (map 0.09–0.25 s), so no cache release/restore was triggered; warm route
  hits were 99.9–100%, host wait 0.65–0.69 ms/token, and prefetch contributed
  60–69% of reads. Cache release/restore remains covered by the S3
  `exl3_store` seed/release/restore test and the wide-acquire no-release
  path above. Decode K-split policy is unchanged from S6 (gate/up S=5,
  down S=2; S1 oracle still 20/2).

### 13.2 Memory budget and headroom

- `runtime/expert_store.cpp`: `kExl3Reserve` raised 1 GiB -> **3 GiB** for the
  non-serving `FitExpertCache` path, which sizes the cache before the decoder
  allocates the chunk scratch: up to 2.585 GiB scratch plus the ~130 MiB
  record-stage delta (EXL3 demand+prefetch stages are 1.65 GiB vs 1.52 GiB
  for GGUF: 10.59 MiB max record x (64 + 96) rows).
- `runner.cpp`: serving `kExl3ExpertHeadroomBytes` stays 1 GiB (stage delta +
  record tables/transient slack; the scratch is already allocated with the
  sessions before the grant and is budgeted separately) and
  `kExl3WidePrefillMarginBytes` stays 512 MiB with the measured margin check.
- `tools/memory_budget.py`: mirrors the new chunk clamp and split-wide scratch
  row limit (`wide_cap` from `DS41_WIDE_PREFILL_ROWS`), reports default chunk
  rows 9216 in split-wide mode, and adds tests for the new clamps and
  split-wide scratch sizing. `docs/MEMORY-BUDGET.md` §1, §2.2 and §3 now
  document the 10 record size classes, 1.65 GiB stage strides, 2.585 GiB
  split-wide scratch, 0.574 GiB non-split scratch, and the 3 GiB non-serving
  reserve.

### 13.3 Validation (full sidecar + GGUF dense, rebuilt gfx1151 binary)

- `BUILD_TESTS=1 scripts/build.sh`: ctest clean run 22 passed + 2
  asset-gated skipped (both pass with local assets; `deepseek41flash.exl3_moe`,
  `exl3_store`, `exl3_format`, `exl3_manifest`, `expert_store`,
  `expert_stream_test`); `scripts/check-static.sh` and
  `scripts/check-publication.sh` pass.
- Load/seed: sidecar 15,360 records / 98.72 GiB validated; seed cached 11,151
  of 13,065 ranked experts from 73.35 GiB in 13.45 s (map 2.56 s, read
  10.89 s); load completed in 15.6 s; expert cache 86.22 GiB (requested
  from the updated planner).
- Cold/warm prefill records with the chosen default (server same as §13.1):
  - Cold first campaign: 4K 4,103 tokens **948.5 tok/s** TTFT 4.326 s;
    16K 16,315 tokens **1,328.0 tok/s** TTFT 12.285 s; 32K 32,594 tokens
    **1,384.1 tok/s** TTFT 23.548 s.
  - Warm campaign: 4K **1,124.9 tok/s** TTFT 3.648 s; 16K **1,360.8 tok/s**
    TTFT 11.988 s; 32K **1,392.6 tok/s** TTFT 23.406 s.
  - Both 16K/32K clear the 500 tok/s prefill gate by >2.6x. Records stored as
    `benchmarks/data/20261223-143329-s8-exl3-prefill-cold.json` and
    `...-143408-s8-exl3-prefill-warm.json` (indexed in `index.csv`).
- Rows 17–63: prompts of 34/40/52/65 tokens returned coherent HTTP 200
  completions through the grouped path; synthetic/real `RunGroupedPrefillParity`
  (rows 17/33/63, heights 32/128, bucket splitting, dropped routes,
  FP32/BF16) passes in `deepseek41flash.exl3_moe`.
- End-to-end smoke: greedy "The capital of France is" -> "**Paris**".
- Diagnostic decode check (64 tokens, DSpark, 1 warmup + 2 measured):
  code 52.5, prose 28.4, reasoning 45.9 tok/s with ~92%/63%/78% draft
  acceptance, 99.9% total session route hits, 0.42 MiB read/token, 0.84 ms
  host wait/token; consistent with the S6 128-token warm run within run-length
  noise.
- Default GGUF lane with the sidecar unset: server loads the IQ2_XXS lane
  normally (no EXL3 log lines, 90.91 GiB cache, 4K fresh prefill 1,285 tok/s),
  confirming the sidecar changes are opt-in and the GGUF lane is unchanged.

## 14. Review fixes, smoke and predeclared Session 9 protocol (2026-12-23)

### 14.1 Review fixes and smoke

The S1–S8 implementation review findings were fixed in commit `06a0c90`
(`Fix EXL3 S1-S8 review findings`) with patch
`zzzzzzzzzzzzzzzzzz-local-deepriver-sessions1-8-review-fixes.patch`; the
details and changed components are listed in §11 and the validation summary
below. Full-sidecar smoke on the clean commit:

- sidecar `59d408df...` / 15,360 records validated, GGUF identity
  `0xb9be1bfb1fc6ae45`; cache seeded 11,143/12,919 experts (73.90 GiB, 19.10 s),
  load 25.2 s.
- greedy "The capital of France is" -> "The capital of France is **Paris**."
  (repeated request identical).
- fresh unique 4,101-token prefill (`cache_prompt=false`, cached=0): TTFT
  4.829 s = 849.3 tok/s. Server stopped cleanly after the smoke.

### 14.2 Session 9 predeclared measurement protocol (M4a)

Run S9 only from a clean commit with a clean rebuild; S7/S8 tuning numbers are
exploratory, not S9 evidence. Freeze and record the following with every result
before measuring:

- clean `git rev-parse HEAD`/`git describe` (no `-dirty`), `bin/gufo` SHA-256,
  `patches/SHA256SUMS` and `patches/patched-tree.sha256` hashes,
  `config/model-manifest.json` SHA-256, `build/BUILD-INFO`;
- full sidecar `/opt/models/deepriver/mia-1214-exl3-155-expert-sidecar`
  (`sidecar_id=59d408dfc97775936949c5aaefb2028366b0263d05ab71f202312f14c49f1b71`,
  fingerprint `a889b310042153ea540ad4b1a5a6f3376a2f5b33574ee9716aa453b38ad1d368`,
  GGUF identity `0xb9be1bfb1fc6ae45`) and all `DS41_*` environment values;
- server config: 1,048,576 context, 1 session, `maximum` profile, DSpark and
  vision enabled, `DS41_WIDE_SPLIT=1`, `DS41_WIDE_PREFILL_ROWS=9216`,
  `DS41_EXL3_CHUNK_ROWS=9216` (default), `DS41_EXL3_TILE_HEIGHT` unset,
  `DS41_EXL3_GROUPED=1`, `DS41_EXL3_ROUND_BF16=0` except the BF16 arm,
  `DS41_EXL3_MULTI` unset, and `DS41_EXPERT_TOPP`/`MIN_K` matching the launcher
  config for both lanes.

**Speed protocol** (`benchmarks/campaign.py`, greedy temperature 0, `top_p=1.0`,
thinking disabled; same binary for EXL3 and IQ2_XXS lanes):

1. **Decode:** fixed code/prose/reasoning prompts, 128 generated tokens,
   2 warmup discarded + 6 measured runs per workload, DSpark on and off
   (separate fresh restarts); report median/min/max and cold-first warmup
   separately, with draft acceptance, route hits, host wait and read MiB/token
   from the server log/usage.
2. **Prefill:** unique UUID prompts with `cache_prompt=false`, sizes 4096 /
   16384 / 32768; cold-first request after `/ready` (one per size), then warm
   fresh 1 warmup + 3 measured repeats per size (require `cached_tokens=0`);
   report median/min/max tok/s and TTFT plus wide-prefill map/release bytes.
3. **Cache/agent/load:** `--phase cache` repeat-4k; `--phase agent
   --agent-turns 4`; record `load_completed`, `expert seed`, route hit % and
   read/token from the log (`campaign.py --server-log <log>` captures interval
   read metrics).
4. **BF16 toggle arm:** fresh restart with `DS41_EXL3_ROUND_BF16=1`; run the
   decode protocol and a 16K fresh-prefill spot check for speed/quality
   reporting (not the primary speed gate).
5. **Correctness smoke:** greedy "The capital of France is" with repeated-run
   determinism; rows 17–63 prompts; sampled decoding; vision and LoRA checks;
   GGUF lane with sidecar unset unchanged.

Speed gates: fresh 16K prefill >= 500 tok/s; decode clears the provisional kill
line (20 code / 12 prose tok/s, DSpark lane) and is reported against Session 14
baseline (51.62 / 31.60 / 44.23 tok/s). Raw JSONs are indexed in
`benchmarks/data/index.csv`.

**Quality protocol** (predeclared before the first quality run):

- **Panel:** 32 held-out documents × 257 model token IDs = **8,192 scored
  next-token positions**: 4 domains (code, prose, reasoning, wiki) × 8
  documents × 256 scored transitions/document. Materialize and freeze the
  token-ID files plus a manifest (source SHA-256s, tokenizer/template hash)
  before the first lane; no document comes from calibration data, tool prompts
  or fixed benchmark prompts; the manifest is immutable after the first score.
  Tokenize each document as plain token IDs with no chat wrapper.
- **Boundaries/resets:** score every document in an independent decoder state
  (reset between documents); the first token is prompt-only, the remaining 256
  transitions are scored, and cross-document transitions are excluded. The
  harness extends `ds41_load_probe`/`compare_logits.py` for per-document reset,
  per-document `logits.f32`, and route traces.
- **Lanes:** IQ2_XXS baseline (sidecar unset), EXL3 default (`ROUND_BF16=0`)
  and EXL3 BF16 toggle (`ROUND_BF16=1`); same commit/binary/config, fresh
  restart per lane. No local higher-quality full source/FP8 reference exists:
  document that absence and report absolute held-out NLL/PPL plus KL/top-1 vs
  IQ2_XXS; Mia README's different 123-chat INT8 panel is not directly
  comparable.
- **Metrics:** weighted mean natural-log token NLL and PPL over all 8,192
  positions; per-domain and per-document NLL/PPL; against IQ2_XXS report `dNLL`
  with 100-token block SE, KL(`IQ2_XXS||run`) and KL(`run||IQ2_XXS`)
  mean/p99/max, and top-1 agreement. The BF16 A/B reports finite/deterministic
  outputs and NLL/KL/top-1 delta vs EXL3 FP32 (no predeclared winner; document
  the difference).
- **Per-K/per-projection slices:** from the quality route trace, tally routed
  slot width codes across all 40 layers per projection (`w1`/`w3` gate+up,
  `w2` down); predeclare token bins low-K (K∈{1,1.5} >=75% routed slots),
  mixed, and high-K (K∈{2,2.5} >=25%), and report each bin's NLL delta/top-1
  plus the width histogram and projection coverage. Kernel/host parity tests
  remain the per-projection correctness evidence.
- **Decision/gates:** record keep/shelve with raw logits/report paths. Quality
  gate: EXL3 mean NLL/PPL beats IQ2_XXS on the frozen panel within reported
  block SE, or the deviation is documented with a keep/shelve decision; speed
  gates above assessed; smoke/correctness checks pass.

## 15. Session 9 end-to-end evaluation and quality panel (2026-12-23)

Measured on the clean commit `049fa68f6fcff420319aa01396861bd661c45acd`
(`v0.6.2-14-g049fa68`), binary SHA-256
`67212b484d94d7fa08ec86d873c84ed85afdde1e5b9f92e3c685e17a1bc41938`, after a
clean rebuild (ctest: 22 passed, 2 asset-gated skipped; both pass with local
assets). The frozen quality panel (32 documents x 257
token IDs = 8,192 scored transitions) and its manifest are tracked under
`benchmarks/quality/panel/` (manifest SHA-256
`5a2ee21783c6cbe52c9c8328d57febe3fb89c8916fc033d4620476c8ddc7c6a7`,
immutable after the first lane; `ds41_load_probe --tokenize-raw --documents DIR
--routes` and the `compare_logits.py --panel` extension are in patch
`zzzzzzzzzzzzzzzzzzzz-local-deepriver-exl3-quality.patch`). Full report:
`reports/0029-exl3-session9-evaluation.md`; condensed data:
`benchmarks/data/20261223-201500-s9-{summary,quality-report,quality-bf16-vs-fp32}.{json,txt}`
and raw campaign records `benchmarks/data/20261223-19*`/`20*` (`s9-*`),
indexed in `benchmarks/data/index.csv`. Raw logits (~12.6 GiB) and logs are
retained locally at `$HOME/Work/s9-quality/`.

Speed results (same binary/commit; `DS41_EXPERT_HOTNESS=0` built-in ranking
for both lanes so no mutable sidecar; raw `DS41_*` env in every record, but the
raw S9 records omit the launcher-only `DS41_DS_EXPERT_TOPP=0.60` /
`DS41_DS_EXPERT_MIN_K=2` and were not bound to the selected server
environment/executable — see report §1. Speed lanes also used uncontrolled
tuned-maximum cache budgets that differed: EXL3 86.81 GiB vs IQ2_XXS 91.20 GiB
DSpark-on, EXL3 91.35 GiB vs IQ2 95.78 GiB DSpark-off; the speed-cache caveat
is addressed by the matched-cache S9b rerun in §18, while the historical S9
records and quality/provenance caveats remain):

- Decode DSpark on (median code/prose/reasoning): EXL3 **55.53 / 30.98 /
  48.35** tok/s vs IQ2_XXS 54.61 / 30.99 / 50.41; BF16 arm 51.67 / 27.62 /
  48.41. EXL3 clears the kill line (20 code / 12 prose) and matches Session 14
  baseline (51.62 / 31.60 / 44.23) within noise. DSpark off: EXL3 22.78 /
  22.79 / 22.60 vs IQ2 24.72 / 24.72 / 24.72.
- Fresh prefill (unique UUID, cached=0; medians, warm n=3, cold n=1): EXL3
  cold-first 4K/16K/32K **907.3 / 1,295.3 / 1,360.6** tok/s, warm **1,083.2 /
  1,352.8 / 1,382.2** tok/s (warm min–max in report §2.2); IQ2_XXS cold
  1,036.5 / 1,539.5 / 1,557.6, warm 1,397.8 / 1,570.7 / 1,605.5; EXL3 BF16
  16K 1,280.6. 16K clears the 500 tok/s gate by ~2.6x; EXL3 prefill is ~14-16%
  slower than IQ2 (confounded by the different cache budgets); all wide
  acquires mapped=1 with released_bytes=0.
- Load/seed/hits: EXL3 seed 11,414/13,082 experts (75.48 GiB, 14.29 s), load
  20.50 s, 86.81 GiB allocated cache, route hits median 99.9%, 0.52 MiB/token,
  host wait 15.21 ms/token; IQ2 seed 11,369/11,393 (90.97 GiB, 17.16 s), load
  20.96 s, 91.20 GiB allocated, 99.9% hits, 0.34 MiB/token, 13.93 ms/token.
  Cache repeat-4k 4,126/4,129 warm cached; 4-turn agent 26.13 tok/s (712
  prompt / 325 generated; IQ2 26.15, 764/366).
- Correctness: greedy "The capital of France is" -> **Paris** repeated
  bit-identical; rows 17-63 prompts coherent; verified 10/10 features
  (vision included) on both lanes; EXL3 + LoRA (`flash-uncensored`) coherent;
  sidecar-unset GGUF lane unchanged.

Quality (frozen panel; all three lanes finite, fresh probe process per lane,
same explicit 90 GiB expert cache; details and provenance caveats in the
report — the tracked quality JSON lacks per-lane commit/binary/model/sidecar/
env/probe provenance):

- Mean NLL/PPL: IQ2_XXS 0.77617 / 2.173; EXL3 FP32 **0.76145 / 2.141**
  (dNLL **-0.01472** vs IQ2, document-preserving 100-token block SE 0.01266 ->
  1.16 SE; document SE 0.01661, paired document bootstrap 95% CI
  [-0.04357, +0.01878] includes zero, **preliminary**;
  KL(IQ2||run) 0.3294/4.08/12.53 mean/p99/max, KL(run||IQ2)
  0.3186/3.98/15.98, top-1 87.23%); EXL3 BF16 0.75836 / 2.135 (dNLL -0.01781,
  block SE 0.01339). Per-domain EXL3 FP32 vs IQ2: code -0.0589, prose -0.0150,
  reasoning -0.0695, wiki **+0.0845** NLL. Corrected scoring keeps blocks
  within documents and includes the final partial block; the earlier
  flattened-block value (0.01413, dropping 92 transitions) is superseded.
- BF16 A/B vs EXL3 FP32: finite and deterministic (repeat fresh pass
  bit-identical logits, combined hash `a320af5b...`); dNLL -0.00308 (block SE
  0.00344; document SE 0.00464), KL means 0.0309/0.0305, top-1 96.40%
  (documented, no predeclared winner). No local high-precision reference
  exists; Mia README panel numbers are not directly comparable.
- K/projection slices from the EXL3 FP32 route trace only (1,966,080 routed
  slots, all 8,192 positions complete across 40 layers, coverage 1.0; BF16
  rows are FP32-route-conditioned): width histogram gate+up
  `{K1:312724, K15:2595384, K2:775762, K25:248290}`, down
  `{K1:89836, K15:785146, K2:492409, K25:598689}`; explicit disjoint bins
  low-K 1,140 (13.9%) / high-K 7,015 (85.6%) / overlap 37 (0.5%) / mixed 0.
  The thresholds are not complementary at the 75%/25% boundary: the 37
  positions satisfying both form an explicit `overlap` bin. Low-K EXL3 dNLL
  vs IQ2 **+0.07303** (top-1 85.61%), high-K **-0.03058** (87.57%), overlap
  **+0.28810** (72.97%), so the mean win is carried by higher-K slots while
  low-K-heavy and overlap-boundary tokens regress.

**Decision: KEEP** for S10 as an experimental opt-in launcher profile without
changing the default GGUF lane. Caveats: quality win is narrow/preliminary
(~1.16 block SE; document bootstrap 95% CI includes zero), wiki-domain and low-K-bin NLL regressions
exist, speed lanes used unmatched cache budgets (the matched-cache S9b rerun
in §18 supersedes only this speed caveat), S9 provenance is incomplete, and
prefill remains slower than IQ2_XXS. Before promoting EXL3 to a default lane,
expand the panel with document-level confidence intervals, per-lane route
traces, and a same-panel higher-precision reference if available.

## 16. Opt-in launcher profile, finalization and release (S10 / M4b)

> Historical S10 record (v0.7.0). The v0.8.0 default shift in §19 makes `flash`
> the EXL3 profile, renames the IQ2_XXS profile to opt-in `flash-iq2`, keeps
> `flash-exl3` as a legacy alias, and changes default profile resolution; the
> descriptions below are the v0.7.x opt-in behavior at the time.

### 16.1 Launcher selection and precedence

- `config/model-profiles.json` adds the opt-in `flash-exl3` profile
  (`DeepRiver-V4.1-Flash-EXL3`, alias `blackriver-deepriver-flash-1214`,
  `exl3: "sidecar"`, mixed GGUF backbone, embedded IQ4_NL Engram, no adapter,
  configured DSpark and vision, opt-in group). The profile requires a readable
  sidecar (`manifest.tsv`) and fails closed without one; it does not change
  the default `flash` lane.
- `start.sh --exl3-expert-sidecar PATH` opts into the EXL3 routed-expert lane
  directly, with `EXL3_EXPERT_SIDECAR` (local overlay or caller environment)
  as the site/configuration variable and the engine's `DS41_EXL3_SIDECAR`
  kept as the final compatibility fallback. Precedence is:
  `start.sh --exl3-expert-sidecar` > `EXTRA_ARGS` >
  `EXL3_EXPERT_SIDECAR` > `DS41_EXL3_SIDECAR`. Giving the option both on the
  command line and in `EXTRA_ARGS` is rejected; an explicitly empty option is
  rejected. Named non-EXL3 profiles (`flash`, `high`, `native*`, `turbo`) keep
  their GGUF lane even when `EXL3_EXPERT_SIDECAR` is set globally; an explicit
  flag or `EXTRA_ARGS` still overrides. Native/Turbo backbones reject the
  sidecar.
- The launcher resolves the sidecar once, validates the directory/manifest,
  forwards one `--exl3-expert-sidecar` to preflight/memory budget and the
  server command line, and never duplicates the option. `--list-profiles`
  shows an `exl3` column and checks `flash-exl3` sidecar availability;
  `--print-config` reports the effective routed-expert lane. `preflight.py`,
  `memory_budget.py` and `campaign.py` accept `EXL3_EXPERT_SIDECAR` with the
  `DS41_EXL3_SIDECAR` fallback; preflight validates the sidecar directory and
  manifest before planning and records the sidecar in campaign provenance.
- No engine kernel or patch change is needed for S10: the 24-patch series is
  finalized as-is (the S9 quality patch is the last patch), with
  `patches/SHA256SUMS` and `patches/patched-tree.sha256` verified by
  `scripts/check-publication.sh`.

### 16.2 Sidecar build and launch (generic paths)

```bash
# Build once from the Mia EXL3 source pack (40 layers x 384 experts):
python3 tools/build_dsv41_expert_sidecar.py \
  --root <mia-1214-exl3-pack> --out <exl3-sidecar-dir> --layers 40
# Optional one-time full integrity pass (manifest + per-record SHA-256 +
# source fingerprint/.bias scan):
python3 tools/verify_exl3_sidecar.py --sidecar <exl3-sidecar-dir> \
  --root <mia-1214-exl3-pack>

# Opt in through the profile (EXL3_EXPERT_SIDECAR from the local overlay,
# environment, or a config file), or pass the flag directly:
EXL3_EXPERT_SIDECAR=<exl3-sidecar-dir> ./start.sh --profile flash-exl3 --dry-run
./start.sh --profile flash-exl3 --exl3-expert-sidecar <exl3-sidecar-dir> --yes --wait
```

The sidecar directory contains `manifest.tsv`, `manifest.json` and
`experts.bin`; runtime load validates the pinned Mia checkpoint fingerprint,
geometry, columns, section/record bounds and alignment, optional
`DS41_EXL3_SIDECAR_ID`, and the GGUF dense-shared-router-head identity
(`0xb9be1bfb1fc6ae45`). Tails files, routing traces and TP2 are rejected with
EXL3; dense/shared/router/head/Engram/DSpark stay on the existing GGUF files.

### 16.3 Memory impact and known limitations

- `tools/memory_budget.py` (and therefore preflight/`start.sh`) validates the
  sidecar manifest/bin and counts its 98.72 GiB record set (15,360 records,
  10 size classes, 4 KiB aligned) instead of the GGUF 123.00 GiB routed
  experts, plus the EXL3 chunk scratch (2.585 GiB split-wide at the default
  9216-row chunk; 0.574 GiB at 2048), the 1 GiB serving headroom/3 GiB
  non-serving reserve and the 512 MiB wide-prefill margin. On the measured
  host the default split-wide configuration resolves to an ~86–88 GiB expert
  cache and meets the prefill gate. See `docs/MEMORY-BUDGET.md` §2.2.
- Limitations for the opt-in lane: no EXL3 dense/attention/shared-expert/
  head/MTP yet (GGUF dense and GGUF DSpark stay in use); no `.bias` support
  (secondary packs fail closed until added); no TP2, tails, routing trace or
  sub-expert overlap; quality win is narrow and preliminary (1.16 block SE;
  document bootstrap 95% CI includes zero), with wiki-domain and low-K-heavy-token NLL regressions
  on the S9 panel; historical S9 speed lanes used unmatched cache budgets
  (86.81 vs 91.20 GiB DSpark-on; superseded for speed only by the matched-cache
  S9b rerun in §18); EXL3 prefill is slower than IQ2_XXS (S9b matched-cache:
  10.6–23.9% slower; cold 16K 1,226.96 tok/s still clears the 500 tok/s gate by
  ~2.4×). The default lane with the sidecar unset is untouched.

### 16.4 Finalization, release and validation (S10)

- The patch series is finalized at 24 patches with no engine changes in S10:
  `patches/SHA256SUMS` (24 patch files) and `patches/patched-tree.sha256`
  verify against a clean `scripts/prepare-source.sh` application to pinned
  Gufo v0.43.0 (`b4ffa663…`); `scripts/check-publication.sh --history` passes.
- One tooling fix was added during finalization:
  `tools/verify_exl3_sidecar.py` now treats a ctime/nlink-only change on a
  bound generation (a concurrent rebuild moving/unlinking legacy top-level
  hardlinks around the `CURRENT` switch) or a moved `CURRENT` as retryable,
  while active-generation size/mtime/content mutation still raises
  `VerifyError`; `tests/test_exl3_sidecar.py` passes repeatedly (8/8 runs).
- Clean release build (Session 10): fresh `build/src`/`build/out`,
  `BUILD_TESTS=1 JOBS=8 scripts/build.sh` pass, `bin/gufo` SHA-256
  `a21afc3b7094f478daac3c8c5a7b323711ad0fcdbf9fdd8c418fff3f4cd04885`,
  `gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)`.
  CTest: 22 passed in the clean run; `deepseek41flash.exl3_format`
  (real Mia layer-0 host hashes `w1 5ebd53835ef2b67f`,
  `w2 f9637041398eeb1d`, `w3 13497446f115f0d3`) and
  `deepseek41flash.text_lora` (`DeepSeek V4.1 Flash text LoRA: ok`) pass when
  local asset env is set. `check-static.sh`, `check-publication.sh --history`,
  all Python/loader tests pass.
- Launcher validation: `--list-profiles` shows `flash-exl3` with an `exl3`
  column and availability; default `--dry-run --context 32768` remains
  `routed experts GGUF (streamed IQ2_XXS)` (92.39 GiB cache);
  `flash-exl3` dry-run resolves the EXL3 budget (88.27 GiB cache = 89.4% of
  98.72 GiB). Live `./start.sh --yes --wait --profile flash-exl3 --context
  32768 --exl3-expert-sidecar <full sidecar>` (with `DS41_EXPERT_HOTNESS=0`,
  `DS41_EXL3_SIDECAR_ID=59d408df…`) reached ready as
  `DeepRiver-V4.1-Flash-EXL3`: log confirmed 40×384 experts / 98.72 GiB /
  sidecar ID and GGUF identity `b9be1bfb1fc6ae45`, seeded 11,501/13,340
  experts (75.92 GiB) in 18.54 s, `load_completed` 24.93 s; two greedy
  cache-disabled requests returned identical `Paris`
  (`sha256 5dd272b4…`); `./stop.sh` exited 0.
- GPU/EXL3 integration coverage is local asset-gated, not in hosted CI: hosted
  CI runs CPU/static suites plus synthetic CPU C++ tests; ROCm/gfx1151 GPU
  targets and `exl3_format`/`text_lora` need local assets. `.github/workflows/
  checks.yml` has an opt-in manual `gpu-exl3` job for a self-hosted gfx1151
  runner (`DR_GPU_CI=true`); see `docs/KNOWN_ISSUES.md` DR-19.
- Release: tag/release **v0.7.0** with notes at
  <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.7.0>;
  session record
  `docs/2026-12-23-deepriver-session-s10-exl3-release.md`; README,
  PROJECT_STATUS, CHANGELOG, STRIX-HALO, OPERATIONS, MEMORY-BUDGET,
  ARCHITECTURE, KNOWN_ISSUES (DR-18), BUILD and VALIDATION §22 updated.
  The default GGUF lane is unchanged.


## 17. v0.7.1 review-fixes release (2026-12-24)

The v0.7.0 final review findings were validated and addressed in the 25th
patch `patches/zzzzzzzzzzzzzzzzzzzzz-local-deepriver-v0.7.1-review-fixes.patch`
plus tooling/docs/tests updates:

- **Launcher/planner:** named non-EXL3 profiles suppress both sidecar
  variables and preflight an explicit `--disable-exl3`; duplicate
  `EXTRA_ARGS` are rejected pre-preflight; decimal normalization and strict
  64-bit env parsing; `PREFILL_BATCH` is a multiple of 16 in 16..4096;
  explicit `EXPERT_CACHE_BYTES=0` is rejected; `CACHE_RAM_BYTES` distinguishes
  automatic/off/explicit; demand/prefetch stages, geometry-based Engram pinned
  staging, DSpark F16->F32 widening, KV/index rows and EXL3 GTT headroom are
  accounted in the planner.
- **Sidecar integrity:** builder rolls back `CURRENT` if a post-commit fsync
  fails (preserving the new generation if rollback fails) and publishes the
  pointer before legacy links; verifier requires/compares `manifest.json`
  `bin_sha256` with full and flat layouts, rechecks manifest/JSON/CURRENT
  mutation and retries concurrent/legacy publication; runtime re-reads
  `manifest.tsv` and supports explicit whole-bin verification with
  `DS41_EXL3_VERIFY_BIN=1` (default remains the trusted immutable-generation
  policy; offline verifier always hashes records and bin).
- **EXL3 runtime/kernels:** rebatched `eval_rows` uses `argmax_offset`,
  places slice logits at their global shared row offset, and sets resident
  metadata once after the outer loop; decoder snapshots validate `comp_layer`;
  chunk tails use grouped WMMA for every chunk when grouped; padded GEMM
  offsets/raw buffers are capped to signed 32-bit resource limits; tile-column
  bounds are validated for generic exact/grouped paths; expert IDs >=384 are
  dropped/zeroed consistently; width masks are independent up/down; split-wide
  routed-plan budget is accounted; verify supports cap-8 buckets; pack APIs
  require `drop_out`; output scaling is ordered `(v*kHadNorm)*svh`; UsesGrouped
  matches runtime (`>16` rows); `NeedsThirdWord` covers wider half-integer
  widths while device routed dispatch remains restricted to {1,15,2,25};
  public BLAS/GEMM/transform bounds are checked.
- **Expert store:** physical allocations (read margins, managed alignment,
  device page rounding) are charged against the Fit grant; failed async
  uploads synchronize before destination reuse; `Release(0)` holds the cache;
  OOM-safe handle ownership; victim eligibility excludes smaller classes.
- **Quality harness:** `compare_logits.py` validates panel schema/counts and
  every per-document `ids_sha256`, checks all logits rows including the
  unscored final row for finiteness, uses disjoint low-K/high-K/overlap bins,
  computes document-preserving blocks (including final partial blocks), and
  adds document SE/bootstrap CI; S9 tracked JSON/text/report were re-scored
  and corrected (dNLL -0.01472, block SE 0.01266, document SE 0.01661,
  bootstrap 95% CI [-0.04357, +0.01878]; K bins 1,140/7,015/37).
- **Provenance/publication:** campaign records select the server by base URL,
  parse cmdline with `shlex`, capture NUL cmdline/env/exe hash and emit a
  machine-readable `run_manifest`; hostnames and private paths are sanitized;
  publication gate scans private model roots, hostnames and history output
  files, and fails on missing checksum manifests; `BUILD-INFO` records
  binary hash/version; opt-in self-hosted `gpu-exl3` CI job added.
- **Known limits:** historical blobs were sanitized by the v0.7.2 follow-up
  history rewrite and the fork was recreated as a standalone repository (§18;
  old GitHub SHAs no longer resolve, `docs/KNOWN_ISSUES.md` DR-20 resolved);
  the S9 speed-lane cache caveat is superseded by the S9b matched-cache rerun
  (§18); GPU/EXL3 integration tests remain local/opt-in.


## 18. v0.7.2 follow-up cleanup: sanitized history, rebuilt sidecar and S9b matched-cache rerun (2026-12-24)

### 18.1 Sanitized repository history

The fork history was rewritten with `git filter-repo` to replace the old lab
hostname and private model-root paths in every historical blob, across all
branches and tags, then force-pushed to the fork. The 117 commits were
preserved with the same HEAD tree; `v0.7.1` tag objects point at the rewritten
release commit. The publication history gate was also fixed to exclude its own
path (its pattern list contains the literal scan terms) from the history diff
scan. Verification: `scripts/check-publication.sh` and
`scripts/check-publication.sh --history` both pass on the rewritten history;
`scripts/prepare-source.sh` and the patch manifests still verify. New commit
`e91c5beaf601025195f004b92b05955a1b732a67` (tree
`70891ca0b745b40c2ce213739c8afc81aabeb211`) carries only that gate fix; the
v0.7.1 signature/rewritten history is under `v0.7.1` (tag object
`1484d58d543ae4276edb02e5a55ba2c1c03b75db` → commit
`557fa22f1e787c459b8298698f0d1730e7d36a26`). The fork was subsequently
deleted and recreated as a standalone public repository with no fork parent,
restoring all sanitized branches, tags and releases; old pre-sanitize SHAs no
longer resolve on the new repository and the private backup mirror was removed
(DR-20 resolved). The README explicitly credits Gufo (MIT), BlackRiver
DeepRiver Flash Server (MIT) and Crucible (Apache-2.0).

### 18.2 Rebuilt EXL3 sidecar (generation layout)

The full EXL3 sidecar was rebuilt from the pinned Mia source pack with the
current builder into a new directory (default `--layers 40 --experts 384
--hidden 5120 --inter 2304`), keeping the old sidecar intact until the new one
passed verification and a live smoke. The new layout has
`CURRENT` + immutable `generations/<id>/` with top-level hardlinks to the active
generation. Identity is deterministic and unchanged from the previous sidecar:

- `sidecar_id` = `manifest.tsv` SHA-256 = `59d408dfc97775936949c5aaefb2028366b0263d05ab71f202312f14c49f1b71`
- `bin_sha256` = `2e0b6f91a83cba266875381513884d850ba65ccab6412cccfbc484b1429a7f0c`
- `bin_bytes` = 106,005,135,360 (98.72 GiB, 15,360 records)
- `checkpoint_fingerprint` = `a889b310042153ea540ad4b1a5a6f3376a2f5b33574ee9716aa453b38ad1d368`
- `generation` = `59d408dfc9777593-1798128248513063065`;
  `manifest.json` SHA-256 `82712ce78ecb0b6b1ca5051f1fe78b82ca6227ba47cc8fc6102b8f2de5dd1a8b`;
  `CURRENT` SHA-256 `e7135af5d87c5699218312563b23d989a27bdb18d6fa76a8be1550d9ec54dab2`.

`tools/verify_exl3_sidecar.py --sidecar <new> --root <mia-pack> --workers 8`
passed all 15,360 records / 106,005,135,360 bytes and the source-pack
fingerprint/bias scan. Planner/preflight dry-runs accept the new path for both
lanes; a live smoke with `DS41_EXL3_VERIFY_BIN=1` loaded the new sidecar
successfully and returned `Paris` for the greedy capital-of-France prompt;
default startup keeps whole-bin verification opt-in. The local untracked
overlay was switched to the new sidecar; the old sidecar remains archived
locally until final cleanup.

### 18.3 S9b matched-cache paired speed rerun

Report [`reports/0030-exl3-matched-cache-speed.md`](../reports/0030-exl3-matched-cache-speed.md)
records the paired EXL3 vs IQ2_XXS rerun on commit `e91c5be` with the unchanged
v0.7.1 binary
(`d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`) and
server-bound `run_manifest` provenance. Both lanes used the same explicit
`--expert-cache-bytes 85899345920` (80.00 GiB): the started 86.81 GiB value was
above the final binary/context preflight's 84.0 GiB host room, so both lanes
were lowered to the same round value. Result: EXL3 was **5.2–9.7% slower** than
IQ2_XXS on DSpark-on decode, **8.3–9.4% slower** on DSpark-off decode, and
**10.6–23.9% slower** on fresh prefill, while still clearing the speed gates
(DSpark code 51.92 ≥ 20, prose 26.90 ≥ 12 tok/s; 16K fresh prefill 1,226.96
cold / 1,330.41 warm ≥ 500 tok/s). The matched-cache rerun supersedes only the
S9 speed-cache-budget caveat; the quality-panel caveats and S9 raw provenance
omissions remain. Caveat: EXL3 DSpark-on prose produced four distinct greedy
text hashes across the six measured requests (all other arms deterministic);
follow-up investigation is needed for greedy byte-determinism in that arm.
Raw records are `benchmarks/data/20261224-*-s9b-*.json`, condensed summary
`benchmarks/data/20261224-103114-s9b-summary.json`, indexed in
`benchmarks/data/index.csv`; consistency tests are in `tests/test_reports.py`
(`S9bMatchedCacheTests`).

## 19. v0.8.0 default shift: EXL3 is the default lane, IQ2_XXS is opt-in (2026-12-24)

**Decision.** After the Deepspire/DeepRiver split, the project focus and default
configuration moved to the higher-quality Mia EXL3 lane. No engine kernel,
patch series (`25` patches) or binary rebuild changed: this is a
launcher/config/UX/evidence shift.

### 19.1 Profile and default semantics

- `config/model-profiles.json` has top-level `"default": "flash"` and profile
  metadata `"default": true` on `flash`.
- `flash` is now the **default EXL3 lane**: primary served name
  `Deepspire-V4.1-Flash-EXL3`, aliases `blackriver-deepriver-flash-1214` and
  `ds-v4.1-flash-1214`, embedded IQ4_NL Engram, no adapter, `exl3: "sidecar"`.
  It requires a readable/verified `EXL3_EXPERT_SIDECAR` or
  `--exl3-expert-sidecar` and **fails closed** before loading when the sidecar
  is missing, not a directory, its manifest is unreadable, or preflight/budget
  rejects it (fingerprint/manifest/sidecar-id validity). There is no silent
  GGUF fallback. The failure prints setup commands
  (`scripts/setup-models.sh` / sidecar builder), the overlay variable and the
  explicit fallback command.
- `flash-exl3` remains a hidden/legacy compatibility profile id with the same
  EXL3 lane and served names.
- `flash-iq2` is the explicit **opt-in faster/lower-quality IQ2_XXS GGUF
  fallback**: served name `Deepspire-V4.1-Flash-IQ2XXS` with the same two
  legacy aliases, `exl3: "none"`. It requires only the shared GGUF base/drafter/
  vision (no Mia pack or sidecar) and suppresses global `EXL3_EXPERT_SIDECAR` /
  `DS41_EXL3_SIDECAR` and preflight `--disable-exl3`; an explicit
  `--exl3-expert-sidecar` / `EXTRA_ARGS` still opts in.
- `flash-uncensored` is now EXL3 primary (`Deepspire-V4.1-Flash-EXL3-Uncensored`)
  and `flash-iq2-uncensored` is the opt-in GGUF fallback pair; both keep the
  legacy aliases. `high`, `native*` and `turbo` are unchanged non-target
  profiles.
- Bare `./start.sh` (no `--profile`) resolves `DEEPRIVER_DEFAULT_PROFILE`
  (tracked default `flash`, built-in fallback `flash`); `none`/`off` disables
  implicit profile application for custom/validation configs. `--profile ID`
  always wins. `--list-profiles` adds a `default` column plus availability
  reasons; `--print-config` shows the served primary name and aliases and
  `routed experts EXL3 sidecar ...` vs `GGUF (streamed IQ2_XXS)`.
- Validation config `config/deepriver.validation.env` inherits the default
  `flash` profile (so it also fails closed without a sidecar); use
  `--profile flash-iq2` (or set `DEEPRIVER_DEFAULT_PROFILE=flash-iq2`) for the
  conservative 32K/safe GGUF shape.

### 19.2 Getting Started / provisioning (`scripts/setup-models.sh`)

README §3 now gives the complete node-zero flow and the helper script
implements the same steps:

- Pinned assets: AtomicChat IQ2_XXS base + BF16 mmproj (only IQ2_XXS files via
  `--include`), MicaQuant MRE IQ2_XXS DSpark drafter (raw pinned file, SHA-256
  `7e530a85…`; no sparse padding needed by the standalone engine), Mia EXL3
  source pack (`79cfc0c…`, ~108.5 GiB), local sidecar build (`--layers 40
  --experts 384 --hidden 5120 --inter 2304`) and full verify (expected
  `sidecar_id=59d408df…`, `bin_sha256=2e0b6f91…`, 106,005,135,360 B, 15,360
  records, fingerprint `a889b310…`).
- Disk: ~445 GiB peak from empty (232 base + 4 drafter + 109 Mia + 99 sidecar);
  recommend ≥500 GiB free. By default the helper removes the Mia source pack
  after successful verification (`--keep-source` keeps it) for ~335 GiB steady
  state; `flash-iq2`-only needs ~236 GiB.
- Helper flags: `--models-dir`, `--download-only`, `--skip-download`,
  `--skip-sidecar-build` (base/drafter-only fallback prep, no Mia download),
  `--keep-source`, `--write-config` (never overwrites an existing overlay),
  `--dry-run`; idempotent, skips verified assets, verifies drafter SHA-256 and
  `model_compat_check.py`, refuses to overwrite a corrupted existing sidecar.
- `config/model-manifest.json` pins the raw MicaQuant drafter (path/size/
  sha256) and records EXL3 source/sidecar identity; the old padded drafter is
  not required.
- The lab overlay switched to the raw drafter path and the default `flash`
  lane; examples are generic (no private paths tracked).

### 19.3 Caveats and evidence

- The EXL3 quality win remains narrow/preliminary as recorded in DR-18
  (1.16 block SE, document bootstrap CI includes zero, wiki/low-K regressions);
  S9b matched-cache 80.00 GiB measured EXL3 5.2–9.7% slower DSpark-on decode,
  8.3–9.4% slower DSpark-off decode and 10.6–23.9% slower fresh prefill, plus
  EXL3 DSpark-on prose greedy hash nondeterminism (4 hashes across 6 runs).
  These caveats are documented honestly in README/DR-18 and the explicit
  `flash-iq2` fallback is the faster/lower-quality escape hatch.
- Tests updated/added in `tests/test_tools.py` cover default/explicit EXL3
  fail-closed, default profile resolution and opt-out, served names/aliases,
  `flash-iq2` suppression, explicit opt-in on `flash-iq2`, legacy
  `flash-exl3`, `--list-profiles` default/availability markers and the helper
  script; the static/publication/history gates and live dry-run/smoke matrix
  are recorded in `docs/VALIDATION.md` §25 and the v0.8.0 release doc. A fresh
  frozen default EXL3 suite was recorded at the automatic 84.84 GiB lab cache
  (code/prose/reasoning 52.24/27.86/48.45 tok/s decode; cold/warm prefill
  883.91/954.40–1,366.01 tok/s; prose greedy still nondeterministic with 2
  hashes across 6 runs): `reports/0031-v0.8-default-exl3-frozen-benchmark.md`.
