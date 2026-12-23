# EXL3 routed-expert port — format oracle and parity contract (S1 / M0)

Date: 2026-12-22 (Session 1, M0; Session 2, M1; Session 3, M2a)
Status: S1 (M0), S2 (M1) and S3 (M2a) complete — host oracle, sidecar
builder/verifier, manifest loader, variable-record Gufo store and EXL3
option/load plumbing. No EXL3 kernels yet: inference with an EXL3 sidecar
fails closed until S5; the default GGUF lane is unchanged.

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
  - `--decode` with the sidecar fails closed with the explicit "EXL3
    routed-expert inference is not wired yet" error.

## 7. Follow-ups

- S4 (M2b): device helpers, decode kernels, GPU parity test using the
  tolerances above and this host oracle.
- S5 (M2c): `exl3_moe()` wiring (decode/verify/prefill fallback), FFN scratch,
  runtime headroom re-check, and coherent smoke/parity/microbench.
