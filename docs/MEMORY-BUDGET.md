# Memory budget

Strix Halo has 128 GB of unified memory. There is no VRAM pool to fill: every
GPU buffer is host RAM, so another workload competes with the expert cache
directly. The number that matters is therefore computed at every start from the
real GGUF metadata and live memory, not stored in a file.

All figures below come from `tools/memory_budget.py`, the GGUF headers, the
host's `/proc/meminfo`, and the server's own load log. None is a guess.

---

## 1. What the model is made of

| Component | Size | Resident? |
| --- | ---: | --- |
| Backbone tensors (1042) | 128.89 GiB | partly |
| — routed experts (384 x 40 x 3) | 123.00 GiB | streamed |
| — dense + shared experts + head | 5.88 GiB | device, minus the embedding |
| — token embedding (row-decoded) | 0.42 GiB | host mapping |
| Engram table (IQ4_NL) | 103.00 GiB | **never** (row reads) |
| DSpark drafter (default pinned MicaQuant MRE IQ2_XXS) | 3.86 GiB file; ~3.98 GiB device | device |
| Vision projector | 927 MiB (0.91 GiB) | device, lazy |

Expert granularity: 123.00 / (40 x 384) = about **8.2 MiB per expert per
layer**; one layer is about 3.07 GiB. Engram rows are 144 bytes each, so at 48
bucket reads per token the table costs NVMe traffic, not model memory.

---

## 2. The allocation formulas

From `tools/memory_budget.py`. Engine constants are mirrored from the runtime
and must stay in sync with it.

```
router_bytes   = 40 * 5120 * 384 * 2                    # BF16 router copy
kv_per_token   = sum((comp_row_bytes + index_row_bytes) / ratio(layer)
                     for layer in [2,8,14,20])
               = (288 + 68)/2*3 + (288 + 68)*1 = 890 B
                 # both KV and index rows are allocated only in the
                 # KV-source branch (layers 2,8,14,20)
kv_bytes       = (context * kv_per_token + context * 8 + 1 MiB) * sessions
scratch_bytes  = 1 GiB + prefill_batch * 0.6 MiB + 256 MiB
wide_scratch   = 9.5 GiB * clamp((16384 - prefill_batch) / (16384 - 2048), 0, 1.25)
                 # 0 when prefill_batch >= 16384; ~9.4-9.6 GiB measured at 16K rows
dspark_bytes   = dspark_upload_bytes (F16->F32 widened except Markov W1/W2;
                 rank-256 W2 quantized) + 0.5 GiB
vision_bytes   = mmproj_tensor_bytes + 0.5 GiB
adapter_bytes  = sum(factor_bytes for .lora_a/.lora_b tensors)
                 + 8 MiB                   # full file size (conservative: no value-range assumption)
stage_bytes    = demand_stage_bytes + prefetch_stage_bytes
                 # store.cpp: max piece/record stride * stage rows
                 # (DS41_DEMAND_STAGE_ROWS 8..512, DS41_PREFETCH_STAGE_ROWS 8..512)
engram_pinned  = 2 buffer sets * 2 Engram layers * cap_rows * 144 B
                 + embedding/one-hot pinned rows
                 + prediction/wave pinned tables   # geometry-based, not fixed
engram_rows    = 0.25 GiB                # EngramRowCache: 256 MiB host row cache
host_overhead  = 1.0 GiB                 # process, tokenizer, queues, page tables

device_fixed   = resident_dense + router_bytes + kv_bytes + scratch_bytes
               + wide_scratch + dspark_bytes + vision_bytes + adapter_bytes
               + stage_bytes + exl3_scratch + exl3_wide_margin + exl3_headroom
host_fixed     = device_fixed + engram_pinned + engram_rows
               + ram_prompt_cache + host_overhead

host_room      = MemAvailable - host_fixed - headroom
gtt_room       = gtt_total - foreign_gtt - device_fixed - gtt_reserve
                 # exl3_headroom is included in device_fixed for GTT too

cache          = max(0, min(host_room, gtt_room))
cache          = min(cache, profile_cap)          # if the profile has a cap
```

Where `ratio(layer)` is `0` below layer 2, `2` below layer 20, and `1` from
layer 20 up; the compressed KV row is 288 B and the index-K row is 68 B. The
extra `context * 8` term covers per-token position bookkeeping and the 1 MiB
covers the fixed state block. `PREFILL_BATCH` must be a multiple of 16 in
16..4096. `EXPERT_CACHE_BYTES` must be positive when set (empty means
automatic; explicit `0` is rejected because the engine treats 0 as automatic).
`CACHE_RAM_BYTES` empty means the runtime automatic RAM cache (budgeted from
the full-context backing formula), `off`/`none`/`0` disables it, and a positive
decimal value is an explicit cap. `DS41_*` tuning values use one strict 64-bit
parser in planner and runtime (overflow rejected, not clamped).

Constants not derived from a model file:

| Constant | Value | Reason |
| --- | ---: | --- |
| `GTT_RESERVE_GIB` | 2.0 | keep GPU allocations away from the hard limit |
| `HOST_OVERHEAD_GIB` | 1.0 | process, tokenizer, queues, page tables |
| `ENGRAM_ROW_CACHE_GIB` | 0.25 | upstream `EngramRowCache` 256 MiB host row cache |
| `DEMAND_STAGE_ROWS` | 64 | expert-store demand stage rows (env 8..512) |
| `PREFETCH_STAGE_ROWS` | 96 | expert-store prefetch stage rows (env 8..512) |
| `WIDE_PREFILL_SCRATCH_GIB` | 9.5 | worst-case mapped extra rows of a 16K-row wide prompt (9358–9574 MiB measured at 32K–1M context) |
| `VISION_SCRATCH_GIB` | 0.5 | encoder activations up to 1024 image tokens |
| `DSPARK_EXTRA_GIB` | 0.5 | draft head + per-batch verification scratch |
| `LORA_SCRATCH_GIB` | 0.008 | 8 MiB alignment/scratch; factors are budgeted at full file size (the shipped ~439 MiB rank-1 adapter is ~0.44 GiB worst case) |

### 2.1 Why two ceilings, not two pools

* `MemAvailable` already nets out other processes and reclaimable page cache,
  so only **our** non-reclaimable allocations are subtracted from it.
* GTT is a separate hardware ceiling on GPU-mapped buffers (112.0 GiB here).
  Foreign GTT is subtracted there once.
* Taking `min()` of the two rooms is not double counting: neither quantity is
  subtracted twice, and the two limits bound the same physical memory from
  different directions.
* Engram page cache is reclaimable and is **not** subtracted.


### 2.2 EXL3 routed-expert sidecar

With `--exl3-expert-sidecar PATH` (or `DS41_EXL3_SIDECAR`, or
`EXTRA_ARGS="--exl3-expert-sidecar PATH"`), `tools/memory_budget.py` parses
and validates the sidecar manifest/bin (fail-closed; missing, malformed, or
mismatched sidecars are rejected). The default `flash` profile (and legacy
`flash-exl3` alias) requires `EXL3_EXPERT_SIDECAR` from the local
overlay/environment or `--exl3-expert-sidecar` and fails closed without it; the
explicit `flash-iq2` fallback profile suppresses both EXL3 environment
variables and uses the GGUF routed-expert accounting instead (see
`docs/EXL3-PORT.md` §16 and §19). Reporting uses the sidecar's record bytes
(and `records / (layers * experts_per_layer)`) for `routed_experts_gib`,
`share_of_experts_pct`, `per_expert_bytes`, and `experts_equivalent`, instead
of the unused GGUF routed tensors.

The Mia 1.55 bpw sidecar is 98.72 GiB in 15,360 records with 10 4 KiB-aligned
size classes from 4,468,736 to 11,104,256 bytes (4.26–10.59 MiB; average
6.58 MiB). The record store therefore has larger fixed stage strides than the
GGUF lane: a 64-row demand stage of `11,104,256 * 64 = 678 MiB` and a 96-row
prefetch stage of `11,104,256 * 96 = 1,017 MiB` (1.65 GiB together), versus
`9.76 MiB * (64 + 96) = 1.52 GiB` for the three GGUF expert pieces (9.76 MiB
sum of per-piece maxima). The difference is about 130 MiB.

```
wide_cap        = clamp(DS41_WIDE_PREFILL_ROWS or 16384, 2048, 16384) // /16*16
exl3_chunk_rows = clamp(DS41_EXL3_CHUNK_ROWS or 9216, 16, 9216)
wide_rows       = wide_cap if DS41_WIDE_SPLIT == "1" else 0
cap_rows        = max(16, min(exl3_chunk_rows, max(prefill_batch, wide_rows)))
slots           = cap_rows * 6
min_up_split    = 20 * 6 * 2304                     # float elements
exl3_scratch    = slots*5120*2*2                    # F16 xh_a + xh_b bytes
                + (max(slots*5120, slots*2304, min_up_split)
                   + max(slots*2304, min_up_split)) * 4
                + 384*48 + 4                       # bucket table + unique count
                + slots*16 + slots*4               # S7 grouped tasks + order
exl3_headroom   = 1 GiB                             # serving headroom
exl3_wide_margin= 0.5 GiB                           # only when wide prefill > 0
device_fixed   += exl3_scratch + exl3_wide_margin + exl3_headroom
host_fixed     += exl3_headroom
```

The S8-tuned default chunk is 9216 rows: it makes one chunk per 9216-row wide
pass (measured 4K/16K/32K cold 948/1328/1384 tok/s vs 861/1203/1285 at 2048)
at a scratch cost of **2.585 GiB** when `DS41_WIDE_SPLIT=1` and the wide cap
is at least 9216. Without split-wide mode the chunk is bounded by
`prefill_batch`: the default 2048-row batch keeps **0.574 GiB**
(616,826,884 B), while a 16-row chunk keeps 5,058,436 B (about 4.82 MiB).
The serving headroom
(`kExl3ExpertHeadroomBytes`, 1 GiB) is separate from the scratch because
serving sizes the cache after the sessions allocate it; the 1 GiB covers the
130 MiB stage-stride delta, record tables and transient slack, and the 512 MiB
`kExl3WidePrefillMarginBytes` margin is checked at `WidePrefill::Acquire`.

With the default EXL3 lane at 1,048,576-token context on the 128 GB target, the
resolved expert cache is host-dependent, typically ~84–88 GiB after the EXL3
record set, chunk scratch, serving headroom and wide margin. The tracked lab
overlay resolved **~84 GiB** (83.88–84.84 GiB across v0.8.0 dry-run/static
checks/frozen benchmark, host-memory dependent; about 85% of the 98.72 GiB
routed records) with a 1 GiB RAM prompt cache and 1 GiB disk-cache budget; a
4 GiB RAM prompt cache resolves ~82–84 GiB. The S9b
matched-cache study used an explicit **80.00 GiB** cap on both lanes for a
paired comparison; treat that as an example cap, not the automatic default.
The `flash-iq2` fallback computes its larger GGUF routed-expert pool from the
same formula and typically resolves slightly more cache at the same host room.
The non-serving `FitExpertCache` path sizes the cache before decoder creation,
so `expert_store.cpp` reserves 3 GiB (`kExl3Reserve`) for the up-to-2.585 GiB
scratch plus the stage delta; the planner counts the exact scratch separately
and uses the serving 1 GiB reserve. `DS41_EXL3_CHUNK_ROWS` is honored by the
planner exactly as by `v41_decode.cpp`.

---

## 3. Estimated allocations (default configuration)

Full stack, 1,048,576 tokens, one session, DSpark and vision on. Values as the
launcher prints them before launch:

| Allocation | GiB | Class |
| --- | ---: | --- |
| Dense weights (device) | 5.46 | device |
| Router BF16 copy | 0.15 | device |
| KV cache (1 x 1M, FP4-compressed) | 1.14 | device |
| Prefill + score workspace (2048 batch) | 2.45 | device |
| Wide prefill scratch (16K rows, transient) | 9.50 | device |
| DSpark drafter + draft head + scratch | 8.42 | device |
| Vision projector + encoder scratch | 1.41 | device |
| LoRA adapter factors (when profile selects one) | 0.44 | device |
| Engram staging (pinned, double-buffered) | 0.06 | host |
| Engram row cache (256 MiB) | 0.25 | host |
| RAM prompt cache (explicit) | 4.00 | host |
| Process overhead | 1.00 | host |
| Host headroom | 4.00 | reserve |
| GTT reserve | 2.00 | reserve |

KV is 1,162 B/token thanks to FP4 compression: 38 MB at 32K, 151 MB at 128K,
1.14 GiB at the native 1M. Long context is cheap in memory here; it is not
cheap in prefill time.

With the EXL3 sidecar lane the routed-expert line becomes 98.72 GiB of
records, the EXL3 chunk scratch adds 2.59 GiB at the split-wide 9216-row
default (0.57 GiB at 2048), the EXL3 wide-prefill margin adds 0.5 GiB and the
serving EXL3 headroom adds 1 GiB reserve. On the measured host that resolves
to an 86.22 GiB expert cache (99.9% warm prefill route hits, 99.9% total
session route hits) and still clears the cold-16K prefill gate by more than
2.6x.

---

## 4. The measured result (historical v0.2 run; v0.5 preflight in report 0028)

The runtime configuration actually measured:

```
--context 1048576 --sessions 1 --stream-experts
expert cache 95,907,853,231 B (89.3 GiB)
RAM prompt cache 4 GiB, disk prompt cache 32 GiB budget
PREFILL_BATCH=2048
--think auto --reasoning-effort auto
--speculative dspark --dspark-model ...
memory profile maximum
```

| Quantity | Measured |
| --- | ---: |
| Resolved expert cache | 95,907,853,231 B = 89.3 GiB |
| Share of the 123.00 GiB routed experts | 72.6 % |
| Experts cached at seed | 11,124 of 11,161 (99.7 %) |
| Seed volume and time | 88.96 GiB in 79.51 s (map 61.64 s, read 17.87 s) |
| GPU device used after load | 107,494 MiB of 114,688 MiB (104.97 of 112.0 GiB) |
| Device headroom left | 7,194 MiB (7.02 GiB) |
| Process RSS after load | 96,678 MiB (94.4 GiB) |
| Host `MemAvailable` after load | 4,872 MiB (4.76 GiB) |
| Load elapsed | 91,687 ms and 101,981 ms in two runs |

Interpretation:

* The cache is the dominant allocation: 89.3 GiB of the 104.97 GiB the device
  reports in use. Everything else in section 3 is small by comparison except
  DSpark.
* The plan in section 3 sums to a slightly different device total than the
  measurement. The planner is deliberately conservative and models the engine's
  fixed costs from constants; it does not reproduce the runtime's byte-level
  allocation. Use it to decide whether a configuration fits, not to predict the
  device counter to the gigabyte.
* 4.76 GiB of host `MemAvailable` is the thin margin described in
  [KNOWN_ISSUES.md](KNOWN_ISSUES.md) DR-06. It is the intended shape of the
  `maximum` profile, not an accident.
* The remaining 33.7 GiB of routed experts are streamed from the SSD by design.
  There is no configuration in this project that makes all 123.00 GiB resident
  beside the dense set on a 128 GB machine.

---

## 5. Profiles

A cap is a **ceiling, never an allocation**. Every profile is still resolved
against the live host and GTT ceilings.

| Profile | Headroom | Cap | Intent |
| --- | ---: | ---: | --- |
| `safe` | max(16 GiB, 12 % of RAM) | 32 GiB | fallback: desktop / other workload coexist |
| `balanced` | 8 GiB | 64 GiB | fallback: dedicated use, light desktop |
| `performance` | 6 GiB | 85 GiB | fallback: exclusive machine |
| `maximum` (default) | 4 GiB | none | full stack at the calculated maximum |

The planner also refuses a resolved cache under 8 GiB (`--profile` independent)
and warns when the explicit `EXPERT_CACHE_BYTES` exceeds what the ceilings
allow.

Resolved cache with the full 1M + DSpark + vision stack, by free memory, as
reported by the planner:

| MemAvailable | safe | balanced | performance | maximum |
| ---: | ---: | ---: | ---: | ---: |
| 118 GiB | 32.0 | 64.0 | 85.0 | 89.9 |
| 100 GiB | 32.0 | 64.0 | 69.9 | 71.9 |
| 80 GiB | 32.0 | 47.9 | 49.9 | 51.9 |

(GiB; these are planner outputs for the stated free memory, not measurements.)

The conservative fallbacks remain available with `MEMORY_PROFILE=safe`, or
`--config config/deepriver.validation.env`, which also pins 32K and disables
DSpark and vision. Neither changes model quality: all 384 experts, the IQ4_NL
Engram and the KV layout are untouched. Only residency changes.

---

## 6. Why the default keeps 4 GiB + 2 GiB

The `maximum` profile is aggressive, but not blind:

* 4 GiB of host headroom covers the desktop, an SSH session and the kernel
  while a 1M-token prefill allocates its workspaces.
* 2 GiB of GTT reserve keeps the last GPU allocations away from the hard
  ceiling, where `amdgpu` failures surface as `device_lost`.
* The RAM prompt cache is pinned at 4 GiB instead of the engine's auto (half of
  free RAM, up to 32 GiB), so it cannot silently evict tens of GiB of experts.
  It still holds several long agent checkpoints; a 4,132-token prompt restores
  in 0.6 ms.
* The engine re-checks memory at startup and its own expert-cache sizing
  applies a headroom (`kExpertHeadroomBytes`, 2 GiB), so a stale preflight
  cannot overcommit silently.
* The wide prefill path reserves the mapped rows in the budget because upstream maps them on demand up to 16,384 rows; BlackRiver keeps the wide pass enabled even for cache-heavy models, and the store gives memory back only when the host is tight. The old monolithic layout (`DS41_WIDE_SPLIT=0`) carries its own 512 MiB margin before it maps 1.37 GiB (1,468,071,936 B) of extra rows at cap 4096. The active aliased bounded layout (`DS41_WIDE_SPLIT=1`, `DS41_WIDE_PREFILL_ROWS=9216`, current series) maps **2.08 GiB** (2,229,272,576 B) of wide streams/exact-MoE buffers at the 9216-row cap (~0.297 MiB per extra row, −21.7% from Session 7's 2.65 GiB); `tools/memory_budget.py` keeps only a small static margin for it because `WidePrefill::Acquire` checks live available memory before mapping and never releases the cache.

If a full run shows pressure (swap growth, stalls, a refused wide acquire), the
documented fallbacks are one config line away.

---

## 7. Host observations used here

Read-only, on the measured machine:

| Metric | Value |
| --- | ---: |
| MemTotal | 122.8 GiB |
| MemAvailable | 80–114 GiB depending on other workloads; 4.76 GiB after load |
| GTT total / used | 112.0 GiB / 0.5–68 GiB depending on other workloads |
| VRAM aperture | 512 MiB (display) |
| Free disk | about 335 GiB observed |
| `CmaFree` | 0 |

The preflight refuses to start beside ComfyUI or more than 4 GiB of foreign GTT
unless `--allow-coexist` is passed, because the resolved cache collapses to a
few GiB in that state and the SSD becomes the bottleneck.

---

## 8. Reading the plan before loading

```sh
python3 tools/memory_budget.py \
  --model-root "$MODEL_ROOT" --dspark "$DSPARK_MODEL" --mmproj "$MMPROJ_MODEL" \
  --context 1048576 --sessions 1 --profile maximum

./start.sh --print-config
```

The second command runs the same arithmetic through the preflight and prints
the allocations plus `expert cache … limited by host|gtt|profile cap`. That
`limited by` field is the answer to "why is my cache this size".
