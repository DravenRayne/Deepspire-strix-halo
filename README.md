# Deepspire Strix Halo — DeepRiver Flash Server fork

Fork of [BlackRiver-AI/DeepRiver-Flash-Server](https://github.com/BlackRiver-AI/DeepRiver-Flash-Server)
carrying the local Strix Halo (`gfx1151`) modifications used on the lab machine:
[current fork](https://github.com/DravenRayne/Deepspire-strix-halo).

The server runs the complete DeepSeek V4.1 Flash 1214 checkpoint — all 384 routed
experts in all 40 layers, a 1,048,576-token context and a 103.00 GiB SSD-backed
Engram table — on one 128 GB unified-memory AMD Strix Halo host. It is the
upstream Gufo engine at a pinned commit plus BlackRiver's patch series and the
local fork patches in `patches/`.

Current verified state (2026-12-21):

- Upstream engine: **Gufo v0.43.0** (`b4ffa663343bc76d565d554a91a4985e8fe005e7`)
- Active checkpoint: **AtomicChat IQ2_XXS + IQ4_NL Engram**, revision
  `253fc5128d161f8824a2f3a52f7335dfdf71685f`
- DSpark drafter: **MRE IQ2_XXS padded** (`3.98 GiB` resident)
- Expert cache: **device pages** (~89–91 GiB, explicit cache budget), seed
  load **17.0–18.1 s** (`map≈1.5–1.9s`, `read≈13.2s`); persisted routing
  hotness sidecar keeps first requests after restart within ~1–2% of warm
- Local patches: **14** applied by `scripts/prepare-source.sh`
  (5 base DeepRiver + 9 fork/local patches)
- `scripts/check-publication.sh`: **OK**

For the fork-specific patch history and rationale, see
[`STRIX-HALO.md`](STRIX-HALO.md). Upstream reference documentation remains in
[`docs/`](docs/).

---

## Hardware measured

| Component | Value |
| --- | --- |
| CPU / APU | AMD Ryzen AI MAX+ 395 w/ Radeon 8060S, 16 cores / 32 threads, 1 NUMA node |
| GPU | AMD Radeon 8060S (integrated), `gfx1151` |
| Memory | 128 GB unified; Linux reports 125.07 GiB host RAM, 117.07 GiB GTT device heap |
| Disk | `/opt/models`: Samsung SSD 9100 PRO 2 TB NVMe; root: WD_BLACK SN770 1 TB NVMe |
| OS | Omarchy |
| Kernel | `7.3.6-17-omarchy` |
| ROCm | TheRock ROCm SDK build for `gfx1151` |
| Engine build | `gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)` |
| Build toolchain | CMake, Ninja, HIP/clang from the SDK, Rust 1.99.1, Python 3 |

The GPU has no separate VRAM pool: buffers are carved from the same 125.07 GiB
of host RAM through the 117.07 GiB GTT heap. The active runtime keeps ~8 GiB
host RAM available after loading the full stack, with ~14–15 GiB free GTT when
the expert cache uses device pages.

---

## Model configuration

| Property | Value |
| --- | --- |
| Checkpoint | `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` |
| Revision | `253fc5128d161f8824a2f3a52f7335dfdf71685f` (pinned historical revision; not `main`) |
| Quantization | IQ2_XXS backbone + IQ4_NL Engram |
| Shards | 7 GGUF shards, 232 GiB (249 GB) |
| Backbone | 1042 tensors, 128.89 GiB (123.00 GiB routed experts, 5.88 GiB dense) |
| Embedded Engram | 2 layers (1 and 14), 4-gram, 768,022,850 rows × 144 B, IQ4_NL, 103.00 GiB |
| External Engram (high profile) | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` MXFP8 table, 202,758,032,592 B |
| Vision | `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf`, 972,208,064 B (927 MiB, BF16, lazy upload) |
| Drafter | `DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.padded.gguf`, 8,506,279,680 B (3.98 GiB resident) |
| Layers / embedding | 40 / 5120 |
| Routed experts | 384 per layer; 6 routed + 1 shared per token |
| Expert FFN | 2304 |
| Attention | 64 heads, 1 KV head, head dim 512 |
| Hyper-connections | 4, 20 Sinkhorn iterations |
| Context / vocabulary | 1,048,576 tokens / 129,280 |
| Experts preserved | all 384 in all 40 layers; no pruning, merging, skipping or requantization |

The IQ2_XS pack was tested on 2026-12-20/21 and reverted: its decode and
prefill wall-clock drop outweighed the quality gain. The pinned IQ2_XXS pack
is the active default.

### Active runtime settings

The untracked local overlay `config/deepriver.local.env` configures the lab
deployment:

```ini
MODEL_HOME="/opt/models/deepriver/1214"
MODEL_ROOT="/opt/models/deepriver/1214/IQ2_XXS"
DSPARK_MODEL="/opt/models/deepriver/dspark-candidates/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.padded.gguf"
MMPROJ_MODEL="/opt/models/deepriver/1214/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"

HOST=127.0.0.1
PORT=13305
SERVED_MODEL_NAME=ds-v4.1-flash-1214
CONTEXT=1048576
SESSIONS=1
PREFILL_BATCH=2048
THINK=auto
REASONING_EFFORT=auto

MEMORY_PROFILE=maximum
EXPERT_CACHE_BYTES=
STREAM_EXPERTS=1
CACHE_DISK=
CACHE_DISK_BYTES=34359738368
CACHE_RAM_BYTES=1073741824

DS41_DS_EXPERT_TOPP=0.60
DS41_DS_EXPERT_MIN_K=2
DS41_WIDE_PREFILL_ROWS=9216
DS41_WIDE_SPLIT=1
DS41_LOOKUP_SHADOWS=1
DSPARK_ENABLED=1
```

The `flash` lanes use the embedded IQ4_NL Engram; the `high` profile can select
the external MXFP8 Engram table. The launcher/systemd integration is outside
this tree under the local switcher; the repository build installs
`bin/gufo`.

---

## Patches in this fork

`scripts/prepare-source.sh` copies `vendor/gufo` (pinned v0.43.0) to
`build/src` and applies every `patches/*.patch` in order:

| Patch | Purpose |
| --- | --- |
| `0001-mxfp8-dense-kernels-and-mmx.patch` | MXFP8 dense kernels, indexer and logit-margin support |
| `0002-native-engram-shard-layout-and-store.patch` | Native Engram/shard layout discovery and store identity |
| `0003-streaming-waves-and-wide-prefill.patch` | Sub-expert waves, lookahead, stats/imatrix, 16-worker burst store |
| `0004-dspark-session-and-engram-identity.patch` | DSpark BF16/adaptive depth, Engram identity, lazy vision, wide-prefill policy |
| `0005-deepseek-construct-hook.patch` | Optional `DEEPRIVER_CONSTRUCT` prompt block hook |
| `local-deepriver-perf.patch` | Local performance/telemetry work (`DS41_GEMM_STATS`, scheduling changes) |
| `zz-local-deepriver-mia.patch` | Optional MIA-style top-p expert pruning and `DS41_WIDE_PREFILL_ROWS` cap |
| `zzz-local-deepriver-iq2xs-q3k.patch` | Q3_K routed down-projection kernels and MMQ typed fallback |
| `zzzz-local-deepriver-upstream-v044.patch` | Selected Gufo v0.44.0 fixes: tokenizer pre-tokenization (`a999e639`), LDS activation-chunk permutation (`481dc4ab`), host-cache GTT budget fix (`14f0789a`), expert-store ClassLRU/ranked near-miss recency (`f62f7edc`), chained decode launches and Engram/embedding read-ahead (`c8c2f019`) |
| `zzzzz-local-deepriver-strix-device-pages.patch` | Allows the expert cache to use 2 MiB device pages on this Strix Halo when the explicit cache budget fits the GTT heap plus a 4 GiB reserve; restores fast, stable startup mapping and keeps cache pages non-swappable |
| `zzzzzz-local-deepriver-hotness.patch` | Counts live routed `(layer,expert)` pairs into a fingerprint-keyed `<first-shard>.expert-hotness` sidecar on graceful stop, verifies it on the next start and blends it into the cache seed ranking; `DS41_EXPERT_HOTNESS=0` disables, `DS41_EXPERT_HOTNESS=<path>` overrides |
| `zzzzzzz-local-deepriver-bounded-wide-prefill.patch` | `DS41_WIDE_SPLIT=1`: bounded wide-pass layout — attention/Engram/score/candidate scratch stays at the 2048-row narrow batch and runs in row slices, while the group-wide streams and exact slot-ordered MoE buffers are VMM-mapped for up to `DS41_WIDE_PREFILL_ROWS` (9216 active) rows; bit-identical greedy/logprobs, ~2.65 GiB transient scratch at cap 9216; LoRA/exact/trace prompts keep the narrow pass path |
| `zzzzzzzz-local-deepriver-aliased-wide-scratch.patch` | Aliases non-overlapping wide VMM tail buffers by lifetime (`g6/u6/sg/su` and shared-expert `sm` inside the dead `h` tail; shared expert down runs per close slice from the wide `sm` rows into narrow `sd`); same `DS41_WIDE_SPLIT=1`/cap 9216, **2.08 GiB** transient scratch (−21.7%, 0.297 MiB/extra row), bit-identical greedy/top-10 logprobs, map ~24% faster, decode/cold/prefill parity |
| `zzzzzzzzz-local-deepriver-shadow-lookup.patch` | Greedy prompt-lookup shadow views: lazily re-tokenizes the prompt as JSON-escaped, `+`-prefixed and space-prefixed diff views and verifies 12-token-minimum point-mass proposals on the existing 16-row path; JSON-content edit decode +58.1% / wall −34.4%, diff edit +10.5% / −7.0%, raw/native/greenfield within ±0.6%, outputs bit-identical, sampled paths unchanged; default on for greedy, `DS41_LOOKUP_SHADOWS=0` disables |

The Q3_K kernel support remains useful for IQ2_XS/other mixed builds, but the
active manifest is back on the pinned IQ2_XXS pack.

---

## Startup and memory behavior

Startup dominating cost is the expert-cache seed (`Store::Fit` → `seed_cache`):

| Cache path | `map=` | `read=` | Total load | Notes |
| --- | ---: | ---: | ---: | --- |
| **Device pages (current default)** | **1.86 s** | 13.21 s | **18.1 s** | Explicit cache budget fits GTT with reserve; non-swappable cache pages |
| Managed fallback (earlier runs) | 21–228 s | 13.3–14.4 s | 37–347 s | Variable depending on host/kernel managed-allocation state |
| First launch after new GGUF download | +100 s one-time | — | — | GGUF SHA-256 identity hash for the disk prompt cache, cached afterwards |

Device-page load measurements on 2026-12-21:

- `load_completed elapsed_ms=18145` (18.1 s) and `17018` (17.0 s) on controlled
  restarts; startup tensor spans (5.17 GiB) prepared in 0.83 s
- `expert seed`: cached 11,086–11,097 of 11,109–11,112 experts (88.67–88.68 GiB)
  in 14.70–15.07 s (`map=1.49–1.86s`, `read=13.21–13.22s`)
- After load: `MemAvailable` ≈ 8.3–8.5 GiB, GTT used 104,654 MiB / 119,883 MiB
  (~14.9 GiB GTT free)
- Persisted hotness blended seed: first requests after `/ready` decoded at
  code 55.62 / prose 29.82 / reasoning 39.91 tok/s against warm medians
  55.78 / 30.20 / 39.54 tok/s (−0.3% / −1.3% / +0.9%; no slow-start ramp)
- An 8,562-token cold prefill after load ran at **1,158 tok/s**; the 1.37 GiB
  wide-prefill scratch mapped and released cleanly, with ~7.7 GiB host
  `MemAvailable` and ~14.5 GB GTT free afterwards
- Model-file page cache after load/requests is ~3.69 GiB, mostly the 3.33 GiB
  Engram row cache in shard 3; dense weight uploads already use unbuffered
  reads, and the non-Engram residual is ~365 MiB of
  metadata/router/token-embedding pages (see the 2026-12-21 optimization
  campaign below)

The device-page path falls back to managed memory if the explicit cache budget
does not fit the GTT heap with the 4 GiB reserve.

---

## Performance

### Latest `llm-bench` speed test (2026-12-21)

Run through the `llm-bench` live proxy against the active `flash-v41` server
(`ds-v4.1-flash-1214`), `--effort low`, samplers `temperature=1.0`,
`top_p=1.0`, prefilling suffixes of 2k/8k/27k tokens (16 generated tokens) and
1,500-token story/code generations:

| Workload | Prompt | Prefill tok/s | Generated | Decode tok/s | Acceptance |
| --- | ---: | ---: | ---: | ---: | ---: |
| pp2k pass 1 | 1,851 | 754.3 | 16 | 32.2 | 0.75 |
| pp2k pass 2 | 1,848 | 969.5 | 16 | 47.6 | 0.92 |
| pp8k pass 1 | 7,419 | 1,048.6 | 16 | 42.0 | 1.00 |
| pp8k pass 2 | 7,418 | 1,203.8 | 16 | 30.7 | 0.62 |
| pp27k pass 1 | 26,187 | 1,328.0 | 16 | 38.8 | 0.90 |
| pp27k pass 2 | 26,188 | 1,384.2 | 16 | 37.0 | 0.75 |
| story (cold) | 462 | 268.6 | 1,500 | 25.3 | 0.53 |
| story (cached prefix) | 46 | 77.8 | 1,500 | 31.6 | 0.67 |
| code (cold) | 478 | 235.1 | 1,500 | 35.9 | 0.74 |
| code (cached prefix) | 59 | 93.4 | 1,500 | 32.5 | 0.71 |

Summary line:

- **Prefill 2k / 8k / 27k:** **861.9 / 1,126.2 / 1,356.1 tok/s**
- **Decode story / code:** **28.5 / 34.2 tok/s**
- **DSpark acceptance story / code:** **0.6 / 0.7**

The previous Dec 19 IQ2_XXS speed test measured prefill 958.7 / 1,093.2 /
1,328.9 tok/s, decode story 29.6 / code 36.4 tok/s, acceptance story 0.6 /
code 0.7. The latest run is equal within single-run sampling variation at
8k/27k prefill and slightly lower on short story/code decode; acceptance is
unchanged.

### Gufo v0.44.0 port A/B (2026-12-21)

Matched greedy decode, thinking disabled, 128 tokens, 3 fixed workloads, 2
warm-up + 6 measured repeats per workload; pre-port = `bb7078a` (rebased
history now `c02b94d` equivalent), post-port = `4a954b1` (rebased
`6a08c2e` equivalent) and device-page build:

| Workload | Pre-port speed / acc | Post-port speed / acc | Device pages speed / acc |
| --- | ---: | ---: | ---: |
| code-greedy | 55.85 t/s / 92.6% | 55.70 t/s / 92.6% | 55.99 t/s / 92.6% |
| prose-greedy | 30.00 t/s / 56.6% | 29.88 t/s / 56.1% | 29.89 t/s / 56.3% |
| reasoning-greedy | 39.95 t/s / 70.0% | 39.72 t/s / 69.0% | 40.01 t/s / 68.9% |

Post-port median changes were -0.27%, -0.41% and -0.59% in speed and -0.5 to
-1.0 percentage points in median acceptance, all within run-to-run variance
(individual post-port runs ranged 54.17–55.95 t/s on code). Greedy output
SHA-256 hashes are **identical** between pre-port, post-port and device-page
builds on every measured prompt.

### Optimization campaign (2026-12-21)

Eleven bounded sessions against the local inference-optimization library kept
the persisted routing hotness seed, the Session 7/8 wide-prefill layout
changes and the Session 11 greedy lookup shadow views, and rejected the rest
after measurement:

- **Kept:** persisted routing hotness seed — controlled-restart first request
  **+20.4% code / +11.7% prose** (default sidecar), first-interval reads
  36.9 → 4.35 MiB/token, warm decode unchanged, greedy output byte-identical.
- **Kept (Session 7):** bounded wide-pass layout (`DS41_WIDE_SPLIT=1`,
  `DS41_WIDE_PREFILL_ROWS=9216`) — +6.5–12.9% fresh prefill at 4–33K,
  2.65 GiB transient scratch, bit-identical outputs.
- **Kept (Session 8):** aliased wide-prefill scratch — 2716 → 2126 MiB
  transient scratch (−21.7%, 0.297 MiB/extra row), ≥5.4 GiB host available
  during map, zero cache releases, bit-identical outputs, decode and cold
  first request neutral-to-positive, fresh prefill parity (+0.6% median).
- **Kept (Session 11):** greedy prompt-lookup shadow views (JSON-escaped and
  diff-prefixed prompt re-tokenizations) — JSON-content edit decode
  **43.9 → 69.5 tok/s (+58.1%)**, wall −34.4%; diff edit +10.5% / −7.0%;
  raw/native/greenfield within ±0.6%; all outputs bit-identical; sampled
  paths unchanged (`DS41_LOOKUP_SHADOWS=0` disables).
- **Rejected:** tail-balanced prefill chunks (−1.0 to −3.3% on tail fixtures);
  Engram per-chunk dedup (wall neutral/negative; host wait already 0.00 ms);
  larger static/bounded wide-prefill caps (+5–10% on 16–33K but −2 to −11% on
  4–8.5K and −36% cold 8.5K; transient scratch 4.1–7.0 GiB); hyper-connection
  Q8 weight-only (≤1.5% gain, KL 0.059/top-1 88.9%); LM-head screening (exact
  Q5_K screen reads 81.8% of head bytes, approximate bounds too loose); DSpark
  calibration/governor (prose −3.2% / −0.6%); startup warm-up/queue priming
  (no slow-start symptom: first requests within 1.3% of warm) and dense
  page-cache drop (dense uploads already unbuffered; residual ~365 MiB mapped
  pages, fadvise freed ~43 MiB with no throughput change).
- Warm greedy decode on the current 14-patch build: code **55.6** / prose
  **29.6** tok/s (paired Session 8; reasoning 39.5 on the preceding build);
  load **17.0–18.1 s**; fresh prefill medians 1,227–1,562 tok/s across 4–33K
  (fresh cold is SSD-bound, see `docs/KNOWN_ISSUES.md`).

### Validation run

- `scripts/check-publication.sh`: all patches apply with no rejects, patched
  tree/SHA-256 manifests match, Python compiles, shell syntax and JSON parse,
  **publication gate OK**
- `deepseek41flash_tokenizer_test`: ok
- `expert_stream_test`: pass (exit 0)
- `deepseek41flash_expert_store_test`: PASS
- `deepseek41flash_hc_state_pass_test`: pass, including ranked router rows
- `deepseek41flash_mmq_typed_test`: PASS (includes Q3_K kernels and chained
  decode-launch cases)

---

## Build and run

```bash
git submodule update --init --recursive

# This lab uses the TheRock ROCm SDK for gfx1151; point these at your SDK.
export ROCM_PREFIX=/path/to/rocm-sdk-devel
export ROCM_PATH="$ROCM_PREFIX"
export PATH="$ROCM_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PREFIX/lib:$ROCM_PREFIX/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

scripts/prepare-source.sh
JOBS=8 scripts/build.sh
```

`scripts/prepare-source.sh` reproduces `build/src` from the pinned Gufo tree
and the full patch series; `scripts/build.sh` installs `bin/gufo` and writes
`build/BUILD-INFO`. `BUILD_TESTS=1 scripts/build.sh` builds the test binaries.

| Item | Path on this lab host |
| --- | --- |
| Model home | `/opt/models/deepriver/1214` |
| Backbone | `/opt/models/deepriver/1214/IQ2_XXS` |
| DSpark drafter | `/opt/models/deepriver/dspark-candidates/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.padded.gguf` |
| Vision projector | `/opt/models/deepriver/1214/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` |
| Disk prompt cache | `<project>/cache` (1 GiB RAM / 32 GiB disk budget) |
| Server endpoint | `http://127.0.0.1:13305/v1` (OpenAI-compatible) |
| Served model id | `ds-v4.1-flash-1214` |
| Health / readiness | `GET /health`, `GET /ready`, `GET /v1/models` |

Example request:

```bash
curl -sS http://127.0.0.1:13305/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "ds-v4.1-flash-1214",
    "messages": [{"role": "user", "content": "What is the capital of France? Give only the city name."}],
    "temperature": 0,
    "max_tokens": 64
  }'
```

The local switcher/systemd units start and stop the server; `run/` and `logs/`
hold runtime state, `bin/gufo.previous` is available for rollback.

---

## Repository layout

```
config/             server configs and pinned model manifest
patches/            base DeepRiver + local fork patch series
scripts/            prepare-source, build, validation and helper scripts
tools/              preflight, memory budget, compatibility and analysis tools
bench/              HTTP benchmark harness
benchmarks/         campaign data and benchmark records
docs/               upstream/operator/architecture documentation
vendor/gufo/        pinned Gufo v0.43.0 submodule
build/              generated source tree and build output (ignored)
bin/gufo            installed engine binary (ignored)
STRIX-HALO.md       fork-specific patch notes and IQ2_XS revert history
```

## Notes and limitations

- The expert cache is seeded from the built-in global ranking; the first
  requests after start are slower while the working set settles (DR-01).
- The IQ2_XS pack remains on disk for comparison but is not active; its decode
  speed was lower on this host and the Q3_K support stays in the patch series.
- Device-page mode consumes ~90 GiB of the 117 GiB GTT cap; the cache is
  non-swappable, and the current 89–91 GiB budget leaves roughly 14 GiB GTT
  free plus ~8 GiB host `MemAvailable`. If the explicit cache budget cannot
  fit the GTT heap with the 4 GiB reserve, the store falls back to managed
  memory automatically.
- The n-gram/prompt cache is budgeted separately (1 GiB RAM, 32 GiB disk); a
  new model file will pay a one-time ~100 s SHA-256 identity hash for the disk
  cache.
- Model weights are not distributed in this repository; the checkpoint,
  drafter, vision projector and Engram tables are downloaded separately from
  their publishers under their own licences.

## Credits and licensing

This fork follows BlackRiver DeepRiver Flash Server (MIT) and upstream Gufo
(MIT). The engine kernels, model architecture, DSpark drafter algorithm, vision
tower and model weights are upstream/third-party work; the local patch series
and operational tooling are maintained in this fork.
