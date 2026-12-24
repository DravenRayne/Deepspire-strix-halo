# Deepspire — Strix Halo inference server for DeepSeek V4.1 Flash 1214

Deepspire is a **standalone** Strix Halo inference server project built on
three upstream works — [Gufo](#credits-and-upstream-projects) (MIT),
[BlackRiver DeepRiver Flash Server](#credits-and-upstream-projects) (MIT), and
[Crucible](#credits-and-upstream-projects) (Apache-2.0) — targeting **one model
backbone on one hardware target for now**: **DeepSeek V4.1 Flash 1214** (pinned
AtomicChat IQ2_XXS backbone + IQ4_NL Engram revision, MRE IQ2_XXS padded DSpark
drafter, BF16 vision) on a **128 GB unified-memory AMD Strix Halo (`gfx1151`)
host**. Routed experts use the default IQ2_XXS GGUF lane, with an **opt-in EXL3
quality lane** (`flash-exl3`, Mia 1.55 bpw routed-expert sidecar) on the same
dense/Engram/DSpark weights.

- **What this is:** a single-session, single-user local inference server exposing
  OpenAI- and Anthropic-compatible APIs for the configuration above. It runs the
  complete 1214 checkpoint — all 384 routed experts in all 40 layers, a
  1,048,576-token context and the 103.00 GiB SSD-backed Engram table — by
  streaming experts through a bounded device-page cache, with adaptive DSpark
  speculation, bounded wide prefill, a component prompt cache, request-scoped
  LoRA, a persisted routing-hotness sidecar and greedy prompt-lookup shadow
  views.
- **What this is not:** it is not multi-user batched serving; not a generic
  ROCm/HIP engine for other GPUs, other models or other quantization packs; not
  a general conversion or quantization tool. Model weights are not redistributed
  in this repository; see [Requirements and model acquisition](#2-requirements-and-model-acquisition).
- **Supported target profile:** `flash` with the embedded IQ4_NL Engram on the
  128 GB Strix Halo host described below; the validated **opt-in** EXL3 lane is
  `flash-exl3` on the same host/backbone. Other non-default profiles are
  labelled in [Non-default profiles](#8-non-default-profiles) and are not
  covered by the frozen benchmark table in this release.

## Credits and upstream projects

Deepspire is maintained as a standalone project and builds on these upstream
projects. Their licences, pins and full component inventories are recorded in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and the vendored engine
notices.

| Project | Licence | Contribution | Link |
| --- | --- | --- | --- |
| **Gufo** | MIT | Pinned upstream inference engine: decoder, HIP kernels, expert streaming, DSpark, prompt cache, scheduler, tokenizer, HTTP server and DeepSeek V4.1 Flash extension (`vendor/gufo`, v0.43.0, commit `b4ffa663343bc76d565d554a91a4985e8fe005e7`) | <https://github.com/gufo-org/gufo> |
| **BlackRiver DeepRiver Flash Server** | MIT | Original server launcher/preflight, benchmark and validation tooling, base patch series, documentation structure and project foundation from which Deepspire diverged | <https://github.com/BlackRiver-AI/DeepRiver-Flash-Server> |
| **Crucible** | Apache-2.0 | EXL3 mul1 format/reference math, sidecar v3 format/builder adaptation and manifest rules, gfx1151 EXL3 device helpers, decode/verify kernels and grouped WMMA prefill pieces (v0.53.0, peeled commit `10260e8024e3aec8eb0b386f51f3f64fc2481694`) | <https://github.com/jaedync/crucible-strix-halo> |

Current state (2026-12-24):

| Item | Value |
| --- | --- |
| Release | **v0.7.2** — cleanup update: sanitized git history and publication history scan, rebuilt generation-layout EXL3 sidecar, matched-cache S9b paired benchmark/report (80.00 GiB explicit cache; engine binary unchanged from v0.7.1); prior [v0.7.1](https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.7.1) · [v0.7.0](https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.7.0) · [v0.6.2](https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.6.2) · [v0.6.1](https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.6.1) · [v0.6.0](https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.6.0) |
| Upstream engine | Gufo v0.43.0 (`b4ffa663343bc76d565d554a91a4985e8fe005e7`) |
| Patch series | **25 patches** (`0001`–`0005` base DeepRiver + 20 local patches including EXL3 format/manifest/store/kernels/prefill/tuning/quality and the v0.7.1 review fixes), applied by `scripts/prepare-source.sh` |
| Release binary (v0.7.1 clean build; unchanged in v0.7.2) | `bin/gufo` SHA-256 `d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83` |
| Checkpoint | `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`, revision `253fc5128d161f8824a2f3a52f7335dfdf71685f` (pinned historical revision, not `main`) |
| Active model configuration | Default: IQ2_XXS backbone + embedded IQ4_NL Engram (103.00 GiB), MRE IQ2_XXS padded DSpark (3.98 GiB resident), BF16 vision (927 MiB lazy upload). Opt-in `flash-exl3`: same GGUF dense/Engram/DSpark/vision with Mia 1.55 bpw EXL3 routed-expert sidecar (98.72 GiB sidecar) |
| Validation | clean-tree `scripts/prepare-source.sh` (25 patches) + `BUILD_TESTS=1 scripts/build.sh`; ctest clean run 22 passed + 2 asset-gated skipped (`exl3_format`, `text_lora`; both passed with local assets) + real-model LoRA runtime test; history rewritten/sanitized (117 commits/branches/tags) and repository updated; `scripts/check-static.sh`, `scripts/check-publication.sh` and `--history` all PASS; generation-layout EXL3 sidecar rebuilt and fully verified (`sidecar_id=59d408df…`, `bin_sha256=2e0b6f91…`) with `DS41_EXL3_VERIFY_BIN=1` live smoke `Paris`; S9b matched-cache paired rerun (80.00 GiB explicit cache both lanes, server-bound `run_manifest`) recorded in `reports/0030`; S9 quality caveats/provenance limits remain documented |
| Frozen benchmarks | 2026-12-22 greedy protocol below; the eight Session 14 frozen raw records are tracked in `benchmarks/data/` and indexed in `benchmarks/data/index.csv` |

Project-specific patch history is in [`STRIX-HALO.md`](STRIX-HALO.md); general
benchmark protocol is in [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md).

---

## 1. Hardware measured

| Component | Value |
| --- | --- |
| CPU / APU | AMD Ryzen AI MAX+ 395 with Radeon 8060S, 16 cores / 32 threads, 1 NUMA node |
| GPU | AMD Radeon 8060S (integrated), `gfx1151` |
| Memory | 128 GB unified; Linux reports 125.07 GiB host RAM and 117.07 GiB GTT device heap |
| Disk | NVMe (`/opt/models` on the measured host); checkpoint plus working space should have ≥ 300 GB free |
| OS / kernel | Omarchy; Linux `7.3.6-17-omarchy` on the measured host |
| ROCm | TheRock ROCm SDK for `gfx1151` on the measured host (upstream install notes target ROCm 7.15) |
| Build toolchain | CMake, Ninja, ROCm HIP/clang (`hipcc`), Rust/cargo, Python 3, ICU/libwebp headers |
| Engine | `gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)` |

The GPU has no separate VRAM pool: buffers are carved from the same unified host
memory through the GTT heap. The `maximum` profile keeps a 4 GiB host headroom
and 2 GiB GTT reserve; see `docs/MEMORY-BUDGET.md` and `docs/KNOWN_ISSUES.md`.

---

## 2. Requirements and model acquisition

### 2.1 Host and software

- x86-64 AMD unified-memory APU/GPU with `gfx1151` and at least 128 GB unified
  memory; an NVMe drive with room for the ~232 GiB checkpoint, optional external
  Engram table, drafter, vision projector, optional 98.72 GiB EXL3 sidecar and
  build/cache state.
- Linux with the `amdgpu` GTT accounting files (measured kernel above), ROCm/HIP
  SDK with `hipcc`, CMake, Ninja, `rsync`, `patch`, `pkg-config`, Rust/cargo and
  Python 3. `scripts/bootstrap-deps.sh` can stage missing ICU/libwebp headers
  without sudo. See [`docs/INSTALLATION.md`](docs/INSTALLATION.md) for the
  upstream build-dependency list; Deepspire uses the same build flow.
- No model weights are in this repository. The pinned files, sizes and hashes
  are recorded in `config/model-manifest.json`.

### 2.2 Pinned files

| Role | File / source | Size |
| --- | --- | ---: |
| Backbone + embedded Engram | `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` @ `253fc5128d161f8824a2f3a52f7335dfdf71685f`, `IQ2_XXS/...-00001..00007-of-00007.gguf` | 248,991,542,784 B (231.9 GiB; 7 shards) |
| Optional external Engram (`high` profile) | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` MXFP8 table | 202,758,032,592 B |
| DSpark drafter | `DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.padded.gguf` | 8,506,279,680 B (3.98 GiB resident) |
| Vision projector | `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` | 972,208,064 B (927 MiB, lazy upload) |
| LoRA adapter (optional) | AtomicChat rank-1 uncensored adapter | ~459.7 MB |
| Optional EXL3 routed-expert sidecar (`flash-exl3`) | built from `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` @ `79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0` routed shards with `tools/build_dsv41_expert_sidecar.py` | 106,005,135,360 B (98.72 GiB; 15,360 records) |

Example download of the pinned checkpoint:

```bash
python3 -m venv ~/.venvs/hf && . ~/.venvs/hf/bin/activate
pip install -U "huggingface_hub[cli]"
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
  --revision 253fc5128d161f8824a2f3a52f7335dfdf71685f \
  --local-dir /models/deepseek-v4.1-flash-1214
```

Keep the publisher's licence/terms for the weights, drafter, vision projector
and Engram table; they are not covered by this repository's MIT licence. Verify
sizes and hashes with `tools/preflight.py` / `tools/model_compat_check.py`
(`config/model-manifest.json` is the pinned record).

---

## 3. Quick start

```bash
git clone --recurse-submodules https://github.com/DravenRayne/Deepspire-strix-halo.git /opt/deepriver
cd /opt/deepriver
git submodule update --init --recursive

cp config/deepriver.local.env.example config/deepriver.local.env
# Edit MODEL_HOME, MODEL_ROOT, DSPARK_MODEL, MMPROJ_MODEL for your paths.

export ROCM_PREFIX=/path/to/rocm-sdk-devel   # TheRock ROCm SDK for gfx1151
export ROCM_PATH="$ROCM_PREFIX"
export PATH="$ROCM_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PREFIX/lib:$ROCM_PREFIX/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

scripts/prepare-source.sh                    # vendor/gufo + 25 patches -> build/src
BUILD_TESTS=1 JOBS=8 scripts/build.sh        # builds bin/gufo and CPU tests
scripts/check-static.sh
scripts/check-publication.sh

./start.sh --dry-run                         # resolves memory/cache plan, loads nothing
./start.sh --yes --wait                      # start and wait for GET /ready
```

Opt-in EXL3 lane (default `flash` lane remains unchanged when unset):

```bash
# sidecar built from the Mia EXL3 pack; see docs/EXL3-PORT.md §16 for details
EXL3_EXPERT_SIDECAR=/path/to/mia-exl3-expert-sidecar \
  ./start.sh --profile flash-exl3 --yes --wait
# or without the profile (sidecar path from a config/local overlay or flag):
./start.sh --exl3-expert-sidecar /path/to/mia-exl3-expert-sidecar --dry-run
```

Health and one greedy request (server on loopback port `13305` in the lab
overlay; the tracked default is `8091`):

```bash
curl -sS http://127.0.0.1:13305/ready
curl -sS http://127.0.0.1:13305/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "ds-v4.1-flash-1214",
    "messages": [{"role": "user", "content": "What is the capital of France? Give only the city name."}],
    "temperature": 0,
    "max_tokens": 64,
    "thinking": {"type": "disabled"}
  }'
```

The lab overlay (`config/deepriver.local.env`, untracked) sets the model paths,
`PORT=13305`, `SERVED_MODEL_NAME=ds-v4.1-flash-1214`, `CONTEXT=1048576`,
`SESSIONS=1`, `THINK=auto`, `REASONING_EFFORT=auto`, `MEMORY_PROFILE=maximum`,
`CACHE_DISK_BYTES=34359738368`, `CACHE_RAM_BYTES=1073741824`, DSpark on, the
wide-prefill flags `DS41_WIDE_SPLIT=1` / `DS41_WIDE_PREFILL_ROWS=9216`, and
`DS41_DS_EXPERT_TOPP=0.60` / `DS41_DS_EXPERT_MIN_K=2`. See
`config/deepriver.local.env.example` and `docs/OPERATIONS.md` for every switch.
The launcher/systemd integration outside this tree is local; `start.sh` and the
direct `bin/gufo serve llm ...` command use the same engine.

### Exact environment for the frozen benchmarks

Frozen numbers in §5 were taken with this release binary and configuration:

```ini
DS41_DS_EXPERT_TOPP=0.60
DS41_DS_EXPERT_MIN_K=2
DS41_WIDE_SPLIT=1
DS41_WIDE_PREFILL_ROWS=9216
DS41_LOOKUP_SHADOWS=1        # default on for greedy; =0 disables
DSPARK_ENABLED=1
# Hotness sidecar enabled by default; frozen runs used a fixed snapshot
# (sha256 1893020f8cd67a98e82dd14c5ccd661a017b7bcd570170b8111fa50c3ed2cbe0).
# The lab deployment also enables the optional DEEPRIVER_CONSTRUCT working
# protocol block (~393 prompt tokens); unset it for the stock prompt.
```

Server address `127.0.0.1:13305`, model id `ds-v4.1-flash-1214`, context
1,048,576, one session, DSpark MRE IQ2_XXS padded, expert-cache argument
`95340676601` bytes (88.79 GiB allocated), GPU DPM `auto`.

---

## 4. Architecture summary

1. **Engine:** pinned upstream Gufo v0.43.0 plus the 25-patch project series in
   `patches/`; the inference kernels, architecture and drafter are upstream
   work, with local patches for streaming/cache/wide-prefill/prefill/speculation
   policy, tooling and the opt-in EXL3 routed-expert lane (Crucible v0.53.0
   Apache-2.0 adapter; see [`docs/EXL3-PORT.md`](docs/EXL3-PORT.md)).
2. **Model:** DeepSeek V4.1 Flash 1214 — 40 layers, 5120 embedding, 384 routed
   experts per layer (all preserved; 6 routed + 1 shared per token), 64
   attention heads / 1 KV head, 1,048,576-token context, 129,280 vocabulary.
3. **Engram:** 2 layers (1 and 14), 4-gram, 768,022,850 rows × 144 B, IQ4_NL,
   103.00 GiB; rows stream from the SSD through a persistent worker pool, a
   256 MiB host row cache and POSIX read-ahead.
4. **Streaming experts:** all 384 experts/layer live on NVMe; a bounded
   device-page cache (~88–90 GiB allocated on the lab host) is seeded by the
   built-in ranking blended with the persisted routing-hotness sidecar, with
   16-worker O_DIRECT burst reads, sub-expert gate/up/down waves and
   deterministic/router-predicted lookahead.
5. **Prefill:** `DS41_WIDE_SPLIT=1` keeps attention/Engram/score scratch at the
   2048-row narrow batch and runs row slices while the group-wide streams and
   exact slot-ordered MoE buffers map up to `DS41_WIDE_PREFILL_ROWS=9216`
   rows; the aliased wide layout uses **2,126 MiB** transient scratch
   (0.297 MiB/extra row), released after the prompt with zero cache releases.
6. **Decode/speculation:** DSpark (MRE IQ2_XXS padded, 3.98 GiB resident) with
   adaptive width from learned confidence, top1–top2 margin, expert-cache
   residency and measured verify cost; greedy outputs are byte-identical with
   speculation on/off. Greedy prompt-lookup shadow views (JSON-escaped,
   `+`-prefixed and space-prefixed prompt re-tokenizations, 12-token minimum)
   verify point-mass proposals on the existing 16-row path.
7. **State/caching:** component prompt cache (1 GiB RAM / 32 GiB disk budget),
   request-scoped LoRA, and a fingerprint-keyed `<first-shard>.expert-hotness`
   sidecar saved on graceful stop and blended into the next seed
   (`DS41_EXPERT_HOTNESS=0` disables; an explicit path overrides).
8. **Memory:** device pages on gfx1151 (explicit cache budget, non-swappable)
   with managed fallback; see `docs/MEMORY-BUDGET.md`, `STRIX-HALO.md` and the
   session reports under `docs/` for the measured layout.
9. **Opt-in EXL3 routed-expert lane (`flash-exl3`):** replaces only the routed
   expert tensors with the Mia 1.55 bpw `mul1` EXL3 sidecar (40 layers × 384
   experts, adaptive K ∈ {1, 1.5, 2, 2.5}, 98.72 GiB in 15,360 4 KiB-aligned
   records) while keeping the GGUF dense/shared/router/head, embedded IQ4_NL
   Engram, DSpark and vision. Variable-record expert streaming, single-row
   decode, multi-row verify (cap 6/8), grouped WMMA prefill, FP32 and optional
   BF16 epilogue toggle are wired behind `--exl3-expert-sidecar` /
   `EXL3_EXPERT_SIDECAR` / `--profile flash-exl3`; no TP2, tails or trace.
   Held-out 32-doc / 8,192-transition panel: NLL 0.76145 / PPL 2.141 vs
   IQ2_XXS 0.77617 / 2.173 (preliminary: 1.16 document-preserving block SE; document bootstrap 95% CI includes zero);
   warm DSpark decode 55.53 / 30.98 / 48.35 tok/s code/prose/reasoning (cache
   budgets differed between lanes); cold 16K fresh prefill 1,295 tok/s. See
   [`docs/EXL3-PORT.md`](docs/EXL3-PORT.md) §15–16 and
   [`reports/0029-exl3-session9-evaluation.md`](reports/0029-exl3-session9-evaluation.md).

---

## 5. Reproducible greedy benchmarks (frozen 2026-12-22)

All headline numbers below are **greedy** (`temperature: 0`, `top_p: 1.0`),
thinking disabled, fixed prompts in `benchmarks/campaign.py`, **128 generated
tokens**, two warm-up requests discarded, six measured runs per decode workload
(median with min–max), warm expert cache with the fixed hotness snapshot. The
protocol and reproduction commands are below; the eight frozen raw records
with full provenance are tracked in `benchmarks/data/` (Session 1–13
exploratory optimization records remain archived locally and are not tracked).

Provenance: the frozen suite was measured on the Session 14 clean build,
binary SHA-256 `fa06c444736f1df9a7754472fa5ef8491036d1a7ae2cc04e00961ffb62b01d87`
(14 patches). The Session 15 release rebuild of the same 14-patch source is
`9298d82045dd119f9048e3c0a68c2bfac4fdfe2fefe4f87002fd4641095ee730`; its release
smoke matrix reproduced the same greedy output hashes. Gufo `0.43.0-deepriver`
at upstream commit
`b4ffa663343bc76d565d554a91a4985e8fe005e7`, model revision
`253fc5128d161f8824a2f3a52f7335dfdf71685f`, server on `127.0.0.1:13305`,
config in §3, hotness snapshot SHA-256
`1893020f8cd67a98e82dd14c5ccd661a017b7bcd570170b8111fa50c3ed2cbe0`.
`DEEPRIVER_CONSTRUCT` was enabled (optional lab working-protocol block adds ~393
prompt tokens; actual prompt-token counts are shown below).

### 5.1 Warm greedy decode

| Workload | Median tok/s | Min–max tok/s | Acceptance (median) | Median TTFT | Cold first request |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | **51.62** | 49.81–51.76 | 88.0% | 1.9 ms | 37.96 tok/s |
| prose | **31.60** | 31.17–31.81 | 68.4% | 2.0 ms | 25.70 tok/s |
| reasoning | **44.23** | 42.50–44.98 | 84.1% | 2.2 ms | 35.90 tok/s |

Warm TTFT is small because the repeated fixed prompt is restored from the
component prompt cache (`cached_tokens = 430 / 415 / 431`; cold-first TTFT is
112–121 ms). The "cold first request" column is the first warm-up request of
each workload and is reported separately; it is not the median. Every measured
run produced the same greedy text hashes (`99f7730d509e…` code,
`d9f6289a5834…` prose, `44428c7eb02c…` reasoning).

### 5.2 Fresh prefill (fixed token lengths; cold vs warm separated)

Unique UUID-prefixed prompts, `cache_prompt: false`, one output token; all runs
report `cached_tokens = 0`.

| Phase / requested content tokens | Actual prompt tokens | TTFT | Prefill tok/s |
| --- | ---: | ---: | ---: |
| **Cold first request after `/ready`** — 8,192 | 8,563 | 6.853 s | **1,249.44** |
| Warm fresh — 4,096 | 4,490 | 3.828 s | **1,172.94** |
| Warm fresh — 8,192 | 8,557 | 6.451 s | **1,326.37** |
| Warm fresh — 16,384 | 16,701 | 10.719 s | **1,558.01** |
| Warm fresh — 32,768 | 32,982 | 20.690 s | **1,594.13** |

The cold-first row is the first request immediately after a fresh server start
(restart 1); the warm rows were measured on a separate start (restart 2) after
the decode suite had settled the cache. One request per size; fresh prefill is
SSD-bound when expert reads miss (DR-16). Wide-prefill maps were 0.85–2.23 GB
with `released_bytes=0` and zero expert-cache release events.

### 5.3 Prompt cache and agent protocol probes

| Probe | Result |
| --- | --- |
| Prompt cache (`repeat-4k`) | 4,518 / 4,518 warm cached tokens, 0 prefill tokens (cold prefilled 4,518) |
| 4-turn growing agent chat | 1,998 prompt tokens total, 143 generated tokens, 7.95 s = **17.98 tok/s** overall; per-turn decode 27.34 / 30.07 / 24.13 / 23.03 tok/s; cached 0 / 450 / 510 / 562 |

### 5.4 Load, seed and memory

| Metric | Value |
| --- | ---: |
| `load_completed` elapsed (frozen restart 2) | **16.62 s** |
| Expert seed | 11,234 of 11,254 experts from 88.60 GiB in 14.25 s (`map=1.05 s`, `read=13.20 s`) |
| Expert cache allocated / final route stats | 88.79 GiB; 98.9% route hits, 1.45 MiB read/token, 1.62 ms host wait/token |
| Host `MemAvailable` at load / after suite | 11,135 MiB / ~11.2 GiB |
| GTT device used / total | 105,152 MiB / 119,883 MiB (~14.7 GiB free) |
| GPU DPM | `auto` |

### 5.5 Fresh-install smoke without hotness sidecar vs with sidecar

With the default sidecar absent (fresh install / built-in V4.1 ranking), first
greedy requests immediately after `/ready` decoded at code **44.20**, prose
**28.45**, reasoning **38.85** tok/s against warm medians (3 measured runs,
cache_prompt false) **53.18 / 32.10 / 45.11** tok/s — first requests at
**83.1% / 88.6% / 86.1%** of warm (DR-01 behaviour without a seed). A graceful
stop wrote a 112,379-byte sidecar (SHA-256 `4e9671bc9971…`). On restart with
that sidecar, the first requests measured **50.50 / 31.47 / 42.64** tok/s =
**95.0% / 98.1% / 94.5%** of the fresh warm medians (97.8% / 99.6% / 96.4% of
the frozen warm medians), with byte-identical greedy output. The production lab
sidecar is kept separately and is the source of the fixed frozen snapshot
above. The Session 15 release-build smoke repeated this matrix on the new clean
build: fresh-install first requests 44.87 / 29.26 / 40.20 tok/s against warm
medians 54.06 / 32.75 / 46.45 (83.0% / 89.3% / 86.5%); restart with the saved
sidecar 50.97 / 32.63 / 43.45 tok/s (94.3% / 99.6% / 93.5% of fresh warm,
98.7% / 103.3% / 98.2% of the frozen medians), identical greedy hashes.
`/health`, `/ready`, `/v1/models`, `/slots`, a greedy chat request, prompt-cache
restore (2,506/2,506 warm cached tokens, 0 prefilled), one sampled request and a
live `flash-uncensored` LoRA profile request (`/lora-adapters` + HTTP 200) all
passed; the final state is ready via the `deepriver-run flash` launcher path.

### 5.6 Reproducing the frozen suite

Start the server with the configuration in §3, then:

```bash
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model ds-v4.1-flash-1214 --tag s14-frozen-decode --phase decode \
  --repeats 6 --warmup 2 --decode-tokens 128
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model ds-v4.1-flash-1214 --tag s14-frozen-prefill --phase prefill \
  --prompt-tokens 4096,8192,16384,32768
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model ds-v4.1-flash-1214 --tag s14-frozen-cache --phase cache
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model ds-v4.1-flash-1214 --tag s14-frozen-agent --phase agent --agent-turns 4
```

The eight Session 14 frozen raw records (decode, prefill, cache, agent,
cold-first, fresh-install and sidecar-restart probes, summary) are tracked in
`benchmarks/data/` and indexed in `benchmarks/data/index.csv`; the Session 14
report is [`docs/2026-12-22-deepriver-session14-readme-benchmarks.md`](docs/2026-12-22-deepriver-session14-readme-benchmarks.md).

Numbers move run to run with draft acceptance and cache warmth (DR-15); compare
medians from the same protocol and do not read a small single-run difference as
an effect. The fresh-install smoke above is the expected first-run DR-01
behaviour; the persisted sidecar is what keeps later restarts near warm.

---

## 6. Sampled decoding (secondary, not a headline benchmark)

Requests with `temperature > 0` are supported, but sampled decoding under
speculation is **not proven distributionally equivalent** to serial decoding
(DR-02; the RNG streams differ and no equivalence test has been run). Sampled
throughput is not run-to-run reproducible in the way the greedy protocol above
is, so **no sampled throughput number is published as a headline here**. If you
need reproducible output, use `temperature: 0`. See
[`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) DR-02.

---

## 7. Known limitations

Concise summary; details, measurements and workarounds are in
[`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md).

| ID | Limitation | Workaround / status |
| --- | --- | --- |
| DR-01 | First requests after a process start run below steady state until the cache settles | Mitigated by the persisted hotness sidecar; measured 83–89% of warm on a fresh install without it and 95–98% after a sidecar restart on 2026-12-22 |
| DR-02 | Sampled decoding under speculation is not proven distributionally equivalent | Use `temperature: 0` for reproducible results; open by design |
| DR-03 | Vision verified with one synthetic 64×64 image only | Treat image understanding quality as unvalidated; `VISION_ENABLED=0` frees ~1.41 GiB |
| DR-04 | One session; no multi-client batching | Serialize clients; raising `--sessions` costs KV/planner budget per session |
| DR-06 | Tight host headroom (`maximum` profile reserves 4 GiB; wide prefill maps transient scratch) | Use `MEMORY_PROFILE=performance\|balanced\|safe`, close other GPU/heavy work, keep desktop idle inhibited during long runs |
| DR-07 | DSpark can be weak or slower on low-acceptance prose | Adaptive depth reduces the cost; disable with `DSPARK_ENABLED=0` for prose-only workloads if needed |
| DR-10 | Wide prefill maps transient scratch (bounded aliased layout cap 9216 rows ≈ 2.08 GiB) | Lower `DS41_WIDE_PREFILL_ROWS` for tighter host memory; `DS41_WIDE_SPLIT=0` falls back to the old 4096-row layout |
| DR-11 | Sustained prefill derates after ~4.5 minutes (~140→119 W, ~2.66→2.53 GHz; no edge thermal throttle) | Prefer DPM `auto`; inhibit sleep/idle and keep the desktop idle during long loops |
| DR-16 | Prefill of a long new prompt is SSD-bound (~15 MiB of expert reads per token when cold) | Warm cache/wide prefill help; the remaining limit is the per-token read volume, not compute |
| DR-18 | Opt-in EXL3 lane is routed-experts only with a narrow quality win and ~14–16% slower prefill | Use `flash-exl3` only as an explicit quality option (§8.1); keep sidecar unset for the unchanged default lane |

Also noted in `KNOWN_ISSUES.md`: decode throughput varies run to run with
cache warmth and acceptance (DR-15), disk prompt cache writes ~12 MB per short
request (DR-05), and long-context retrieval is single-fact validated only
through 260K in the upstream record (DR-08).

---

## 8. Non-default profiles

`flash` (embedded IQ4_NL Engram, no adapter) is the supported default target
profile and the one covered by the headline frozen benchmarks. `flash-exl3` is
the validated **opt-in** EXL3 routed-expert lane on the same backbone and host;
other profiles exist in the launcher/profile table from upstream:

| Profile(s) | Status in this release |
| --- | --- |
| `flash`, `flash-uncensored` | `flash` is the supported default; uncensored uses the optional AtomicChat rank-1 LoRA adapter (request-scoped LoRA runtime test passes; not benchmarked as a headline profile) |
| `flash-exl3` | **Opt-in** EXL3 routed-expert lane: same GGUF dense/shared/router/head/embedded IQ4_NL Engram/DSpark/vision, routed experts from the Mia 1.55 bpw EXL3 sidecar. Requires `EXL3_EXPERT_SIDECAR` or `--exl3-expert-sidecar`; default `flash` lane is unchanged when unset. See §8.1 and [`docs/EXL3-PORT.md`](docs/EXL3-PORT.md) §16 |
| `high`, `high-uncensored` | External MXFP8 Engram table required; lab/upstream-validated only, **not** part of the frozen benchmark or target validation here |
| `native`, `native-256k`, `native-1m` (+ uncensored) | Upstream Native lossless MXFP4/MXFP8 profile requiring a separate native checkpoint; **not validated or released** in this project's 128 GB IQ2_XXS target |
| `turbo` | Upstream **experimental** quantized candidate requiring its own checkpoint; **not supported** in this release |

### 8.1 EXL3 opt-in lane (`flash-exl3`)

The lane reuses the same pinned IQ2_XXS GGUF dense/shared/router/head tensors,
embedded IQ4_NL Engram, MRE IQ2_XXS padded DSpark and BF16 vision, and replaces
the 40 × 384 routed experts with the Mia EXL3 `mul1` sidecar (98.72 GiB,
15,360 records, 10 size classes). The sidecar is built offline from the Mia
source pack; weights are not distributed here:

```bash
python3 tools/build_dsv41_expert_sidecar.py \
  --root /path/to/mia-1214-exl3-pack --out /path/to/mia-exl3-expert-sidecar --layers 40
python3 tools/verify_exl3_sidecar.py --sidecar /path/to/mia-exl3-expert-sidecar --root /path/to/mia-1214-exl3-pack
```

Selection is explicit: `--profile flash-exl3`, `--exl3-expert-sidecar PATH`,
`EXTRA_ARGS="--exl3-expert-sidecar PATH"`, or `EXL3_EXPERT_SIDECAR` in the
local overlay/environment (precedence CLI/EXTRA/flag over config/env; named
non-EXL3 profiles stay on GGUF unless the sidecar flag is explicit; native/Turbo
backbones reject it). The `flash-exl3` profile fails closed if no readable
sidecar manifest is configured.

Memory impact (measured planner): the 98.72 GiB record set replaces the
123.00 GiB routed experts, plus EXL3 chunk scratch (2.585 GiB split-wide at the
default 9216-row chunk; 0.574 GiB at 2048), 1 GiB serving headroom (3 GiB
non-serving reserve), and a 512 MiB wide-prefill margin; earlier validation
resolved to an ~86–88 GiB expert cache, while the S9b matched-cache run's
preflight on the final binary/context allowed 84.0 GiB host room and used an
explicit 80.00 GiB cap for both lanes. See `docs/MEMORY-BUDGET.md` §2.2.

Known limits: routed experts only (no EXL3 dense/MTP/head; no `.bias`
support), no TP2/tails/routing trace, no sub-expert overlap, quality win is
narrow and preliminary (1.16 block SE; document bootstrap 95% CI includes zero; wiki-domain and
low-K-token regressions). Historical S9 speed lanes used unmatched cache
budgets; the S9b matched-cache paired rerun at 80.00 GiB explicit cache on both
lanes measured EXL3 5.2–9.7% slower DSpark-on decode, 8.3–9.4% slower
DSpark-off decode and 10.6–23.9% slower fresh prefill than IQ2_XXS (16K cold
1,226.96 / warm 1,330.41 tok/s, still >2.4× the 500 tok/s gate), and noted
non-deterministic EXL3 DSpark-on prose hashes (4 across 6 measured runs).
Frozen S9 results remain: held-out NLL/PPL 0.76145 / 2.141 vs IQ2_XXS 0.77617
/ 2.173; warm DSpark decode 55.53 / 30.98 / 48.35 tok/s code/prose/reasoning;
cold 16K fresh prefill 1,295 tok/s; greedy "The capital of France is" →
`Paris`; default lane with sidecar unset unchanged. Full details in
[`docs/EXL3-PORT.md`](docs/EXL3-PORT.md) §15–16, §18,
[`reports/0029-exl3-session9-evaluation.md`](reports/0029-exl3-session9-evaluation.md)
and [`reports/0030-exl3-matched-cache-speed.md`](reports/0030-exl3-matched-cache-speed.md).

---

## 9. Patches in this project

`scripts/prepare-source.sh` copies `vendor/gufo` (pinned v0.43.0) to
`build/src` and applies every `patches/*.patch` in order (25 total):

| Patch | Purpose |
| --- | --- |
| `0001-mxfp8-dense-kernels-and-mmx.patch` | MXFP8 dense kernels, indexer and logit-margin support |
| `0002-native-engram-shard-layout-and-store.patch` | Native Engram/shard layout discovery and store identity |
| `0003-streaming-waves-and-wide-prefill.patch` | Sub-expert waves, lookahead, stats/imatrix, 16-worker burst store |
| `0004-dspark-session-and-engram-identity.patch` | DSpark BF16/adaptive depth, Engram identity, lazy vision, wide-prefill policy |
| `0005-deepseek-construct-hook.patch` | Optional `DEEPRIVER_CONSTRUCT` prompt block hook |
| `local-deepriver-perf.patch` | Local performance/telemetry (`DS41_GEMM_STATS`, BF16 tile path, scheduling) |
| `zz-local-deepriver-mia.patch` | Optional lossy top-p pruning controls and `DS41_WIDE_PREFILL_ROWS` cap |
| `zzz-local-deepriver-iq2xs-q3k.patch` | Q3_K routed down-projection kernels and MMQ typed fallback |
| `zzzz-local-deepriver-upstream-v044.patch` | Selected upstream Gufo v0.44.0 fixes (tokenizer pre-tokenization, LDS chunk permutation, GTT budget, ClassLRU/near-miss, chained decode launches/read-ahead) |
| `zzzzz-local-deepriver-strix-device-pages.patch` | Device-page expert cache on gfx1151 with GTT reserve and managed fallback |
| `zzzzzz-local-deepriver-hotness.patch` | Persisted fingerprint-keyed routing-hotness sidecar and blended seed (`DS41_EXPERT_HOTNESS`) |
| `zzzzzzz-local-deepriver-bounded-wide-prefill.patch` | Bounded wide-pass layout (`DS41_WIDE_SPLIT=1`, `DS41_WIDE_PREFILL_ROWS=9216`; 2048-row narrow slices, bit-identical MoE schedule) |
| `zzzzzzzz-local-deepriver-aliased-wide-scratch.patch` | Lifetime-aliased wide tail buffers (`g6/u6/sg/su`, shared-expert `sm` in dead `h` tail); 2,126 MiB transient scratch, 0.297 MiB/extra row |
| `zzzzzzzzz-local-deepriver-shadow-lookup.patch` | Greedy prompt-lookup JSON-escaped/`+`/space-prefixed shadow views on the 16-row verify path; sampled paths untouched (`DS41_LOOKUP_SHADOWS=0` disables) |
| `zzzzzzzzzz-local-deepriver-review-fixes.patch` | Review fixes: wide replay temp buffer, Engram ticket drain, skipped-string bound, consistent Engram type allowlists, construct/hotness cache identity, MXFP8 scale conversion, GEMM stats validation, adaptive-draft baseline scaling |
| `zzzzzzzzzzz-local-deepriver-exl3-format.patch` | EXL3 mul1 format oracle: host/device-safe constants, width codes, lane-window/state extraction, host WHT128/matvec reference, FP32/BF16 and split-K/dispatch oracles |
| `zzzzzzzzzzzz-local-deepriver-exl3-manifest.patch` | Pure-host sidecar v3 manifest validator (`runtime/exl3_manifest.*`), pinned Mia checkpoint fingerprint/optional `sidecar_id`, record descriptors (`w1`→Gate, `w3`→Up, `w2`→Down) |
| `zzzzzzzzzzzzz-local-deepriver-exl3-store.patch` | Gufo variable-record `expert_stream::Store` mode, EXL3 wrapper/descriptor table, `--exl3-expert-sidecar`/`DS41_EXL3_SIDECAR` plumbing, headroom |
| `zzzzzzzzzzzzzz-local-deepriver-exl3-kernels.patch` | EXL3 device helpers (`exl3_common.h`) and decode/verify/multi-row kernels (`ds41_exl3_moe.hip.cpp`) with explicit FP32/BF16 epilogues and GPU parity test |
| `zzzzzzzzzzzzzzz-local-deepriver-exl3-moe.patch` | `exl3_moe()` decode/verify/prefill fallback wiring in `v41_decode.cpp`, EXL3 FFN scratch, fused SwiGLU/verify and multi-row paths |
| `zzzzzzzzzzzzzzzz-local-deepriver-exl3-prefill.patch` | Grouped WMMA EXL3 prefill (`ds41_exl3_routed.hip.cpp`): route grouping, pack up/down, route project, mixed-K tile heights 32/128, chunk task/order scratch |
| `zzzzzzzzzzzzzzzzz-local-deepriver-exl3-tuning.patch` | EXL3 prefill chunk/height tuning: 9216-row chunk default, split-wide scratch accounting, non-serving reserve update |
| `zzzzzzzzzzzzzzzzzz-local-deepriver-sessions1-8-review-fixes.patch` | EXL3 S1–S8 review fixes: base-checkpoint identity, immutable sidecar generations/`CURRENT`, strict env parsing, split-wide shared-down safety, store/overlap/kernel bounds hardening |
| `zzzzzzzzzzzzzzzzzzzz-local-deepriver-exl3-quality.patch` | EXL3 quality harness: `ds41_load_probe --tokenize-raw --documents/--routes` per-document reset logits/routes and `compare_logits.py --panel` NLL/PPL/KL/top-1/K-slice analysis |

The active manifest stays on the pinned AtomicChat IQ2_XXS + IQ4_NL Engram
checkpoint. The IQ2_XS pack remains on disk in the lab for comparison but is
not active. The EXL3 routed-expert sidecar is an opt-in replacement selected
only through the launcher/profile or sidecar flag/env described in §8.1; see
[`docs/EXL3-PORT.md`](docs/EXL3-PORT.md) for the full S1–S10 record.

---

## 10. Validation run (Session 10 / v0.7.0 release, clean tree)

- `scripts/prepare-source.sh`: 24 patches applied with no rejects to pinned
  `vendor/gufo` (`b4ffa663…`); `patches/SHA256SUMS` and
  `patches/patched-tree.sha256` verified.
- `BUILD_TESTS=1 JOBS=8 scripts/build.sh`: pass from fresh `build/src` and
  `build/out`; `bin/gufo` SHA-256
  `a21afc3b7094f478daac3c8c5a7b323711ad0fcdbf9fdd8c418fff3f4cd04885`,
  `bin/gufo --version` →
  `gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)`.
- CTest: 22 targets passed in the clean run; `deepseek41flash.exl3_format`
  and `deepseek41flash.text_lora` skipped without local asset env, and both
  were re-run with local assets and passed — real Mia layer-0 host hashes
  `5ebd53835ef2b67f` / `f9637041398eeb1d` / `13497446f115f0d3`.
- Python/tools: `tests/test_tools.py`, `tests/test_exl3_ref.py`,
  `tests/test_exl3_sidecar.py`, `scripts/test-loader.sh` pass;
  `deepseek41flash_text_lora_test` with the real first shard →
  `DeepSeek V4.1 Flash text LoRA: ok`.
- Gates: `scripts/check-static.sh` OK; `scripts/check-publication.sh` OK
  (24 patches, manifests, syntax/JSON, no personal paths/artefacts; the
  strengthened `--history` scan still flags pre-existing historical blobs —
  see `docs/KNOWN_ISSUES.md` DR-20).
- S9 frozen EXL3 evaluation (run on clean `049fa68`, same binary; speed lanes
  used different cache budgets — see report): held-out 32-doc /
  8,192-transition panel NLL/PPL 0.76145/2.141 vs IQ2_XXS 0.77617/2.173
  (preliminary; 95% CI includes zero); warm DSpark decode 55.53/30.98/48.35
  tok/s; cold 16K prefill 1,295.3 tok/s; greedy `Paris`; rows 17–63, features
  10/10, LoRA coherent. Record: `reports/0029-exl3-session9-evaluation.md`
  and `docs/EXL3-PORT.md` §15.
- Default lane with sidecar unset: dry-run reports
  `routed experts GGUF (streamed IQ2_XXS)`; frozen default-lane numbers in §5
  remain the release headline (Session 14/15 records).
- Opt-in launcher smoke: `--profile flash-exl3 --exl3-expert-sidecar <sidecar>`
  dry-run resolved the EXL3 budget (88.27 GiB cache = 89.4% of 98.72 GiB);
  live start reached ready (`DeepRiver-V4.1-Flash-EXL3`, 40×384 experts /
  sidecar `59d408df…`, seed 11,501/13,340 experts in 18.54 s, load 24.93 s),
  two greedy requests returned identical `Paris`, `./stop.sh` stopped cleanly.
  The `tools/verify_exl3_sidecar.py` concurrent-generation retry fix makes
  `tests/test_exl3_sidecar.py` pass repeatedly while active-generation tamper
  still fails closed.
- Release published from this tree: tag `v0.7.0`; release notes at
  <https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.7.0>;
  full Session 10 record:
  [`docs/2026-12-23-deepriver-session-s10-exl3-release.md`](docs/2026-12-23-deepriver-session-s10-exl3-release.md).

---

## 10.1 Validation run (v0.7.1 bugfix release, clean tree)

- `scripts/prepare-source.sh`: 25 patches applied with no rejects to pinned
  `vendor/gufo` (`b4ffa663…`); `patches/SHA256SUMS` and
  `patches/patched-tree.sha256` verified.
- `BUILD_TESTS=1 JOBS=8 scripts/build.sh`: pass from fresh `build/src` and
  `build/out`; `bin/gufo` SHA-256
  `d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`,
  version `gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)`;
  `build/BUILD-INFO` now records `binary_sha256` and `binary_version`.
- CTest: clean run 22 passed + 2 asset-gated skipped; re-run with local assets
  passed `exl3_format`, `exl3_manifest`, `exl3_store`, `exl3_moe`,
  `expert_store` and `expert_stream_test`; `text_lora` passed standalone with
  `GUFO_DS41_MODEL=<first shard>`.
- Python/tools: `tests/test_tools.py`, `tests/test_exl3_ref.py`,
  `tests/test_exl3_sidecar.py`, `tests/test_benchmarks.py`,
  `tests/test_reports.py`, `tests/test_quality_tools.py` pass (real Mia layer-0
  assets included); `scripts/test-loader.sh` passes; `scripts/check-static.sh`
  OK.
- Publication: `scripts/check-publication.sh` current-tree gate OK (25 patches,
  manifests, syntax/JSON, no personal paths/artefacts). `--history` now
  correctly flags pre-existing older blobs containing the lab hostname and
  private model roots; see `docs/KNOWN_ISSUES.md` DR-20 (history filter required
  before publishing a mirror).
- Launcher: default dry-run reports GGUF lane; `--profile flash` with both
  `EXL3_EXPERT_SIDECAR` and `DS41_EXL3_SIDECAR` set reports GGUF (suppressed);
  `--profile flash-exl3 --exl3-expert-sidecar <full sidecar>` dry-run reports
  EXL3 sidecar, 2.59 GiB chunk scratch and 86.15 GiB cache (87.3% of 98.72
  GiB records). Real-model `text_lora` load passed.
- S9 quality artifacts re-scored with the corrected validator (panel ID hashes,
  all-row finiteness, document-preserving blocks + tail, explicit overlap
  bin): EXL3 FP32 dNLL −0.01472, block SE 0.01266 (1.16 SE), document SE
  0.01661 / bootstrap 95% CI [−0.04357, +0.01878]; BF16 dNLL −0.00308 block SE
  0.00344; low-K 1,140 / high-K 7,015 / overlap 37. See
  `reports/0029-exl3-session9-evaluation.md`.
- Release record:
  `docs/2026-12-24-deepriver-v0.7.1-review-fixes-release.md`.

---

## 10.2 Validation run (v0.7.2 cleanup update, 2026-12-24)

- History rewrite: `git filter-repo` rewrote all 117 commits and all
  branches/tags with generic host/private-root replacements (same HEAD tree);
  the repository was force-pushed and tracking refs refreshed; the publication
  history scan now excludes the gate script itself (commit `e91c5be`).
  `scripts/check-publication.sh` and `--history` pass; the fork was then
  deleted and recreated as a standalone public repository with no fork parent
  (old GitHub SHAs no longer resolve; DR-20 resolved).
- Sidecar rebuilt with the current builder into a generation layout (`CURRENT`
  + `generations/<id>` hardlinks); identity is unchanged
  (`sidecar_id=59d408df…`, `bin_sha256=2e0b6f91…`,
  `bin_bytes=106,005,135,360`). `tools/verify_exl3_sidecar.py --workers 8`
  passed all 15,360 records and source checkpoint fingerprint/bias scan;
  `DS41_EXL3_VERIFY_BIN=1` live smoke loaded the new sidecar and returned
  `Paris`; default startup keeps whole-bin verification opt-in; the local
  untracked overlay was switched.
- Matched-cache S9b paired rerun (`reports/0030-exl3-matched-cache-speed.md`,
  commit `e91c5be`, unchanged binary): 12 raw campaign records / 130 index
  rows, server-bound `run_manifest` with `provenance_complete=true`, identical
  explicit `--expert-cache-bytes 85899345920` (80.00 GiB) both lanes, summary
  `benchmarks/data/20261224-103114-s9b-summary.json`. EXL3 vs IQ2_XXS:
  −5.2% to −9.7% DSpark-on decode, −8.3% to −9.4% DSpark-off decode, −10.6%
  to −23.9% fresh prefill; still clears speed gates. Consistency tests added
  to `tests/test_reports.py`; docs/known-issues updated; EXL3 DSpark-on prose
  hash non-determinism documented as follow-up.
- Final gates: `scripts/prepare-source.sh`, `scripts/check-static.sh`,
  `scripts/check-publication.sh`, `scripts/check-publication.sh --history`,
  Python suites and `scripts/test-loader.sh` pass; release record:
  `docs/2026-12-24-deepriver-v0.7.2-cleanup-release.md`.
- Standalone repository migration: fork deleted and recreated as
  `DravenRayne/Deepspire-strix-halo` (`isFork=false`, `parent=null`) with all
  sanitized branches/tags and six releases restored; README credits Gufo
  (MIT), BlackRiver DeepRiver Flash Server (MIT) and Crucible (Apache-2.0).

---

## 11. Repository layout

```
config/             server configs, model profiles and pinned model manifest
patches/            base DeepRiver + local project patch series (25 patches)
scripts/            prepare-source, build, validation and helper scripts
tools/              preflight, memory budget, compatibility and analysis tools
bench/              HTTP benchmark harness
benchmarks/         campaign harness, raw records and append-only index.csv
docs/               operator/architecture/validation/benchmarking documentation
vendor/gufo/        pinned Gufo v0.43.0 submodule
build/              generated source tree and build output (ignored)
bin/gufo            installed engine binary (ignored)
STRIX-HALO.md       project-specific patch notes and optimization record
```

## 12. Licensing and weights

Deepspire builds on BlackRiver DeepRiver Flash Server (MIT) and upstream Gufo
(MIT). Engine kernels, model architecture, DSpark drafter, vision tower and
model weights are upstream/third-party work under their own licences; the local
patch series and operational tooling are maintained in this standalone project. The EXL3
routed-expert format oracle and kernels are adapted from Crucible v0.53.0
(Apache-2.0; see `THIRD_PARTY_NOTICES.md` and `docs/EXL3-PORT.md`). Model
weights and the optional EXL3 sidecar are not distributed here — obtain them
from their publishers, verify them against `config/model-manifest.json` /
`docs/EXL3-PORT.md`, and follow their terms.
