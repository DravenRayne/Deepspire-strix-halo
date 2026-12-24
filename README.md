# Deepspire — Strix Halo inference server for DeepSeek V4.1 Flash 1214

Deepspire is a **standalone** Strix Halo inference server project built on three
upstream works — [Gufo](#credits-and-upstream-projects) (MIT), [BlackRiver
DeepRiver Flash Server](#credits-and-upstream-projects) (MIT), and
[Crucible](#credits-and-upstream-projects) (Apache-2.0) — targeting **one model
backbone on one hardware target**: **DeepSeek V4.1 Flash 1214** (pinned
AtomicChat IQ2_XXS backbone + IQ4_NL Engram, MRE IQ2_XXS padded DSpark drafter,
BF16 vision) on a **128 GB unified-memory AMD Strix Halo (`gfx1151`) host**.
Routed experts use the default IQ2_XXS GGUF lane, with an **opt-in EXL3 quality
lane** (`flash-exl3`, Mia 1.55 bpw routed-expert sidecar) on the same
dense/Engram/DSpark weights.

- **What this is:** a single-session, single-user local inference server exposing
  OpenAI- and Anthropic-compatible APIs. It streams all 384 routed experts in all
  40 layers and the 103.00 GiB SSD-backed Engram table through a bounded
  device-page cache, a 1,048,576-token context, adaptive DSpark speculation,
  bounded wide prefill, component prompt cache, request-scoped LoRA, persisted
  routing hotness and greedy prompt-lookup shadow views.
- **What this is not:** multi-user batched serving, a generic ROCm/HIP engine for
  other models/GPUs, or a conversion/quantization tool. Weights are not
  redistributed here; see [Requirements and model acquisition](#2-requirements-and-model-acquisition).
- **Supported target:** `flash` with embedded IQ4_NL Engram on the 128 GB Strix
  Halo host; the validated opt-in lane is `flash-exl3` on the same
  host/backbone. Other profiles are listed in [Non-default profiles](#8-non-default-profiles).

## Credits and upstream projects

Deepspire is maintained as a standalone project and builds on these upstream
projects. Licences, pins and full component inventories are in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and the vendored engine
notices.

| Project | Licence | Contribution | Link |
| --- | --- | --- | --- |
| **Gufo** | MIT | Pinned upstream engine: decoder, HIP kernels, expert streaming, DSpark, prompt cache, scheduler, tokenizer, HTTP server and DeepSeek V4.1 Flash extension (`vendor/gufo`, v0.43.0, commit `b4ffa663343bc76d565d554a91a4985e8fe005e7`) | <https://github.com/gufo-org/gufo> |
| **BlackRiver DeepRiver Flash Server** | MIT | Original server launcher/preflight, benchmark and validation tooling, base patch series, documentation structure and project foundation from which Deepspire diverged | <https://github.com/BlackRiver-AI/DeepRiver-Flash-Server> |
| **Crucible** | Apache-2.0 | EXL3 mul1 format/reference math, sidecar v3 format/builder adaptation and manifest rules, gfx1151 EXL3 device helpers, decode/verify kernels and grouped WMMA prefill pieces (v0.53.0, peeled commit `10260e8024e3aec8eb0b386f51f3f64fc2481694`) | <https://github.com/jaedync/crucible-strix-halo> |

Current state (2026-12-24):

| Item | Value |
| --- | --- |
| Release | **v0.7.2** — cleanup: sanitized history, rebuilt generation-layout EXL3 sidecar, matched-cache S9b paired benchmark; prior: [v0.7.1](https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.7.1) · [v0.7.0](https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.7.0) · [v0.6.2](https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.6.2) · [v0.6.1](https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.6.1) · [v0.6.0](https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.6.0) |
| Engine / patches | Gufo v0.43.0 (`b4ffa663…`) + **25 patches** applied by `scripts/prepare-source.sh` |
| Release binary | `bin/gufo` SHA-256 `d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83` (v0.7.1 clean build; unchanged in v0.7.2) |
| Checkpoint | `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` @ `253fc5128d161f8824a2f3a52f7335dfdf71685f` |
| Default lane | `flash`: IQ2_XXS backbone + embedded IQ4_NL Engram; MRE IQ2_XXS padded DSpark (3.98 GiB resident); BF16 vision (lazy) |
| Opt-in EXL3 lane | `flash-exl3`: same GGUF dense/Engram/DSpark/vision; routed experts from Mia 1.55 bpw EXL3 sidecar (98.72 GiB, 15,360 records) |
| Validation | `scripts/check-static.sh`, `scripts/check-publication.sh`, `--history` pass; full matrix in [`docs/VALIDATION.md`](docs/VALIDATION.md), matched-cache study in [`reports/0030-exl3-matched-cache-speed.md`](reports/0030-exl3-matched-cache-speed.md) |
| Benchmarks | Frozen 2026-12-22 greedy suite in §5; raw records under `benchmarks/data/` and `benchmarks/data/index.csv` |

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
| ROCm | TheRock ROCm SDK for `gfx1151` on the measured host (upstream notes target ROCm 7.15) |
| Build toolchain | CMake, Ninja, ROCm HIP/clang (`hipcc`), Rust/cargo, Python 3, ICU/libwebp headers |
| Engine | `gufo version 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)` |

The GPU has no separate VRAM pool: buffers are carved from unified host memory
through the GTT heap. The `maximum` profile keeps 4 GiB host headroom and 2 GiB
GTT reserve; see [`docs/MEMORY-BUDGET.md`](docs/MEMORY-BUDGET.md) and
[`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md).

---

## 2. Requirements and model acquisition

### 2.1 Host and software

- x86-64 AMD unified-memory APU/GPU with `gfx1151`, ≥ 128 GB unified memory,
  and an NVMe drive with room for the ~232 GiB checkpoint plus optional Engram
  table, drafter, vision projector, 98.72 GiB EXL3 sidecar and build/cache state.
- Linux with the `amdgpu` GTT accounting files, ROCm/HIP SDK with `hipcc`, CMake,
  Ninja, `rsync`, `patch`, `pkg-config`, Rust/cargo and Python 3.
  `scripts/bootstrap-deps.sh` can stage missing ICU/libwebp headers without sudo;
  see [`docs/INSTALLATION.md`](docs/INSTALLATION.md).
- No model weights are in this repository. Pinned files, sizes and hashes are in
  `config/model-manifest.json`.

### 2.2 Pinned files

| Role | File / source | Size |
| --- | --- | ---: |
| Backbone + embedded Engram | `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` @ `253fc5128d161f8824a2f3a52f7335dfdf71685f`, `IQ2_XXS/...-00001..00007-of-00007.gguf` | 248,991,542,784 B (231.9 GiB; 7 shards) |
| Optional external Engram (`high` profile) | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` MXFP8 table | 202,758,032,592 B |
| DSpark drafter | `DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.padded.gguf` | 8,506,279,680 B (3.98 GiB resident) |
| Vision projector | `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` | 972,208,064 B (927 MiB, lazy upload) |
| LoRA adapter (optional) | AtomicChat rank-1 uncensored adapter | ~459.7 MB |
| Optional EXL3 routed-expert sidecar (`flash-exl3`) | built from `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` @ `79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0` routed shards via `tools/build_dsv41_expert_sidecar.py` | 106,005,135,360 B (98.72 GiB; 15,360 records) |

```bash
python3 -m venv ~/.venvs/hf && . ~/.venvs/hf/bin/activate
pip install -U "huggingface_hub[cli]"
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
  --revision 253fc5128d161f8824a2f3a52f7335dfdf71685f \
  --local-dir /models/deepseek-v4.1-flash-1214
```

Keep the publisher's licence/terms for the weights, drafter, vision projector
and Engram table; they are not covered by this repository's MIT licence. Verify
sizes and hashes with `tools/preflight.py` / `tools/model_compat_check.py`.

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
# build/verify a sidecar from the Mia EXL3 pack; see docs/EXL3-PORT.md §16
python3 tools/build_dsv41_expert_sidecar.py \
  --root /path/to/mia-1214-exl3-pack --out /path/to/mia-exl3-expert-sidecar --layers 40
python3 tools/verify_exl3_sidecar.py \
  --sidecar /path/to/mia-exl3-expert-sidecar --root /path/to/mia-1214-exl3-pack

EXL3_EXPERT_SIDECAR=/path/to/mia-exl3-expert-sidecar \
  ./start.sh --profile flash-exl3 --yes --wait
# or without the profile:
./start.sh --exl3-expert-sidecar /path/to/mia-exl3-expert-sidecar --dry-run
```

Health and one greedy request (the lab overlay uses port `13305`; the tracked
default is `8091`):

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

`config/deepriver.local.env` (untracked) holds machine-specific model paths,
port/model id and lab runtime switches such as `MEMORY_PROFILE=maximum`,
`CACHE_RAM_BYTES=1073741824`, `DS41_WIDE_SPLIT=1`,
`DS41_WIDE_PREFILL_ROWS=9216`, `DS41_DS_EXPERT_TOPP=0.60`,
`DS41_DS_EXPERT_MIN_K=2` and the EXL3 sidecar path. See
`config/deepriver.local.env.example` and [`docs/OPERATIONS.md`](docs/OPERATIONS.md)
for every switch. `start.sh` and direct `bin/gufo serve llm` invocations use
the same engine.

---

## 4. Architecture summary

1. **Engine:** pinned Gufo v0.43.0 plus the 25-patch project series in
   `patches/`; local changes cover streaming/cache/wide-prefill/speculation
   policy, tooling and the opt-in EXL3 lane (see [`docs/EXL3-PORT.md`](docs/EXL3-PORT.md)).
2. **Model:** DeepSeek V4.1 Flash 1214 — 40 layers, 5120 embedding, 384 routed
   experts per layer (all preserved; 6 routed + 1 shared per token), 64
   attention heads / 1 KV head, 1,048,576-token context, 129,280 vocabulary.
3. **Engram:** 2 layers (1 and 14), 4-gram, 768,022,850 rows × 144 B, IQ4_NL,
   103.00 GiB; rows stream from SSD through a worker pool, 256 MiB host row
   cache and POSIX read-ahead.
4. **Streaming experts:** all 384 experts/layer live on NVMe; a bounded
   device-page cache (~88–90 GiB allocated on the lab host) is seeded by the
   built-in ranking blended with the persisted routing-hotness sidecar, using
   16-worker O_DIRECT burst reads, sub-expert waves and router-predicted lookahead.
5. **Prefill:** `DS41_WIDE_SPLIT=1` keeps attention/Engram/score scratch at the
   2048-row narrow batch while group-wide streams and exact MoE buffers map up
   to `DS41_WIDE_PREFILL_ROWS=9216` rows; aliased wide scratch uses **2,126 MiB**
   transient memory (0.297 MiB/extra row), released with zero cache releases.
6. **Decode/speculation:** DSpark (3.98 GiB resident) with adaptive draft width;
   greedy output is byte-identical with speculation on/off. Greedy prompt-lookup
   shadow views verify point-mass proposals on the 16-row verify path
   (`DS41_LOOKUP_SHADOWS=0` disables).
7. **State/caching:** component prompt cache (1 GiB RAM / 32 GiB disk budget),
   request-scoped LoRA, and a fingerprint-keyed
   `<first-shard>.expert-hotness` sidecar saved on graceful stop and blended
   into the next seed (`DS41_EXPERT_HOTNESS=0` disables).
8. **Memory:** device pages on gfx1151 (explicit cache budget, non-swappable)
   with managed fallback; details in [`docs/MEMORY-BUDGET.md`](docs/MEMORY-BUDGET.md).
9. **Opt-in EXL3 lane:** replaces only routed-expert tensors with the Mia 1.55
   bpw `mul1` sidecar (40×384 experts, adaptive K ∈ {1, 1.5, 2, 2.5}, 98.72 GiB
   in 15,360 4 KiB-aligned records) while keeping GGUF dense/shared/router/head,
   embedded Engram, DSpark and vision. See §8.1.

---

## 5. Reproducible greedy benchmarks (frozen 2026-12-22)

All headline numbers are **greedy** (`temperature: 0`, `top_p: 1.0`), thinking
disabled, fixed prompts in `benchmarks/campaign.py`, **128 generated tokens**,
2 warm-up + 6 measured decode runs (median with min–max), and unique
UUID-prefixed prefill prompts with `cache_prompt: false`. Full protocol,
environment and reproduction notes are in
[`docs/BENCHMARKING.md`](docs/BENCHMARKING.md) §0; raw records are in
`benchmarks/data/` (indexed in `benchmarks/data/index.csv`).

Provenance: Session 14 clean build binary SHA-256
`fa06c444736f1df9a7754472fa5ef8491036d1a7ae2cc04e00961ffb62b01d87`
(14 patches); Session 15 release rebuild
`9298d82045dd119f9048e3c0a68c2bfac4fdfe2fefe4f87002fd4641095ee730` reproduced
the same greedy hashes. Gufo `b4ffa663…`, model revision
`253fc5128d161f8824a2f3a52f7335dfdf71685f`, server `127.0.0.1:13305`, hotness
snapshot `1893020f8cd67a98e82dd14c5ccd661a017b7bcd570170b8111fa50c3ed2cbe0`.
`DEEPRIVER_CONSTRUCT` was enabled in the frozen lab run (~393 prompt tokens).

### 5.1 Warm greedy decode

| Workload | Median tok/s | Min–max tok/s | Acceptance | Median TTFT | Cold first request |
| --- | ---: | ---: | ---: | ---: | ---: |
| code | **51.62** | 49.81–51.76 | 88.0% | 1.9 ms | 37.96 tok/s |
| prose | **31.60** | 31.17–31.81 | 68.4% | 2.0 ms | 25.70 tok/s |
| reasoning | **44.23** | 42.50–44.98 | 84.1% | 2.2 ms | 35.90 tok/s |

Warm TTFT reflects component prompt-cache restore (`cached_tokens = 430 / 415 /
431`; cold-first TTFT 112–121 ms). Every measured run produced the same greedy
text hashes (`99f7730d509e…` code, `d9f6289a5834…` prose, `44428c7eb02c…`
reasoning).

### 5.2 Fresh prefill (unique UUID prompt, `cached_tokens=0`)

| Phase / requested content tokens | Actual prompt tokens | TTFT | Prefill tok/s |
| --- | ---: | ---: | ---: |
| **Cold first request after `/ready`** — 8,192 | 8,563 | 6.853 s | **1,249.44** |
| Warm fresh — 4,096 | 4,490 | 3.828 s | **1,172.94** |
| Warm fresh — 8,192 | 8,557 | 6.451 s | **1,326.37** |
| Warm fresh — 16,384 | 16,701 | 10.719 s | **1,558.01** |
| Warm fresh — 32,768 | 32,982 | 20.690 s | **1,594.13** |

Wide-prefill maps were 0.85–2.23 GB with `released_bytes=0` and zero cache
releases. Fresh prefill is SSD-bound when expert reads miss (DR-16).

### 5.3 Load, seed, cache and probes

| Metric | Result |
| --- | --- |
| Load/seed | `load_completed` 16.62 s; 11,234 / 11,254 experts from 88.60 GiB in 14.25 s (`map=1.05 s`, `read=13.20 s`); 88.79 GiB allocated; 98.9% route hits, 1.45 MiB read/token, 1.62 ms host wait/token |
| Memory | Host `MemAvailable` 11,135 MiB at load, ~11.2 GiB after suite; GTT used 105,152 / 119,883 MiB; GPU DPM `auto` |
| Prompt cache (`repeat-4k`) | 4,518 / 4,518 warm cached tokens, 0 prefilled (cold prefilled 4,518) |
| 4-turn agent | 1,998 prompt / 143 generated tokens in 7.95 s = **17.98 tok/s** overall; per-turn decode 27.34 / 30.07 / 24.13 / 23.03 tok/s |
| Fresh-install vs sidecar restart | Session 14 first requests without hotness sidecar: 44.20 / 28.45 / 38.85 tok/s = 83.1 / 88.6 / 86.1% of warm; restart with saved sidecar: 50.50 / 31.47 / 42.64 tok/s = 95.0 / 98.1 / 94.5% of fresh warm, byte-identical hashes. Session 15 rebuild repeated: 83.0 / 89.3 / 86.5% and 94.3 / 99.6 / 93.5% |

### 5.4 Reproducing the frozen suite

Start the server with the configuration in §3 and the environment in
`docs/BENCHMARKING.md` §0, then run:

```bash
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model ds-v4.1-flash-1214 --tag s14-frozen-decode --phase decode --repeats 6 --warmup 2
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model ds-v4.1-flash-1214 --tag s14-frozen-prefill --phase prefill --prompt-tokens 4096,8192,16384,32768
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model ds-v4.1-flash-1214 --tag s14-frozen-cache --phase cache
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model ds-v4.1-flash-1214 --tag s14-frozen-agent --phase agent --agent-turns 4
```

The eight Session 14 frozen records (decode, prefill, cache, agent, cold-first,
fresh-install/restart probes, summary) are tracked under `benchmarks/data/`;
the Session 14 report is
[`docs/2026-12-22-deepriver-session14-readme-benchmarks.md`](docs/2026-12-22-deepriver-session14-readme-benchmarks.md).
Numbers move with draft acceptance and cache warmth (DR-15); compare medians
from the same protocol. The fresh-install behavior and sidecar restart result
are expected DR-01 behavior.

---

## 6. Sampled decoding (secondary, not a headline benchmark)

Requests with `temperature > 0` are supported, but sampled decoding under
speculation is **not proven distributionally equivalent** to serial decoding
(DR-02; RNG streams differ and no equivalence test has been run). Sampled
throughput is not run-to-run reproducible like the greedy protocol above, so no
sampled throughput is published as a headline number. Use `temperature: 0` for
reproducible output. See [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md) DR-02.

---

## 7. Known limitations

Concise summary; details, measurements and workarounds are in
[`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md).

| ID | Limitation | Workaround / status |
| --- | --- | --- |
| DR-01 | First requests after a process start run below steady state until the cache settles | Mitigated by the persisted hotness sidecar: 83–89% of warm on fresh install without it, 95–98% after sidecar restart |
| DR-02 | Sampled decoding under speculation is not proven distributionally equivalent | Use `temperature: 0` for reproducible results |
| DR-03 | Vision verified with one synthetic 64×64 image only | Treat image-understanding quality as unvalidated; `VISION_ENABLED=0` frees ~1.41 GiB |
| DR-04 | One session; no multi-client batching | Serialize clients; more sessions cost KV/planner budget per session |
| DR-06 | Tight host headroom (`maximum` reserves 4 GiB; wide prefill maps transient scratch) | Use `MEMORY_PROFILE=performance\|balanced\|safe`; close other GPU/heavy work |
| DR-07 | DSpark can be weak or slower on low-acceptance prose | Adaptive depth reduces cost; `DSPARK_ENABLED=0` for prose-only workloads if needed |
| DR-10 | Wide prefill maps transient scratch (bounded aliased layout cap 9216 rows ≈ 2.08 GiB) | Lower `DS41_WIDE_PREFILL_ROWS`; `DS41_WIDE_SPLIT=0` uses the old 4096-row layout |
| DR-11 | Sustained prefill derates after ~4.5 min (~140→119 W, ~2.66→2.53 GHz; no edge throttle) | Prefer DPM `auto`; inhibit sleep/idle during long loops |
| DR-16 | Long new-prompt prefill is SSD-bound (~15 MiB expert reads/token when cold) | Warm cache/wide prefill help; remaining limit is read volume, not compute |
| DR-18 | Opt-in EXL3 lane is routed-experts only; quality win narrow/preliminary; S9b matched-cache run: 5.2–9.7% slower DSpark decode, 8.3–9.4% DSpark-off decode, 10.6–23.9% slower prefill | Use `flash-exl3` only as explicit quality option (§8.1); keep sidecar unset for default lane |

Also in `KNOWN_ISSUES.md`: decode variance (DR-15), disk prompt-cache writes
(DR-05), single-fact long-context validation (DR-08), GPU/EXL3 tests local-only
(DR-19).

---

## 8. Non-default profiles

`flash` (embedded IQ4_NL Engram, no adapter) is the supported default and the
one covered by the frozen benchmarks. `flash-exl3` is the validated opt-in EXL3
lane on the same backbone/host; other launcher profiles come from the base
project:

| Profile(s) | Status in this release |
| --- | --- |
| `flash`, `flash-uncensored` | `flash` is default; uncensored adds the AtomicChat rank-1 LoRA adapter via request-scoped LoRA (tested, not headline-benchmarked) |
| `flash-exl3` | **Opt-in** EXL3 routed-expert lane; requires `EXL3_EXPERT_SIDECAR` or `--exl3-expert-sidecar`; default `flash` unchanged; see §8.1 |
| `high`, `high-uncensored` | External MXFP8 Engram table required; lab/upstream-validated only, not part of target validation here |
| `native`, `native-256k`, `native-1m` (+ uncensored) | Native lossless MXFP4/MXFP8 profile requiring a separate native checkpoint; **not validated or released** for this IQ2_XXS target |
| `turbo` | Experimental quantized candidate requiring its own checkpoint; **not supported** in this release |

### 8.1 EXL3 opt-in lane (`flash-exl3`)

The lane reuses the pinned IQ2_XXS GGUF dense/shared/router/head tensors,
embedded IQ4_NL Engram, padded MRE DSpark and BF16 vision, replacing the 40×384
routed experts with the Mia EXL3 `mul1` sidecar (98.72 GiB, 15,360 records, 10
size classes). Build/verify commands are in §3. Selection is explicit:
`--profile flash-exl3`, `--exl3-expert-sidecar PATH`,
`EXTRA_ARGS="--exl3-expert-sidecar PATH"`, or `EXL3_EXPERT_SIDECAR` (precedence
CLI/EXTRA > config/env > `DS41_EXL3_SIDECAR`; named non-EXL3 profiles stay on
GGUF unless explicitly overridden; native/Turbo reject it). `flash-exl3` fails
closed without a readable sidecar manifest.

The planner accounts for the 98.72 GiB record set, 2.585 GiB split-wide EXL3
chunk scratch at the default 9216-row chunk (0.574 GiB at 2048), 1 GiB serving
headroom (3 GiB non-serving reserve) and 512 MiB wide-prefill margin; earlier
validation resolved ~86–88 GiB cache, while the S9b matched-cache run used an
explicit 80.00 GiB cap for both lanes after 86.81 GiB exceeded that run's
84.0 GiB host room. See [`docs/MEMORY-BUDGET.md`](docs/MEMORY-BUDGET.md) §2.2.

Known limits: routed experts only (no EXL3 dense/MTP/head), no `.bias` support,
no TP2/tails/routing trace/sub-expert overlap; quality win is narrow and
preliminary (held-out panel NLL 0.76145 / PPL 2.141 vs IQ2_XXS 0.77617 / 2.173;
1.16 block SE; document bootstrap 95% CI includes zero; wiki and low-K
regressions). Historical S9 speed lanes used unmatched cache budgets; the S9b
matched-cache paired rerun at 80.00 GiB measured EXL3 5.2–9.7% slower DSpark-on
decode, 8.3–9.4% slower DSpark-off decode and 10.6–23.9% slower fresh prefill
(16K cold 1,226.96 / warm 1,330.41 tok/s, still >2.4× the 500 tok/s gate), and
observed non-deterministic EXL3 DSpark-on prose hashes (4 across 6 measured
runs). The rerun supersedes only the S9 speed-cache caveat, not the quality or
provenance caveats. Greedy capital-of-France smoke returns `Paris`; default lane
with sidecar unset is unchanged. Full detail:
[`docs/EXL3-PORT.md`](docs/EXL3-PORT.md), [`reports/0029-exl3-session9-evaluation.md`](reports/0029-exl3-session9-evaluation.md)
and [`reports/0030-exl3-matched-cache-speed.md`](reports/0030-exl3-matched-cache-speed.md).

---

## 9. Patches and build inputs

`scripts/prepare-source.sh` copies `vendor/gufo` (pinned v0.43.0) to
`build/src` and applies all 25 patches in `patches/`: base DeepRiver patches
`0001`–`0005`, local performance/telemetry, wide-prefill, hotness and
prompt-lookup patches, the EXL3 format/manifest/store/kernels/prefill/quality
series, and the v0.7.1 review-fixes patch. `patches/SHA256SUMS` and
`patches/patched-tree.sha256` pin the complete set. See
[`docs/BUILD.md`](docs/BUILD.md) for the build workflow,
[`STRIX-HALO.md`](STRIX-HALO.md) for local tuning experiments, and
[`docs/EXL3-PORT.md`](docs/EXL3-PORT.md) for the EXL3 record. The active
manifest stays on the pinned AtomicChat IQ2_XXS + IQ4_NL Engram checkpoint;
EXL3 is opt-in only through §8.1.

---

## 10. Validation and release history

Current gates pass: `scripts/check-static.sh`, `scripts/check-publication.sh`
and `scripts/check-publication.sh --history`; the 25 patches apply cleanly to
pinned Gufo and the engine binary is unchanged at
`d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`. Detailed
validation evidence, per-release records and historical results live in
[`docs/VALIDATION.md`](docs/VALIDATION.md),
[`CHANGELOG.md`](CHANGELOG.md), [`docs/KNOWN_ISSUES.md`](docs/KNOWN_ISSUES.md)
and the GitHub releases; the matched-cache EXL3 study is
[`reports/0030-exl3-matched-cache-speed.md`](reports/0030-exl3-matched-cache-speed.md).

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
patch series and operational tooling are maintained in this standalone project.
The EXL3 routed-expert format oracle and kernels are adapted from Crucible
v0.53.0 (Apache-2.0; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and
[`docs/EXL3-PORT.md`](docs/EXL3-PORT.md)). Model weights and the optional EXL3
sidecar are not distributed here — obtain them from their publishers, verify
them against `config/model-manifest.json` / `docs/EXL3-PORT.md`, and follow
their terms.
