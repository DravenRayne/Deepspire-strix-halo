# Deepspire — Strix Halo inference server for DeepSeek V4.1 Flash 1214 (MiaAI EXL3)

Deepspire is a **standalone** Strix Halo inference server project built on three
upstream works — [Gufo](#credits-and-upstream-projects) (MIT), [BlackRiver
DeepRiver Flash Server](#credits-and-upstream-projects) (MIT), and
[Crucible](#credits-and-upstream-projects) (Apache-2.0) — targeting **one model
configuration on one hardware target**: **DeepSeek V4.1 Flash 1214 in the
MiaAI EXL3 1.55 bpw routed-expert configuration** — the
`Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` EXL3 routed-expert sidecar
on the pinned AtomicChat GGUF dense/shared/router/head + embedded IQ4_NL
Engram carrier, with the MicaQuant MRE IQ2_XXS DSpark drafter and BF16 vision —
on a **128 GB unified-memory AMD Strix Halo (`gfx1151`) host**. The default
`flash` profile runs this EXL3 lane and **fails closed** when the sidecar is
missing or invalid; it never silently falls back to GGUF. The explicit
`flash-iq2` profile keeps the older streamed IQ2_XXS GGUF routed-expert
configuration as a faster, lower-quality opt-in fallback.

- **What this is:** a single-session, single-user local inference server exposing
  OpenAI- and Anthropic-compatible APIs. It streams all 384 EXL3 routed experts
  in all 40 layers and the 103.00 GiB SSD-backed Engram table through a bounded
  device-page cache, a 1,048,576-token context, adaptive DSpark speculation,
  bounded wide prefill, component prompt cache, request-scoped LoRA, persisted
  routing hotness and greedy prompt-lookup shadow views.
- **What this is not:** multi-user batched serving, a generic ROCm/HIP engine for
  other models/GPUs, or a conversion/quantization tool. Weights are not
  redistributed here; see [Requirements and model acquisition](#2-requirements-and-model-acquisition).
- **Supported target:** `flash` — the default **MiaAI EXL3 1.55 bpw
  routed-expert configuration** on the shared GGUF carrier and embedded IQ4_NL
  Engram; plus the explicit opt-in `flash-iq2` fast/lower-quality IQ2_XXS GGUF
  fallback, on the same 128 GB Strix Halo host. Legacy `flash-exl3` remains an
  alias for `flash`. Other profiles are listed in [Profiles and non-default profiles](#8-profiles-and-non-default-profiles).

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
| Release | **v0.8.0** — default EXL3 lane shift: `flash` becomes EXL3 routed experts (fails closed without a verified sidecar), `flash-iq2` becomes the explicit faster/lower-quality IQ2_XXS GGUF fallback, `flash-exl3` stays a legacy alias; one-command setup helper and README Getting Started flow; prior: [v0.7.2](https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.7.2) · [v0.7.1](https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.7.1) · [v0.7.0](https://github.com/DravenRayne/Deepspire-strix-halo/releases/tag/v0.7.0) |
| Engine / patches | Gufo v0.43.0 (`b4ffa663…`) + **25 patches** applied by `scripts/prepare-source.sh` (unchanged by the v0.8.0 launcher/config shift) |
| Release binary | `bin/gufo` SHA-256 `d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83` (v0.7.1 clean build; unchanged in v0.7.2 and v0.8.0) |
| Model target | **MiaAI EXL3 1.55 bpw routed experts** from `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` @ `79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0` over the pinned AtomicChat `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` @ `253fc5128d161f8824a2f3a52f7335dfdf71685f` GGUF dense/shared/router/head + embedded IQ4_NL Engram carrier |
| Default lane | `flash`: EXL3 routed experts from the Mia 1.55 bpw sidecar (98.72 GiB, 15,360 records) + pinned IQ2_XXS GGUF dense/shared/router/head + embedded IQ4_NL Engram + MRE IQ2_XXS DSpark (3.98 GiB resident) + BF16 vision (lazy). Requires `EXL3_EXPERT_SIDECAR`; fails closed without it |
| Fallback lane (opt-in) | `flash-iq2`: streamed IQ2_XXS GGUF routed experts + embedded IQ4_NL Engram; faster and lower quality; no Mia pack or sidecar required; suppresses global EXL3 env |
| Served names | Primary `Deepspire-V4.1-Flash-EXL3` (default) / `Deepspire-V4.1-Flash-IQ2XXS` (fallback); both keep legacy aliases `blackriver-deepriver-flash-1214` and `ds-v4.1-flash-1214` |
| Validation | `scripts/check-static.sh`, `scripts/check-publication.sh`, `--history` pass; full matrix in [`docs/VALIDATION.md`](docs/VALIDATION.md), matched-cache study in [`reports/0030-exl3-matched-cache-speed.md`](reports/0030-exl3-matched-cache-speed.md) |
| Benchmarks | Frozen greedy suite records under `benchmarks/data/` and `benchmarks/data/index.csv`; see §5 for the default EXL3 / fallback IQ2_XXS framing |

Project-specific patch history is in [`STRIX-HALO.md`](STRIX-HALO.md); general
benchmark protocol is in [`docs/BENCHMARKING.md`](docs/BENCHMARKING.md).

---

## 1. Hardware measured

| Component | Value |
| --- | --- |
| CPU / APU | AMD Ryzen AI MAX+ 395 with Radeon 8060S, 16 cores / 32 threads, 1 NUMA node |
| GPU | AMD Radeon 8060S (integrated), `gfx1151` |
| Memory | 128 GB unified; Linux reports 125.07 GiB host RAM and 117.07 GiB GTT device heap |
| Disk | NVMe; see §3.1 for the default EXL3 disk plan (≥500 GiB peak during sidecar build, ~335 GiB steady state) |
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

- x86-64 AMD unified-memory APU/GPU with `gfx1151`, ≥ 128 GB unified memory.
- Linux with the `amdgpu` GTT accounting files, ROCm/HIP SDK with `hipcc`, CMake,
  Ninja, `rsync`, `patch`, `pkg-config`, Rust/cargo and Python 3.
  `scripts/bootstrap-deps.sh` can stage missing ICU/libwebp headers without sudo;
  see [`docs/INSTALLATION.md`](docs/INSTALLATION.md).
- NVMe disk planning:
  - **Default EXL3 lane, from empty:** ~445 GiB peak while building the sidecar
    (~232 GiB GGUF base + ~4 GiB drafter + ~109 GiB Mia source pack + ~99 GiB
    sidecar); allow **≥ 500 GiB free** plus build/cache state. After full sidecar
    verification the Mia source pack can be deleted to reclaim ~109 GiB; steady
    state is ~335 GiB (base + drafter + sidecar) plus optional LoRA.
  - **`flash-iq2` fallback only:** ~236 GiB (GGUF base + MRE drafter + BF16
    vision); no Mia pack or sidecar.
- No model weights are in this repository. Pinned files, sizes and hashes are in
  `config/model-manifest.json`.

### 2.2 Pinned files

| Role | Source / pin | Size |
| --- | --- | ---: |
| Hybrid GGUF base + embedded IQ4_NL Engram | `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` @ `253fc5128d161f8824a2f3a52f7335dfdf71685f`, `IQ2_XXS/...-00001..00007-of-00007.gguf` | 248,991,542,784 B (231.9 GiB; 7 shards) |
| Vision projector | same AtomicChat revision, `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` | 972,208,064 B (927 MiB, lazy upload) |
| DSpark drafter | `MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE` @ `c9247319d815e366b5ee1ac0a9a9650350c8e113`, raw `DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf`, SHA-256 `7e530a859c04fc5bbfd2854034a78b083ff289bc47fad6045c04cd7323318942` | 4,139,505,728 B (3.86 GiB; ~3.98 GiB resident) |
| EXL3 source pack (build/verify only) | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` @ `79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0` | ~108.5 GiB |
| Default EXL3 routed-expert sidecar (built locally) | `tools/build_dsv41_expert_sidecar.py` from the Mia pack; deterministic identity `sidecar_id=59d408df…`, `bin_sha256=2e0b6f91…` | 106,005,135,360 B (98.72 GiB; 15,360 records) |
| Optional external Engram (`high` profiles) | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` MXFP8 table | 202,758,032,592 B |
| Optional LoRA adapter | AtomicChat rank-1 uncensored / OpenUncensored adapter | ~459.7 MB |

Deepspire's standalone engine accepts the raw pinned MicaQuant MRE drafter
directly; **no sparse padding is required**. The old 8,506,279,680-byte padded
copy was only for a retired external launcher size guard (`config/deepriver.local.env`
kept older assets on the lab host; new setups use the raw file). The EXL3
sidecar is not redistributed; build and verify it locally with the pinned
commands in §3.3. Verify sizes/hashes with `tools/preflight.py --hash-mode full`
or `tools/model_compat_check.py`.

---

## 3. Getting Started (default EXL3 lane)

This is the node-zero path: clone, build, provision pinned assets, build/verify
the EXL3 sidecar, write the local overlay, dry-run, start and smoke. The helper
script and the equivalent manual commands are both shown.

### 3.1 Prerequisites and disk

- Linux on `gfx1151` with ≥ 128 GB unified memory, ROCm/HIP SDK, build deps and
  Python 3 (`venv`, `numpy`, `huggingface_hub[cli]`). See
  [`docs/INSTALLATION.md`](docs/INSTALLATION.md) for OS/ROCm/build packages.
- Default EXL3 setup needs ~445 GiB peak and **≥ 500 GiB free recommended**;
  after the Mia source pack is removed steady state is ~335 GiB. If disk is
  tight, use the `flash-iq2` fallback path in §3.6 (~236 GiB).
- The default EXL3 lane fails closed without a readable, verified sidecar; it
  does not silently fall back to GGUF.

### 3.2 Clone and build

```bash
git clone --recurse-submodules https://github.com/DravenRayne/Deepspire-strix-halo.git /opt/deepriver
cd /opt/deepriver
git submodule update --init --recursive

export ROCM_PREFIX=/path/to/rocm-sdk-devel   # TheRock ROCm SDK or system ROCm for gfx1151
export ROCM_PATH="$ROCM_PREFIX"
export PATH="$ROCM_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$ROCM_PREFIX/lib:$ROCM_PREFIX/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

scripts/prepare-source.sh                    # vendor/gufo + 25 patches -> build/src
BUILD_TESTS=1 JOBS=8 scripts/build.sh        # builds bin/gufo and CPU tests
scripts/check-static.sh
scripts/check-publication.sh
```

### 3.3 Provision pinned assets and build/verify the EXL3 sidecar

**One-command helper (recommended):**

```bash
python3 -m venv ~/.venvs/hf
. ~/.venvs/hf/bin/activate
pip install -U "huggingface_hub[cli]" numpy

export MODELS=/opt/models/deepriver      # adjust to your models root
export HF_HOME="$MODELS/.hf"
./scripts/setup-models.sh --models-dir "$MODELS" --write-config
```

The helper checks disk headroom, downloads the pinned AtomicChat GGUF base
(IQ2_XXS files only), MicaQuant MRE drafter, and Mia EXL3 source pack, verifies
the drafter SHA-256 and checkpoint compatibility, builds and fully verifies the
sidecar, and by default removes the Mia source pack after verification to
reclaim ~109 GiB (pass `--keep-source` to keep it). It is idempotent: existing
verified assets are skipped; it never overwrites an existing
`config/deepriver.local.env` (`--write-config` only creates it when absent).
Useful flags: `--download-only`, `--skip-download`, `--skip-sidecar-build`,
`--keep-source`, `--dry-run`, `--help`.

**Manual equivalent (validated exact pins):**

```bash
export MODELS="${MODELS:-/opt/models/deepriver}"
export HF_HOME="$MODELS/.hf"
python3 -m venv ~/.venvs/hf && . ~/.venvs/hf/bin/activate
pip install -U "huggingface_hub[cli]" numpy
mkdir -p "$MODELS/1214" "$MODELS/dspark-candidates" "$MODELS/mia-1214-exl3-155"

# 1) Hybrid GGUF base + embedded IQ4_NL Engram + vision projector (only IQ2_XXS files)
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
  --revision 253fc5128d161f8824a2f3a52f7335dfdf71685f \
  --local-dir "$MODELS/1214" \
  --include "IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-*.gguf" \
            "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf" \
            "chat_template.jinja" "metrics.json" "examples.md" \
            "README.md" "LICENSE"

# 2) MicaQuant MRE DSpark drafter (raw pinned file; no padding)
hf download MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE \
  --revision c9247319d815e366b5ee1ac0a9a9650350c8e113 \
  --local-dir "$MODELS/dspark-candidates" \
  --include "DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf" \
            "SHA256SUMS.txt" "LICENSE"
sha256sum "$MODELS/dspark-candidates/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf"
# expected: 7e530a859c04fc5bbfd2854034a78b083ff289bc47fad6045c04cd7323318942

# 3) Mia EXL3 source pack (needed to build/verify the sidecar)
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark \
  --revision 79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0 \
  --local-dir "$MODELS/mia-1214-exl3-155"

# 4) Build + full verify the sidecar (from the repo root; active venv has numpy)
python3 tools/build_dsv41_expert_sidecar.py \
  --root "$MODELS/mia-1214-exl3-155" \
  --out "$MODELS/mia-1214-exl3-155-expert-sidecar-v071" \
  --layers 40 --experts 384 --hidden 5120 --inter 2304
python3 tools/verify_exl3_sidecar.py \
  --sidecar "$MODELS/mia-1214-exl3-155-expert-sidecar-v071" \
  --root "$MODELS/mia-1214-exl3-155" --workers 8
# expected identity: sidecar_id 59d408dfc9777593... bin_sha256 2e0b6f91...
# after successful verification the source pack can be deleted:
#   rm -rf "$MODELS/mia-1214-exl3-155"
```

### 3.4 Local overlay

Create `config/deepriver.local.env` (git-ignored) with the block below (the
helper's `--write-config` writes exactly this block when the file is absent; if
the file exists it prints the block without overwriting):

```ini
MODEL_HOME="/opt/models/deepriver/1214"
MODEL_ROOT="/opt/models/deepriver/1214/IQ2_XXS"
MMPROJ_MODEL="/opt/models/deepriver/1214/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"
DSPARK_MODEL="/opt/models/deepriver/dspark-candidates/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf"
EXL3_EXPERT_SIDECAR="/opt/models/deepriver/mia-1214-exl3-155-expert-sidecar-v071"
```

`./start.sh` with no `--profile` applies the default `flash` profile
(`DEEPRIVER_DEFAULT_PROFILE`, built-in default `flash`). `--profile ID` always
wins; `DEEPRIVER_DEFAULT_PROFILE=none` opts out to the legacy raw config lane.

### 3.5 Dry-run, start and smoke

```bash
./start.sh --dry-run       # should print: routed experts  EXL3 sidecar <path>
./start.sh --yes --wait    # starts and waits for GET /ready
curl -sS http://127.0.0.1:8091/ready
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Deepspire-V4.1-Flash-EXL3",
    "messages": [{"role": "user", "content": "What is the capital of France? Give only the city name."}],
    "temperature": 0,
    "max_tokens": 64,
    "thinking": {"type": "disabled"}
  }'
# greedy reply should be "Paris"; legacy aliases blackriver-deepriver-flash-1214
# and ds-v4.1-flash-1214 resolve to the same served profile.
./stop.sh
```

The lab overlay on the measured host uses port `13305` and tuning switches
(`MEMORY_PROFILE=maximum`, explicit prompt-cache bytes, `DS41_WIDE_SPLIT=1`,
`DS41_WIDE_PREFILL_ROWS=9216`, `DS41_DS_EXPERT_TOPP=0.60`,
`DS41_DS_EXPERT_MIN_K=2`); adjust `HOST`/`PORT` in your overlay as needed. See
`config/deepriver.local.env.example` and [`docs/OPERATIONS.md`](docs/OPERATIONS.md)
for every switch. `start.sh` and direct `bin/gufo serve llm` invocations use
the same engine.

### 3.6 Faster/lower-quality fallback: `flash-iq2`

The default `flash` lane intentionally fails closed when the EXL3 sidecar is
missing. If you need the faster, lower-quality IQ2_XXS GGUF lane (or have no
Mia pack/sidecar), use the explicit fallback profile:

```bash
# Base + drafter + vision only; no Mia pack download and no sidecar build.
./scripts/setup-models.sh --models-dir /opt/models/deepriver --skip-sidecar-build --write-config
./start.sh --profile flash-iq2 --dry-run
./start.sh --profile flash-iq2 --yes --wait
```

If you skip the sidecar, nothing falls back silently: the bare default start
still fails closed with setup/fallback instructions. To make the fallback the
bare default, set `DEEPRIVER_DEFAULT_PROFILE=flash-iq2` in the overlay. Named
`flash-iq2` profiles suppress a global `EXL3_EXPERT_SIDECAR` /
`DS41_EXL3_SIDECAR`; an explicit `--exl3-expert-sidecar` /
`EXTRA_ARGS` still opts in.

---

## 4. Architecture summary

1. **Engine:** pinned Gufo v0.43.0 plus the 25-patch project series in
   `patches/`; local changes cover streaming/cache/wide-prefill/speculation
   policy, tooling and the default EXL3 routed-expert lane (see [`docs/EXL3-PORT.md`](docs/EXL3-PORT.md)).
2. **Model:** DeepSeek V4.1 Flash 1214 — 40 layers, 5120 embedding, 384 routed
   experts per layer (all preserved; 6 routed + 1 shared per token), 64
   attention heads / 1 KV head, 1,048,576-token context, 129,280 vocabulary.
3. **Engram:** 2 layers (1 and 14), 4-gram, 768,022,850 rows × 144 B, IQ4_NL,
   103.00 GiB; rows stream from SSD through a worker pool, 256 MiB host row
   cache and POSIX read-ahead.
4. **Streaming experts:** all 384 experts/layer live on NVMe. The default
   `flash` lane reads them from the Mia EXL3 sidecar; the opt-in `flash-iq2`
   fallback reads the GGUF routed tensors. A bounded device-page cache
   (~84–88 GiB typical at 1M context on the 128 GB target; 83.9–84.8 GiB
   across v0.8.0 lab checks, host-dependent) is
   seeded by the built-in ranking blended with the persisted routing-hotness
   sidecar, using 16-worker O_DIRECT burst reads, sub-expert waves and
   router-predicted lookahead.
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
9. **Default EXL3 lane (`flash`):** replaces only routed-expert tensors with the
   Mia 1.55 bpw `mul1` sidecar (40×384 experts, adaptive K ∈ {1, 1.5, 2, 2.5},
   98.72 GiB in 15,360 4 KiB-aligned records) while keeping GGUF
   dense/shared/router/head, embedded IQ4_NL Engram, MRE DSpark and BF16 vision.
   Requires a verified `EXL3_EXPERT_SIDECAR` and fails closed without it; use
   `--profile flash-iq2` for the opt-in IQ2_XXS GGUF fallback. See §8.1.

---

## 5. Frozen greedy benchmarks

All headline numbers are **greedy** (`temperature: 0`, `top_p: 1.0`), thinking
disabled, fixed prompts in `benchmarks/campaign.py`, **128 generated tokens**,
2 warm-up + 6 measured decode runs (median with min–max), and unique
UUID-prefixed prefill prompts with `cache_prompt: false`. Full protocol,
environment and reproduction notes are in
[`docs/BENCHMARKING.md`](docs/BENCHMARKING.md) §0; raw records are in
`benchmarks/data/` (indexed in `benchmarks/data/index.csv`).

### 5.1 Default EXL3 lane (frozen 2026-12-24, v0.8.0)

Measured on the unchanged 25-patch binary
`d85c720f2b06e29b4f0ba9968c8944705c88fcc9565e122e115c1d1ba0e64d83`
(Gufo `b4ffa663…`) at base `86cfc67` plus the v0.8.0 default-shift working
tree, default `flash` profile, served `Deepspire-V4.1-Flash-EXL3` (aliases
`blackriver-deepriver-flash-1214`, `ds-v4.1-flash-1214`), raw MicaQuant MRE
DSpark drafter, sidecar `59d408df…`, automatic expert cache **84.84 GiB**
(1 GiB RAM prompt cache, disk cache on), `DS41_WIDE_SPLIT=1`,
`DS41_WIDE_PREFILL_ROWS=9216`, `DS41_DS_EXPERT_TOPP=0.60`,
`DS41_DS_EXPERT_MIN_K=2`, no construct block. Raw records:
`benchmarks/data/20261224-161513..161820-v0.8-default-exl3-*.json` and summary
`20261224-161842-v0.8-default-exl3-summary.json`; report
[`reports/0031-v0.8-default-exl3-frozen-benchmark.md`](reports/0031-v0.8-default-exl3-frozen-benchmark.md).

| Workload | Median tok/s | Min–max tok/s | Acceptance | Median TTFT | Cold first request | Greedy text hashes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| code | **52.24** | 49.82–53.09 | 86.5% | 1.7 ms | 33.17 tok/s | 1 (deterministic) |
| prose | **27.86** | 26.63–27.95 | 53.3% | 1.6 ms | 22.07 tok/s | **2** (nondeterministic) |
| reasoning | **48.45** | 47.87–48.63 | 80.8% | 1.9 ms | 41.11 tok/s | 1 (deterministic) |

| Fresh prefill (unique UUID prompt, `cached_tokens=0`) | Actual prompt tokens | TTFT | Prefill tok/s |
| --- | ---: | ---: | ---: |
| **Cold first request after `/ready`** — requested 8,192 | 8,169 | 9.242 s | **883.91** |
| Warm fresh — 4,096 | 4,100 | 4.296 s | **954.40** |
| Warm fresh — 8,192 | 8,169 | 6.582 s | **1,241.05** |
| Warm fresh — 16,384 | 16,313 | 12.360 s | **1,319.83** |
| Warm fresh — 32,768 | 32,598 | 23.864 s | **1,366.01** |

Prompt cache `repeat-4k`: 4,127 / 4,127 warm cached tokens, 0 prefilled.
4-turn growing agent: 737 prompt / 349 generated in 14.545 s = **23.99 tok/s**
overall (per-turn decode 27.05 / 23.28 / 27.17 / 30.15 tok/s; cached
0/106/220/322). Load/seed: `load_completed` 22.31 s; 11,000 / 12,808 experts
from 72.60 GiB in 15.67 s (`map=4.89 s`, `read=10.78 s`); host `MemAvailable`
8,938 MiB at load; GTT used 103,872 / 119,883 MiB; final 98.7% route hits,
0.92 MiB read/token, 1.88 ms host wait/token. Wide-prefill records report
`cached_tokens=0` for every fresh request.

Caveat: this is a fresh default-config suite, not a paired A/B replacement.
The matched-cache paired rerun in
[`reports/0030-exl3-matched-cache-speed.md`](reports/0030-exl3-matched-cache-speed.md)
used identical explicit 80.00 GiB cache on both lanes and measured EXL3
**5.2–9.7% slower** DSpark-on decode, **8.3–9.4% slower** DSpark-off decode and
**10.6–23.9% slower** fresh prefill, while still clearing the speed gates.
The EXL3 DSpark-on prose greedy output was not byte-deterministic (2 hashes
across 6 measured runs here; 4 in S9b), tracked in DR-18.

### 5.2 Opt-in IQ2_XXS GGUF fallback baseline (frozen 2026-12-22, Session 14)

Retained historical records for the **opt-in `flash-iq2` fallback** (they were
the default before v0.8.0): Session 14 clean build
`fa06c444736f1df9a7754472fa5ef8491036d1a7ae2cc04e00961ffb62b01d87` (14 patches),
Session 15 rebuild `9298d820…` reproduced the same greedy hashes, explicit
expert cache 88.79 GiB, lab construct block enabled (~393 prompt tokens).
Raw records: `benchmarks/data/20261222-*-s14-*`; report
[`docs/2026-12-22-deepriver-session14-readme-benchmarks.md`](docs/2026-12-22-deepriver-session14-readme-benchmarks.md).

| Workload | Median tok/s | Min–max tok/s | Acceptance | Cold first tok/s |
| --- | ---: | ---: | ---: | ---: |
| code | 51.62 | 49.81–51.76 | 88.0% | 37.96 |
| prose | 31.60 | 31.17–31.81 | 68.4% | 25.70 |
| reasoning | 44.23 | 42.50–44.98 | 84.1% | 35.90 |

Fresh prefill (S14): cold-first 8,192 **1,249.44**; warm 4K/8K/16K/32K
**1,172.94 / 1,326.37 / 1,558.01 / 1,594.13** tok/s. Load/seed: 16.62 s,
11,234/11,254 experts from 88.60 GiB; 4-turn agent 17.98 tok/s; prompt cache
4,518/4,518 restored. Fresh-install first requests without hotness sidecar
were 83.1 / 88.6 / 86.1% of warm; sidecar restart 95.0 / 98.1 / 94.5% of warm,
byte-identical greedy output.

### 5.3 Reproducing

```bash
./start.sh --dry-run          # default flash EXL3 lane; needs EXL3_EXPERT_SIDECAR
./start.sh --yes --wait

# Default EXL3 frozen suite (v0.8.0)
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model Deepspire-V4.1-Flash-EXL3 --tag v0.8-default-exl3-decode --phase decode \
  --repeats 6 --warmup 2
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model Deepspire-V4.1-Flash-EXL3 --tag v0.8-default-exl3-prefill --phase prefill \
  --prompt-tokens 4096,8192,16384,32768 --prefill-repeats 1 --prefill-warmup 0
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model Deepspire-V4.1-Flash-EXL3 --tag v0.8-default-exl3-cache --phase cache
python3 benchmarks/campaign.py --base http://127.0.0.1:13305 \
  --model Deepspire-V4.1-Flash-EXL3 --tag v0.8-default-exl3-agent --phase agent --agent-turns 4
```

For the opt-in fallback baseline, start `./start.sh --profile flash-iq2 --yes --wait`
and use `--model Deepspire-V4.1-Flash-IQ2XXS` with the S14 tags/environment in
`docs/BENCHMARKING.md` §0.2. Numbers move with draft acceptance and cache
warmth (DR-15); compare medians from the same protocol.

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
| DR-18 | Default EXL3 lane is routed-experts only; quality win narrow/preliminary; S9b matched-cache run: 5.2–9.7% slower DSpark decode, 8.3–9.4% DSpark-off decode, 10.6–23.9% slower prefill; EXL3 DSpark-on prose greedy hash nondeterminism observed | Default with honest caveats (§8.1); use `flash-iq2` for the faster/lower-quality GGUF fallback; default fails closed without a sidecar |
| DR-21 | Default EXL3 setup needs ~445 GiB peak disk plus a ~109 GiB Mia download and sidecar build time | Plan ≥500 GiB free; helper removes the source pack after verification (~335 GiB steady state); use `flash-iq2` (~236 GiB) when disk is tight |

Also in `KNOWN_ISSUES.md`: decode variance (DR-15), disk prompt-cache writes
(DR-05), single-fact long-context validation (DR-08), GPU/EXL3 tests local-only
(DR-19), and the v0.8.0 provisioning fallback note (DR-21).

---

## 8. Profiles and non-default profiles

`flash` is the default EXL3 lane on the standard quantized backbone; `flash-iq2`
is the explicit opt-in faster/lower-quality IQ2_XXS GGUF fallback. Both share
the pinned GGUF base/Engram/vision assets; only the routed-expert tensors differ.

| Profile(s) | Status in this release |
| --- | --- |
| `flash` | **Default** EXL3 routed-expert lane: Mia 1.55 bpw sidecar (98.72 GiB, 15,360 records) + embedded IQ4_NL Engram. Requires `EXL3_EXPERT_SIDECAR` or `--exl3-expert-sidecar`; fails closed without a readable, verified sidecar |
| `flash-exl3` | Legacy compatibility alias for `flash` (same EXL3 lane and served name) |
| `flash-uncensored` | Default EXL3 lane + AtomicChat rank-1 uncensored LoRA via request-scoped LoRA (requires sidecar; tested coherent, not headline-benchmarked) |
| `flash-iq2` | **Opt-in fallback**: streamed IQ2_XXS GGUF routed experts (faster, lower quality, no Mia pack/sidecar). Suppresses global EXL3 env unless explicitly overridden |
| `flash-iq2-uncensored` | Opt-in IQ2_XXS GGUF fallback + AtomicChat rank-1 uncensored LoRA |
| `high`, `high-uncensored` | External MXFP8 Engram table required; lab/upstream-validated only, not part of target validation here |
| `native`, `native-256k`, `native-1m` (+ uncensored) | Native lossless MXFP4/MXFP8 profile requiring a separate native checkpoint; **not validated or released** for this IQ2_XXS target |
| `turbo` | Experimental quantized candidate requiring its own checkpoint; **not supported** in this release |

Profiles set the served model primary ID and aliases. The default EXL3 lane
serves `Deepspire-V4.1-Flash-EXL3`; `flash-iq2` serves
`Deepspire-V4.1-Flash-IQ2XXS`. Both keep `blackriver-deepriver-flash-1214` and
`ds-v4.1-flash-1214` as working aliases so existing clients keep resolving.
`./start.sh --list-profiles` marks the default profile and availability reasons.
The default profile is `DEEPRIVER_DEFAULT_PROFILE` (tracked default `flash`,
built-in default `flash`; set `none`/`off` to disable implicit profile
application for custom configs). `--profile ID` always wins.

### 8.1 Default EXL3 lane (`flash`; legacy alias `flash-exl3`)

The lane reuses the pinned IQ2_XXS GGUF dense/shared/router/head tensors,
embedded IQ4_NL Engram, raw MRE IQ2_XXS DSpark and BF16 vision, replacing the
40×384 routed experts with the Mia EXL3 `mul1` sidecar (98.72 GiB, 15,360
records, 10 size classes). Build/verify commands are in §3.3. Selection and
fail-closed behavior:

- Bare `./start.sh` applies the default `flash` profile. If
  `EXL3_EXPERT_SIDECAR`/`--exl3-expert-sidecar` is missing, not a directory, or
  the manifest is unreadable/invalid, it fails before loading with setup and
  fallback instructions; there is **no silent GGUF fallback**.
- Explicit selection: `--profile flash`, legacy `--profile flash-exl3`,
  `--exl3-expert-sidecar PATH`, `EXTRA_ARGS="--exl3-expert-sidecar PATH"`, or
  `EXL3_EXPERT_SIDECAR` (config/env first, `DS41_EXL3_SIDECAR` fallback;
  precedence CLI/EXTRA > config/env > engine fallback).
- Named `flash-iq2` / `flash-iq2-uncensored` profiles suppress global
  `EXL3_EXPERT_SIDECAR` / `DS41_EXL3_SIDECAR` and pass preflight
  `--disable-exl3`; an explicit `--exl3-expert-sidecar` or `EXTRA_ARGS` still
  opts in. Native/Turbo profiles reject a sidecar.

The planner accounts for the 98.72 GiB record set, 2.585 GiB split-wide EXL3
chunk scratch at the default 9216-row chunk (0.574 GiB at 2048), 1 GiB serving
headroom (3 GiB non-serving reserve) and 512 MiB wide-prefill margin. With a
1,048,576-token context and the tracked 4 GiB RAM prompt cache on the 128 GB
target, the resolved default EXL3 expert cache is host-dependent (~84–88 GiB
typical; the tracked lab overlay resolved ~84 GiB, 83.9–84.8 GiB across v0.8.0
checks with a 1 GiB RAM prompt cache, including 84.84 GiB in the frozen benchmark); the S9b matched-cache study used an explicit 80.00 GiB cap
on both lanes. See [`docs/MEMORY-BUDGET.md`](docs/MEMORY-BUDGET.md) §2.2.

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
provenance caveats. Greedy capital-of-France smoke returns `Paris`; the
`flash-iq2` fallback is available when those trade-offs do not fit the
workload. Full detail:
[`docs/EXL3-PORT.md`](docs/EXL3-PORT.md), [`reports/0029-exl3-session9-evaluation.md`](reports/0029-exl3-session9-evaluation.md)
and [`reports/0030-exl3-matched-cache-speed.md`](reports/0030-exl3-matched-cache-speed.md).

---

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
both lanes share it, and the default EXL3 routing is selected by the `flash`
profile (see §8.1). The v0.8.0 default-lane shift changed only configuration,
launcher/profile resolution, setup helper, tests and docs — no engine patch,
binary rebuild or sidecar format change was needed.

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
The v0.8.0 default-EXL3-shift release record is
[`docs/2026-12-24-deepriver-v0.8.0-default-exl3-release.md`](docs/2026-12-24-deepriver-v0.8.0-default-exl3-release.md).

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
[`docs/EXL3-PORT.md`](docs/EXL3-PORT.md)). Model weights and the locally built EXL3
sidecar are not distributed here — obtain them from their publishers, verify
them against `config/model-manifest.json` / `docs/EXL3-PORT.md`, and follow
their terms.
