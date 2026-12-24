# Installation

A reproducible procedure from a clean Ubuntu 26.04 installation to a validated
first start. Paths use `/opt/deepriver`; substitute your own location but keep
the layout, because several scripts assume it.

Assumptions: x86-64, an AMD unified-memory APU/GPU with `gfx1151`, at least
128 GB of unified memory, an NVMe drive with enough room for the default EXL3
setup (~445 GiB peak, ≥ 500 GiB free recommended; ~335 GiB steady state after
the Mia source pack is removed; the `flash-iq2` GGUF fallback needs ~236 GiB),
and no other GPU workload while validating.

---

## 1. Operating system

```sh
lsb_release -ds        # Ubuntu 26.04.1 LTS
uname -r               # 7.0.0-48-generic
```

The measured machine runs Ubuntu 26.04.1 (Resolute Raccoon) on kernel
7.0.0-48-generic. Newer kernels are not tested; the version matters mostly
because of the `amdgpu` GTT accounting files the planner reads.

---

## 2. ROCm 7.15

ROCm supplies HIP, `hipcc`, the AMD clang and the runtime the engine links.

```sh
sudo apt install -y wget gnupg ca-certificates
# packagecloud repository for the ROCm release you are installing
wget -qO- https://repo.radeon.com/rocm/rocm.gpg.key \
  | sudo gpg --dearmor -o /etc/apt/keyrings/rocm.gpg
# <codename> is this Ubuntu release's codename; check AMD's ROCm install
# page for the 7.15 repository that matches it before adding the line.
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] \
  https://repo.radeon.com/rocm/apt/7.15 <codename> main" \
  | sudo tee /etc/apt/sources.list.d/rocm.list
sudo apt update
sudo apt install -y rocm-hip-runtime rocm-hip-sdk rocm-llvm
```

Verify the versions the project was built and measured with:

```sh
/opt/rocm/bin/hipconfig --version
# HIP 7.15.26333-0000000, AMD clang 23.0.0git (rocm/llvm-project 8f497e0)
rocminfo | grep -m1 gfx
# gfx1151
```

Add yourself to the groups the runtime needs (`render`, `video`) and log out and
back in. Confirm `/opt/rocm/bin/hipcc` exists and is executable.

---

## 3. Build dependencies

```sh
sudo apt install -y \
  build-essential cmake ninja-build git curl rsync patch pkg-config \
  python3 python3-venv jq \
  libssl-dev uuid-dev zlib1g-dev \
  cargo rustup
```

Notes:

* `scripts/build.sh` needs `cmake`, `ninja`, `hipcc`, `pkg-config` and a working
  `cargo`. If no rustup default toolchain is configured, the script selects the
  first installed one and exports `RUSTUP_TOOLCHAIN`.
* ICU and libwebp headers are needed by the core. If they are missing system
  wide, `scripts/bootstrap-deps.sh` downloads the matching Ubuntu packages with
  `apt-get download` (no sudo) into `deps/sysroot` and rewrites their
  `pkg-config` prefixes. The measured host used this path.

---

## 4. Clone

```sh
sudo mkdir -p /opt/deepriver
sudo chown "$USER":"$USER" /opt/deepriver
git clone --recurse-submodules <repository-url> /opt/deepriver
cd /opt/deepriver
git submodule update --init --recursive
```

`vendor/gufo` must be at commit
`b4ffa663343bc76d565d554a91a4985e8fe005e7` (recorded in `vendor/UPSTREAM`).
`scripts/prepare-source.sh` refuses to run if the checkout is at another
commit.

---

## 5. Model assets and EXL3 sidecar

The default `flash` lane needs the pinned hybrid GGUF base + embedded IQ4_NL
Engram + BF16 vision (`AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` @
`253fc5128d161f8824a2f3a52f7335dfdf71685f`), the raw pinned MicaQuant MRE
IQ2_XXS DSpark drafter (`MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE` @
`c9247319d815e366b5ee1ac0a9a9650350c8e113`, file SHA-256
`7e530a859c04fc5bbfd2854034a78b083ff289bc47fad6045c04cd7323318942`), and a
locally built + verified Mia EXL3 sidecar. The sidecar is built from
`Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark` @
`79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0` (~108.5 GiB source pack; removed
after verification to reclaim space).

The shortest path is the one-command helper; exact manual download/build/verify
commands, disk planning, the overlay block and the smoke test are in
[`README.md` §3 Getting Started](../README.md#3-getting-started-default-exl3-lane).

```sh
cd /opt/deepriver
python3 -m venv ~/.venvs/hf && . ~/.venvs/hf/bin/activate
pip install -U "huggingface_hub[cli]" numpy
export MODELS=/opt/models/deepriver
export HF_HOME="$MODELS/.hf"
./scripts/setup-models.sh --models-dir "$MODELS" --write-config
```

The helper downloads only the needed IQ2_XXS AtomicChat files, verifies the
drafter SHA-256 and checkpoint compatibility, builds and fully verifies the
EXL3 sidecar, and removes the Mia source pack after verification unless
`--keep-source` is passed. It never overwrites an existing local overlay and is
idempotent.

Expected layout under `$MODELS` (default `/opt/models/deepriver`):

```
$MODELS/
├── 1214/
│   ├── IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001..00007-of-00007.gguf
│   ├── mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf
│   ├── chat_template.jinja, metrics.json, examples.md, README.md, LICENSE
├── dspark-candidates/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf
├── mia-1214-exl3-155/                 # optional source pack (deleted after verify by default)
└── mia-1214-exl3-155-expert-sidecar-v071/
    ├── CURRENT
    ├── manifest.tsv, manifest.json
    └── experts.bin                     # 106,005,135,360 B (98.72 GiB), 15,360 records
```

Deepspire's standalone engine accepts the raw pinned MicaQuant drafter directly;
the old 8,506,279,680-byte sparse-padded copy is **not** required (it was only
for a retired external launcher size guard).

### 5.1 Verify against the manifest and sidecar identity

`config/model-manifest.json` pins the base/drafter/vision files and records the
EXL3 source/sidecar identity. Sizes are checked on every start; hashes are
checked when asked. The full sidecar verifier checks every record and the
source fingerprint/bias scan:

```sh
cd /opt/deepriver
python3 tools/verify_exl3_sidecar.py \
  --sidecar "$MODELS/mia-1214-exl3-155-expert-sidecar-v071" \
  --root "$MODELS/mia-1214-exl3-155" --workers 8
# expected deterministic identity: sidecar_id=59d408df…, bin_sha256=2e0b6f91…,
# bin_bytes=106,005,135,360, checkpoint fingerprint a889b310…
```

Optional heavier checks:

```sh
python3 tools/preflight.py --model-root "$MODELS/1214/IQ2_XXS" \
  --exl3-expert-sidecar "$MODELS/mia-1214-exl3-155-expert-sidecar-v071" \
  --hash-mode full --skip-compat
```

This reads every byte of the checkpoint (~249 GB); `--hash-mode sample` prints
head/tail digests. A size mismatch is a hard failure (`preflight` exit 3). Do
not repack, merge or convert the files: the loader validates the published
layout and the Engram discovery expects a table-only shard.

If disk is tight or the Mia sidecar is not available, prepare only the shared
GGUF base/drafter and run the explicit fallback:

```sh
./scripts/setup-models.sh --models-dir "$MODELS" --skip-sidecar-build --write-config
./start.sh --profile flash-iq2 --dry-run
./start.sh --profile flash-iq2 --yes --wait
```

The bare default still fails closed without a sidecar; it never silently falls
back to GGUF.

---

## 6. Directory layout

```
/opt/deepriver/
├── start.sh  stop.sh
├── config/
│   ├── deepriver.env              reviewed defaults, full stack, default EXL3 profile
│   ├── deepriver.validation.env   32K / safe / DSpark+vision off (inherits default flash)
│   ├── deepriver.local.env.example primary EXL3 overlay example (copy to deepriver.local.env)
│   └── model-manifest.json        pinned files, drafter, EXL3 sidecar identity, sizes, sha256
├── patches/0001..0004
├── scripts/                       bootstrap-deps, prepare-source, build,
│                                  build-watch, check-static, test-loader, setup-models
├── tools/                         preflight, memory_budget, model_compat_check,
│                                  gguf_inspect, stats
├── bench/                         bench.py, bench.sh
├── benchmarks/                    campaign.py, data/
├── examples/                      curl scripts + opencode.json
├── tests/
├── vendor/gufo                    upstream checkout (submodule)
├── build/                         generated: src/, out/, BUILD-INFO
├── bin/gufo                       installed binary
├── deps/                          generated: sysroot, env.sh
├── cache/                         disk prompt cache (ignored)
├── logs/                          server logs (ignored)
├── run/                           pid + preflight report (ignored)
└── artifacts/                     recorded evidence (ignored)
```

---

## 7. Build

Three scripts, in order. Each is safe to rerun.

```sh
cd /opt/deepriver

# 1. Headers, isolated under deps/sysroot (no sudo, no system change)
scripts/bootstrap-deps.sh

# 2. vendor/gufo + patches/0001..0004 -> build/src (idempotent)
scripts/prepare-source.sh

# 3. configure, compile, install -> bin/gufo
scripts/build.sh
```

`scripts/build.sh` configures:

```
-DCMAKE_BUILD_TYPE=RelWithDebInfo
-DENGINE_ENABLE_HIP=ON
-DCMAKE_HIP_ARCHITECTURES=gfx1151
-DGUFO_EXTENSIONS=deepseek41flash
-DBUILD_TESTING=OFF
-DCMAKE_INSTALL_PREFIX=<project>
```

Optional knobs: `JOBS=16 scripts/build.sh`, `BUILD_TESTS=1 scripts/build.sh`,
`ROCM_PREFIX=/opt/rocm scripts/build.sh`.

If the machine is memory-tight or another workload is resident, use the guarded
wrapper instead of step 3:

```sh
scripts/build-watch.sh
```

It starts at two jobs under `nice 19`/`ionice idle` and raises to four only
while memory pressure stays low.

Expected result:

```
version     gufo 0.43.0-deepriver (b4ffa663343bc76d565d554a91a4985e8fe005e7)
binary      bin/gufo, 455,238,424 bytes, 293 targets
arch        102 gfx1151 code-object strings
```

`build/BUILD-INFO` records the host, ROCm path, HIP arch, jobs, upstream
commit, binary sha256 and binary version. Check the binary before going further:

```sh
bin/gufo --version
ldd bin/gufo | grep 'not found' || echo "no missing libraries"
strings bin/gufo | grep -c gfx1151
```

Static checks:

```sh
scripts/check-static.sh
```

---

## 8. Configure

Copy `config/deepriver.local.env.example` to the untracked
`config/deepriver.local.env` (or let `scripts/setup-models.sh --write-config`
create it) and edit the paths. The tracked `config/deepriver.env` keeps the
machine-independent defaults, including `DEEPRIVER_DEFAULT_PROFILE=flash`.
Minimum local overlay for the default EXL3 lane:

```ini
MODEL_HOME="/opt/models/deepriver/1214"
MODEL_ROOT="/opt/models/deepriver/1214/IQ2_XXS"
MMPROJ_MODEL="/opt/models/deepriver/1214/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"
DSPARK_MODEL="/opt/models/deepriver/dspark-candidates/DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf"
EXL3_EXPERT_SIDECAR="/opt/models/deepriver/mia-1214-exl3-155-expert-sidecar-v071"
```

Quote values that contain spaces. The overlay is sourced by `start.sh` and
parsed (not executed) by the preflight, so keep paths absolute. The default
`flash` profile sets the served name/aliases (legacy `blackriver-deepriver-flash-1214`
and `ds-v4.1-flash-1214` remain aliases). Set
`DEEPRIVER_DEFAULT_PROFILE=flash-iq2` in the overlay to make the faster/lower-quality
IQ2_XXS GGUF fallback the bare default; set `none` to disable implicit profile
application.

---

## 9. Choose a memory profile

| Profile | Host headroom | Cap | When |
| --- | ---: | ---: | --- |
| `safe` | max(16 GiB, 12% of RAM) | 32 GiB | shared machine, desktop in use |
| `balanced` | 8 GiB | 64 GiB | dedicated use, light desktop |
| `performance` | 6 GiB | 85 GiB | exclusive machine |
| `maximum` (default) | 4 GiB | none | full stack at the calculated maximum |

A cap is a ceiling, never an allocation: the resolved cache is the smaller of
the host room, the GTT room and the cap, computed from live memory at start.

Check what you will get before loading anything:

```sh
./start.sh --print-config
```

On the measured machine with the full stack (1M context, DSpark, vision, default
EXL3 lane) the resolved cache is host-dependent, typically ~84–88 GiB with the
EXL3 record set and chunk scratch accounted; the tracked lab overlay resolved
83.9–84.8 GiB across v0.8.0 checks with a 1 GiB RAM prompt cache. On a machine with
less free memory, expect less and read the printed `limited by` field; the S9b
matched-cache study used an explicit 80.00 GiB cap for both lanes. The
`flash-iq2` fallback resolves its own (GGUF) budget, typically slightly higher
at the same host room.

---

## 10. First start

```sh
./start.sh --dry-run     # every gate, nothing loaded
./start.sh --yes --wait  # load; waits for /ready up to LOAD_TIMEOUT (900 s)
```

Without `--yes` the script asks you to type `start`. The first start takes
**17–18 s** on the lab fork's 2 MiB device-page path: the expert seed reads
88.67 GiB in 14.70 s (`map=1.49s`, `read=13.22s`), and startup tensor spans
(5.17 GiB) take 0.83 s. The historical managed-memory path took 92–102 s.

Expected log lines:

```
GGUF layout: 7 shards, Engram table in shard 3 of 7, 6 backbone shard(s)
DeepSeek V4.1 Flash: 6 backbone shard(s), ... Engram ... (shard 3 of 7, 103.00 GiB, 144 B rows, read from disk)
expert seed (built-in V4.1 ranking): cached ... experts ... from ... GiB in ... s
event=load_completed ... context_tokens=1048576 ...
```

---

## 11. Health checks

```sh
curl -fsS http://127.0.0.1:8091/health
curl -fsS http://127.0.0.1:8091/ready
curl -sS  http://127.0.0.1:8091/v1/models | python3 -m json.tool
curl -sS  http://127.0.0.1:8091/props     | python3 -m json.tool
```

Expect `{"status":"ok"}`, `{"status":"ready","model":"blackriver-deepriver-flash-1214"}`,
one model entry with `context_length: 1048576`, and `/props` reporting
`default_generation_settings.n_ctx` 1048576 and `total_slots` 1.

Live metrics and host view:

```sh
tools/stats.py
tools/stats.py --watch 10
```

---

## 12. Smoke test

```sh
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"blackriver-deepriver-flash-1214",
       "messages":[{"role":"user","content":"What is the capital of France? Give only the city name."}],
       "temperature":0,"max_tokens":64}'
```

Expect a `choices[0].message.content` containing `Paris`, `finish_reason:
"stop"`, and a `usage` object with `prompt_tokens`, `completion_tokens`,
`cached_tokens`, `completion_tokens_per_second`, `draft_tokens` and
`draft_tokens_accepted`.

Then the rest of the surface:

```sh
python3 bench/bench.py --mode decode  --max-tokens 128 --runs 3
python3 bench/bench.py --mode cache   --prompt-tokens 4096
python3 bench/bench.py --mode tools
./stop.sh
```

A decode median in the high teens (no DSpark) or low thirties on code (DSpark)
means the stack is healthy. On the lab fork the persisted routing-hotness
sidecar keeps first requests after a restart within ~1–2% of warm decode;
without it a first request much slower than the rest is the expert cache
settling (see [KNOWN_ISSUES.md](KNOWN_ISSUES.md) DR-01).

---

## 13. Stop

```sh
./stop.sh            # SIGTERM, waits, escalates only against the verified pid
./stop.sh --status   # is the tracked instance running?
```

Never `killall gufo` or `pkill -f gufo`: `stop.sh` validates the pid's start
time and command line before signalling and refuses anything that does not
match the recorded instance.

---

## 14. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| preflight exit 3, `missing …gguf` | wrong `MODEL_ROOT`, or the download is incomplete |
| preflight exit 3, `size … != pinned` | wrong revision, or a repacked file; re-download the pinned revision |
| preflight exit 3, `no shard holds the Engram table` | the IQ2_XXS directory is incomplete, or you pointed at the Q3_K release |
| preflight exit 3, `Engram shard … holds N tensors` | the file is a different build; discovery requires a table-only shard |
| preflight exit 4 | not enough memory for the profile: lower `CONTEXT`, use a smaller profile, or free memory |
| preflight exit 5 | `HOST:PORT` already in use |
| preflight exit 6 | ComfyUI/Ollama/llama-server or > 4 GiB foreign GTT; stop it or use `--allow-coexist` |
| preflight exit 7 | `bin/gufo` missing or unresolved libraries; rebuild, then `ldd bin/gufo` |
| `ICU/libwebp development files missing` | run `scripts/bootstrap-deps.sh` |
| CMake cannot find ROCm | `ROCM_PREFIX=/opt/rocm scripts/build.sh` |
| `cargo: no default toolchain` | run `rustup default stable`, or let `build.sh` pick one |
| build fails on `hipcc` | the ROCm clang path is wrong: check `/opt/rocm/llvm/bin/clang++` |
| server exits with a shard error | re-check sizes against `config/model-manifest.json` |
| `/ready` 503 for minutes | still loading; the seed reads 88.96 GiB |
| decode ~15 tok/s after a long prefill | the expert cache is settling; run 2 warm-up requests |
| `stop.sh` refuses to signal | the pid was reused; inspect the printed command line |

---

## 15. Rollback to V0.1

V0.1 is the same engine with only patch 0001: no BF16 drafter projection, no
wide-prefill retention, no Markov BF16 path, no Engram instrumentation and no
lazy vision upload. Its DSpark could not produce usable drafts on this
checkpoint (the baseline run recorded zero draft tokens), so the V0.1 column in
the benchmark tables is effectively autoregressive. V0.1 exists so a regression
can be isolated to the patch series rather than to the model.

The V0.1 reference material is checked in under `artifacts/v0.1/`: the binary,
`BUILD-INFO`, the runtime config, the preflight report, the server log, and
`metrics.txt` / `props.json` / `slots.json` / `stats-after.txt`.

To reproduce V0.1 from source:

```sh
cd /opt/deepriver
git checkout v0.1-baseline          # recorded commit 7f9f301; patches/ then holds 0001 only
git submodule update --init --recursive
scripts/prepare-source.sh
scripts/build.sh
bin/gufo --version                  # gufo 0.43.0-deepriver (b4ffa66…)
```

The tag's own `patches/` directory contains only
`0001-loader-content-based-engram-discovery.patch`, so no files need moving.

Then run it. Its DSpark path is unusable on this checkpoint, so the honest
configuration is the conservative one:

```sh
./start.sh --yes --wait --config config/deepriver.validation.env
```

To return to the current build: check out the current branch or release tag
(`git checkout main`), then rerun `scripts/prepare-source.sh` and
`scripts/build.sh`. Nothing in `cache/`, `logs/` or `run/` needs cleaning
between the two, but the prompt cache is invalidated by the binary change, which
is the intended behaviour.
