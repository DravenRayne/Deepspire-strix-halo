# Operations

Everything is driven from the project directory. Nothing outside it is
modified, tuned or killed.

A clean install from an empty Ubuntu 26.04 system is described in
[INSTALLATION.md](INSTALLATION.md); this page assumes the server is already
built and running.

---

## 1. Configuration

`config/deepriver.env` is read by `start.sh` (exported into the server's
environment) and parsed by `tools/preflight.py`. Paths containing spaces must
stay quoted.

| Key | Default | Meaning |
| --- | --- | --- |
| `MODEL_ROOT` | IQ2_XXS directory | backbone shards |
| `MODEL_HOME` | model root | drafter, projector, documents |
| `FIRST_SHARD` | auto | first shard; empty finds `*-00001-of-*.gguf` |
| `DSPARK_MODEL` | MicaQuant MRE IQ2_XXS (local overlay) | drafter path; raw pinned file, no padding needed |
| `DSPARK_ENABLED` | `1` | enable `--speculative dspark` |
| `MMPROJ_MODEL` | 1214 BF16 mmproj | vision projector |
| `VISION_ENABLED` | `1` | enable `--mmproj` (uploaded lazily) |
| `HOST` / `PORT` | `127.0.0.1` / `8091` | bind address |
| `DEEPRIVER_DEFAULT_PROFILE` | `flash` | profile applied when `--profile` is omitted (`none`/`off` disables implicit profile application) |
| `SERVED_MODEL_NAME` | `blackriver-deepriver-flash-1214` | fallback API model id when no profile is applied; profiles set their own primary name and aliases |
| `CONTEXT` | `1048576` | tokens per request (native maximum) |
| `SESSIONS` | `1` | concurrent requests |
| `PREFILL_BATCH` | `2048` | prefill batch and memory planning |
| `MEMORY_PROFILE` | `maximum` | `safe`/`balanced`/`performance`/`maximum`; caps are ceilings resolved against live memory |
| `EXPERT_CACHE_BYTES` | empty | explicit cache size (still checked against free memory) |
| `STREAM_EXPERTS` | `1` | stream routed experts |
| `ALLOW_COEXIST` | `0` | allow starting beside other GPU work |
| `COEXIST_GTT_LIMIT_GIB` | `4` | foreign GTT that triggers the gate |
| `CACHE_DISK` | `cache/` | persistent prompt cache directory; empty/unset uses `<project>/cache`, while `off`/`none`/`no`/`0` disables persistence |
| `CACHE_DISK_BYTES` | `34359738368` | retained disk-cache budget (32 GiB) |
| `CACHE_RAM_BYTES` | `4294967296` | RAM prompt-cache cap (explicit, so it cannot steal the expert cache) |
| `THINK` | `auto` | `on`/`off`/`auto` |
| `REASONING_EFFORT` | `auto` | `minimal`…`max` |
| `SERVER_BINARY` | `bin/gufo` | engine binary |
| `LOG_DIR` / `RUN_DIR` | `logs/` / `run/` | logs, pid and identity |
| `LOG_LEVEL` | `info` | `error`/`warn`/`info`/`debug` |
| `LOG_PROGRESS` | `0` | log live prefill/decode progress at info level |
| `STOP_TIMEOUT` | `120` | seconds before SIGKILL in `stop.sh` |
| `LOAD_TIMEOUT` | `900` | `--wait` readiness timeout |
| `EXTRA_ARGS` | empty | appended verbatim to the server command |
| `EXL3_EXPERT_SIDECAR` | unset in tracked config; set by local overlay | EXL3 routed-expert sidecar directory; the default `flash` lane requires a readable/verified sidecar and fails closed without it; `--profile flash-iq2` suppresses it (see `docs/EXL3-PORT.md` §16 and §19) |
| `DEEPRIVER_CONSTRUCT` | empty | optional path to a text file read once per process and prepended to the initial system block by the chat formatter; unset uses the stock prompt; unreadable/empty fails with HTTP 400 |

Configuration files are sourced in order: the optional base file named by
`DEEPRIVER_BASE_CONFIG`, the selected config file, then the untracked
`config/deepriver.local.env` overlay. Later files override earlier ones, and
values in the files override same-named variables from the caller's
environment; variables not set by any file keep the caller's value (CLI flags
such as `--context` and `--allow-coexist`, and `DEEPRIVER_MEMORY_PROFILE`, are
applied after configuration). `start.sh` and `stop.sh` share this loader. A
role file can set `DEEPRIVER_BASE_CONFIG` to inherit the reviewed defaults and
override a few keys; `config/deepriver.validation.env` does exactly that. The
default profile is resolved after configuration: `--profile ID` wins, otherwise
`DEEPRIVER_DEFAULT_PROFILE` (tracked default `flash`, built-in fallback `flash`)
is applied; set it to `none`/`off` to keep the legacy raw config/env lane for
custom role files or tests.

---

## 2. Default and fallback configurations

`config/deepriver.env` is the default and the full stack: default profile
`flash` (EXL3 routed experts; fails closed without a verified sidecar),
1,048,576-token context, one session, DSpark, BF16 vision, streamed experts,
`maximum` memory profile, disk + RAM prompt caching, loopback only. `start.sh`
prints the resolved allocations and the actual cache size before asking for
confirmation.

Provision the assets and sidecar once with `scripts/setup-models.sh` (or the
manual README Getting Started commands). The explicit faster/lower-quality
fallback is `./start.sh --profile flash-iq2 ...`; it needs no Mia pack or
sidecar and suppresses a globally set `EXL3_EXPERT_SIDECAR`. Set
`DEEPRIVER_DEFAULT_PROFILE=flash-iq2` in the local overlay to make that the
bare default; set `DEEPRIVER_DEFAULT_PROFILE=none` to disable implicit profile
application.

Historical v0.2 measurement: expert cache 95,907,853,231 B (89.3 GiB), device
used 107,494 MiB of 114,688 MiB after load, host `MemAvailable` 4,872 MiB.
In v0.5 the preflight additionally reserves 256 MiB `EngramRowCache`, 9.5 GiB
worst-case 16K wide-prefill scratch and LoRA factors (~0.22 GiB for the shipped
adapter), so the resolved cache is computed from live memory after those terms;
see [MEMORY-BUDGET.md](MEMORY-BUDGET.md) and `reports/0028-v05-gufo-043-migration.md`.

```sh
./start.sh --dry-run          # full report, nothing loaded
./start.sh --wait             # launch (asks you to type "start")
```

If the full run shows pressure, isolate the cause without touching the model:
`config/deepriver.validation.env` (32K, safe 32 GiB, DSpark and vision off) is
the conservative fallback, and `MEMORY_PROFILE=safe|balanced|performance` keeps
the full stack with a smaller cache.

Change one axis per diagnosis. [VALIDATION.md](VALIDATION.md) lists the ladder.

---

## 3. start.sh

```
./start.sh --dry-run       # all checks + effective config, nothing loaded
./start.sh --print-config  # same, shorter
./start.sh                 # asks you to type "start"
./start.sh --yes           # non-interactive
./start.sh --yes --wait    # wait for GET /ready (the first load is SSD-bound)
./start.sh --yes --allow-coexist
./start.sh --config other.env
./start.sh --dry-run                         # default flash EXL3 ; needs sidecar
./start.sh --profile flash-iq2 --dry-run     # opt-in faster/lower-quality IQ2_XXS GGUF fallback
./start.sh --profile flash-exl3 --exl3-expert-sidecar /path/to/sidecar --dry-run
./start.sh --profile flash-uncensored --dry-run
```

Preflight gates, in order, with their exit codes:

| Code | Gate |
| ---: | --- |
| 0 | all good |
| 3 | model files / layout / architecture / memory-metadata mismatch |
| 4 | not enough memory for the profile |
| 5 | `host:port` already in use |
| 6 | ComfyUI or > `COEXIST_GTT_LIMIT_GIB` of foreign GPU memory, without `--allow-coexist` |
| 7 | binary missing or unresolved shared libraries |

### Model profiles

Profiles are startup-time presets: they select a backbone, an Engram table,
an optional adapter, an optional fixed context and a DSpark drafter. A profile
never duplicates a weight or reloads the backbone.

```
./start.sh --list-profiles            # id, default marker, backbone, engram, adapter, exl3, availability
./start.sh --profile high-uncensored --yes --wait
```

| id | backbone | Engram | adapter | notes |
| --- | --- | --- | --- | --- |
| `flash` | mixed IQ2_XXS dense + EXL3 routed sidecar | embedded IQ4_NL | none | **default** EXL3 lane; requires `EXL3_EXPERT_SIDECAR` or `--exl3-expert-sidecar`; fails closed without a readable/verified sidecar |
| `flash-uncensored` | mixed IQ2_XXS dense + EXL3 routed sidecar | embedded IQ4_NL | AtomicChat rank 1 | default EXL3 lane + LoRA; requires sidecar |
| `flash-iq2` | mixed IQ2_XXS GGUF routed experts | embedded IQ4_NL | none | **opt-in** faster/lower-quality fallback; no Mia pack/sidecar; suppresses global EXL3 env |
| `flash-iq2-uncensored` | mixed IQ2_XXS GGUF routed experts | embedded IQ4_NL | AtomicChat rank 1 | opt-in fallback + LoRA |
| `flash-exl3` | mixed IQ2_XXS dense + EXL3 routed sidecar | embedded IQ4_NL | none | legacy alias for `flash` |
| `high` | mixed IQ2_XXS | external MXFP8 | none | |
| `high-uncensored` | mixed IQ2_XXS | external MXFP8 | AtomicChat rank 1 | |
| `native-256k` | native lossless | external MXFP8 | none | fixed 262,144 context; compact DSpark |
| `native-1m` | native lossless | external MXFP8 | none | fixed 1,048,576 context; compact DSpark |
| `native-uncensored-256k` | native lossless | external MXFP8 | AtomicChat rank 1 | fixed 262,144 context; compact DSpark |
| `native-uncensored-1m` | native lossless | external MXFP8 | AtomicChat rank 1 | fixed 1,048,576 context; compact DSpark |
| `native` / `native-uncensored` | native lossless | external MXFP8 | none / AtomicChat | legacy CLI profiles, arbitrary context; compact DSpark |
| `turbo` | Turbo candidate | external MXFP8 | none | **experimental, shown in Workspace 6.13.135 under an Experimental group; compact DSpark |

The profile name is the primary served identifier: default `flash` serves
`Deepspire-V4.1-Flash-EXL3` and `flash-iq2` serves
`Deepspire-V4.1-Flash-IQ2XXS`; both keep `blackriver-deepriver-flash-1214` and
`ds-v4.1-flash-1214` as working aliases for existing clients.
`./start.sh --list-profiles` prints a `default` column plus availability
reasons. The table lives in `config/model-profiles.json` and names no file: the
launcher resolves `external` to `ENGRAM_MXFP8_PATH` (or the table published
beside the checkpoint) and the adapter to `ADAPTER_UNCENSORED_PATH` (or `lora/`
inside the build directory), and resolves `exl3=sidecar` to
`EXL3_EXPERT_SIDECAR` (local overlay/environment) or `--exl3-expert-sidecar`,
refusing to start with an actionable setup/fallback message when a required
file is missing. Nothing falls back to a different profile or silently to GGUF.
Bare `./start.sh` applies `DEEPRIVER_DEFAULT_PROFILE` (default `flash`); named
non-EXL3 profiles (`flash-iq2`, `high`, native, Turbo) stay on their GGUF lane
even if `EXL3_EXPERT_SIDECAR` is set globally, unless the sidecar flag is
passed explicitly, and named non-EXL3 profiles scrub both sidecar env variables
for preflight/server.

The script never starts a second instance: a live pid in `run/deepriver.pid` is
refused after its command line is checked. It writes
`logs/deepriver-<stamp>.log` (symlinked as `logs/deepriver.log`),
`run/deepriver.pid` and `run/deepriver.process.json` (pid, `/proc` start time,
binary, host/port, log). If the process dies within 5 s, the tail of the log is
printed and the start fails.

---

## 4. stop.sh

```
./stop.sh --status        # is the tracked instance running?
./stop.sh                 # SIGTERM, wait, SIGKILL only if verified
./stop.sh --timeout 300
./stop.sh --force         # skip the grace period; SIGKILL immediately
```

Identity is checked before any signal: the pid must exist, the recorded start
time must match `/proc/<pid>/stat`, and the command line must contain the
recorded binary and `serve`. If anything differs, `stop.sh` refuses and prints
the process it found. It never uses `killall`, `pkill` or a group kill.

A graceful shutdown lets pending prompt-cache writes finish and releases GPU
memory and model mappings. It is also the only moment the engine writes its
expert-cache summary:

```
expert cache total: 99.1% route hits, 1.86 MiB read/token, 2.61 ms host wait/token
  (1.95 routes, 0.54 reads), 89.32 GiB allocated, 139.95 GiB prefetched (4.96 GiB dropped)
```

---

## 5. API

With the defaults:

| Route | Purpose |
| --- | --- |
| `GET /v1/models` | served ids, context, input modalities |
| `POST /v1/chat/completions` | chat: streaming, reasoning, tools, images |
| `POST /v1/completions`, `/completion` | plain completion |
| `POST /v1/responses` | Responses API |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/chat/completions/input_tokens` | token counting |
| `POST /tokenize`, `/apply-template` | tokenizer and template |
| `GET /health`, `/ready` | liveness / readiness |
| `GET /metrics`, `/slots`, `/props` | Prometheus and llama-server status |

Full request/response shapes, error bodies and usage counters are in
[API.md](API.md).

Example:

```sh
curl -sS http://127.0.0.1:8091/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Deepspire-V4.1-Flash-EXL3",
       "messages":[{"role":"user","content":"What is the capital of France? Give only the city name."}],
       "temperature":0,"max_tokens":64}'
```

`examples/` has ready-to-run variants (streaming, tools, image, Anthropic).

---

## 6. OpenCode

`examples/opencode.json` is an **example only**; it does not touch your current
OpenCode configuration. It uses an OpenAI-compatible provider pointing at
`http://127.0.0.1:8091/v1`, model `blackriver-deepriver-flash-1214`.

The V2 provider block, the reasoning-field compatibility setting, context
accounting and a worked example are in [OPENCODE.md](OPENCODE.md).

---

## 7. Logs and metrics

* Server log: `logs/deepriver.log`. Startup prints the discovered layout
  (`GGUF layout: 7 shards, Engram table in shard 3 of 7, 6 backbone shard(s)`),
  backbone and Engram sizes, the expert seed line, then
  `event=load_completed` with elapsed time, RSS, host availability and device
  usage.
* During a long prompt, `event=wide_prefill_acquire` / `wide_prefill_release`
  record the mapping decision, `map_ms` and the room before and after.
* `/metrics` exposes token, time, speculative and cache counters;
  `tools/stats.py` turns them into prefill/decode rates, TTFT, inter-token
  latency, lookup acceptance, prefix-cache hit rate, and adds GTT/host memory.
  DSpark acceptance is per response (`usage.draft_tokens*`); the expert-cache
  and SSD summaries are written at shutdown. See [METRICS.md](METRICS.md).
* `run/preflight.json` keeps the last preflight report (files, layout,
  compatibility, memory plan, workloads).

---

## 8. Coexistence and safety

* Default bind is loopback. Do not expose the port without reading upstream's
  exposure guidance: anyone who can reach it can use the model.
* ComfyUI running, or more than 4 GiB of foreign GTT, blocks startup unless you
  pass `--allow-coexist`. DeepRiver never stops, restarts or reconfigures the
  other workload.
* The `safe` profile leaves at least 16 GiB (or 12 % of RAM) free.
* `performance` proposes 85 GiB of cache with 6 GiB headroom; `maximum` has no
  cap and computes from live memory with 4 GiB headroom. Neither is permission
  to allocate: the resolved value is printed before launch and checked again by
  the engine.
* No profile prunes experts or lowers Engram precision; they only change how
  much of the 123.00 GiB expert set is resident.
* `stop.sh` only signals the process whose identity it recorded. If it refuses,
  read the printed command line; do not escalate by hand.

---

## 9. Routine checks

```sh
./stop.sh --status                       # is it running?
curl -fsS http://127.0.0.1:8091/health
curl -fsS http://127.0.0.1:8091/ready
tools/stats.py                           # one snapshot
tools/stats.py --watch 10                # interval rates
df -h /opt/deepriver/cache                # disk cache budget is 32 GiB
tail -n 50 logs/deepriver.log
```

Expect `/ready` to stay 503 until the expert seed finishes reading the cache
(~88.7 GiB). On the lab fork's 2 MiB device-page path a controlled restart
reaches `/ready` in **17.0–18.1 s** (seed 14.7–15.1 s: map 1.5–1.9 s, read
13.2 s at ~6.7 GiB/s; 16-worker O_DIRECT). The historical managed-memory path
took 92–102 s.

---

## 10. Troubleshooting

| Symptom | Check |
| --- | --- |
| preflight exit 3 | `python3 tools/model_compat_check.py --model-root "$MODEL_ROOT"` |
| preflight exit 4 | `python3 tools/memory_budget.py --model-root "$MODEL_ROOT" --context N --profile P` |
| preflight exit 6 | stop or finish the other GPU job, or authorise coexistence |
| server exits with "Engram shard …" | a shard is missing or mixed; compare sizes with `config/model-manifest.json` |
| `no shard holds the Engram table` | wrong directory or an incomplete download |
| load is very slow | the expert seed is reading ~88.7 GiB (~17–18 s on the lab device-page path; 92–102 s on the historical managed path) |
| first long prompt stalls | wide-prefill mapping failed and fell back; check `wide_prefill_acquire` and host `MemAvailable` |
| the first decodes of a session are 25–45% slower | the persisted hotness sidecar is absent/disabled or the cache is still settling after a process start; see [KNOWN_ISSUES.md](KNOWN_ISSUES.md) DR-01 |
| `stop.sh` refuses | the pid was reused; inspect the printed command line |
| `/metrics` has no expert-cache numbers | the summary is only written at shutdown |
