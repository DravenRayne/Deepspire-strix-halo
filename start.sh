#!/usr/bin/env bash
# BlackRiver DeepRiver Flash Server -- start.
#
# Loads nothing unless every gate passes AND the user confirms. Use --dry-run
# for a full preflight that never launches the server.
#
#   ./start.sh --dry-run            # preflight + effective configuration
#   ./start.sh                      # asks "type start to confirm"
#   ./start.sh --yes                # non-interactive confirmation
#   ./start.sh --yes --wait         # also wait for GET /ready
#
# This script never kills or stops anything, never tunes the system and never
# touches ComfyUI or any other workload.
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
CONFIG_FILE="${DEEPRIVER_CONFIG:-$PROJECT_DIR/config/deepriver.env}"
PYTHON3="${PYTHON3:-python3}"

DRY_RUN=0
ASSUME_YES=0
WAIT_READY=0
PRINT_ONLY=0
ALLOW_COEXIST_CLI=0
PROFILE_ID=""
PROFILE_CONTEXT=""
PROFILE_BACKBONE="mixed"
PROFILE_EXL3="none"
PROFILE_DEFAULTED=0
PROFILE_ALIASES=()
LIST_PROFILES=0
CONTEXT_CLI=""
EXL3_SIDECAR_CLI=""
EXL3_SIDECAR_CLI_PRESENT=0
EXL3_SUPPRESSED=0

usage() {
  sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  cat <<'EOF'

Options:
  --dry-run          Run every check, print the configuration, do not launch.
  --yes              Do not ask for confirmation (still refuses on failed gates).
  --wait             After launch, wait for GET /ready up to LOAD_TIMEOUT.
  --print-config     Print the effective configuration and exit.
  --allow-coexist    Allow launching beside ComfyUI/other GPU workloads.
  --config PATH      Use another configuration file.
  --profile ID       Start one of config/model-profiles.json's profiles.
                     Without --profile the default profile is used
                     (DEEPRIVER_DEFAULT_PROFILE, built-in default: flash).
  --exl3-expert-sidecar PATH
                     Use an EXL3 routed-expert sidecar (the default flash lane;
                     also EXL3_EXPERT_SIDECAR or DS41_EXL3_SIDECAR).
  --context N        Context tokens for this start (default: the configured value).
  --list-profiles    Print the profile table with the default marker and
                     availability and exit.
  -h, --help         This text.

Default profile: flash (EXL3 routed experts; fails closed without a verified
sidecar). The opt-in IQ2_XXS GGUF fallback is --profile flash-iq2.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --yes|-y) ASSUME_YES=1 ;;
    --wait) WAIT_READY=1 ;;
    --print-config) PRINT_ONLY=1; DRY_RUN=1 ;;
    --allow-coexist) ALLOW_COEXIST_CLI=1 ;;
    --config) CONFIG_FILE="${2:?--config needs a path}"; shift ;;
    --profile) PROFILE_ID="${2:?--profile needs an id}"; shift ;;
    --exl3-expert-sidecar)
      if (( $# < 2 )); then
        echo "start.sh: --exl3-expert-sidecar needs a path" >&2; exit 2
      fi
      EXL3_SIDECAR_CLI="$2"; EXL3_SIDECAR_CLI_PRESENT=1; shift ;;
    --exl3-expert-sidecar=*)
      EXL3_SIDECAR_CLI="${1#*=}"; EXL3_SIDECAR_CLI_PRESENT=1 ;;
    --context) CONTEXT_CLI="${2:?--context needs a token count}"; shift ;;
    --list-profiles) LIST_PROFILES=1; DRY_RUN=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "start.sh: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

trap 'rc=$?; echo "start.sh: failed at line $LINENO (exit $rc)" >&2' ERR

fail() { printf 'start.sh: %s\n' "$*" >&2; exit 1; }

exl3_setup_hint() {
  cat >&2 <<'EOF'
Deepspire's default EXL3 lane requires a verified routed-expert sidecar and
fails closed; it never silently falls back to GGUF.
  Set one up from the README Getting Started flow:
    ./scripts/setup-models.sh --models-dir /path/to/deepriver --write-config
    # or build/verify from a Mia EXL3 pack with tools/build_dsv41_expert_sidecar.py
  Then set EXL3_EXPERT_SIDECAR in config/deepriver.local.env.
  For the faster, lower-quality IQ2_XXS GGUF fallback:
    ./start.sh --profile flash-iq2 ...
EOF
}

exl3_fail() {
  printf 'start.sh: %s\n' "$*" >&2
  if [[ "$PROFILE_EXL3" == sidecar ]]; then
    exl3_setup_hint
  fi
  exit 1
}

# Normalize a decimal-only string to base 10 without Bash's octal rules
# (08 would otherwise be an arithmetic error and 0010 would be octal 8).
normalize_decimal() {
  local value="$1"
  while [[ "$value" == 0* && "$value" != 0 ]]; do
    value="${value#0}"
  done
  printf '%s' "$value"
}

require_decimal() {
  local name="$1" value="$2"
  if [[ -z "$value" || ! "$value" =~ ^[0-9]+$ ]]; then
    fail "$name must be a decimal integer (got '$value')"
  fi
  normalize_decimal "$value"
}

# --- configuration ---------------------------------------------------------

# Load the optional base configuration (DEEPRIVER_BASE_CONFIG), the selected
# file, and the untracked local overlay in the same order stop.sh does.
# shellcheck source=scripts/load-config.sh
source "$PROJECT_DIR/scripts/load-config.sh"
deepriver_load_config "$PROJECT_DIR" "$CONFIG_FILE" start.sh || exit $?

# A caller (BlackRiver Workspace) may request the stricter admission-aware
# memory profile for this launch; direct CLI runs keep config/deepriver.env's
# MEMORY_PROFILE. The preflight still computes the cache from live memory.
if [[ -n "${DEEPRIVER_MEMORY_PROFILE:-}" ]]; then
  MEMORY_PROFILE="$DEEPRIVER_MEMORY_PROFILE"
fi

: "${HOST:=127.0.0.1}"
: "${PORT:=8091}"
: "${SERVED_MODEL_NAME:=blackriver-deepriver-flash-1214}"
: "${SERVED_MODEL_ALIAS:=}"
: "${CONTEXT:=32768}"
: "${SESSIONS:=1}"
: "${MEMORY_PROFILE:=safe}"
: "${EXPERT_CACHE_BYTES:=}"
: "${STREAM_EXPERTS:=1}"
: "${ALLOW_COEXIST:=0}"
: "${DSPARK_ENABLED:=0}"
: "${VISION_ENABLED:=0}"
# CACHE_DISK is a directory; an empty or unset value means the project cache,
# as the configuration documents. The reserved words below disable the disk
# tier for real: they used to be passed through as a directory name, which
# created and used a cache called "off". Keep CACHE_DISK itself as sourced so
# preflight sees the same raw setting.
: "${CACHE_DISK:=}"
case "${CACHE_DISK}" in
  off|none|no|0) CACHE_DISK_DIR="" ;;
  "") CACHE_DISK_DIR="$PROJECT_DIR/cache" ;;
  *) CACHE_DISK_DIR="$CACHE_DISK" ;;
esac
: "${CACHE_RAM_BYTES:=}"
: "${CACHE_DISK_BYTES:=}"
: "${LOG_PROGRESS:=0}"
: "${SERVER_BINARY:=$PROJECT_DIR/bin/gufo}"
: "${LOG_DIR:=$PROJECT_DIR/logs}"
: "${RUN_DIR:=$PROJECT_DIR/run}"
: "${LOG_LEVEL:=info}"
: "${STOP_TIMEOUT:=120}"
: "${LOAD_TIMEOUT:=900}"
: "${EXTRA_ARGS:=}"
: "${THINK:=auto}"
: "${REASONING_EFFORT:=auto}"
: "${PREFILL_BATCH:=2048}"
# EXL3 routed-expert sidecar directory (the default flash lane requires it;
# flash-iq2 suppresses it). Not assigned by the tracked config, so the local
# overlay or the caller's environment supplies it; --exl3-expert-sidecar and
# the flash/flash-exl3 profile resolve it explicitly.
: "${EXL3_EXPERT_SIDECAR:=}"
: "${DEEPRIVER_DEFAULT_PROFILE:=flash}"

# Normalize and validate numeric configuration before any arithmetic or
# child process sees it. Empty optional byte budgets keep their meaning.
PORT="$(require_decimal PORT "$PORT")"
SESSIONS="$(require_decimal SESSIONS "$SESSIONS")"
CONTEXT="$(require_decimal CONTEXT "$CONTEXT")"
if (( CONTEXT < 512 || CONTEXT > 2097152 )); then
  fail "CONTEXT must be 512..2097152 tokens (got '$CONTEXT')"
fi
if [[ -n "$EXPERT_CACHE_BYTES" ]]; then
  EXPERT_CACHE_BYTES="$(require_decimal EXPERT_CACHE_BYTES "$EXPERT_CACHE_BYTES")"
  if (( EXPERT_CACHE_BYTES == 0 )); then
    fail "EXPERT_CACHE_BYTES must be positive when set (empty means automatic)"
  fi
fi
case "${CACHE_RAM_BYTES,,}" in
  ""|off|none|no|0)
    case "${CACHE_RAM_BYTES,,}" in
      off|none|no|0) CACHE_RAM_BYTES="off" ;;
      "") CACHE_RAM_BYTES="" ;;
    esac
    ;;
  *)
    CACHE_RAM_BYTES="$(require_decimal CACHE_RAM_BYTES "$CACHE_RAM_BYTES")"
    if [[ "$CACHE_RAM_BYTES" == 0 ]]; then CACHE_RAM_BYTES="off"; fi
    ;;
esac
if [[ -n "$CACHE_DISK_BYTES" ]]; then
  CACHE_DISK_BYTES="$(require_decimal CACHE_DISK_BYTES "$CACHE_DISK_BYTES")"
fi
LOAD_TIMEOUT="$(require_decimal LOAD_TIMEOUT "$LOAD_TIMEOUT")"
STOP_TIMEOUT="$(require_decimal STOP_TIMEOUT "$STOP_TIMEOUT")"
PREFILL_BATCH="$(require_decimal PREFILL_BATCH "$PREFILL_BATCH")"
if (( PREFILL_BATCH < 16 || PREFILL_BATCH > 4096 || PREFILL_BATCH % 16 != 0 )); then
  fail "PREFILL_BATCH must be a multiple of 16 in 16..4096 tokens (got '$PREFILL_BATCH')"
fi

if [[ "$ALLOW_COEXIST_CLI" == 1 ]]; then ALLOW_COEXIST=1; fi

# --- model profiles --------------------------------------------------------
# One backbone, four published names. A profile only decides which Engram table
# is streamed and whether an adapter is applied; both are startup-time choices,
# so nothing is duplicated and the backbone is never reloaded for a profile
# change. Everything a profile needs is resolved and verified here, before the
# server is launched, so an unavailable profile fails loudly instead of serving
# a different one.
PROFILES_FILE="$PROJECT_DIR/config/model-profiles.json"
profile_field() {
  "$PYTHON3" - "$PROFILES_FILE" "$1" "$2" <<'PYEOF'
import json, sys
path, ident, key = sys.argv[1:4]
doc = json.load(open(path))
for p in doc["profiles"]:
    if p["id"] == ident:
        v = p.get(key)
        print("" if v is None else (str(v).lower() if isinstance(v, bool) else v))
        raise SystemExit(0)
raise SystemExit(3)
PYEOF
}
profile_caps() {
  "$PYTHON3" - "$PROFILES_FILE" "$1" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1]))
for p in doc["profiles"]:
    if p["id"] == sys.argv[2]:
        print(" ".join(p.get("capabilities", [])))
        raise SystemExit(0)
raise SystemExit(3)
PYEOF
}
profile_aliases() {
  "$PYTHON3" - "$PROFILES_FILE" "$1" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1]))
for p in doc["profiles"]:
    if p["id"] == sys.argv[2]:
        names = []
        if p.get("alias"):
            names.append(p["alias"])
        for name in p.get("aliases") or []:
            if name and name not in names:
                names.append(name)
        for name in names:
            print(name)
        raise SystemExit(0)
raise SystemExit(3)
PYEOF
}
native_capability() {
  "$PYTHON3" - "$PROJECT_DIR/config/native-capabilities.json" "$1" <<'PYEOF'
import json, sys
try:
    doc = json.load(open(sys.argv[1]))
except OSError:
    print("false"); raise SystemExit(0)
print("true" if doc.get(sys.argv[2]) is True else "false")
PYEOF
}
native_model_root() {
  local r="${NATIVE_MODEL_ROOT:-}"
  if [[ -z "$r" && -n "${MODEL_ROOT:-}" ]]; then
    r="$(dirname -- "$(dirname -- "$MODEL_ROOT")")/DeepSeek-V4.1-Flash-1214-Native-Lossless"
  fi
  printf '%s' "$r"
}
native_first_shard() {
  local r; r="$(native_model_root)"
  # Missing optional model directories are expected here; never let pipefail
  # turn a failed probe into an ERR-trap message during --list-profiles.
  find "$r" -maxdepth 1 -name '*-00001-of-*.gguf' -print 2>/dev/null | sort | head -n1 || true
}
turbo_model_root() {
  local r="${TURBO_MODEL_ROOT:-}"
  if [[ -z "$r" && -n "${MODEL_ROOT:-}" ]]; then
    r="$(dirname -- "$(dirname -- "$MODEL_ROOT")")/DeepSeek-V4.1-Flash-1214-Turbo"
  fi
  printf '%s' "$r"
}
turbo_first_shard() {
  local r; r="$(turbo_model_root)"
  find "$r" -maxdepth 1 -name '*-00001-of-*.gguf' -print 2>/dev/null | sort | head -n1 || true
}
profile_path() {
  # engram|adapter -> path, from the site configuration or the checkpoint layout.
  local kind="$1" root="${MODEL_ROOT:-}" p=""
  if [[ "$kind" == engram ]]; then
    p="${ENGRAM_MXFP8_PATH:-}"
    if [[ -z "$p" && -n "${MODEL_HOME:-}" ]]; then
      # The table sits beside the checkpoint directories, whatever the
      # selected backbone's depth.
      p="$(dirname -- "$MODEL_HOME")/DeepSeek-V4.1-Flash-1214-engram-MXFP8/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"
    fi
    if [[ -z "$p" && -n "$root" ]]; then
      p="$(dirname -- "$(dirname -- "$root")")/DeepSeek-V4.1-Flash-1214-engram-MXFP8/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file"
    fi
  else
    p="${ADAPTER_UNCENSORED_PATH:-}"
    if [[ -z "$p" ]]; then
      # The adapter ships with the mixed checkpoint, not with the native
      # backbone; resolve it from MODEL_HOME when that is set.
      p="${MODEL_HOME:-$(dirname -- "$root")}/lora/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf"
    fi
  fi
  printf '%s' "$p"
}
exl3_sidecar_setting() {
  local p="${EXL3_EXPERT_SIDECAR:-}"
  if [[ -z "$p" ]]; then p="${DS41_EXL3_SIDECAR:-}"; fi
  printf '%s' "$p"
}
print_profiles() {
  local exl3_path
  exl3_path="$(exl3_sidecar_setting)"
  if (( EXL3_SIDECAR_CLI_PRESENT )); then exl3_path="$EXL3_SIDECAR_CLI"; fi
  "$PYTHON3" - "$PROFILES_FILE" "$(profile_path engram)" "$(profile_path adapter)" \
    "$(native_model_root)" "$(native_first_shard)" "$PROJECT_DIR/config/native-capabilities.json" \
    "$(turbo_model_root)" "$(turbo_first_shard)" "$exl3_path" <<'PYEOF'
import json, glob, os, sys
path, mx, ad, native_root, native_first, caps_path, turbo_root, turbo_first, exl3_path = sys.argv[1:10]
doc = json.load(open(path))
try:
    caps = json.load(open(caps_path))
except OSError:
    caps = {}
need = {"native-decode": "decode", "native-prefill": "prefill", "native-adapter": "adapter"}

def availability(p):
    reasons = []
    if p.get("backbone", "mixed") == "native":
        if not native_first:
            reasons.append(f"needs the native backbone in {native_root}")
        if not os.path.exists(os.path.join(native_root, "native-manifest.json")):
            reasons.append("needs native-manifest.json")
    if p.get("backbone", "mixed") == "turbo":
        if not turbo_first:
            reasons.append(f"needs the Turbo candidate in {turbo_root}")
        if not os.path.exists(os.path.join(turbo_root, "turbo-manifest.json")):
            reasons.append("needs turbo-manifest.json")
    if p["engram"] == "external" and (not mx or not os.access(mx, os.R_OK)):
        reasons.append(f"needs {mx or '<engram path not set>'}")
    if p["adapter"] != "none" and (not ad or not os.access(ad, os.R_OK)):
        reasons.append(f"needs {ad or '<adapter path not set>'}")
    if p.get("exl3", "none") == "sidecar":
        if not exl3_path:
            reasons.append("needs EXL3_EXPERT_SIDECAR (or --exl3-expert-sidecar)")
        elif (not os.path.isdir(exl3_path) or
              not os.access(os.path.join(exl3_path, "manifest.tsv"), os.R_OK)):
            reasons.append(f"needs readable EXL3 sidecar manifest in {exl3_path}")
    for cap in p.get("capabilities", []):
        if caps.get(need.get(cap, cap)) is not True:
            reasons.append(f"needs runtime capability {cap}")
    return reasons

default_id = doc.get("default") or next(
    (p["id"] for p in doc["profiles"] if p.get("default") is True), "")
print(f"{'id':24s} {'default':7s} {'backbone':8s} {'engram':9s} {'adapter':11s} {'exl3':8s} {'available':9s} name")
for p in doc["profiles"]:
    reasons = availability(p)
    is_default = "yes" if p["id"] == default_id else ""
    print(f"{p['id']:24s} {is_default:7s} {p.get('backbone','mixed'):8s} {p['engram']:9s} "
          f"{p['adapter']:11s} {p.get('exl3','none'):8s} "
          f"{'yes' if not reasons else 'NO':9s} {p['name']}")
    for r in reasons:
        print(f"{'':24s} {r}")
PYEOF
}
if [[ "$LIST_PROFILES" == 1 ]]; then
  print_profiles
  exit 0
fi
if [[ -z "$PROFILE_ID" ]]; then
  case "${DEEPRIVER_DEFAULT_PROFILE,,}" in
    ""|none|off|no|0) ;;
    *)
      PROFILE_ID="$DEEPRIVER_DEFAULT_PROFILE"
      PROFILE_DEFAULTED=1
      ;;
  esac
fi
if [[ -n "$PROFILE_ID" ]]; then
  if [[ ! -r "$PROFILES_FILE" ]]; then
    echo "start.sh: profile table not found: $PROFILES_FILE" >&2; exit 2
  fi
  p_name="$(profile_field "$PROFILE_ID" name || true)"
  if [[ -z "$p_name" ]]; then
    if [[ "$PROFILE_DEFAULTED" == 1 ]]; then
      echo "start.sh: unknown default profile '$PROFILE_ID' (from DEEPRIVER_DEFAULT_PROFILE; see ./start.sh --list-profiles)" >&2
    else
      echo "start.sh: unknown profile '$PROFILE_ID' (see ./start.sh --list-profiles)" >&2
    fi
    exit 2
  fi
  PROFILE_ALIASES=()
  mapfile -t PROFILE_ALIASES < <(profile_aliases "$PROFILE_ID" || true)
  p_backbone="$(profile_field "$PROFILE_ID" backbone || true)"
  : "${p_backbone:=mixed}"
  p_engram="$(profile_field "$PROFILE_ID" engram)"
  p_adapter="$(profile_field "$PROFILE_ID" adapter)"
  p_context="$(profile_field "$PROFILE_ID" context || true)"
  p_dspark="$(profile_field "$PROFILE_ID" dspark || true)"
  p_exl3="$(profile_field "$PROFILE_ID" exl3 || true)"
  : "${p_exl3:=none}"
  case "$p_exl3" in
    none|sidecar) ;;
    *) echo "start.sh: profile '$PROFILE_ID' has an unknown exl3 selector '$p_exl3'" >&2; exit 2 ;;
  esac
  PROFILE_BACKBONE="$p_backbone"
  PROFILE_EXL3="$p_exl3"
  if [[ "$p_backbone" == native ]]; then
    n_root="$(native_model_root)"
    n_first="$(native_first_shard)"
    if [[ -z "$n_first" || ! -r "$n_first" ]]; then
      echo "start.sh: profile '$PROFILE_ID' needs the native backbone shards in $n_root" >&2
      echo "  build them with scripts/convert-native.sh (see docs/NATIVE.md)" >&2
      exit 2
    fi
    if [[ ! -r "$n_root/native-manifest.json" ]]; then
      echo "start.sh: profile '$PROFILE_ID' needs $n_root/native-manifest.json (tools/native_manifest.py)" >&2
      exit 2
    fi
    for cap in $(profile_caps "$PROFILE_ID"); do
      key="${cap#native-}"
      if [[ "$(native_capability "$key")" != true ]]; then
        echo "start.sh: profile '$PROFILE_ID' requires runtime capability $cap, which this build has not validated" >&2
        exit 2
      fi
    done
    MODEL_ROOT="$n_root"
    FIRST_SHARD="$n_first"
    export MODEL_ROOT FIRST_SHARD
    export DS41_NATIVE_BACKBONE=1
    # Keep the checkpoint's F32 routers instead of the BF16 narrowing.
    export DS41_F32_ROUTERS=1
    # Native MXFP4 experts use the FP16 matrix-core prompt kernel (routed_f16)
    # for wide batches, so the native profile gets the same prefill window as
    # the mixed profiles. Smaller batches keep the grouped decode kernel.
    : "${DS41_PREFILL_BATCH:=2048}"
    export DS41_PREFILL_BATCH
  elif [[ "$p_backbone" == turbo ]]; then
    t_root="$(turbo_model_root)"
    t_first="$(turbo_first_shard)"
    if [[ -z "$t_first" || ! -r "$t_first" ]]; then
      echo "start.sh: profile '$PROFILE_ID' needs the Turbo candidate shards in $t_root" >&2
      exit 2
    fi
    if [[ ! -r "$t_root/turbo-manifest.json" ]]; then
      echo "start.sh: profile '$PROFILE_ID' needs $t_root/turbo-manifest.json" >&2
      exit 2
    fi
    MODEL_ROOT="$t_root"
    FIRST_SHARD="$t_first"
    export MODEL_ROOT FIRST_SHARD
    # The Turbo candidate uses the native dense shard (MXFP8/BF16/F32) and
    # mixed-precision routed experts; keep the F32 routers untouched.
    export DS41_F32_ROUTERS=1
    : "${DS41_PREFILL_BATCH:=2048}"
    export DS41_PREFILL_BATCH
  elif [[ "$p_backbone" != mixed ]]; then
    echo "start.sh: profile '$PROFILE_ID' has an unknown backbone '$p_backbone'" >&2
    exit 2
  fi
  case "$p_engram" in
    embedded) unset DS41_ENGRAM_PATH ;;
    external)
      engram_path="$(profile_path engram)"
      if [[ ! -r "${engram_path:-/nonexistent}" ]]; then
        echo "start.sh: profile '$PROFILE_ID' needs the MXFP8 Engram table; set ENGRAM_MXFP8_PATH (looked for: ${engram_path:-<unset>})" >&2
        exit 2
      fi
      export DS41_ENGRAM_PATH="$engram_path" ;;
    *) echo "start.sh: profile '$PROFILE_ID' has an unknown engram selector '$p_engram'" >&2; exit 2 ;;
  esac
  case "$p_adapter" in
    none) unset DS41_LORA DS41_LORA_SCALE ;;
    *)
      adapter_path="$(profile_path adapter)"
      if [[ ! -r "${adapter_path:-/nonexistent}" ]]; then
        echo "start.sh: profile '$PROFILE_ID' needs the $p_adapter adapter; set ADAPTER_${p_adapter^^}_PATH (looked for: ${adapter_path:-<unset>})" >&2
        exit 2
      fi
      export DS41_LORA="$adapter_path"
      : "${DS41_LORA_SCALE:=1}"
      export DS41_LORA_SCALE ;;
  esac
  # Profiles that name a context window are distinct configurations and fix it
  # exactly; a conflicting --context is rejected below rather than silently
  # serving a window that is not the selected profile.
  if [[ -n "$p_context" ]]; then
    if ! [[ "$p_context" =~ ^[0-9]+$ ]]; then
      echo "start.sh: profile '$PROFILE_ID' has an invalid context '$p_context'" >&2
      exit 2
    fi
    p_context="$(normalize_decimal "$p_context")"
    if (( p_context < 512 || p_context > 2097152 )); then
      echo "start.sh: profile '$PROFILE_ID' has an invalid context '$p_context'" >&2
      exit 2
    fi
    PROFILE_CONTEXT="$p_context"
    CONTEXT="$p_context"
    export CONTEXT
  fi
  # The validated compact IQ2_XS DSpark drafter is selected declaratively so
  # native profiles never depend on whichever drafter a site config names.
  case "$p_dspark" in
    '') ;;
    compact)
      n_dspark="${NATIVE_DSPARK_MODEL:-${COMPACT_DSPARK_MODEL:-}}"
      if [[ -z "$n_dspark" ]]; then
        dspark_base="${MODEL_HOME:-$(dirname -- "${MODEL_ROOT:-}")}"
        dspark_base="$(dirname -- "$dspark_base")"
        n_dspark="$dspark_base/DeepSeek-V4.1-Flash-1214-DSpark-IQ2XS/DeepSeek-V4.1-Flash-1214-DSpark-IQ2XS.gguf"
      fi
      if [[ ! -r "$n_dspark" ]]; then
        echo "start.sh: profile '$PROFILE_ID' needs the compact IQ2_XS DSpark drafter; set NATIVE_DSPARK_MODEL (looked for: $n_dspark)" >&2
        exit 2
      fi
      DSPARK_MODEL="$n_dspark"
      DSPARK_ENABLED=1
      export DSPARK_MODEL DSPARK_ENABLED
      ;;
    none|off)
      DSPARK_ENABLED=0
      export DSPARK_ENABLED
      ;;
    *)
      echo "start.sh: profile '$PROFILE_ID' has an unknown dspark selector '$p_dspark'" >&2
      exit 2
      ;;
  esac
  # The published profile name is primary; legacy identifiers stay working
  # aliases so existing clients keep resolving.
  SERVED_MODEL_NAME="$p_name"
  SERVED_MODEL_ALIAS=""
  _filtered_aliases=()
  for _profile_alias in "${PROFILE_ALIASES[@]}"; do
    if [[ -n "$_profile_alias" && "$_profile_alias" != "$SERVED_MODEL_NAME" ]]; then
      _filtered_aliases+=("$_profile_alias")
    fi
  done
  if (( ${#_filtered_aliases[@]} )); then
    PROFILE_ALIASES=("${_filtered_aliases[@]}")
  else
    PROFILE_ALIASES=()
  fi
  unset _profile_alias _filtered_aliases
  export DEEPRIVER_PROFILE="$PROFILE_ID"
fi


export DEEPRIVER_CONFIG="$CONFIG_FILE"

mkdir -p "$LOG_DIR" "$RUN_DIR" "$PROJECT_DIR/cache"

# --- helpers ---------------------------------------------------------------

say()  { printf '%s\n' "$*"; }

# The engine links ROCm by rpath, but a large shared allocation only succeeds
# when the process resolves the ROCm runtime libraries the way a login shell
# does. A launcher started from a desktop application does not inherit that
# search path, and the failure is a bare "decoder allocation failed" at session
# creation. Put the path back here so the launcher is independent of the caller;
# ROCM_LIB_PATHS overrides the discovery.
if [[ -z "${ROCM_LIB_PATHS:-}" ]]; then
  rocm_libs=()
  for d in "${ROCM_PATH:-/opt/rocm}/lib"            "${ROCM_PATH:-/opt/rocm}"/core-*/lib            "${ROCM_PATH:-/opt/rocm}"/core-*/lib/llvm/lib; do
    [[ -d "$d" ]] && rocm_libs+=("$d")
  done
else
  read -r -a rocm_libs <<<"$ROCM_LIB_PATHS"
fi
if (( ${#rocm_libs[@]} )); then
  joined=""
  for d in "${rocm_libs[@]}"; do
    [[ -d "$d" ]] || continue
    case ":${LD_LIBRARY_PATH:-}:" in *":$d:"*) continue ;; esac
    joined="${joined:+$joined:}$d"
  done
  if [[ -n "$joined" ]]; then
    LD_LIBRARY_PATH="${joined}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LD_LIBRARY_PATH
  fi
fi

# A context chosen for this start. It is applied after the configuration so it
# always wins, and it is validated before the preflight sizes the KV budget. The
# engine's configured maximum stays the default; this only lowers it for a start
# that does not need the whole window.
if [[ -n "${CONTEXT_CLI:-}" ]]; then
  if ! [[ "$CONTEXT_CLI" =~ ^[0-9]+$ ]]; then
    echo "start.sh: --context must be 512..2097152 tokens" >&2
    exit 2
  fi
  CONTEXT_CLI="$(normalize_decimal "$CONTEXT_CLI")"
  if (( CONTEXT_CLI < 512 || CONTEXT_CLI > 2097152 )); then
    echo "start.sh: --context must be 512..2097152 tokens" >&2
    exit 2
  fi
  if [[ -n "$PROFILE_CONTEXT" && "$CONTEXT_CLI" != "$PROFILE_CONTEXT" ]]; then
    echo "start.sh: profile '$PROFILE_ID' is fixed at $PROFILE_CONTEXT tokens; --context $CONTEXT_CLI would not match it" >&2
    exit 2
  fi
  CONTEXT="$CONTEXT_CLI"
  if [[ -z "$PROFILE_CONTEXT" ]]; then
    say "  context override  $CONTEXT tokens for this start"
  fi
fi

require_cmd() {
  command -v "$1" >/dev/null 2>&1 || fail "required command not found: $1"
}

# --- preconditions ---------------------------------------------------------

require_cmd "$PYTHON3"
[[ -d "$PROJECT_DIR/tools" ]] || fail "tools/ directory missing"

FIRST_SHARD="${FIRST_SHARD:-}"
if [[ -z "$FIRST_SHARD" ]]; then
  [[ -n "${MODEL_ROOT:-}" ]] || fail "MODEL_ROOT is not set in $CONFIG_FILE"
  mapfile -t _candidates < <(find "$MODEL_ROOT" -maxdepth 1 -name '*-00001-of-*.gguf' -print 2>/dev/null | sort)
  [[ ${#_candidates[@]} -eq 1 ]] || fail "expected exactly one *-00001-of-*.gguf in $MODEL_ROOT, found ${#_candidates[@]}"
  FIRST_SHARD="${_candidates[0]}"
fi
[[ -r "$FIRST_SHARD" ]] || fail "first shard not readable: $FIRST_SHARD"

DSPARK_ARG=()
if [[ "$DSPARK_ENABLED" == 1 ]]; then
  [[ -n "${DSPARK_MODEL:-}" && -r "$DSPARK_MODEL" ]] || fail "DSPARK_ENABLED=1 but DSPARK_MODEL is missing or unreadable"
  DSPARK_ARG=(--speculative dspark --dspark-model "$DSPARK_MODEL")
fi

MMPROJ_ARG=()
if [[ "$VISION_ENABLED" == 1 ]]; then
  [[ -n "${MMPROJ_MODEL:-}" && -r "$MMPROJ_MODEL" ]] || fail "VISION_ENABLED=1 but MMPROJ_MODEL is missing or unreadable"
  MMPROJ_ARG=(--mmproj "$MMPROJ_MODEL")
fi

# --- duplicate instance ----------------------------------------------------

PID_FILE="$RUN_DIR/deepriver.pid"
PROC_FILE="$RUN_DIR/deepriver.process.json"

if [[ -f "$PID_FILE" ]]; then
  candidate="$(head -n1 "$PID_FILE" | tr -dc '0-9')"
  if [[ -n "$candidate" && -d "/proc/$candidate" ]]; then
    cmdline="$(tr '\0' ' ' < "/proc/$candidate/cmdline" 2>/dev/null || true)"
    if [[ "$cmdline" == *"$SERVER_BINARY"* && "$cmdline" == *"serve"* ]]; then
      fail "DeepRiver is already running (pid $candidate). Use ./stop.sh first."
    fi
    fail "pid $candidate from $PID_FILE is alive but is not DeepRiver:
  $cmdline
  Inspect that process yourself; remove $PID_FILE only if it is stale."
  fi
  say "start.sh: removing stale pid file (the recorded process is gone)"
  rm -f "$PID_FILE" "$PROC_FILE"
fi

# --- preflight (read-only, no weights) -------------------------------------

# Parse EXTRA_ARGS with shell quoting rules once; the same token array feeds
# preflight resolution and the final server command (shlex, not bash word
# splitting).
EXTRA_TOKENS=()
if [[ -n "$EXTRA_ARGS" ]]; then
  _extra_token_file="$(mktemp "$RUN_DIR/extra-args.XXXXXX")"
  if ! "$PYTHON3" "$PROJECT_DIR/tools/shell_args.py" "$EXTRA_ARGS" >"$_extra_token_file"; then
    rm -f "$_extra_token_file"
    fail "invalid EXTRA_ARGS; check shell quoting"
  fi
  mapfile -d '' -t EXTRA_TOKENS <"$_extra_token_file"
  rm -f "$_extra_token_file"
fi

# Resolve one effective prefill batch before Model::Load and use it for the
# planner, engine allocation and runner scheduling. The runtime clamps the
# allocation to prefill_batch/16*16 with a minimum of 16, so every other
# value is rejected once here rather than drifting between planner/engine.
if ! [[ "$PREFILL_BATCH" =~ ^[0-9]+$ ]]; then
  fail "PREFILL_BATCH must be a decimal integer (got '$PREFILL_BATCH')"
fi
PREFILL_BATCH="$(normalize_decimal "$PREFILL_BATCH")"
if (( PREFILL_BATCH < 16 || PREFILL_BATCH > 4096 || PREFILL_BATCH % 16 != 0 )); then
  fail "PREFILL_BATCH must be a multiple of 16 in 16..4096 tokens (got '$PREFILL_BATCH')"
fi
export DS41_PREFILL_BATCH="$PREFILL_BATCH"

# Resolve the EXL3 sidecar path once so preflight budgets the same model the
# server will load: start.sh --exl3-expert-sidecar wins, then EXTRA_ARGS, then
# EXL3_EXPERT_SIDECAR (local overlay or environment), then the engine's
# DS41_EXL3_SIDECAR fallback. The default flash (and legacy flash-exl3) profile
# requires the sidecar and fails closed without it. Opt-in non-EXL3 profiles
# such as flash-iq2 stay on their GGUF lane even when EXL3_EXPERT_SIDECAR is
# set globally; an explicit flag/EXTRA_ARGS still overrides.
EXL3_SIDECAR="$(exl3_sidecar_setting)"
EXL3_EXTRA_PRESENT=0
EXL3_SIDECAR_FROM_EXTRA=0
for ((i = 0; i < ${#EXTRA_TOKENS[@]}; i++)); do
  case "${EXTRA_TOKENS[$i]}" in
    --exl3-expert-sidecar)
      EXL3_EXTRA_PRESENT=1
      if (( i + 1 >= ${#EXTRA_TOKENS[@]} )); then
        fail "--exl3-expert-sidecar needs a value"
      fi
      EXL3_SIDECAR="${EXTRA_TOKENS[$((i + 1))]}"
      EXL3_SIDECAR_FROM_EXTRA=1
      ((i++)) || true
      ;;
    --exl3-expert-sidecar=*)
      EXL3_EXTRA_PRESENT=1
      EXL3_SIDECAR="${EXTRA_TOKENS[$i]#*=}"
      EXL3_SIDECAR_FROM_EXTRA=1
      ;;
  esac
done
if (( EXL3_SIDECAR_CLI_PRESENT && EXL3_EXTRA_PRESENT )); then
  fail "--exl3-expert-sidecar given both on the start.sh command line and in EXTRA_ARGS"
fi
if (( EXL3_SIDECAR_CLI_PRESENT )); then
  if [[ -z "$EXL3_SIDECAR_CLI" ]]; then
    fail "--exl3-expert-sidecar must not be empty"
  fi
  EXL3_SIDECAR="$EXL3_SIDECAR_CLI"
  EXL3_SIDECAR_FROM_EXTRA=0
elif (( EXL3_EXTRA_PRESENT )); then
  if [[ -z "$EXL3_SIDECAR" ]]; then
    fail "--exl3-expert-sidecar in EXTRA_ARGS must not be empty"
  fi
fi
if [[ -n "$PROFILE_ID" && "$PROFILE_EXL3" != sidecar ]] \
   && (( EXL3_SIDECAR_CLI_PRESENT == 0 && EXL3_EXTRA_PRESENT == 0 )); then
  EXL3_SIDECAR=""
  EXL3_SUPPRESSED=1
  # Both the launcher variable and the engine's own fallback must be scrubbed
  # from the preflight and server environments.
  unset EXL3_EXPERT_SIDECAR DS41_EXL3_SIDECAR
fi
if [[ -n "$PROFILE_ID" && "$PROFILE_EXL3" == sidecar && -z "$EXL3_SIDECAR" ]]; then
  exl3_fail "profile '$PROFILE_ID' needs a verified EXL3 routed-expert sidecar, but none is configured"
fi
if [[ -n "$EXL3_SIDECAR" ]]; then
  [[ -d "$EXL3_SIDECAR" ]] || exl3_fail "EXL3 sidecar directory not found: $EXL3_SIDECAR"
  [[ -r "$EXL3_SIDECAR/manifest.tsv" ]] || exl3_fail "EXL3 sidecar manifest not readable: $EXL3_SIDECAR/manifest.tsv"
  if [[ "$PROFILE_BACKBONE" != mixed || "${DS41_NATIVE_BACKBONE:-}" == 1 ]]; then
    fail "--exl3-expert-sidecar is only supported with the mixed GGUF backbone"
  fi
fi

# Reject EXTRA_ARGS that repeat a generated server option or each other before
# preflight, matching the engine's duplicate-option rejection.
declare -A GENERATED_OPTS=()
_generated=(
  --model --served-model-name --host --port --context --sessions --log-level
  --expert-cache-bytes
)
for _opt in "${_generated[@]}"; do GENERATED_OPTS["$_opt"]=1; done
if [[ "$STREAM_EXPERTS" == 1 ]]; then GENERATED_OPTS[--stream-experts]=1; fi
if [[ -n "$EXL3_SIDECAR" && "$EXL3_SIDECAR_FROM_EXTRA" != 1 ]]; then
  GENERATED_OPTS[--exl3-expert-sidecar]=1
fi
if (( ${#DSPARK_ARG[@]} )); then
  GENERATED_OPTS[--speculative]=1
  GENERATED_OPTS[--dspark-model]=1
fi
if (( ${#MMPROJ_ARG[@]} )); then GENERATED_OPTS[--mmproj]=1; fi
if [[ -n "${DS41_LORA:-}" ]]; then
  GENERATED_OPTS[--lora]=1
  GENERATED_OPTS[--lora-scaled]=1
fi
if [[ -n "$CACHE_DISK_DIR" ]]; then
  GENERATED_OPTS[--cache-disk]=1
  [[ -n "$CACHE_DISK_BYTES" ]] && GENERATED_OPTS[--cache-disk-bytes]=1
fi
if [[ -n "$CACHE_RAM_BYTES" ]]; then GENERATED_OPTS[--cache-ram-bytes]=1; fi
if [[ "$LOG_PROGRESS" == 1 ]]; then GENERATED_OPTS[--log-progress]=1; fi
if [[ -n "$THINK" ]]; then GENERATED_OPTS[--think]=1; fi
if [[ -n "$REASONING_EFFORT" ]]; then GENERATED_OPTS[--reasoning-effort]=1; fi
declare -A EXTRA_SEEN=()
for _token in "${EXTRA_TOKENS[@]}"; do
  [[ "$_token" == --* ]] || continue
  _name="${_token%%=*}"
  if [[ -n "${GENERATED_OPTS[$_name]:-}" ]]; then
    fail "EXTRA_ARGS option $_name duplicates an option generated by start.sh"
  fi
  if [[ -n "${EXTRA_SEEN[$_name]:-}" ]]; then
    fail "EXTRA_ARGS repeats option $_name"
  fi
  EXTRA_SEEN["$_name"]=1
done

PRE_ARGS=(--config "$CONFIG_FILE" --context "$CONTEXT" --sessions "$SESSIONS"
          --profile "$MEMORY_PROFILE" --prefill-batch "$PREFILL_BATCH")
if [[ -n "$EXPERT_CACHE_BYTES" ]]; then PRE_ARGS+=(--expert-cache-bytes "$EXPERT_CACHE_BYTES"); fi
if (( EXL3_SUPPRESSED )); then PRE_ARGS+=(--disable-exl3); fi
if [[ -n "$EXL3_SIDECAR" ]]; then PRE_ARGS+=(--exl3-expert-sidecar "$EXL3_SIDECAR"); fi
if [[ -n "${DS41_LORA:-}" ]]; then
  [[ -r "$DS41_LORA" ]] || fail "DS41_LORA is set but not readable: $DS41_LORA"
  PRE_ARGS+=(--lora "$DS41_LORA")
fi
if [[ "$ALLOW_COEXIST" == 1 ]]; then PRE_ARGS+=(--allow-coexist); fi

PRE_JSON="$RUN_DIR/preflight.json"
trap - ERR
set +e
"$PYTHON3" "$PROJECT_DIR/tools/preflight.py" "${PRE_ARGS[@]}" --json >"$PRE_JSON"
PRE_RC=$?
set -e
trap 'rc=$?; echo "start.sh: failed at line $LINENO (exit $rc)" >&2' ERR

if [[ $PRE_RC -ne 0 ]]; then
  say ""
  "$PYTHON3" - "$PRE_JSON" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    d = json.load(f)
for note in d.get("notes", []):
    print(f"  note  {note}")
for warning in d.get("warnings", []):
    print(f"  warn  {warning}")
for problem in d.get("problems", []):
    print(f"  BLOCK {problem}")
PY
  say ""
  if [[ "$PROFILE_EXL3" == sidecar ]] && grep -qiE 'exl3|sidecar' "$PRE_JSON" 2>/dev/null; then
    exl3_setup_hint
    say ""
  fi
  if [[ "$PRE_RC" == 6 ]]; then
    say "DeepRiver did not start. To proceed:"
    say "  1) stop ComfyUI or the other GPU job yourself, then rerun:"
    say "       ./start.sh --wait"
    say "  2) or share the machine deliberately (smaller cache, both jobs at risk):"
    say "       ./start.sh --allow-coexist --wait"
    say ""
  fi
  say "start.sh: preflight blocked (exit $PRE_RC); nothing was loaded" >&2
  exit "$PRE_RC"
fi

read -r CACHE_BYTES CACHE_GIB < <("$PYTHON3" - "$PRE_JSON" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))["budget"]["expert_cache"]
print(int(c["bytes"]), f'{c["gib"]:.2f}')
PYEOF
)

# The adapter's factors are budgeted by memory_budget.py via --lora at full
# file size (about 0.44 GiB for the shipped rank-1 AtomicChat adapter), so the
# preflight cache already leaves room for them beside the expert cache.
if [[ -n "${DS41_LORA:-}" ]]; then
  if [[ ! -r "$DS41_LORA" ]]; then
    echo "start.sh: DS41_LORA is set but not readable: $DS41_LORA" >&2
    exit 2
  fi
fi

served_aliases_display=""
if [[ -n "${SERVED_MODEL_ALIAS:-}" ]]; then served_aliases_display="$SERVED_MODEL_ALIAS"; fi
if (( ${#PROFILE_ALIASES[@]} )); then
  for _served_alias in "${PROFILE_ALIASES[@]}"; do
    if [[ -z "$served_aliases_display" ]]; then
      served_aliases_display="$_served_alias"
    else
      served_aliases_display+=", $_served_alias"
    fi
  done
fi

print_config() {
  "$PYTHON3" - "$PRE_JSON" "$SERVED_MODEL_NAME" "${CACHE_DISK_DIR:-off}" "$THINK" "$REASONING_EFFORT" "$CACHE_BYTES" "${DS41_LORA:-}" "$served_aliases_display" <<'PYEOF'
import json, sys
path, served, cache_disk, think, effort, cache_bytes_arg, adapter, served_aliases = sys.argv[1:]
d = json.load(open(path))
cfg = d["config"]
mb = d["budget"]
b, m, c, alloc = mb["budget"], mb["model"], mb["expert_cache"], mb["allocations"]
# The adapter reserve is carved out of the preflight cache after the budget;
# report the cache the engine is actually given, not the pre-adapter ceiling.
cache_bytes = int(cache_bytes_arg) if cache_bytes_arg else int(c["bytes"])
cache_gib = cache_bytes / 1024**3
routed_bytes = m["routed_experts_gib"] * 1024**3
cache_share = 0.0 if routed_bytes <= 0 else 100.0 * cache_bytes / routed_bytes
cache_equiv = int(cache_bytes) // int(m["per_expert_bytes"]) if m.get("per_expert_bytes") else 0
print("BlackRiver DeepRiver Flash Server -- resolved configuration")
print(f"  binary            {cfg['binary']}")
print(f"  served model      {served}")
if served_aliases:
    print(f"  served aliases    {served_aliases}")
print(f"  bind              {cfg['host']}:{cfg['port']}")
print(f"  context           {cfg['context']:,} tokens x {cfg['sessions']} session")
print(f"  memory profile    {cfg['profile']}")
print(f"  DSpark            {cfg['dspark'] or 'off'}")
print(f"  vision            {cfg['mmproj'] or 'off'}")
if cfg.get('lora'):
    print(f"  adapter           {', '.join(cfg['lora'])}")
if cfg.get('exl3_sidecar'):
    print(f"  routed experts    EXL3 sidecar {cfg['exl3_sidecar']}")
else:
    print("  routed experts    GGUF (streamed IQ2_XXS)")
print(f"  disk prompt cache {cache_disk}")
print(f"  reasoning         think={think} effort={effort}")
print()
print("Estimated allocations:")
for a in alloc:
    if a["gib"] > 0:
        print(f"  [{a['kind']:<7}] {a['label']:<44} {a['gib']:8.2f} GiB")
print()
print(f"  host        MemTotal {b['mem_total_gib']:.1f}  MemAvailable {b['mem_available_gib']:.1f} GiB")
print(f"  host room   {b['host_room_gib']:.2f} GiB after our allocations and {b['headroom_gib']:.1f} GiB headroom")
if b["gtt_total_gib"]:
    print(f"  gtt         total {b['gtt_total_gib']:.1f}  foreign {b['gtt_foreign_gib']:.1f}  room {b['gtt_room_gib']:.2f} GiB")
print(f"  expert cache {cache_gib:.2f} GiB = {cache_share:.1f}% of {m['routed_experts_gib']:.2f} GiB routed experts "
      f"(~{cache_equiv:,} rows), limited by {c['limited_by']}")
if c["cap_gib"]:
    print(f"  profile cap  {c['cap_gib']:.0f} GiB (ceiling, not an allocation)")
print(f"  engram       {m['engram_on_disk_gib']:.2f} GiB on NVMe, read row by row")
print(f"  backbone     {m['backbone_gib']:.2f} GiB (experts {m['routed_experts_gib']:.2f}, dense {m['resident_dense_gib']:.2f})")
for warning in list(d.get("warnings", [])) + list(b.get("warnings", [])):
    print(f"  warning      {warning}")
PYEOF
}


print_config
if [[ "$PRINT_ONLY" == 1 ]]; then
  say ""
  say "print-config: nothing was loaded"
  exit 0
fi

if [[ "$DRY_RUN" == 1 ]]; then
  say ""
  say "dry-run: every check passed; the server was not started and no weights were read."
  exit 0
fi

# --- explicit confirmation ------------------------------------------------

if [[ "$ASSUME_YES" != 1 ]]; then
  if [[ ! -t 0 ]]; then
    fail "no terminal to confirm on; rerun with --yes when you are ready to load the model"
  fi
  say ""
  say "This will load ~5.5 GiB of dense weights, map $([[ -n "$CACHE_GIB" ]] && echo "$CACHE_GIB GiB of") expert cache"
  say "and take the whole machine's memory budget shown above."
  printf 'Type "start" to continue: '
  read -r answer
  [[ "$answer" == "start" ]] || fail "not confirmed; nothing was loaded"
fi

# --- launch ----------------------------------------------------------------

CMD=("$SERVER_BINARY" serve llm
     --model "$FIRST_SHARD"
     --served-model-name "$SERVED_MODEL_NAME"
     --host "$HOST" --port "$PORT"
     --context "$CONTEXT" --sessions "$SESSIONS"
     --log-level "$LOG_LEVEL")
if [[ "$STREAM_EXPERTS" == 1 ]]; then CMD+=(--stream-experts); fi
if [[ -n "$CACHE_BYTES" && "$CACHE_BYTES" != 0 ]]; then CMD+=(--expert-cache-bytes "$CACHE_BYTES"); fi
if [[ -n "${SERVED_MODEL_ALIAS:-}" ]]; then
  CMD+=(--served-model-name "$SERVED_MODEL_ALIAS")
fi
if (( ${#PROFILE_ALIASES[@]} )); then
  for _served_alias in "${PROFILE_ALIASES[@]}"; do
    CMD+=(--served-model-name "$_served_alias")
  done
fi
if [[ -n "$CACHE_DISK_DIR" ]]; then
  CMD+=(--cache-disk "$CACHE_DISK_DIR")
  if [[ -n "$CACHE_DISK_BYTES" ]]; then CMD+=(--cache-disk-bytes "$CACHE_DISK_BYTES"); fi
fi
if [[ -n "$CACHE_RAM_BYTES" ]]; then CMD+=(--cache-ram-bytes "$CACHE_RAM_BYTES"); fi
if [[ "$LOG_PROGRESS" == 1 ]]; then CMD+=(--log-progress); fi
if [[ -n "$THINK" ]]; then CMD+=(--think "$THINK"); fi
if [[ -n "$REASONING_EFFORT" ]]; then CMD+=(--reasoning-effort "$REASONING_EFFORT"); fi
if [[ ${#DSPARK_ARG[@]} -gt 0 ]]; then CMD+=("${DSPARK_ARG[@]}"); fi
if [[ ${#MMPROJ_ARG[@]} -gt 0 ]]; then CMD+=("${MMPROJ_ARG[@]}"); fi
if [[ -n "$EXL3_SIDECAR" && "$EXL3_SIDECAR_FROM_EXTRA" != 1 ]]; then
  CMD+=(--exl3-expert-sidecar "$EXL3_SIDECAR")
fi
if [[ -n "${DS41_LORA:-}" ]]; then
  if [[ -n "${DS41_LORA_SCALE:-}" && "${DS41_LORA_SCALE}" != "1" && "${DS41_LORA_SCALE}" != "1.0" ]]; then
    CMD+=(--lora-scaled "${DS41_LORA}:${DS41_LORA_SCALE}")
  else
    CMD+=(--lora "$DS41_LORA")
  fi
fi
if (( ${#EXTRA_TOKENS[@]} )); then
  CMD+=("${EXTRA_TOKENS[@]}")
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
LOG_FILE="$LOG_DIR/deepriver-$STAMP.log"
ln -sfn "$LOG_FILE" "$LOG_DIR/deepriver.log"

say ""
say "launching: ${CMD[*]}"
say "log:       $LOG_FILE"

cd "$PROJECT_DIR"
nohup "$SERVER_BINARY" "${CMD[@]:1}" >>"$LOG_FILE" 2>&1 </dev/null &
PID=$!
disown "$PID" 2>/dev/null || true

sleep 5
if ! kill -0 "$PID" 2>/dev/null; then
  say ""
  say "the server exited during startup; last log lines:"
  tail -n 40 "$LOG_FILE" || true
  rm -f "$PID_FILE" "$PROC_FILE"
  fail "startup failed"
fi

STARTTIME="$(awk '{print $22}' "/proc/$PID/stat" 2>/dev/null || true)"
printf '%s\n' "$PID" >"$PID_FILE"
"$PYTHON3" - "$PROC_FILE" "$PID" "$STARTTIME" "$SERVER_BINARY" "$HOST" "$PORT" "$LOG_FILE" <<'PY'
import json, sys, time
path, pid, starttime, binary, host, port, log = sys.argv[1:]
with open(path, "w", encoding="utf-8") as f:
    json.dump({"pid": int(pid), "starttime": starttime, "binary": binary,
               "host": host, "port": int(port), "log": log,
               "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, f, indent=2)
PY

say ""
say "DeepRiver started: pid $PID"
say "  health   http://$HOST:$PORT/health"
say "  ready    http://$HOST:$PORT/ready"
say "  models   http://$HOST:$PORT/v1/models"
say "  logs     $LOG_FILE"
say "  stop     $PROJECT_DIR/stop.sh"

if [[ "$WAIT_READY" == 1 ]]; then
  probe_host="$HOST"
  [[ "$probe_host" == "0.0.0.0" ]] && probe_host="127.0.0.1"
  [[ "$probe_host" == "::" ]] && probe_host="[::1]"
  say ""
  say "waiting for /ready (up to ${LOAD_TIMEOUT}s); the first load reads shards from the SSD..."
  deadline=$((SECONDS + LOAD_TIMEOUT))
  until curl -fsS --max-time 3 "http://$probe_host:$PORT/ready" >/dev/null 2>&1; do
    if ! kill -0 "$PID" 2>/dev/null; then
      tail -n 60 "$LOG_FILE" || true
      fail "the server exited while loading"
    fi
    if (( SECONDS >= deadline )); then
      say "still not ready after ${LOAD_TIMEOUT}s; it may still be loading. Follow: tail -f $LOG_FILE"
      exit 0
    fi
    sleep 5
  done
  say "ready: http://$probe_host:$PORT/ready"
fi
