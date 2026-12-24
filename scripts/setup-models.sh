#!/usr/bin/env bash
# Provision the pinned Deepspire default EXL3-lane assets from scratch:
#   * AtomicChat IQ2_XXS hybrid GGUF base + BF16 vision projector
#   * MicaQuant MRE IQ2_XXS DSpark drafter (raw pinned file)
#   * Mia EXL3 source pack
#   * locally built + fully verified Mia EXL3 routed-expert sidecar
#
# The helper is idempotent: already-present verified assets are skipped. It
# never overwrites an existing config/deepriver.local.env. By default the Mia
# source pack is removed after the sidecar verifies (pass --keep-source to
# keep it). No model weights or private paths are stored in this repository.
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
PYTHON3="${PYTHON3:-python3}"

MODELS_DIR="/opt/models/deepriver"
DOWNLOAD_ONLY=0
SKIP_DOWNLOAD=0
SKIP_SIDECAR_BUILD=0
KEEP_SOURCE=0
WRITE_CONFIG=0
DRY_RUN=0
VERIFY_WORKERS="${EXL3_VERIFY_WORKERS:-8}"

BASE_REPO="AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF"
BASE_REV="253fc5128d161f8824a2f3a52f7335dfdf71685f"
DRAFTER_REPO="MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE"
DRAFTER_REV="c9247319d815e366b5ee1ac0a9a9650350c8e113"
DRAFTER_FILE="DeepSeek-V4.1-Flash-1214-DSpark-MRE-IQ2_XXS.gguf"
DRAFTER_SIZE=4139505728
DRAFTER_SHA="7e530a859c04fc5bbfd2854034a78b083ff289bc47fad6045c04cd7323318942"
MIA_REPO="Mia-AiLab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark"
MIA_REV="79cfc0c795b7a4035e0ea4f74bc79d8fd47cb7a0"
EXPECTED_SIDECAR_ID="59d408dfc97775936949c5aaefb2028366b0263d05ab71f202312f14c49f1b71"
EXPECTED_FINGERPRINT="a889b310042153ea540ad4b1a5a6f3376a2f5b33574ee9716aa453b38ad1d368"

usage() {
  cat <<'EOF'
Usage: scripts/setup-models.sh [options]

Downloads the pinned Deepspire default-lane assets, builds and fully verifies
the Mia EXL3 routed-expert sidecar, and prints (or writes) the local overlay.

Options:
  --models-dir PATH       Models root (default: /opt/models/deepriver)
  --download-only         Download and verify all pinned assets (including the
                          Mia source pack), stop before the sidecar build
  --skip-download         Do not call hf; use/verify already-downloaded files
  --skip-sidecar-build    Prepare only the shared GGUF base/drafter (for the
                          flash-iq2 fallback): no Mia download, no sidecar build
  --keep-source           Keep the Mia EXL3 source pack after verification
  --write-config          Create config/deepriver.local.env if absent; never overwrite
  --dry-run               Print the plan and overlay block; do nothing
  -h, --help              This text

Environment:
  HF_HOME                 Hugging Face cache (default: <models-dir>/.hf)
  EXL3_VERIFY_WORKERS     Sidecar verifier workers (default: 8)
  PYTHON3                 Python interpreter used for the tools (default: python3)

Disk planning:
  Peak during sidecar build: ~445 GiB (~232 GiB base + ~4 GiB drafter +
  ~109 GiB Mia source + ~99 GiB sidecar); allow >= 500 GiB free plus cache.
  After a verified build the source pack is removed unless --keep-source;
  steady state is ~335 GiB (base + drafter + sidecar).
EOF
}

while (( $# )); do
  case "$1" in
    --models-dir)
      MODELS_DIR="${2:?--models-dir needs a path}"; shift ;;
    --models-dir=*) MODELS_DIR="${1#*=}" ;;
    --download-only) DOWNLOAD_ONLY=1 ;;
    --skip-download) SKIP_DOWNLOAD=1 ;;
    --skip-sidecar-build) SKIP_SIDECAR_BUILD=1 ;;
    --keep-source) KEEP_SOURCE=1 ;;
    --write-config) WRITE_CONFIG=1 ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "setup-models.sh: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

case "$MODELS_DIR" in
  /*) ;;
  *) MODELS_DIR="$PWD/$MODELS_DIR" ;;
esac
MODELS_DIR="${MODELS_DIR%/}"

MODEL_HOME="$MODELS_DIR/1214"
MODEL_ROOT="$MODEL_HOME/IQ2_XXS"
MMPROJ="$MODEL_HOME/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf"
DRAFTER_DIR="$MODELS_DIR/dspark-candidates"
DRAFTER_PATH="$DRAFTER_DIR/$DRAFTER_FILE"
MIA_SOURCE="$MODELS_DIR/mia-1214-exl3-155"
SIDECAR="$MODELS_DIR/mia-1214-exl3-155-expert-sidecar-v071"
OVERLAY="$PROJECT_DIR/config/deepriver.local.env"

say() { printf '%s\n' "$*"; }
die() { printf 'setup-models.sh: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

require_cmd() {
  have "$1" || die "required command not found: $1"
}

overlay_block() {
  cat <<EOF
MODEL_HOME="$MODEL_HOME"
MODEL_ROOT="$MODEL_ROOT"
MMPROJ_MODEL="$MMPROJ"
DSPARK_MODEL="$DRAFTER_PATH"
EXL3_EXPERT_SIDECAR="$SIDECAR"
EOF
}

next_commands() {
  cat <<EOF
Next steps:
  cd "$PROJECT_DIR"
  ./start.sh --dry-run                    # should show EXL3 sidecar + memory plan
  ./start.sh --yes --wait                 # start the default EXL3 server
  ./start.sh --profile flash-iq2 --yes --wait
                                          # opt-in faster/lower-quality IQ2_XXS fallback
EOF
}

# Check whether the pinned GGUF base, mmproj and drafter are complete.
assets_complete() {
  "$PYTHON3" - "$PROJECT_DIR/config/model-manifest.json" "$MODEL_HOME" <<'PY'
import json, os, sys
manifest_path, root = sys.argv[1], sys.argv[2]
manifest = json.load(open(manifest_path, encoding="utf-8"))
missing = []
for entry in manifest.get("files", []):
    path = os.path.join(root, entry["path"])
    if not os.path.isfile(path):
        missing.append(f"missing {entry['path']}")
    elif os.path.getsize(path) != entry["size"]:
        missing.append(f"wrong size {entry['path']}: {os.path.getsize(path)} != {entry['size']}")
raise SystemExit(0 if not missing else 1)
PY
}

verify_drafter() {
  [[ -f "$DRAFTER_PATH" ]] || die "drafter missing: $DRAFTER_PATH"
  local size sha
  size="$(stat -c %s "$DRAFTER_PATH")"
  [[ "$size" == "$DRAFTER_SIZE" ]] || die "drafter size $size != pinned $DRAFTER_SIZE: $DRAFTER_PATH"
  sha="$("$PYTHON3" - "$DRAFTER_PATH" <<'PY'
import hashlib, sys
h = hashlib.sha256()
with open(sys.argv[1], "rb") as f:
    for chunk in iter(lambda: f.read(8 << 20), b""):
        if not chunk:
            break
        h.update(chunk)
print(h.hexdigest())
PY
)"
  [[ "$sha" == "$DRAFTER_SHA" ]] || die "drafter sha256 $sha != pinned $DRAFTER_SHA: $DRAFTER_PATH"
  say "  ok   drafter sha256 matches pinned MicaQuant MRE IQ2_XXS ($DRAFTER_FILE)"
}

verify_base_assets() {
  say "== verify pinned GGUF base, vision projector and drafter sizes"
  "$PYTHON3" - "$PROJECT_DIR/config/model-manifest.json" "$MODEL_HOME" <<'PY'
import json, os, sys
manifest_path, root = sys.argv[1], sys.argv[2]
manifest = json.load(open(manifest_path, encoding="utf-8"))
problems = []
for entry in manifest.get("files", []):
    path = os.path.normpath(os.path.join(root, entry["path"]))
    if not os.path.isfile(path):
        problems.append(f"missing {entry['path']} ({path})")
    elif os.path.getsize(path) != entry["size"]:
        problems.append(
            f"wrong size {entry['path']}: {os.path.getsize(path)} != {entry['size']}")
if problems:
    for p in problems:
        print(f"  FAIL {p}", file=sys.stderr)
    raise SystemExit(1)
print(f"  ok   all {len(manifest.get('files', []))} manifest files exist with pinned sizes")
PY
  verify_drafter
  say "== static checkpoint/drafter/vision compatibility check"
  "$PYTHON3" "$PROJECT_DIR/tools/model_compat_check.py" \
    --model-root "$MODEL_ROOT" --dspark "$DRAFTER_PATH" --mmproj "$MMPROJ" >/dev/null \
    || die "model_compat_check.py rejected the downloaded assets"
  say "  ok   model_compat_check.py passed"
}

sidecar_present() {
  [[ -r "$SIDECAR/manifest.tsv" && -r "$SIDECAR/manifest.json" &&
     -r "$SIDECAR/experts.bin" ]]
}

verify_sidecar() {
  local -a args=(--sidecar "$SIDECAR" --workers "$VERIFY_WORKERS"
                 --expected-sidecar-id "$EXPECTED_SIDECAR_ID"
                 --expected-fingerprint "$EXPECTED_FINGERPRINT")
  if [[ -d "$MIA_SOURCE" ]]; then
    args+=(--root "$MIA_SOURCE")
  else
    say "  note Mia source pack absent; verifying the sidecar without --root fingerprint rehash"
  fi
  "$PYTHON3" "$PROJECT_DIR/tools/verify_exl3_sidecar.py" "${args[@]}"
}

disk_probe() {
  local p="$MODELS_DIR"
  while [[ ! -d "$p" && "$p" != "/" ]]; do p="$(dirname -- "$p")"; done
  [[ -d "$p" ]] || p="/"
  printf '%s' "$p"
}

check_disk() {
  local probe free_kib needed_bytes needed_gib free_gib
  probe="$(disk_probe)"
  free_kib="$(df -Pk "$probe" | awk 'NR == 2 { print $4 }')"
  free_gib=$(( free_kib / 1024 / 1024 ))
  local want_sidecar="${1:-1}"
  needed_bytes="$("$PYTHON3" - "$PROJECT_DIR/config/model-manifest.json" "$MODELS_DIR" "$MODEL_HOME" "$SIDECAR" "$want_sidecar" <<'PY'
import json, os, sys
manifest_path, models, home, sidecar, want_sidecar = sys.argv[1:6]
manifest = json.load(open(manifest_path, encoding="utf-8"))
needed = 0
for entry in manifest.get("files", []):
    path = os.path.normpath(os.path.join(home, entry["path"]))
    try:
        if os.path.getsize(path) == entry["size"]:
            continue
    except OSError:
        pass
    needed += entry["size"]
need_sidecar = want_sidecar == "1" and not (
    os.path.isfile(os.path.join(sidecar, "manifest.tsv")) and
    os.path.isfile(os.path.join(sidecar, "manifest.json")) and
    os.path.isfile(os.path.join(sidecar, "experts.bin")))
source = os.path.join(models, "mia-1214-exl3-155")
if need_sidecar:
    if not (os.path.isfile(os.path.join(source, "config.json")) and
            os.path.isfile(os.path.join(source, "dense-00.safetensors"))):
        needed += 116_500_000_000
    needed += 106_005_135_360
print(needed)
PY
)"
  needed_gib=$(( needed_bytes / 1024 / 1024 / 1024 ))
  say "== disk check"
  say "  path             $probe"
  say "  free             ${free_gib} GiB"
  say "  needed (est.)    ${needed_gib} GiB (downloads + sidecar build; budget ~500 GiB peak if starting empty)"
  if (( free_gib < needed_gib + 5 )); then
    die "not enough free disk: ${free_gib} GiB free, need about ${needed_gib} GiB plus headroom"
  fi
  if (( free_gib < 500 )) && (( needed_gib > 0 )); then
    say "  note less than the recommended 500 GiB peak headroom; proceeding with existing/cached assets only"
  fi
}

download_assets() {
  require_cmd hf
  export HF_HOME="${HF_HOME:-$MODELS_DIR/.hf}"
  mkdir -p "$MODEL_HOME" "$DRAFTER_DIR" "$MIA_SOURCE" "$HF_HOME"

  if assets_complete; then
    say "== base/drafter assets already present; skipping download"
  else
    say "== download pinned AtomicChat GGUF base + vision projector (IQ2_XXS lane files only)"
    hf download "$BASE_REPO" \
      --revision "$BASE_REV" \
      --local-dir "$MODEL_HOME" \
      --include "IQ2_XXS/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-*.gguf" \
                "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf" \
                "chat_template.jinja" "metrics.json" "examples.md" \
                "README.md" "LICENSE"

    say "== download pinned MicaQuant MRE IQ2_XXS DSpark drafter"
    hf download "$DRAFTER_REPO" \
      --revision "$DRAFTER_REV" \
      --local-dir "$DRAFTER_DIR" \
      --include "$DRAFTER_FILE" "SHA256SUMS.txt" "LICENSE"
  fi

  if (( SKIP_SIDECAR_BUILD && ! DOWNLOAD_ONLY )); then
    say "== --skip-sidecar-build: skipping Mia EXL3 source pack download"
  elif [[ -d "$MIA_SOURCE" && -f "$MIA_SOURCE/dense-00.safetensors" && -f "$MIA_SOURCE/config.json" ]]; then
    say "== Mia EXL3 source pack already present; skipping download"
  else
    say "== download pinned Mia EXL3 source pack (~108.5 GiB)"
    hf download "$MIA_REPO" \
      --revision "$MIA_REV" \
      --local-dir "$MIA_SOURCE"
  fi
}

show_plan() {
  say "Deepspire model setup plan"
  say "  models dir       $MODELS_DIR"
  say "  base GGUF        $MODEL_HOME ($BASE_REPO @ $BASE_REV, IQ2_XXS only)"
  say "  drafter          $DRAFTER_PATH ($DRAFTER_REPO @ $DRAFTER_REV, raw pinned file)"
  say "  vision           $MMPROJ"
  say "  Mia source       $MIA_SOURCE ($MIA_REPO @ $MIA_REV)"
  say "  EXL3 sidecar     $SIDECAR (built locally, expected sidecar_id $EXPECTED_SIDECAR_ID)"
  say "  flags            download_only=$DOWNLOAD_ONLY skip_download=$SKIP_DOWNLOAD skip_sidecar_build=$SKIP_SIDECAR_BUILD keep_source=$KEEP_SOURCE write_config=$WRITE_CONFIG"
  say ""
  say "Overlay block:"
  overlay_block | sed 's/^/  /'
}

if (( DRY_RUN )); then
  case "$MODELS_DIR" in
    *$'\n'*) die "--models-dir must not contain a newline" ;;
  esac
  show_plan
  exit 0
fi

require_cmd "$PYTHON3"
[[ -r "$PROJECT_DIR/config/model-manifest.json" ]] || die "missing config/model-manifest.json"
[[ -r "$PROJECT_DIR/tools/build_dsv41_expert_sidecar.py" ]] || die "missing sidecar builder"
[[ -r "$PROJECT_DIR/tools/verify_exl3_sidecar.py" ]] || die "missing sidecar verifier"

say "== Deepspire model setup: $MODELS_DIR"
mkdir -p "$MODELS_DIR"
if (( ! SKIP_DOWNLOAD )); then
  require_cmd hf
fi
if (( ! SKIP_DOWNLOAD )); then
  if (( SKIP_SIDECAR_BUILD && ! DOWNLOAD_ONLY )); then
    check_disk 0
  else
    check_disk 1
  fi
fi

if (( SKIP_DOWNLOAD )); then
  say "== --skip-download: using existing files under $MODELS_DIR"
else
  download_assets
fi

verify_base_assets

if (( DOWNLOAD_ONLY || SKIP_SIDECAR_BUILD )); then
  say "== skipping EXL3 sidecar build/verify ($( (( DOWNLOAD_ONLY )) && echo download-only || echo skip-sidecar-build ))"
  if sidecar_present; then
    say "  found existing sidecar: $SIDECAR"
  else
    cat <<EOF
  sidecar not built yet. Build and verify it manually:
    $PYTHON3 tools/build_dsv41_expert_sidecar.py \\
      --root "$MIA_SOURCE" \\
      --out "$SIDECAR" \\
      --layers 40 --experts 384 --hidden 5120 --inter 2304
    $PYTHON3 tools/verify_exl3_sidecar.py \\
      --sidecar "$SIDECAR" --root "$MIA_SOURCE" --workers $VERIFY_WORKERS
  Default ./start.sh fails closed until EXL3_EXPERT_SIDECAR points at a verified sidecar.
EOF
  fi
else
  if sidecar_present; then
    say "== verifying existing EXL3 sidecar (full record + manifest check)"
    if ! verify_sidecar; then
      die "existing sidecar failed verification: $SIDECAR (remove or repair it; refusing to overwrite existing data)"
    fi
    say "  ok   existing sidecar verified; skipping build"
  else
    [[ -d "$MIA_SOURCE" ]] || die "missing Mia source pack: $MIA_SOURCE (download it or omit --skip-download)"
    "$PYTHON3" -c 'import numpy' 2>/dev/null \
      || die "numpy is required to build the sidecar (activate a venv with numpy, or pip install numpy)"
    say "== build EXL3 routed-expert sidecar (~99 GiB)"
    "$PYTHON3" "$PROJECT_DIR/tools/build_dsv41_expert_sidecar.py" \
      --root "$MIA_SOURCE" \
      --out "$SIDECAR" \
      --layers 40 --experts 384 --hidden 5120 --inter 2304
    say "== full offline verify of the EXL3 sidecar (records + source fingerprint)"
    verify_sidecar || die "new sidecar failed verification: $SIDECAR"
    say "  ok   sidecar verified (sidecar_id $EXPECTED_SIDECAR_ID)"
    if (( ! KEEP_SOURCE )); then
      say "== remove Mia source pack to reclaim ~109 GiB (pass --keep-source to keep it)"
      case "$MIA_SOURCE" in
        "$MODELS_DIR"/mia-1214-exl3-155) rm -rf -- "$MIA_SOURCE" ;;
        *) die "refusing to remove unexpected source path: $MIA_SOURCE" ;;
      esac
    fi
  fi
fi

say ""
say "== local overlay block (paths under $MODELS_DIR)"
overlay_block

if (( WRITE_CONFIG )); then
  say ""
  if [[ -e "$OVERLAY" ]]; then
    say "== not overwriting existing $OVERLAY; merge the block above if needed"
  else
    {
      echo "# Local machine overlay generated by scripts/setup-models.sh (untracked)."
      echo "# Default lane: flash (EXL3 routed experts). See README Getting Started."
      overlay_block
      echo
      echo "# Opt-in faster/lower-quality IQ2_XXS GGUF fallback:"
      echo "#   ./start.sh --profile flash-iq2 --yes --wait"
    } >"$OVERLAY"
    say "== wrote $OVERLAY"
  fi
fi

say ""
next_commands
