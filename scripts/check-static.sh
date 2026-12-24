#!/usr/bin/env bash
# Every check that needs no model load and no GPU. Safe to run any time.
set -Eeuo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJECT_DIR"

echo "== tools tests"
python3 tests/test_tools.py

echo
echo "== benchmark provenance and report consistency tests"
python3 tests/test_benchmarks.py
python3 tests/test_reports.py

echo
echo "== EXL3 format oracle tests"
python3 tests/test_exl3_ref.py

echo
echo "== EXL3 sidecar builder/verifier tests"
python3 tests/test_exl3_sidecar.py

echo
echo "== quality tool tests"
python3 tests/test_quality_tools.py

echo
echo "== loader discovery tests"
scripts/test-loader.sh

echo
echo "== checkpoint compatibility"
# The tracked defaults are machine-independent; the untracked local overlay
# (sourced by start.sh) carries this machine's paths.
set -a
# shellcheck source=/dev/null
source config/deepriver.env
if [[ -r config/deepriver.local.env ]]; then
  # shellcheck source=/dev/null
  source config/deepriver.local.env
fi
set +a
DSPARK_PATH="${DSPARK_MODEL:-$MODEL_HOME/DeepSeek-V4.1-Flash-1214-DSpark.gguf}"
MMPROJ_PATH="${MMPROJ_MODEL:-$MODEL_HOME/mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf}"
ARGS=(--model-root "$MODEL_ROOT")
[[ -f "$DSPARK_PATH" ]] && ARGS+=(--dspark "$DSPARK_PATH")
[[ -f "$MMPROJ_PATH" ]] && ARGS+=(--mmproj "$MMPROJ_PATH")
python3 tools/model_compat_check.py "${ARGS[@]}"

echo
echo "== memory budget (default profile and context from config)"
CTX="${CONTEXT:-1048576}"
PROFILE="${MEMORY_PROFILE:-maximum}"
MEM_ARGS=(--model-root "$MODEL_ROOT" --context "${CTX:-1048576}" --profile "${PROFILE:-maximum}")
[[ -f "$DSPARK_PATH" ]] && MEM_ARGS+=(--dspark "$DSPARK_PATH")
[[ -f "$MMPROJ_PATH" ]] && MEM_ARGS+=(--mmproj "$MMPROJ_PATH")
python3 tools/memory_budget.py "${MEM_ARGS[@]}"

echo
echo "static checks: OK"
