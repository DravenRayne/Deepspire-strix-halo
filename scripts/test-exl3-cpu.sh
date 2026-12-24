#!/usr/bin/env bash
# Build and run the EXL3 CPU-only C++ tests (format oracle and manifest
# validator) without a HIP build. Requires g++, OpenSSL headers and a prepared
# build/src tree; no model or GPU is used.
set -Eeuo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$PROJECT_DIR"

[[ -d build/src/src/models/deepseek41flash ]] || scripts/prepare-source.sh
OUT_DIR="$PROJECT_DIR/build/cpu-tests"
mkdir -p "$OUT_DIR"

CXX="${CXX:-g++}"
COMMON=(
  -std=c++20 -O2 -ffp-contract=off
  -I build/src
  -I build/src/include
  -I build/src/public-include
  -I build/src/src/models/deepseek41flash
  -I build/src/src/formats/json/include
  -I build/src/src/platform/crypto/include
)

"$CXX" "${COMMON[@]}" \
  build/src/src/models/deepseek41flash/tests/exl3_format_test.cpp \
  tests/support/exl3_cpu_link.cpp -lcrypto \
  -o "$OUT_DIR/exl3_format_test"
set +e
"$OUT_DIR/exl3_format_test"
fmt_rc=$?
set -e
if [[ $fmt_rc -ne 0 && $fmt_rc -ne 77 ]]; then
  echo "exl3_format_test failed (rc=$fmt_rc)" >&2
  exit "$fmt_rc"
fi

"$CXX" "${COMMON[@]}" \
  build/src/src/models/deepseek41flash/tests/exl3_manifest_test.cpp \
  build/src/src/models/deepseek41flash/runtime/exl3_manifest.cpp \
  build/src/src/platform/crypto/sha256.cpp \
  build/src/src/platform/os/fs_posix.cpp \
  build/src/src/platform/os/mapped_file.cpp \
  tests/support/exl3_cpu_link.cpp -lcrypto \
  -o "$OUT_DIR/exl3_manifest_test"
"$OUT_DIR/exl3_manifest_test"

echo "EXL3 CPU C++ tests passed"
