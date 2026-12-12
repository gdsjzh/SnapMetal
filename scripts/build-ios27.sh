#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT}/build-ios27"
# Xcode with an iPhoneOS SDK >= 27.0: $DEVELOPER_DIR, else xcode-select, else /Applications/Xcode*.app.
DEVELOPER_DIR="$(PYTHONDONTWRITEBYTECODE=1 python3 "${ROOT}/scripts/snapmetal_toolchain.py")"
export DEVELOPER_DIR

SDK_PATH="$(xcrun --sdk iphoneos --show-sdk-path)"
CC_BIN="$(xcrun --sdk iphoneos --find clang)"
CXX_BIN="$(xcrun --sdk iphoneos --find clang++)"

cmake -S "${ROOT}" -B "${BUILD_DIR}" \
  -DCMAKE_SYSTEM_NAME=iOS \
  -DCMAKE_OSX_SYSROOT="${SDK_PATH}" \
  -DCMAKE_OSX_ARCHITECTURES=arm64e \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=27.0 \
  -DCMAKE_C_COMPILER="${CC_BIN}" \
  -DCMAKE_CXX_COMPILER="${CXX_BIN}" \
  -DSNAPMETAL_WITH_IOKIT=ON \
  -DSNAPMETAL_BUILD_COMPILER=OFF \
  -DCMAKE_BUILD_TYPE=Release

cmake --build "${BUILD_DIR}" --target snapmetal_core snapmetal-probe -j
