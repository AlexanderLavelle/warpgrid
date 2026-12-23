#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
HEADERS_DIR="${BUILD_DIR}/headers"
IOS_MIN_VER="${IOS_MIN_VER:-16.0}"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}/iphoneos" "${BUILD_DIR}/iphonesimulator-arm64" "${BUILD_DIR}/iphonesimulator-x86_64" "${BUILD_DIR}/iphonesimulator" "${HEADERS_DIR}"

if [ ! -f "${ROOT_DIR}/src/version_stamp.hpp" ]; then
    VER="$(git -C "${ROOT_DIR}" describe --tags --always --dirty 2>/dev/null || echo ios)"
    printf '#pragma once\n#define WARPGRID_VERSION "%s"\n' "${VER}" > "${ROOT_DIR}/src/version_stamp.hpp"
fi

cp "${ROOT_DIR}/src/android/warpgrid_mobile_api.h" "${HEADERS_DIR}/warpgrid_mobile_api.h"
cp "${SCRIPT_DIR}/module.modulemap" "${HEADERS_DIR}/module.modulemap"

COMMON_FLAGS=(
    -O3
    -std=c++20
    -I"${ROOT_DIR}/src"
    -Wall
    -Wno-unused-function
    -DWARPGRID_NO_CUDA=1
    -fvisibility=hidden
)

IOS_SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
SIM_SDK="$(xcrun --sdk iphonesimulator --show-sdk-path)"

echo "[warpgrid-ios] Compiling iphoneos arm64..."
xcrun --sdk iphoneos clang++ \
    "${COMMON_FLAGS[@]}" \
    -arch arm64 \
    -miphoneos-version-min="${IOS_MIN_VER}" \
    -isysroot "${IOS_SDK}" \
    -c "${SCRIPT_DIR}/warpgrid_ios_bridge.cpp" \
    -o "${BUILD_DIR}/iphoneos/warpgrid_ios_bridge.o"
xcrun --sdk iphoneos libtool -static -o "${BUILD_DIR}/iphoneos/libwarpgrid.a" "${BUILD_DIR}/iphoneos/warpgrid_ios_bridge.o"

echo "[warpgrid-ios] Compiling iphonesimulator arm64..."
xcrun --sdk iphonesimulator clang++ \
    "${COMMON_FLAGS[@]}" \
    -arch arm64 \
    -mios-simulator-version-min="${IOS_MIN_VER}" \
    -isysroot "${SIM_SDK}" \
    -c "${SCRIPT_DIR}/warpgrid_ios_bridge.cpp" \
    -o "${BUILD_DIR}/iphonesimulator-arm64/warpgrid_ios_bridge.o"

echo "[warpgrid-ios] Compiling iphonesimulator x86_64..."
xcrun --sdk iphonesimulator clang++ \
    "${COMMON_FLAGS[@]}" \
    -arch x86_64 \
    -mios-simulator-version-min="${IOS_MIN_VER}" \
    -isysroot "${SIM_SDK}" \
    -c "${SCRIPT_DIR}/warpgrid_ios_bridge.cpp" \
    -o "${BUILD_DIR}/iphonesimulator-x86_64/warpgrid_ios_bridge.o"

xcrun --sdk iphonesimulator libtool -static -o "${BUILD_DIR}/iphonesimulator-arm64/libwarpgrid.a" "${BUILD_DIR}/iphonesimulator-arm64/warpgrid_ios_bridge.o"
xcrun --sdk iphonesimulator libtool -static -o "${BUILD_DIR}/iphonesimulator-x86_64/libwarpgrid.a" "${BUILD_DIR}/iphonesimulator-x86_64/warpgrid_ios_bridge.o"
lipo -create \
    "${BUILD_DIR}/iphonesimulator-arm64/libwarpgrid.a" \
    "${BUILD_DIR}/iphonesimulator-x86_64/libwarpgrid.a" \
    -output "${BUILD_DIR}/iphonesimulator/libwarpgrid.a"

echo "[warpgrid-ios] Packaging libwarpgrid.xcframework..."
xcodebuild -create-xcframework \
    -library "${BUILD_DIR}/iphoneos/libwarpgrid.a" -headers "${HEADERS_DIR}" \
    -library "${BUILD_DIR}/iphonesimulator/libwarpgrid.a" -headers "${HEADERS_DIR}" \
    -output "${BUILD_DIR}/libwarpgrid.xcframework"

echo "[warpgrid-ios] Built ${BUILD_DIR}/libwarpgrid.xcframework"
