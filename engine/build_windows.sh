#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK_DIR="$DIR/../vendor/vst3sdk/vst3sdk"
CLAP_INC="$DIR/../vendor/clap/include"

if [ ! -f "$CLAP_INC/clap/clap.h" ] || [ ! -f "$SDK_DIR/pluginterfaces/base/funknown.cpp" ]; then
    bash "$DIR/fetch_sdks.sh"
fi

echo "Building grandvirtuoso_engine.dll (Windows x64 + CLAP + VST3 + WinMM)..."
g++ -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter -shared \
    -DWIN32_LEAN_AND_MEAN -DNOMINMAX \
    -I"$CLAP_INC" \
    -I"$SDK_DIR" \
    "$DIR/grandvirtuoso_engine.cpp" \
    "$SDK_DIR/pluginterfaces/base/funknown.cpp" \
    "$SDK_DIR/pluginterfaces/base/coreiids.cpp" \
    "$SDK_DIR/pluginterfaces/base/ustring.cpp" \
    -o "$DIR/grandvirtuoso_engine.dll" \
    -lwinmm -lole32 -luuid -static-libgcc -static-libstdc++
echo "Built: $DIR/grandvirtuoso_engine.dll"
