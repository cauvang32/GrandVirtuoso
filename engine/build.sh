#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK_DIR="$DIR/../vendor/vst3sdk/vst3sdk"
CLAP_INC="$DIR/../vendor/clap/include"

if [ ! -f "$CLAP_INC/clap/clap.h" ] || [ ! -f "$SDK_DIR/pluginterfaces/base/funknown.cpp" ]; then
    bash "$DIR/fetch_sdks.sh"
fi

echo "Building libgrandvirtuoso_engine.so (with CLAP + VST3 host)..."
g++ -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter -shared -fPIC \
    -I"$CLAP_INC" \
    -I"$SDK_DIR" \
    "$DIR/grandvirtuoso_engine.cpp" \
    "$SDK_DIR/pluginterfaces/base/funknown.cpp" \
    "$SDK_DIR/pluginterfaces/base/coreiids.cpp" \
    "$SDK_DIR/pluginterfaces/base/ustring.cpp" \
    -o "$DIR/libgrandvirtuoso_engine.so" \
    -pthread -ldl -lm
echo "Built: $DIR/libgrandvirtuoso_engine.so"
