#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENDOR="$DIR/../vendor"
mkdir -p "$VENDOR"

if [ ! -f "$VENDOR/clap/include/clap/clap.h" ]; then
    echo "Fetching CLAP 1.2.10 headers..."
    rm -rf "$VENDOR/clap"
    git -c advice.detachedHead=false clone --depth 1 --branch 1.2.10 https://github.com/free-audio/clap.git "$VENDOR/clap"
fi

if [ ! -f "$VENDOR/vst3sdk/vst3sdk/pluginterfaces/base/funknown.cpp" ]; then
    echo "Fetching Steinberg VST3 SDK pluginterfaces (v3.7.12_build_20)..."
    rm -rf "$VENDOR/vst3sdk/vst3sdk/pluginterfaces"
    mkdir -p "$VENDOR/vst3sdk/vst3sdk"
    git -c advice.detachedHead=false clone --depth 1 --branch v3.7.12_build_20 \
        https://github.com/steinbergmedia/vst3_pluginterfaces.git \
        "$VENDOR/vst3sdk/vst3sdk/pluginterfaces"
fi

echo "SDK headers ready in $VENDOR"
