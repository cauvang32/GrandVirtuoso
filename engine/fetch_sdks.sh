#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENDOR="$DIR/../vendor"
mkdir -p "$VENDOR"

if [ ! -f "$VENDOR/clap/include/clap/clap.h" ]; then
    echo "Fetching CLAP 1.2.10 headers..."
    rm -rf "$VENDOR/clap"
    git clone --depth 1 --branch 1.2.10 https://github.com/free-audio/clap.git "$VENDOR/clap"
fi

if [ ! -f "$VENDOR/vst3sdk/vst3sdk/pluginterfaces/base/funknown.cpp" ]; then
    echo "Fetching Steinberg VST3 SDK pluginterfaces..."
    rm -rf "$VENDOR/vst3sdk"
    mkdir -p "$VENDOR/vst3sdk"
    git clone --depth 1 --filter=blob:none --sparse \
        https://github.com/steinbergmedia/vst3sdk.git "$VENDOR/vst3sdk/vst3sdk"
    git -C "$VENDOR/vst3sdk/vst3sdk" sparse-checkout set pluginterfaces
fi

echo "SDK headers ready in $VENDOR"
