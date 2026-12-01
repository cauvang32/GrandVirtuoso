#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/.." && pwd)"
CACHE_DIR="$ROOT/dist/.cache"
OUT_SF="$CACHE_DIR/MuseScore_General.sf3"
LOCAL_SF="$ROOT/soundfonts/MuseScore_General.sf3"
SF_URL="https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3"
MIN_BYTES=10000000

mkdir -p "$CACHE_DIR"

file_size_bytes() {
    python3 - "$1" <<'EOF'
import os, sys
p = sys.argv[1]
print(os.path.getsize(p) if os.path.isfile(p) else 0)
EOF
}

if [ -f "$OUT_SF" ] && [ "$(file_size_bytes "$OUT_SF")" -ge "$MIN_BYTES" ]; then
    echo "$OUT_SF"
    exit 0
fi

if [ -f "$LOCAL_SF" ] && [ "$(file_size_bytes "$LOCAL_SF")" -ge "$MIN_BYTES" ]; then
    cp "$LOCAL_SF" "$OUT_SF"
    echo "$OUT_SF"
    exit 0
fi

PART_SF="${OUT_SF}.part"
rm -f "$PART_SF"

echo "Downloading MuseScore_General.sf3 (~38 MB, MIT license)..." >&2
if command -v curl >/dev/null 2>&1; then
    curl -fSL --retry 3 --connect-timeout 20 -A "GrandVirtuoso/2.0" -o "$PART_SF" "$SF_URL"
elif command -v wget >/dev/null 2>&1; then
    wget -q --tries=3 -O "$PART_SF" "$SF_URL"
else
    python3 - "$SF_URL" "$PART_SF" <<'EOF'
import sys, urllib.request
url, dst = sys.argv[1], sys.argv[2]
req = urllib.request.Request(url, headers={"User-Agent": "GrandVirtuoso/2.0"})
with urllib.request.urlopen(req, timeout=60) as resp, open(dst, "wb") as out:
    while True:
        chunk = resp.read(65536)
        if not chunk:
            break
        out.write(chunk)
EOF
fi

SZ="$(file_size_bytes "$PART_SF")"
if [ "$SZ" -lt "$MIN_BYTES" ]; then
    rm -f "$PART_SF"
    echo "ERROR: Downloaded SoundFont too small ($SZ bytes)" >&2
    exit 1
fi

mv -f "$PART_SF" "$OUT_SF"
echo "$OUT_SF"
