#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/.." && pwd)"
DIST="$ROOT/dist"
APPDIR="$DIST/AppDir"
APP_SHARE="$APPDIR/usr/share/grandvirtuoso"
OUT_APPIMAGE="$DIST/GrandVirtuoso-Linux-x86_64.AppImage"

APPDIR_ONLY=0
if [ "${1:-}" = "--appdir-only" ]; then
    APPDIR_ONLY=1
fi

if [ ! -f "$ROOT/engine/libgrandvirtuoso_engine.so" ]; then
    echo "libgrandvirtuoso_engine.so not found; building first..."
    bash "$ROOT/engine/build.sh"
fi

rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" \
         "$APPDIR/usr/lib" \
         "$APPDIR/usr/share/applications" \
         "$APPDIR/usr/share/icons/hicolor/scalable/apps" \
         "$APPDIR/usr/share/icons/hicolor/256x256/apps" \
         "$APPDIR/usr/share/metainfo" \
         "$APP_SHARE/engine" \
         "$APP_SHARE/soundfonts" \
         "$APP_SHARE/plugins" \
         "$APP_SHARE/assets"

# Copy application Python source & native C++ library
cp "$ROOT/grandvirtuoso.py" "$APP_SHARE/"
cp "$ROOT/README.md" "$APP_SHARE/"
cp -a "$ROOT/grandvirtuoso" "$APP_SHARE/"
cp -a "$ROOT/ai_transcriber" "$APP_SHARE/"
cp -a "$ROOT/sheet_engraver" "$APP_SHARE/"
cp -a "$ROOT/pdf_omr" "$APP_SHARE/"
cp -a "$ROOT/assets/." "$APP_SHARE/assets/"
cp "$ROOT/engine/libgrandvirtuoso_engine.so" "$APP_SHARE/engine/"
find "$APP_SHARE" -type d -name "__pycache__" -prune -exec rm -rf {} +

if [ "${GV_SKIP_SOUNDFONT:-0}" != "1" ]; then
    echo "Bundling default GM SoundFont (MuseScore_General.sf3)..."
    DEFAULT_SF="$(bash "$DIR/fetch_default_soundfont.sh")"
    cp "$DEFAULT_SF" "$APP_SHARE/soundfonts/MuseScore_General.sf3"
fi

# Bundle libfluidsynth.so.3 and its standalone synth/codec runtime deps
# Exclude glibc, C++ stdlib, PulseAudio/PipeWire/JACK/ALSA daemons, X11/Wayland/GTK
FLUID_SO="$(ldconfig -p | awk '/libfluidsynth\.so\.3 .*x86-64/ {print $NF; exit}')"
if [ -z "$FLUID_SO" ] || [ ! -f "$FLUID_SO" ]; then
    for cand in /lib/x86_64-linux-gnu/libfluidsynth.so.3 /usr/lib/x86_64-linux-gnu/libfluidsynth.so.3 /usr/lib64/libfluidsynth.so.3; do
        if [ -f "$cand" ]; then
            FLUID_SO="$cand"
            break
        fi
    done
fi

if [ -n "$FLUID_SO" ] && [ -f "$FLUID_SO" ]; then
    echo "Bundling FluidSynth: $FLUID_SO"
    cp -L "$FLUID_SO" "$APPDIR/usr/lib/libfluidsynth.so.3"
    EXCLUDE_RE='/(ld-linux|libc\.so|libm\.so|libmvec\.so|libpthread\.so|libdl\.so|librt\.so|libresolv\.so|libstdc\+\+\.so|libgcc_s\.so|libpulse|libpipewire|libjack|libasound|libdbus|libsystemd|libX11|libXext|libXau|libXdmcp|libXcursor|libXfixes|libXi\.so|libXrandr|libXrender|libXss|libXtst|libxcb|libwayland|libdrm|libgbm|libdecor|libxkbcommon|libgtk|libgdk|libadwaita|libglib|libgobject|libgio|libgmodule|libgthread|libffi|libz\.so|libpcre|libexpat)'
    (ldd "$FLUID_SO" 2>/dev/null || true) | awk '/=> \// {print $3}' | grep -Ev "$EXCLUDE_RE" | while read -r dep; do
        if [ -f "$dep" ]; then
            base="$(basename "$dep")"
            [ -e "$APPDIR/usr/lib/$base" ] || cp -L "$dep" "$APPDIR/usr/lib/$base"
        fi
    done
else
    echo "WARNING: libfluidsynth.so.3 not found; AppImage will rely on host libfluidsynth.so.3"
fi

# AppRun launcher (GTK4/PyGObject + optional local user SoundFonts/Plugins alongside AppImage)
cat > "$APPDIR/AppRun" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LD_LIBRARY_PATH="$HERE/usr/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$HERE/usr/share/grandvirtuoso:${PYTHONPATH:-}"
export XDG_DATA_DIRS="$HERE/usr/share:${XDG_DATA_DIRS:-/usr/local/share:/usr/share}"
exec python3 "$HERE/usr/share/grandvirtuoso/grandvirtuoso.py" "$@"
EOF
chmod +x "$APPDIR/AppRun"
ln -sf "../../AppRun" "$APPDIR/usr/bin/grandvirtuoso"

# Desktop entry, PNG/SVG icons & AppStream metadata
cp "$ROOT/assets/io.grandvirtuoso.StudioPlayer.desktop" "$APPDIR/io.grandvirtuoso.StudioPlayer.desktop"
cp "$ROOT/assets/io.grandvirtuoso.StudioPlayer.desktop" "$APPDIR/usr/share/applications/io.grandvirtuoso.StudioPlayer.desktop"
cp "$ROOT/assets/io.grandvirtuoso.StudioPlayer.png" "$APPDIR/io.grandvirtuoso.StudioPlayer.png"
cp "$ROOT/assets/io.grandvirtuoso.StudioPlayer.png" "$APPDIR/.DirIcon"
cp "$ROOT/assets/io.grandvirtuoso.StudioPlayer.png" "$APPDIR/usr/share/icons/hicolor/256x256/apps/io.grandvirtuoso.StudioPlayer.png"
cp "$ROOT/assets/io.grandvirtuoso.StudioPlayer.svg" "$APPDIR/usr/share/icons/hicolor/scalable/apps/io.grandvirtuoso.StudioPlayer.svg"
cp "$ROOT/assets/io.grandvirtuoso.StudioPlayer.appdata.xml" "$APPDIR/usr/share/metainfo/io.grandvirtuoso.StudioPlayer.appdata.xml"

if [ "$APPDIR_ONLY" -eq 1 ]; then
    echo "AppDir prepared (--appdir-only): $APPDIR"
    exit 0
fi

APPIMAGETOOL=""
if command -v appimagetool >/dev/null 2>&1; then
    APPIMAGETOOL="$(command -v appimagetool)"
else
    mkdir -p "$DIST/.tools"
    APPIMAGETOOL="$DIST/.tools/appimagetool-x86_64.AppImage"
    if [ ! -x "$APPIMAGETOOL" ]; then
        echo "Downloading appimagetool-x86_64.AppImage..."
        wget -q -O "$APPIMAGETOOL" \
            "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
        chmod +x "$APPIMAGETOOL"
    fi
fi

ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$APPIMAGETOOL" "$APPDIR" "$OUT_APPIMAGE"
chmod +x "$OUT_APPIMAGE"
echo "Built AppImage: $OUT_APPIMAGE"
ls -lh "$OUT_APPIMAGE"
