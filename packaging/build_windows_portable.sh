#!/usr/bin/env bash
set -euo pipefail

# Packages a self-contained Windows x64 portable zip inside MSYS2 UCRT64 shell.
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$DIR/.." && pwd)"
DIST="$ROOT/dist"
PKG_NAME="GrandVirtuoso-Windows-x64"
PKG_DIR="$DIST/$PKG_NAME"
OUT_ZIP="$DIST/${PKG_NAME}.zip"
UCRT="${MINGW_PREFIX:-/ucrt64}"

if [ ! -f "$ROOT/engine/grandvirtuoso_engine.dll" ]; then
    echo "grandvirtuoso_engine.dll not found; building first..."
    bash "$ROOT/engine/build_windows.sh"
fi

rm -rf "$PKG_DIR" "$OUT_ZIP"
mkdir -p "$PKG_DIR/engine" \
         "$PKG_DIR/soundfonts" \
         "$PKG_DIR/plugins" \
         "$PKG_DIR/assets" \
         "$PKG_DIR/ucrt64/bin" \
         "$PKG_DIR/ucrt64/lib" \
         "$PKG_DIR/ucrt64/share/glib-2.0/schemas" \
         "$PKG_DIR/ucrt64/share/icons/hicolor/scalable/apps"

# Copy application code & native Windows engine
cp "$ROOT/grandvirtuoso.py" "$PKG_DIR/"
cp "$ROOT/README.md" "$PKG_DIR/"
cp -a "$ROOT/grandvirtuoso" "$PKG_DIR/"
cp -a "$ROOT/ai_transcriber" "$PKG_DIR/"
cp -a "$ROOT/sheet_engraver" "$PKG_DIR/"
cp -a "$ROOT/assets/." "$PKG_DIR/assets/"
cp "$ROOT/engine/grandvirtuoso_engine.dll" "$PKG_DIR/engine/"
find "$PKG_DIR" -type d -name "__pycache__" -prune -exec rm -rf {} +

# Copy Python UCRT64 runtime + site-packages (PyGObject, pycairo)
PY_VER_DIR="$(python3 -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")')"
cp "$UCRT/bin/python.exe" "$PKG_DIR/ucrt64/bin/"
[ -f "$UCRT/bin/pythonw.exe" ] && cp "$UCRT/bin/pythonw.exe" "$PKG_DIR/ucrt64/bin/"
mkdir -p "$PKG_DIR/ucrt64/lib/$PY_VER_DIR"
cp -a "$UCRT/lib/$PY_VER_DIR/." "$PKG_DIR/ucrt64/lib/$PY_VER_DIR/"
rm -rf "$PKG_DIR/ucrt64/lib/$PY_VER_DIR/test" \
       "$PKG_DIR/ucrt64/lib/$PY_VER_DIR/idlelib" \
       "$PKG_DIR/ucrt64/lib/$PY_VER_DIR/tkinter" \
       "$PKG_DIR/ucrt64/lib/$PY_VER_DIR/ensurepip"
find "$PKG_DIR/ucrt64/lib/$PY_VER_DIR" -type d -name "__pycache__" -prune -exec rm -rf {} +

# Copy GTK4 / Adwaita typelibs, GLib schemas, GdkPixbuf loaders & icons
cp -a "$UCRT/lib/girepository-1.0" "$PKG_DIR/ucrt64/lib/"
cp -a "$UCRT/lib/gdk-pixbuf-2.0" "$PKG_DIR/ucrt64/lib/"
cp -a "$UCRT/share/glib-2.0/schemas/." "$PKG_DIR/ucrt64/share/glib-2.0/schemas/"
glib-compile-schemas "$PKG_DIR/ucrt64/share/glib-2.0/schemas"
[ -d "$UCRT/share/icons/Adwaita" ] && cp -a "$UCRT/share/icons/Adwaita" "$PKG_DIR/ucrt64/share/icons/"
[ -d "$UCRT/share/icons/hicolor" ] && cp -a "$UCRT/share/icons/hicolor" "$PKG_DIR/ucrt64/share/icons/"
cp "$ROOT/assets/io.grandvirtuoso.StudioPlayer.svg" \
   "$PKG_DIR/ucrt64/share/icons/hicolor/scalable/apps/io.grandvirtuoso.StudioPlayer.svg"

# Seed core runtime executables/DLLs for recursive ldd closure
for seed in \
    "$PKG_DIR/engine/grandvirtuoso_engine.dll" \
    "$UCRT/bin/python.exe" \
    "$UCRT/bin/libfluidsynth-3.dll" \
    "$UCRT/bin/libgtk-4-1.dll" \
    "$UCRT/bin/libadwaita-1-0.dll" \
    "$UCRT/bin/librsvg-2-2.dll"; do
    if [ -f "$seed" ] && [ "$(dirname "$seed")" = "$UCRT/bin" ]; then
        cp -n "$seed" "$PKG_DIR/ucrt64/bin/" || true
    fi
done

# Collect all UCRT64 DLL dependencies required by binaries, .pyd, & loaders
TARGETS=()
TARGETS+=("$PKG_DIR/engine/grandvirtuoso_engine.dll")
TARGETS+=("$PKG_DIR/ucrt64/bin/python.exe")
[ -f "$UCRT/bin/libfluidsynth-3.dll" ] && TARGETS+=("$PKG_DIR/ucrt64/bin/libfluidsynth-3.dll")
[ -f "$UCRT/bin/libgtk-4-1.dll" ] && TARGETS+=("$PKG_DIR/ucrt64/bin/libgtk-4-1.dll")
[ -f "$UCRT/bin/libadwaita-1-0.dll" ] && TARGETS+=("$PKG_DIR/ucrt64/bin/libadwaita-1-0.dll")
[ -f "$UCRT/bin/librsvg-2-2.dll" ] && TARGETS+=("$PKG_DIR/ucrt64/bin/librsvg-2-2.dll")

while IFS= read -r -d '' f; do
    TARGETS+=("$f")
done < <(find "$PKG_DIR/ucrt64/lib" -type f \( -name "*.pyd" -o -name "*.dll" \) -print0)

copy_ucrt_deps() {
    for t in "$@"; do
        ldd "$t" 2>/dev/null | awk -v prefix="$UCRT/bin/" '
            {
                low = tolower($0)
                pref_low = tolower(prefix)
                for (i=1; i<=NF; i++) {
                    tok_low = tolower($i)
                    if (index(tok_low, pref_low) == 1 && tok_low ~ /\.dll$/) {
                        print $i
                    }
                }
            }
        ' | while read -r dll_path; do
            if [ -f "$dll_path" ]; then
                cp -n "$dll_path" "$PKG_DIR/ucrt64/bin/" || true
            fi
        done
    done
}

copy_ucrt_deps "${TARGETS[@]}"
# Second pass over copied bin/*.dll to guarantee full transitive closure
copy_ucrt_deps "$PKG_DIR/ucrt64/bin/"*.dll

# Windows console launcher & silent GUI double-click launcher
cat > "$PKG_DIR/GrandVirtuoso.bat" <<'EOF'
@echo off
setlocal
set "ROOT=%~dp0"
set "UCRT=%ROOT%ucrt64"
set "PATH=%UCRT%\bin;%ROOT%engine;%PATH%"
set "PYTHONHOME=%UCRT%"
set "PYTHONPATH=%ROOT%"
set "GI_TYPELIB_PATH=%UCRT%\lib\girepository-1.0"
set "XDG_DATA_DIRS=%UCRT%\share"
set "GDK_PIXBUF_MODULEDIR=%UCRT%\lib\gdk-pixbuf-2.0\2.10.0\loaders"
"%UCRT%\bin\python.exe" "%ROOT%grandvirtuoso.py" %*
EOF

cat > "$PKG_DIR/GrandVirtuoso.vbs" <<'EOF'
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
root = fso.GetParentFolderName(WScript.ScriptFullName)
cmd = """" & root & "\GrandVirtuoso.bat"""
If WScript.Arguments.Count > 0 Then
    cmd = cmd & " """ & WScript.Arguments(0) & """"
End If
shell.Run cmd, 0, False
EOF

DIST_WIN="$(cygpath -m "$DIST" 2>/dev/null || echo "$DIST")"
OUT_ZIP_WIN="$(cygpath -m "$OUT_ZIP" 2>/dev/null || echo "$OUT_ZIP")"
python3 -c "
import os, zipfile
root_dir = r'$DIST_WIN'
pkg_name = r'$PKG_NAME'
out_zip = r'$OUT_ZIP_WIN'
with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    base = os.path.join(root_dir, pkg_name)
    for cur, _, files in os.walk(base):
        for fn in sorted(files):
            full = os.path.join(cur, fn)
            rel = os.path.relpath(full, root_dir)
            zf.write(full, rel)
print('Wrote', out_zip, round(os.path.getsize(out_zip) / (1024*1024), 2), 'MB')
"
