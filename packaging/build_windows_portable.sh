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

echo "[1/7] Checking native Windows engine DLL..."
if [ ! -f "$ROOT/engine/grandvirtuoso_engine.dll" ]; then
    echo "grandvirtuoso_engine.dll not found; building first..."
    bash "$ROOT/engine/build_windows.sh"
fi

echo "[2/7] Preparing portable directory layout..."
rm -rf "$PKG_DIR" "$OUT_ZIP"
mkdir -p "$PKG_DIR/engine" \
         "$PKG_DIR/soundfonts" \
         "$PKG_DIR/plugins/clap" \
         "$PKG_DIR/plugins/vst3" \
         "$PKG_DIR/assets" \
         "$PKG_DIR/ucrt64/bin" \
         "$PKG_DIR/ucrt64/lib" \
         "$PKG_DIR/ucrt64/share/glib-2.0/schemas" \
         "$PKG_DIR/ucrt64/share/icons/hicolor/scalable/apps"

echo "[3/7] Copying GrandVirtuoso source, assets & DLL..."
cp "$ROOT/grandvirtuoso.py" "$PKG_DIR/"
cp "$ROOT/README.md" "$PKG_DIR/"
cp -r "$ROOT/grandvirtuoso" "$PKG_DIR/"
cp -r "$ROOT/ai_transcriber" "$PKG_DIR/"
cp -r "$ROOT/sheet_engraver" "$PKG_DIR/"
cp -r "$ROOT/pdf_omr" "$PKG_DIR/"
cp -r "$ROOT/assets/." "$PKG_DIR/assets/"
cp "$ROOT/engine/grandvirtuoso_engine.dll" "$PKG_DIR/engine/"
find "$PKG_DIR" -type d -name "__pycache__" -prune -exec rm -rf {} +

if [ "${GV_SKIP_SOUNDFONT:-0}" != "1" ]; then
    echo "Bundling default GM SoundFont (MuseScore_General.sf3)..."
    DEFAULT_SF="$(bash "$DIR/fetch_default_soundfont.sh")"
    cp "$DEFAULT_SF" "$PKG_DIR/soundfonts/MuseScore_General.sf3"
fi

echo "[4/7] Copying UCRT64 Python runtime & site-packages..."
PY_VER_DIR="$(python3 -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")')"
cp "$UCRT/bin/python.exe" "$PKG_DIR/ucrt64/bin/"
if [ -f "$UCRT/bin/pythonw.exe" ]; then
    cp "$UCRT/bin/pythonw.exe" "$PKG_DIR/ucrt64/bin/"
fi
mkdir -p "$PKG_DIR/ucrt64/lib/$PY_VER_DIR"
cp -r "$UCRT/lib/$PY_VER_DIR/." "$PKG_DIR/ucrt64/lib/$PY_VER_DIR/"
rm -rf "$PKG_DIR/ucrt64/lib/$PY_VER_DIR/test" \
       "$PKG_DIR/ucrt64/lib/$PY_VER_DIR/idlelib" \
       "$PKG_DIR/ucrt64/lib/$PY_VER_DIR/tkinter" \
       "$PKG_DIR/ucrt64/lib/$PY_VER_DIR/ensurepip"
find "$PKG_DIR/ucrt64/lib/$PY_VER_DIR" -type d -name "__pycache__" -prune -exec rm -rf {} +

echo "[5/7] Copying GTK4 typelibs, schemas, pixbuf loaders & icons..."
cp -r "$UCRT/lib/girepository-1.0" "$PKG_DIR/ucrt64/lib/"
cp -r "$UCRT/lib/gdk-pixbuf-2.0" "$PKG_DIR/ucrt64/lib/"
cp -r "$UCRT/share/glib-2.0/schemas/." "$PKG_DIR/ucrt64/share/glib-2.0/schemas/"
glib-compile-schemas "$PKG_DIR/ucrt64/share/glib-2.0/schemas" || true
if [ -d "$UCRT/share/icons/Adwaita" ]; then
    cp -rL "$UCRT/share/icons/Adwaita" "$PKG_DIR/ucrt64/share/icons/"
fi
if [ -d "$UCRT/share/icons/hicolor" ]; then
    cp -rL "$UCRT/share/icons/hicolor" "$PKG_DIR/ucrt64/share/icons/"
fi
cp "$ROOT/assets/io.grandvirtuoso.StudioPlayer.svg" \
   "$PKG_DIR/ucrt64/share/icons/hicolor/scalable/apps/io.grandvirtuoso.StudioPlayer.svg"

# Normalize loaders.cache paths to relative/portable loader locations if present
find "$PKG_DIR/ucrt64/lib/gdk-pixbuf-2.0" -name "loaders.cache" | while read -r cache_file; do
    if [ -f "$cache_file" ]; then
        sed -i -E 's|"[^"]*gdk-pixbuf-2\.0|"ucrt64/lib/gdk-pixbuf-2.0|g' "$cache_file" || true
    fi
done

echo "[6/7] Collecting transitive UCRT64 PE DLL closure..."
for seed in \
    "$UCRT/bin/libpython"*.dll \
    "$UCRT/bin/libgirepository"*.dll \
    "$UCRT/bin/libglib"*.dll \
    "$UCRT/bin/libgobject"*.dll \
    "$UCRT/bin/libgio"*.dll \
    "$UCRT/bin/libgmodule"*.dll \
    "$UCRT/bin/libcairo"*.dll \
    "$UCRT/bin/libfluidsynth"*.dll \
    "$UCRT/bin/libgtk-4"*.dll \
    "$UCRT/bin/libadwaita"*.dll \
    "$UCRT/bin/librsvg"*.dll; do
    if [ -f "$seed" ]; then
        base="$(basename "$seed")"
        if [ ! -e "$PKG_DIR/ucrt64/bin/$base" ]; then
            cp -L "$seed" "$PKG_DIR/ucrt64/bin/$base"
        fi
    fi
done

PKG_DIR_WIN="$(cygpath -m "$PKG_DIR" 2>/dev/null || echo "$PKG_DIR")"
UCRT_WIN="$(cygpath -m "$UCRT" 2>/dev/null || echo "$UCRT")"
python3 - "$PKG_DIR_WIN" "$UCRT_WIN" <<'EOF'
import os
import re
import shutil
import subprocess
import sys

pkg_dir, ucrt_dir = sys.argv[1], sys.argv[2]
ucrt_bin = os.path.join(ucrt_dir, "bin")
pkg_bin = os.path.join(pkg_dir, "ucrt64", "bin")
objdump_bin = shutil.which("objdump") or os.path.join(ucrt_bin, "objdump.exe")

ucrt_map = {}
for fn in os.listdir(ucrt_bin):
    full = os.path.join(ucrt_bin, fn)
    if os.path.isfile(full) and fn.lower().endswith(".dll"):
        ucrt_map[fn.lower()] = full

dll_re = re.compile(r"DLL Name:\s*(\S+)", re.IGNORECASE)
scanned = set()
copied = 0

while True:
    to_scan = []
    for root, _dirs, files in os.walk(pkg_dir):
        for fn in files:
            low = fn.lower()
            if low.endswith((".exe", ".dll", ".pyd")):
                full = os.path.join(root, fn)
                if full not in scanned:
                    to_scan.append(full)
    if not to_scan:
        break

    new_round = 0
    for pe in to_scan:
        scanned.add(pe)
        try:
            out = subprocess.check_output(
                [objdump_bin, "-p", pe],
                stderr=subprocess.DEVNULL,
                text=True,
                errors="replace",
            )
        except Exception:
            continue
        for match in dll_re.findall(out):
            dep_low = match.strip().lower()
            src = ucrt_map.get(dep_low)
            if not src:
                continue
            dst = os.path.join(pkg_bin, os.path.basename(src))
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
                copied += 1
                new_round += 1
    if new_round == 0:
        break

total_dlls = sum(1 for fn in os.listdir(pkg_bin) if fn.lower().endswith(".dll"))
print(f"PE closure complete: scanned {len(scanned)} binaries, added {copied} DLLs ({total_dlls} DLLs total in ucrt64/bin)")
EOF

# Register portable ucrt64/bin via Python sitecustomize so python.exe finds _gi / pycairo DLLs on Windows 3.8+
SITE_PKGS="$PKG_DIR/ucrt64/lib/$PY_VER_DIR/site-packages"
mkdir -p "$SITE_PKGS"
cat > "$SITE_PKGS/sitecustomize.py" <<'EOF'
import os
import sys

if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
    for _cand in (os.path.dirname(sys.executable), os.path.join(sys.prefix, "bin")):
        if os.path.isdir(_cand):
            try:
                os.add_dll_directory(_cand)
            except OSError:
                pass
EOF

# Ensure libfluidsynth-3.dll exists if a versioned DLL was matched
if [ ! -e "$PKG_DIR/ucrt64/bin/libfluidsynth-3.dll" ]; then
    for cand in "$PKG_DIR/ucrt64/bin/libfluidsynth"*.dll; do
        if [ -f "$cand" ]; then
            cp "$cand" "$PKG_DIR/ucrt64/bin/libfluidsynth-3.dll"
            break
        fi
    done
fi

echo "[7/7] Writing launchers & creating portable zip archive..."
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
if exist "%UCRT%\lib\gdk-pixbuf-2.0\2.10.0\loaders.cache" set "GDK_PIXBUF_MODULE_FILE=%UCRT%\lib\gdk-pixbuf-2.0\2.10.0\loaders.cache"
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
python3 - "$DIST_WIN" "$PKG_NAME" "$OUT_ZIP_WIN" <<'EOF'
import os, sys, zipfile
root_dir, pkg_name, out_zip = sys.argv[1], sys.argv[2], sys.argv[3]
with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    base = os.path.join(root_dir, pkg_name)
    for cur, _, files in os.walk(base):
        for fn in sorted(files):
            full = os.path.join(cur, fn)
            rel = os.path.relpath(full, root_dir)
            zf.write(full, rel)
print("Wrote", out_zip, round(os.path.getsize(out_zip) / (1024 * 1024), 2), "MB")
EOF
