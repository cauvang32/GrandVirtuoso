"""Cross-platform Studio Assets & Auto-Setup Manager (SoundFonts, VST3/CLAP, LilyPond, AI Runtime)."""

from __future__ import annotations

import os
import posixpath
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USER_AGENT = "GrandVirtuoso/4.0.0"

_DRAGONFLY_VERSION = "3.2.10"
_SURGE_VERSION = "1.3.4"
_LILYPOND_VERSION = "2.24.4"
_YOURMT3_REL = os.path.join(
    "mt3",
    "yourmt3",
    "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2",
    "model.ckpt",
)


@dataclass(frozen=True)
class AssetSpec:
    key: str
    name: str
    category: str       # "piano_soundfont" | "soundfont" | "plugin" | "sheet" | "ai_runtime" | "ai_model"
    size_mb: int
    license_name: str
    description: str
    recommended: bool = False


ASSET_CATALOG: List[AssetSpec] = [
    AssetSpec(
        key="ydp_grand",
        name="YDP Concert Grand Piano (Warm Yamaha Grand — 113 MB SF2)",
        category="piano_soundfont",
        size_mb=35,
        license_name="CC-BY 3.0",
        description="Warm concert grand piano extracted from FreePats YDP-20160804.",
        recommended=True,
    ),
    AssetSpec(
        key="salamander_grand",
        name="Salamander Grand Piano V3 (Yamaha C5 — 1.2 GB SF2)",
        category="piano_soundfont",
        size_mb=296,
        license_name="CC-BY 3.0",
        description="Studio-grade 16-velocity sampled Yamaha C5 Concert Grand Piano (1.2 GB extracted).",
        recommended=False,
    ),
    AssetSpec(
        key="musescore_sf3",
        name="MuseScore General SoundFont (.sf3)",
        category="soundfont",
        size_mb=38,
        license_name="MIT",
        description="Lightweight full 128-instrument General MIDI + drum bank for instant MIDI playback.",
        recommended=True,
    ),
    AssetSpec(
        key="generaluser_gs",
        name="GeneralUser GS v2.0 (.sf2)",
        category="soundfont",
        size_mb=31,
        license_name="Freeware",
        description="Balanced expressive acoustic & electronic General MIDI bank with punchy drums and synths.",
        recommended=True,
    ),
    AssetSpec(
        key="fluidr3_gm",
        name="FluidR3 GM Uncompressed (.sf2)",
        category="soundfont",
        size_mb=126,
        license_name="MIT",
        description="Classic uncompressed 141 MB full General MIDI & multi-drum studio SoundFont.",
        recommended=False,
    ),
    AssetSpec(
        key="musescore_sf2",
        name="MuseScore General Uncompressed (.sf2)",
        category="soundfont",
        size_mb=206,
        license_name="MIT",
        description="Uncompressed lossless GM orchestra & studio instrument bank (lowest CPU load).",
        recommended=False,
    ),
    AssetSpec(
        key="sonatina_orchestra",
        name="Sonatina Symphonic Orchestra (.sf2)",
        category="soundfont",
        size_mb=398,
        license_name="CC-Sampling+",
        description="Rich orchestral strings, brass, choir & woodwind samples for cinematic playback.",
        recommended=False,
    ),
    AssetSpec(
        key="dragonfly_reverb",
        name="Dragonfly Reverb Suite (VST3 + CLAP)",
        category="plugin",
        size_mb=22,
        license_name="GPLv3",
        description="Concert Hall, Plate, Room & Early Reflections studio reverb FX plugins.",
        recommended=True,
    ),
    AssetSpec(
        key="surge_xt",
        name=f"Surge XT {_SURGE_VERSION} Hybrid Synthesizer & FX (VST3 + CLAP)",
        category="plugin",
        size_mb=47 if sys.platform == "win32" else 93,
        license_name="GPLv3",
        description="Open-source hybrid wavetable synthesizer & stereo FX suite for tracks or global override.",
        recommended=False,
    ),
    AssetSpec(
        key="lilypond",
        name=f"LilyPond {_LILYPOND_VERSION} Sheet Engraver",
        category="sheet",
        size_mb=38,
        license_name="GPLv3",
        description="Publication-grade vector Sheet Music PDF & score engraver.",
        recommended=True,
    ),
    AssetSpec(
        key="ai_runtime",
        name="AI Audio-to-MIDI Engine (Python + PyTorch + Demucs + Transkun + YourMT3+)",
        category="ai_runtime",
        size_mb=2200,
        license_name="MIT / Apache-2.0",
        description="Self-contained MP3/Audio-to-MIDI neural runtime (auto-detects NVIDIA GPU or CPU via uv).",
        recommended=False,
    ),
    AssetSpec(
        key="muscriptor_runtime",
        name="Studio Ultra + MuScriptor 1.3B Multi-Instrument AI Engine",
        category="ai_runtime",
        size_mb=3200,
        license_name="Apache-2.0 / MIT / CC BY-NC 4.0",
        description="Studio Ultra (BS-RoFormer 6-Stem + Dettato v2, zero-token) + MuScriptor 1.3B Full-Song & Solo AI runtime (isolated muscriptor_venv via uv).",
        recommended=False,
    ),
    AssetSpec(
        key="omr_runtime",
        name="AI PDF Sheet-to-MIDI Engine (HOMR Neural OMR + ONNX)",
        category="ai_runtime",
        size_mb=450,
        license_name="AGPLv3 / MIT",
        description="Neural PDF & photo sheet music to MIDI + MusicXML converter (auto-detects NVIDIA GPU or CPU via uv).",
        recommended=False,
    ),
    AssetSpec(
        key="bytedance_piano",
        name="ByteDance Piano High-Res CRNN Checkpoint",
        category="ai_model",
        size_mb=164,
        license_name="MIT",
        description="High-accuracy piano pedal & note onset model for Dual-AI Ensemble mode.",
        recommended=False,
    ),
    AssetSpec(
        key="yourmt3_moe",
        name="YourMT3+ MoE Multi-Instrument Checkpoint",
        category="ai_model",
        size_mb=724,
        license_name="Apache-2.0",
        description="Full-song multi-instrument Transformer (Piano, Guitar, Bass, Synths, Strings, Drums).",
        recommended=False,
    ),
]

ASSET_BY_KEY: Dict[str, AssetSpec] = {a.key: a for a in ASSET_CATALOG}


def get_user_data_dir() -> str:
    """Return writable per-user data directory across Windows, Linux AppImage, and source runs."""
    override = os.environ.get("GRANDVIRTUOSO_DATA_DIR")
    if override:
        return os.path.abspath(override)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        return os.path.join(base, "GrandVirtuoso")
    xdg = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(xdg, "grandvirtuoso")


def user_soundfonts_dir() -> str:
    return os.path.join(get_user_data_dir(), "soundfonts")


def user_plugins_dir() -> str:
    return os.path.join(get_user_data_dir(), "plugins")


def user_lilypond_dir() -> str:
    return os.path.join(get_user_data_dir(), "vendor", "lilypond")


def user_ai_models_dir() -> str:
    return os.path.join(get_user_data_dir(), "ai_models")


def user_ai_venv_dir() -> str:
    return os.path.join(get_user_data_dir(), "ai_venv")


def user_muscriptor_venv_dir() -> str:
    return os.path.join(get_user_data_dir(), "muscriptor_venv")


def user_omr_venv_dir() -> str:
    return os.path.join(get_user_data_dir(), "omr_venv")


def user_bin_dir() -> str:
    return os.path.join(get_user_data_dir(), "bin")


def _venv_python_path(venv_dir: str) -> str:
    if sys.platform == "win32":
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python")


def resolve_ai_python() -> Optional[str]:
    """Locate an installed AI venv Python interpreter in PROJECT_ROOT or per-user data dir."""
    for base in (os.path.join(PROJECT_ROOT, "ai_venv"), user_ai_venv_dir()):
        py = _venv_python_path(base)
        if os.path.isfile(py):
            return py
    return None


def resolve_muscriptor_python() -> Optional[str]:
    """Locate an installed MuScriptor venv Python interpreter in PROJECT_ROOT or per-user data dir."""
    for base in (os.path.join(PROJECT_ROOT, "muscriptor_venv"), user_muscriptor_venv_dir()):
        py = _venv_python_path(base)
        if os.path.isfile(py):
            return py
    return None


def resolve_omr_python() -> Optional[str]:
    """Locate an installed OMR venv Python interpreter in PROJECT_ROOT or per-user data dir."""
    for base in (os.path.join(PROJECT_ROOT, "omr_venv"), user_omr_venv_dir()):
        py = _venv_python_path(base)
        if os.path.isfile(py):
            return py
    return None


def resolve_ai_model_path(rel_path: str) -> str:
    """Return existing checkpoint in PROJECT_ROOT or per-user data dir (defaults to user dir target)."""
    local_p = os.path.join(PROJECT_ROOT, "ai_models", rel_path)
    if os.path.isfile(local_p):
        return local_p
    user_p = os.path.join(user_ai_models_dir(), rel_path)
    if os.path.isfile(user_p):
        return user_p
    return user_p


def resolve_lilypond_bin() -> Optional[str]:
    """Return path to LilyPond binary across local vendor, user assets, or system PATH."""
    exe = "lilypond.exe" if sys.platform == "win32" else "lilypond"
    for base in (os.path.join(PROJECT_ROOT, "vendor", "lilypond"), user_lilypond_dir()):
        cand = os.path.join(base, "bin", exe)
        if os.path.isfile(cand):
            return cand
    return shutil.which("lilypond")


def _any_file_matching(dirs: List[str], predicate: Callable[[str], bool]) -> bool:
    for d in dirs:
        if not os.path.isdir(d):
            continue
        try:
            for fn in os.listdir(d):
                full = os.path.join(d, fn)
                if predicate(fn.lower()) and (os.path.isfile(full) or os.path.isdir(full)):
                    return True
        except OSError:
            continue
    return False


def _plugin_search_dirs() -> List[str]:
    return [
        os.path.join(PROJECT_ROOT, "plugins", "clap"),
        os.path.join(PROJECT_ROOT, "plugins", "vst3"),
        os.path.join(user_plugins_dir(), "clap"),
        os.path.join(user_plugins_dir(), "vst3"),
        os.path.expanduser("~/.clap"),
        os.path.expanduser("~/.vst3"),
    ]


def is_asset_installed(key: str) -> bool:
    """Return True if the specified asset key is present locally or in user downloads."""
    sf_dirs = [os.path.join(PROJECT_ROOT, "soundfonts"), user_soundfonts_dir()]
    if key == "ydp_grand":
        return _any_file_matching(sf_dirs, lambda n: "ydp" in n and n.endswith((".sf2", ".sf3")))
    if key == "salamander_grand":
        return _any_file_matching(sf_dirs, lambda n: "salamander" in n and n.endswith((".sf2", ".sf3")))
    if key == "musescore_sf3":
        return _any_file_matching(sf_dirs, lambda n: n == "musescore_general.sf3")
    if key == "generaluser_gs":
        return _any_file_matching(sf_dirs, lambda n: n == "generaluser-gs.sf2")
    if key == "fluidr3_gm":
        return _any_file_matching(sf_dirs, lambda n: "fluidr3" in n and n.endswith((".sf2", ".sf3")))
    if key == "musescore_sf2":
        return _any_file_matching(sf_dirs, lambda n: n in ("musescore_general.sf2", "musescore_general_hq.sf2"))
    if key == "sonatina_orchestra":
        return _any_file_matching(sf_dirs, lambda n: "sonatina" in n and n.endswith((".sf2", ".sf3")))
    if key == "dragonfly_reverb":
        return _any_file_matching(
            _plugin_search_dirs(),
            lambda n: "dragonfly" in n and (n.endswith(".clap") or n.endswith(".vst3")),
        )
    if key == "surge_xt":
        return _any_file_matching(
            _plugin_search_dirs(),
            lambda n: "surge" in n and (n.endswith(".clap") or n.endswith(".vst3")),
        )
    if key == "lilypond":
        return resolve_lilypond_bin() is not None
    if key == "ai_runtime":
        return resolve_ai_python() is not None
    if key == "muscriptor_runtime":
        return resolve_muscriptor_python() is not None
    if key == "omr_runtime":
        return resolve_omr_python() is not None
    if key == "bytedance_piano":
        return os.path.isfile(resolve_ai_model_path("bytedance_piano_F1_0.9677.pth"))
    if key == "yourmt3_moe":
        return os.path.isfile(resolve_ai_model_path(_YOURMT3_REL))
    return False


def is_safe_archive_member(member_name: str) -> bool:
    """Reject absolute paths, Windows drive letters, or parent-directory traversal in archives."""
    if not member_name:
        return False
    norm = member_name.replace("\\", "/")
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        return False
    clean = posixpath.normpath(norm)
    if clean == ".." or clean.startswith("../"):
        return False
    return True


def _safe_extract_archive(archive_path: str, dest_dir: str) -> None:
    os.makedirs(dest_dir, exist_ok=True)
    real_dest = os.path.realpath(dest_dir)
    low = archive_path.lower()

    if low.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if not is_safe_archive_member(info.filename):
                    raise ValueError(f"Unsafe zip entry rejected: {info.filename}")
                target = os.path.realpath(os.path.join(real_dest, info.filename))
                if target != real_dest and not target.startswith(real_dest + os.sep):
                    raise ValueError(f"Path traversal in zip rejected: {info.filename}")
            zf.extractall(real_dest)
    elif low.endswith((".tar.gz", ".tgz", ".tar.xz", ".txz", ".tar.bz2", ".tbz2")):
        if low.endswith((".tar.xz", ".txz")):
            mode = "r:xz"
        elif low.endswith((".tar.bz2", ".tbz2")):
            mode = "r:bz2"
        else:
            mode = "r:gz"
        with tarfile.open(archive_path, mode) as tf:
            members = tf.getmembers()
            for m in members:
                if not is_safe_archive_member(m.name):
                    raise ValueError(f"Unsafe tar entry rejected: {m.name}")
                if m.issym() or m.islnk():
                    if not is_safe_archive_member(m.linkname):
                        raise ValueError(f"Unsafe symlink in tar rejected: {m.name}")
                target = os.path.realpath(os.path.join(real_dest, m.name))
                if target != real_dest and not target.startswith(real_dest + os.sep):
                    raise ValueError(f"Path traversal in tar rejected: {m.name}")
            tf.extractall(real_dest, members=members)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")


def _download_file(
    url: str,
    dest_path: str,
    label: str,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    min_bytes: int = 1024,
) -> str:
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    part_path = f"{dest_path}.part"
    if os.path.exists(part_path):
        os.remove(part_path)

    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    downloaded = 0
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(part_path, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Download cancelled by user")
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if progress_cb:
                    if total > 0:
                        frac = min(0.95, 0.05 + 0.85 * (downloaded / float(total)))
                        mb_done = downloaded / (1024.0 * 1024.0)
                        mb_tot = total / (1024.0 * 1024.0)
                        progress_cb(frac, f"Downloading {label}: {mb_done:.1f} / {mb_tot:.1f} MB...")
                    else:
                        mb_done = downloaded / (1024.0 * 1024.0)
                        progress_cb(0.45, f"Downloading {label}: {mb_done:.1f} MB...")
        if os.path.getsize(part_path) < min_bytes:
            raise RuntimeError(f"Downloaded file for {label} appears truncated ({os.path.getsize(part_path)} bytes)")
        os.replace(part_path, dest_path)
        return dest_path
    except Exception:
        if os.path.exists(part_path):
            try:
                os.remove(part_path)
            except OSError:
                pass
        raise


def _subprocess_kwargs() -> dict:
    kw: dict = {}
    if sys.platform == "win32" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kw["creationflags"] = subprocess.CREATE_NO_WINDOW
    return kw


def _has_nvidia_gpu() -> bool:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    try:
        res = subprocess.run([smi], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, **_subprocess_kwargs())
        return res.returncode == 0
    except Exception:
        return False


def _install_soundfont_archive(
    url: str,
    ext: str,
    label: str,
    progress_cb: Optional[Callable[[float, str], None]],
    cancel_event: Optional[threading.Event],
    min_bytes: int = 5_000_000,
) -> str:
    with tempfile.TemporaryDirectory() as tmpd:
        arc = os.path.join(tmpd, f"soundfont{ext}")
        _download_file(url, arc, label, progress_cb, cancel_event, min_bytes=min_bytes)
        if progress_cb:
            progress_cb(0.92, f"Extracting {label} SoundFont...")
        stage = os.path.join(tmpd, "stage")
        _safe_extract_archive(arc, stage)

        dst_dir = user_soundfonts_dir()
        os.makedirs(dst_dir, exist_ok=True)
        installed = 0
        for root, _dirs, files in os.walk(stage):
            for fname in files:
                if fname.lower().endswith((".sf2", ".sf3")):
                    src = os.path.join(root, fname)
                    if os.path.isfile(src) and os.path.getsize(src) > 1_000_000:
                        shutil.copy2(src, os.path.join(dst_dir, fname))
                        installed += 1
        if installed == 0:
            raise RuntimeError(f"No .sf2/.sf3 SoundFont found inside {label} archive")
    return dst_dir


def _install_plugin_archive(
    win_url: str,
    win_ext: str,
    linux_url: str,
    linux_ext: str,
    label: str,
    progress_cb: Optional[Callable[[float, str], None]],
    cancel_event: Optional[threading.Event],
    min_bytes: int = 500_000,
) -> str:
    if sys.platform == "win32":
        url, ext = win_url, win_ext
    else:
        url, ext = linux_url, linux_ext

    with tempfile.TemporaryDirectory() as tmpd:
        arc = os.path.join(tmpd, f"plugins{ext}")
        _download_file(url, arc, label, progress_cb, cancel_event, min_bytes=min_bytes)
        if progress_cb:
            progress_cb(0.92, f"Extracting {label} VST3 & CLAP plugins...")
        stage = os.path.join(tmpd, "stage")
        _safe_extract_archive(arc, stage)

        clap_dst = os.path.join(user_plugins_dir(), "clap")
        vst3_dst = os.path.join(user_plugins_dir(), "vst3")
        os.makedirs(clap_dst, exist_ok=True)
        os.makedirs(vst3_dst, exist_ok=True)

        installed = 0
        for root, dirs, files in os.walk(stage):
            for dname in list(dirs):
                if dname.lower().endswith(".vst3"):
                    src = os.path.join(root, dname)
                    dst = os.path.join(vst3_dst, dname)
                    if os.path.exists(dst):
                        shutil.rmtree(dst)
                    shutil.copytree(src, dst)
                    dirs.remove(dname)
                    installed += 1
            for fname in files:
                low = fname.lower()
                src = os.path.join(root, fname)
                if low.endswith(".clap"):
                    shutil.copy2(src, os.path.join(clap_dst, fname))
                    installed += 1
                elif low.endswith(".vst3") and os.path.isfile(src):
                    shutil.copy2(src, os.path.join(vst3_dst, fname))
                    installed += 1

        if installed == 0:
            raise RuntimeError(f"No .vst3 or .clap binaries found inside {label} archive")
    return user_plugins_dir()


def _install_lilypond(
    progress_cb: Optional[Callable[[float, str], None]],
    cancel_event: Optional[threading.Event],
) -> str:
    if sys.platform == "win32":
        url = f"https://gitlab.com/lilypond/lilypond/-/releases/v{_LILYPOND_VERSION}/downloads/lilypond-{_LILYPOND_VERSION}-mingw-x86_64.zip"
        ext = ".zip"
        exe_name = "lilypond.exe"
    else:
        url = f"https://gitlab.com/lilypond/lilypond/-/releases/v{_LILYPOND_VERSION}/downloads/lilypond-{_LILYPOND_VERSION}-linux-x86_64.tar.gz"
        ext = ".tar.gz"
        exe_name = "lilypond"

    with tempfile.TemporaryDirectory() as tmpd:
        arc = os.path.join(tmpd, f"lilypond{ext}")
        _download_file(url, arc, f"LilyPond {_LILYPOND_VERSION}", progress_cb, cancel_event, min_bytes=5_000_000)
        if progress_cb:
            progress_cb(0.92, "Extracting LilyPond Sheet Music Engraver...")
        stage = os.path.join(tmpd, "stage")
        _safe_extract_archive(arc, stage)

        src_root: Optional[str] = None
        for root, _dirs, files in os.walk(stage):
            if exe_name in files and os.path.basename(root) == "bin":
                src_root = os.path.dirname(root)
                break
        if not src_root:
            raise RuntimeError(f"Could not find bin/{exe_name} inside LilyPond archive")

        dest = user_lilypond_dir()
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if os.path.exists(dest):
            shutil.rmtree(dest)
        shutil.copytree(src_root, dest)

        bin_file = os.path.join(dest, "bin", exe_name)
        if sys.platform != "win32" and os.path.isfile(bin_file):
            os.chmod(bin_file, os.stat(bin_file).st_mode | stat.S_IXUSR | stat.S_IXGRP)
        return bin_file


def _ensure_uv_binary(
    progress_cb: Optional[Callable[[float, str], None]],
    cancel_event: Optional[threading.Event],
) -> str:
    uv_name = "uv.exe" if sys.platform == "win32" else "uv"
    local_uv = os.path.join(user_bin_dir(), uv_name)
    if os.path.isfile(local_uv):
        return local_uv
    sys_uv = shutil.which("uv")
    if sys_uv:
        return sys_uv

    if sys.platform == "win32":
        url = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
        ext = ".zip"
    else:
        url = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-unknown-linux-gnu.tar.gz"
        ext = ".tar.gz"

    with tempfile.TemporaryDirectory() as tmpd:
        arc = os.path.join(tmpd, f"uv{ext}")
        _download_file(url, arc, "uv Package Manager", progress_cb, cancel_event, min_bytes=1_000_000)
        stage = os.path.join(tmpd, "stage")
        _safe_extract_archive(arc, stage)
        for root, _dirs, files in os.walk(stage):
            if uv_name in files:
                os.makedirs(user_bin_dir(), exist_ok=True)
                shutil.copy2(os.path.join(root, uv_name), local_uv)
                if sys.platform != "win32":
                    os.chmod(local_uv, os.stat(local_uv).st_mode | stat.S_IXUSR | stat.S_IXGRP)
                return local_uv
    raise RuntimeError(f"Failed to locate {uv_name} inside downloaded archive")


def _run_checked(cmd: List[str], label: str) -> None:
    proc = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        **_subprocess_kwargs(),
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout or "").splitlines()[-12:])
        raise RuntimeError(f"{label} failed (exit {proc.returncode}):\n{tail}")


def _install_ai_runtime(
    progress_cb: Optional[Callable[[float, str], None]],
    cancel_event: Optional[threading.Event],
) -> str:
    uv_bin = _ensure_uv_binary(progress_cb, cancel_event)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Installation cancelled by user")

    venv_dir = user_ai_venv_dir()
    if progress_cb:
        progress_cb(0.25, "Creating self-contained Python 3.11 AI environment...")
    os.makedirs(os.path.dirname(venv_dir), exist_ok=True)
    _run_checked([uv_bin, "venv", "--python", "3.11", "--clear", venv_dir], "uv venv")

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Installation cancelled by user")

    venv_py = _venv_python_path(venv_dir)
    has_nv = _has_nvidia_gpu()
    torch_idx = "https://download.pytorch.org/whl/cu124" if has_nv else "https://download.pytorch.org/whl/cpu"
    hw_lbl = "NVIDIA GPU CUDA 12.4" if has_nv else "Universal CPU / Auto"

    if progress_cb:
        progress_cb(0.45, f"Installing PyTorch 2.5.1 ({hw_lbl})...")
    _run_checked(
        [uv_bin, "pip", "install", "--python", venv_py, "torch==2.5.1", "torchaudio==2.5.1", "--index-url", torch_idx],
        "PyTorch install",
    )

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Installation cancelled by user")

    if progress_cb:
        progress_cb(0.75, "Installing Demucs, Transkun v2, YourMT3+, Beat This! & Audio libraries...")
    pkgs = [
        "numpy==1.26.4",
        "transformers==4.43.4",
        "tokenizers==0.19.1",
        "mt3-infer==0.2.0",
        "demucs",
        "transkun",
        "beat-this",
        "music21",
        "librosa",
        "soundfile",
        "soxr",
        "mido",
        "piano-transcription-inference",
    ]
    _run_checked([uv_bin, "pip", "install", "--python", venv_py, *pkgs], "AI dependencies install")
    if progress_cb:
        progress_cb(1.0, "AI Audio-to-MIDI engine installed!")
    return venv_py


def _install_omr_runtime(
    progress_cb: Optional[Callable[[float, str], None]],
    cancel_event: Optional[threading.Event],
) -> str:
    uv_bin = _ensure_uv_binary(progress_cb, cancel_event)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Installation cancelled by user")

    venv_dir = user_omr_venv_dir()
    if progress_cb:
        progress_cb(0.20, "Creating isolated Python 3.11 OMR environment...")
    os.makedirs(os.path.dirname(venv_dir), exist_ok=True)
    _run_checked([uv_bin, "venv", "--python", "3.11", "--clear", venv_dir], "uv omr venv")

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Installation cancelled by user")

    venv_py = _venv_python_path(venv_dir)
    has_nv = _has_nvidia_gpu()
    homr_pkg = "homr[cuda]" if has_nv else "homr[cpu]"
    hw_lbl = "ONNX CUDA GPU" if has_nv else "ONNX CPU"

    if progress_cb:
        progress_cb(0.42, f"Installing HOMR Neural OMR + music21 + mido ({hw_lbl})...")
    try:
        _run_checked([uv_bin, "pip", "install", "--python", venv_py, homr_pkg, "music21", "mido"], "HOMR install")
    except Exception:
        if has_nv:
            _run_checked([uv_bin, "pip", "install", "--python", venv_py, "homr[cpu]", "music21", "mido"], "HOMR CPU install")
        else:
            raise

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Installation cancelled by user")

    if progress_cb:
        progress_cb(0.78, "Downloading HOMR Transformer & SegNet ONNX weights...")
    _run_checked([venv_py, "-m", "homr.main", "--init"], "HOMR model weight initialization")

    if progress_cb:
        progress_cb(1.0, "AI PDF Sheet-to-MIDI engine installed!")
    return venv_py


def _install_muscriptor_runtime(
    progress_cb: Optional[Callable[[float, str], None]],
    cancel_event: Optional[threading.Event],
) -> str:
    uv_bin = _ensure_uv_binary(progress_cb, cancel_event)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Installation cancelled by user")

    venv_dir = user_muscriptor_venv_dir()
    if progress_cb:
        progress_cb(0.20, "Creating isolated Python 3.11 MuScriptor environment...")
    os.makedirs(os.path.dirname(venv_dir), exist_ok=True)
    _run_checked([uv_bin, "venv", "--python", "3.11", "--clear", venv_dir], "uv muscriptor venv")

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Installation cancelled by user")

    venv_py = _venv_python_path(venv_dir)
    has_nv = _has_nvidia_gpu()
    torch_idx = "https://download.pytorch.org/whl/cu124" if has_nv else "https://download.pytorch.org/whl/cpu"
    hw_lbl = "NVIDIA GPU CUDA 12.4" if has_nv else "Universal CPU / Auto"

    if progress_cb:
        progress_cb(0.45, f"Installing PyTorch ({hw_lbl})...")
    _run_checked(
        [uv_bin, "pip", "install", "--python", venv_py, "torch", "torchaudio", "--index-url", torch_idx],
        "PyTorch install (MuScriptor)",
    )

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Installation cancelled by user")

    if progress_cb:
        progress_cb(0.75, "Installing Studio Mastering / Ultra (BS-RoFormer + Dettato v2 + torchfcpe) + MuScriptor 1.3B...")
    _run_checked(
        [
            uv_bin,
            "pip",
            "install",
            "--python",
            venv_py,
            "muscriptor",
            "dettato",
            "bs-roformer-infer @ git+https://github.com/openmirlab/bs-roformer-infer.git",
            "torchfcpe",
        ],
        "Studio Mastering / Ultra + MuScriptor install",
    )
    if progress_cb:
        progress_cb(1.0, "Studio Mastering / Ultra + MuScriptor 1.3B engine installed!")
    return venv_py


def install_asset(
    key: str,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """Download and install one Studio asset into the per-user writable data directory."""
    spec = ASSET_BY_KEY.get(key)
    if spec is None:
        raise KeyError(f"Unknown asset key: {key}")

    if progress_cb:
        progress_cb(0.02, f"Starting {spec.name}...")

    if key == "ydp_grand":
        return _install_soundfont_archive(
            "https://freepats.zenvoid.org/Piano/YDP-GrandPiano/YDP-GrandPiano-SF2-20160804.tar.bz2",
            ".tar.bz2",
            spec.name,
            progress_cb,
            cancel_event,
            min_bytes=10_000_000,
        )
    if key == "salamander_grand":
        return _install_soundfont_archive(
            "https://freepats.zenvoid.org/Piano/SalamanderGrandPiano/SalamanderGrandPiano-SF2-V3+20200602.tar.xz",
            ".tar.xz",
            spec.name,
            progress_cb,
            cancel_event,
            min_bytes=100_000_000,
        )
    if key == "musescore_sf3":
        return _download_file(
            "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3",
            os.path.join(user_soundfonts_dir(), "MuseScore_General.sf3"),
            spec.name,
            progress_cb,
            cancel_event,
            min_bytes=10_000_000,
        )
    if key == "generaluser_gs":
        return _download_file(
            "https://github.com/mrbumpy409/GeneralUser-GS/raw/main/GeneralUser-GS.sf2",
            os.path.join(user_soundfonts_dir(), "GeneralUser-GS.sf2"),
            spec.name,
            progress_cb,
            cancel_event,
            min_bytes=10_000_000,
        )
    if key == "fluidr3_gm":
        return _install_soundfont_archive(
            "https://ftp.osuosl.org/pub/musescore/soundfont/fluid-soundfont.zip",
            ".zip",
            spec.name,
            progress_cb,
            cancel_event,
            min_bytes=50_000_000,
        )
    if key == "musescore_sf2":
        return _download_file(
            "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf2",
            os.path.join(user_soundfonts_dir(), "MuseScore_General.sf2"),
            spec.name,
            progress_cb,
            cancel_event,
            min_bytes=50_000_000,
        )
    if key == "sonatina_orchestra":
        return _install_soundfont_archive(
            "https://ftp.osuosl.org/pub/musescore/soundfont/Sonatina_Symphonic_Orchestra_SF2.zip",
            ".zip",
            spec.name,
            progress_cb,
            cancel_event,
            min_bytes=100_000_000,
        )
    if key == "dragonfly_reverb":
        return _install_plugin_archive(
            f"https://github.com/michaelwillis/dragonfly-reverb/releases/download/{_DRAGONFLY_VERSION}/dragonfly-reverb-{_DRAGONFLY_VERSION}-win64.zip",
            ".zip",
            f"https://github.com/michaelwillis/dragonfly-reverb/releases/download/{_DRAGONFLY_VERSION}/dragonfly-reverb-{_DRAGONFLY_VERSION}-linux-x86_64.tar.xz",
            ".tar.xz",
            "Dragonfly Reverb",
            progress_cb,
            cancel_event,
            min_bytes=500_000,
        )
    if key == "surge_xt":
        return _install_plugin_archive(
            f"https://github.com/surge-synthesizer/releases-xt/releases/download/{_SURGE_VERSION}/surge-xt-win64-{_SURGE_VERSION}-pluginsonly.zip",
            ".zip",
            f"https://github.com/surge-synthesizer/releases-xt/releases/download/{_SURGE_VERSION}/surge-xt-linux-{_SURGE_VERSION}-pluginsonly.tar.gz",
            ".tar.gz",
            "Surge XT",
            progress_cb,
            cancel_event,
            min_bytes=10_000_000,
        )
    if key == "lilypond":
        return _install_lilypond(progress_cb, cancel_event)
    if key == "ai_runtime":
        return _install_ai_runtime(progress_cb, cancel_event)
    if key == "muscriptor_runtime":
        return _install_muscriptor_runtime(progress_cb, cancel_event)
    if key == "omr_runtime":
        return _install_omr_runtime(progress_cb, cancel_event)
    if key == "bytedance_piano":
        return _download_file(
            "https://zenodo.org/records/4034264/files/CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1",
            os.path.join(user_ai_models_dir(), "bytedance_piano_F1_0.9677.pth"),
            spec.name,
            progress_cb,
            cancel_event,
            min_bytes=50_000_000,
        )
    if key == "yourmt3_moe":
        return _download_file(
            "https://huggingface.co/spaces/mimbres/YourMT3/resolve/main/amt/logs/2024/mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2/checkpoints/model.ckpt",
            os.path.join(user_ai_models_dir(), _YOURMT3_REL),
            spec.name,
            progress_cb,
            cancel_event,
            min_bytes=100_000_000,
        )
    raise KeyError(f"Unhandled asset key: {key}")


def install_recommended_pack(
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> List[str]:
    """Install all missing recommended starter assets (SoundFonts + Dragonfly Reverb + LilyPond)."""
    todo = [a for a in ASSET_CATALOG if a.recommended and not is_asset_installed(a.key)]
    if not todo:
        if progress_cb:
            progress_cb(1.0, "All recommended assets are already installed.")
        return []

    installed: List[str] = []
    n = len(todo)
    for idx, spec in enumerate(todo):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Download cancelled by user")

        def _sub_cb(sub_p: float, msg: str, i: int = idx, name: str = spec.name) -> None:
            if progress_cb:
                overall = (i + max(0.0, min(1.0, sub_p))) / float(n)
                progress_cb(overall, f"[{i + 1}/{n}] {msg}")

        path = install_asset(spec.key, progress_cb=_sub_cb, cancel_event=cancel_event)
        installed.append(path)

    if progress_cb:
        progress_cb(1.0, f"Installed {len(installed)} recommended add-on(s) cleanly!")
    return installed
