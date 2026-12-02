"""ctypes bridge to libgrandvirtuoso_engine.so v2 (SoundFonts + CLAP/VST3 Plugins + Exporter)."""

from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from .asset_manager import user_plugins_dir, user_soundfonts_dir
from .midi_parser import MidiEvent

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if sys.platform == "win32":
    _dll_primary = os.path.join(PROJECT_ROOT, "engine", "grandvirtuoso_engine.dll")
    _dll_alt = os.path.join(PROJECT_ROOT, "engine", "libgrandvirtuoso_engine.dll")
    ENGINE_LIB_PATH = _dll_primary if os.path.isfile(_dll_primary) else _dll_alt
    CONFIG_PATH = os.path.join(
        os.environ.get("APPDATA", os.path.expanduser("~")),
        "GrandVirtuoso",
        "settings.json",
    )
else:
    ENGINE_LIB_PATH = os.path.join(PROJECT_ROOT, "engine", "libgrandvirtuoso_engine.so")
    CONFIG_PATH = os.path.expanduser("~/.config/grandvirtuoso/settings.json")

SOUNDFONTS_DIR = os.path.join(PROJECT_ROOT, "soundfonts")
PLUGINS_DIR = os.path.join(PROJECT_ROOT, "plugins")


class GvMidiEvent(ctypes.Structure):
    _fields_ = [
        ("time_sec", ctypes.c_double),
        ("track", ctypes.c_int32),
        ("status", ctypes.c_uint8),
        ("d1", ctypes.c_uint8),
        ("d2", ctypes.c_uint8),
        ("pad", ctypes.c_uint8),
    ]


class GvDspParams(ctypes.Structure):
    _fields_ = [
        ("volume", ctypes.c_float),
        ("reverb_mix", ctypes.c_float),
        ("reverb_decay", ctypes.c_float),
        ("reverb_size", ctypes.c_float),
        ("reverb_damp", ctypes.c_float),
        ("reverb_predelay_ms", ctypes.c_float),
        ("sympathetic", ctypes.c_float),
        ("warmth_db", ctypes.c_float),
        ("brilliance_db", ctypes.c_float),
        ("air_db", ctypes.c_float),
        ("stereo_width", ctypes.c_float),
        ("velocity_curve", ctypes.c_int32),
        ("humanize", ctypes.c_float),
    ]


class GvEngineState(ctypes.Structure):
    _fields_ = [
        ("is_playing", ctypes.c_int32),
        ("current_time", ctypes.c_double),
        ("duration", ctypes.c_double),
        ("peak_l", ctypes.c_float),
        ("peak_r", ctypes.c_float),
        ("rms_l", ctypes.c_float),
        ("rms_r", ctypes.c_float),
        ("active_voices", ctypes.c_int32),
        ("sustain_down", ctypes.c_int32),
        ("active_keys", ctypes.c_uint8 * 128),
        ("key_tracks", ctypes.c_int8 * 128),
    ]


class GvPluginInfo(ctypes.Structure):
    _fields_ = [
        ("path", ctypes.c_char * 512),
        ("plugin_index", ctypes.c_int32),
        ("id", ctypes.c_char * 128),
        ("name", ctypes.c_char * 128),
        ("vendor", ctypes.c_char * 128),
        ("format", ctypes.c_int32),
        ("is_instrument", ctypes.c_int32),
        ("is_fx", ctypes.c_int32),
    ]


class GvParamInfo(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_uint32),
        ("name", ctypes.c_char * 128),
        ("min_val", ctypes.c_double),
        ("max_val", ctypes.c_double),
        ("default_val", ctypes.c_double),
        ("current_val", ctypes.c_double),
    ]


ProgressCBType = ctypes.CFUNCTYPE(None, ctypes.c_double, ctypes.c_void_p)


@dataclass
class PluginEntry:
    path: str
    plugin_index: int
    id: str
    name: str
    vendor: str
    format_str: str
    is_instrument: bool
    is_fx: bool

    @property
    def display_name(self) -> str:
        return f"{self.name} [{self.format_str}]"


@dataclass
class ParamInfo:
    id: int
    name: str
    min_val: float
    max_val: float
    default_val: float
    current_val: float


@dataclass
class DspConfig:
    volume: float = 0.92
    reverb_mix: float = 0.28
    reverb_decay: float = 2.40
    reverb_size: float = 1.05
    reverb_damp: float = 0.42
    reverb_predelay_ms: float = 22.0
    sympathetic: float = 0.45
    warmth_db: float = 1.5
    brilliance_db: float = 0.5
    air_db: float = 1.0
    stereo_width: float = 1.15
    velocity_curve: int = 0
    humanize: float = 0.15

    def to_c(self) -> GvDspParams:
        return GvDspParams(
            volume=self.volume,
            reverb_mix=self.reverb_mix,
            reverb_decay=self.reverb_decay,
            reverb_size=self.reverb_size,
            reverb_damp=self.reverb_damp,
            reverb_predelay_ms=self.reverb_predelay_ms,
            sympathetic=self.sympathetic,
            warmth_db=self.warmth_db,
            brilliance_db=self.brilliance_db,
            air_db=self.air_db,
            stereo_width=self.stereo_width,
            velocity_curve=self.velocity_curve,
            humanize=self.humanize,
        )


ACOUSTIC_PRESETS: Dict[str, DspConfig] = {
    "Concert Hall (Carnegie)": DspConfig(
        volume=0.92, reverb_mix=0.28, reverb_decay=2.40, reverb_size=1.08,
        reverb_damp=0.40, reverb_predelay_ms=22.0, sympathetic=0.50,
        warmth_db=2.0, brilliance_db=0.4, air_db=1.0, stereo_width=1.15,
        velocity_curve=0, humanize=0.15,
    ),
    "Recital Room": DspConfig(
        volume=0.92, reverb_mix=0.20, reverb_decay=1.45, reverb_size=0.90,
        reverb_damp=0.38, reverb_predelay_ms=14.0, sympathetic=0.40,
        warmth_db=1.4, brilliance_db=0.8, air_db=0.8, stereo_width=1.05,
        velocity_curve=0, humanize=0.12,
    ),
    "Intimate Studio": DspConfig(
        volume=0.92, reverb_mix=0.12, reverb_decay=0.80, reverb_size=0.68,
        reverb_damp=0.32, reverb_predelay_ms=8.0, sympathetic=0.30,
        warmth_db=1.2, brilliance_db=1.2, air_db=0.8, stereo_width=1.00,
        velocity_curve=2, humanize=0.10,
    ),
    "Cathedral / Ethereal": DspConfig(
        volume=0.90, reverb_mix=0.42, reverb_decay=4.00, reverb_size=1.35,
        reverb_damp=0.48, reverb_predelay_ms=32.0, sympathetic=0.58,
        warmth_db=1.5, brilliance_db=0.0, air_db=1.8, stereo_width=1.25,
        velocity_curve=1, humanize=0.18,
    ),
    "Warm Felt / Cinematic": DspConfig(
        volume=0.96, reverb_mix=0.26, reverb_decay=1.80, reverb_size=0.95,
        reverb_damp=0.68, reverb_predelay_ms=18.0, sympathetic=0.55,
        warmth_db=3.2, brilliance_db=-3.2, air_db=-2.8, stereo_width=1.05,
        velocity_curve=1, humanize=0.22,
    ),
    "Dry Reference": DspConfig(
        volume=0.92, reverb_mix=0.0, reverb_decay=1.0, reverb_size=1.0,
        reverb_damp=0.40, reverb_predelay_ms=10.0, sympathetic=0.0,
        warmth_db=0.0, brilliance_db=0.0, air_db=0.0, stereo_width=1.00,
        velocity_curve=4, humanize=0.0,
    ),
}

VELOCITY_CURVES = [
    "Natural Concert",
    "Expressive Soft",
    "Dynamic Pop / Anime",
    "Soft Night / Intimate",
    "Linear Raw",
]


def _label_soundfont(path: str) -> str:
    bn = os.path.basename(path)
    low = bn.lower()
    if "balwin" in low or "baldwin" in low:
        return "Baldwin Monarch Grand (Warm Acoustic)"
    if "salamander" in low:
        return "Salamander Grand Piano (Yamaha C5 1.2GB)"
    if "musescore_general_hq" in low or "full" in low:
        return "MuseScore General HQ (Lossless 467MB)"
    if "ydp" in low:
        return "YDP Concert Grand (Warm)"
    if "generaluser" in low:
        return "GeneralUser GS v2.0 (Expressive GM)"
    if "fluidr3" in low:
        return "FluidR3 GM (Uncompressed 142MB)"
    if "musescore_general" in low:
        return "MuseScore General (SF3)"
    if "timgm" in low or "default-gm" in low:
        return f"System GM ({bn})"
    return os.path.splitext(bn)[0]


def discover_soundfonts() -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Return (piano_soundfonts, gm_soundfonts) as [(display_name, path), ...]."""
    search_dirs = [
        SOUNDFONTS_DIR,
        user_soundfonts_dir(),
        os.path.expanduser("~/Documents/SoundFonts"),
        os.path.expanduser("~/.local/share/soundfonts"),
        "/usr/share/sounds/sf2",
        "/usr/share/soundfonts",
    ]
    found: List[str] = []
    seen = set()
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith((".sf2", ".sf3")):
                full = os.path.realpath(os.path.join(d, fn))
                if full not in seen and os.path.getsize(full) > 1024:
                    seen.add(full)
                    found.append(full)

    def piano_rank(path: str) -> Tuple[int, str]:
        low = os.path.basename(path).lower()
        if "balwin" in low or "baldwin" in low:
            return (0, low)
        if "salamander" in low:
            return (1, low)
        if "musescore_general_hq" in low:
            return (2, low)
        if "ydp" in low:
            return (3, low)
        if "generaluser" in low:
            return (4, low)
        if "fluidr3" in low:
            return (5, low)
        return (6, low)

    def gm_rank(path: str) -> Tuple[int, str]:
        low = os.path.basename(path).lower()
        if "musescore_general_hq" in low:
            return (0, low)
        if "generaluser" in low:
            return (1, low)
        if "fluidr3" in low:
            return (2, low)
        if "musescore_general" in low:
            return (3, low)
        if "timgm" in low or "default-gm" in low:
            return (5, low)
        return (4, low)

    piano_list = [(_label_soundfont(p), p) for p in sorted(found, key=piano_rank)]
    # GM list prioritizes full multi-instrument GM banks
    gm_candidates = [
        p for p in found
        if not any(k in os.path.basename(p).lower() for k in ("balwin", "baldwin", "salamander", "ydp"))
    ] or found
    gm_list = [(_label_soundfont(p), p) for p in sorted(gm_candidates, key=gm_rank)]
    return piano_list, gm_list


class EngineBridge:
    def __init__(self) -> None:
        if not os.path.isfile(ENGINE_LIB_PATH):
            raise FileNotFoundError(f"Native engine library not found: {ENGINE_LIB_PATH}")
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            for dll_dir in (
                os.path.dirname(ENGINE_LIB_PATH),
                os.path.join(sys.prefix, "bin"),
            ):
                if os.path.isdir(dll_dir):
                    try:
                        os.add_dll_directory(dll_dir)
                    except OSError:
                        pass
        self._lib = ctypes.CDLL(ENGINE_LIB_PATH)
        self._setup_signatures()
        self._ctx = self._lib.gv_create()
        if not self._ctx:
            raise RuntimeError("Failed to initialize GrandVirtuoso native audio engine.")
        self._state_buf = GvEngineState()
        self._dsp = DspConfig()

    def _setup_signatures(self) -> None:
        L = self._lib
        vp = ctypes.c_void_p

        L.gv_create.restype = vp
        L.gv_destroy.argtypes = [vp]

        L.gv_load_soundfonts.argtypes = [vp, ctypes.c_char_p, ctypes.c_char_p]
        L.gv_load_soundfonts.restype = ctypes.c_int
        L.gv_set_piano_soundfont.argtypes = [vp, ctypes.c_char_p]
        L.gv_set_piano_soundfont.restype = ctypes.c_int
        L.gv_set_gm_soundfont.argtypes = [vp, ctypes.c_char_p]
        L.gv_set_gm_soundfont.restype = ctypes.c_int
        L.gv_set_force_piano.argtypes = [vp, ctypes.c_int]

        L.gv_inspect_plugin.argtypes = [ctypes.c_char_p, ctypes.POINTER(GvPluginInfo), ctypes.c_int]
        L.gv_inspect_plugin.restype = ctypes.c_int

        L.gv_set_master_fx.argtypes = [vp, ctypes.c_char_p, ctypes.c_int]
        L.gv_set_master_fx.restype = ctypes.c_int
        L.gv_master_fx_param_count.argtypes = [vp]
        L.gv_master_fx_param_count.restype = ctypes.c_int
        L.gv_master_fx_param_info.argtypes = [vp, ctypes.c_int, ctypes.POINTER(GvParamInfo)]
        L.gv_master_fx_param_info.restype = ctypes.c_int
        L.gv_master_fx_set_param.argtypes = [vp, ctypes.c_uint32, ctypes.c_double]

        L.gv_set_track_plugin.argtypes = [vp, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        L.gv_set_track_plugin.restype = ctypes.c_int
        L.gv_track_plugin_param_count.argtypes = [vp, ctypes.c_int]
        L.gv_track_plugin_param_count.restype = ctypes.c_int
        L.gv_track_plugin_param_info.argtypes = [vp, ctypes.c_int, ctypes.c_int, ctypes.POINTER(GvParamInfo)]
        L.gv_track_plugin_param_info.restype = ctypes.c_int
        L.gv_track_plugin_set_param.argtypes = [vp, ctypes.c_int, ctypes.c_uint32, ctypes.c_double]

        L.gv_load_events.argtypes = [vp, ctypes.POINTER(GvMidiEvent), ctypes.c_int, ctypes.c_double]
        L.gv_load_events.restype = ctypes.c_int

        L.gv_play.argtypes = [vp]
        L.gv_pause.argtypes = [vp]
        L.gv_stop.argtypes = [vp]
        L.gv_seek.argtypes = [vp, ctypes.c_double]

        L.gv_set_loop.argtypes = [vp, ctypes.c_int]
        L.gv_set_ab_loop.argtypes = [vp, ctypes.c_int, ctypes.c_double, ctypes.c_double]
        L.gv_set_tempo_scale.argtypes = [vp, ctypes.c_double]
        L.gv_set_transpose.argtypes = [vp, ctypes.c_int]

        L.gv_set_track_mute.argtypes = [vp, ctypes.c_int, ctypes.c_int]
        L.gv_set_track_solo.argtypes = [vp, ctypes.c_int, ctypes.c_int]
        if hasattr(L, "gv_set_track_gain"):
            L.gv_set_track_gain.argtypes = [vp, ctypes.c_int, ctypes.c_float]
        if hasattr(L, "gv_set_track_program"):
            L.gv_set_track_program.argtypes = [vp, ctypes.c_int, ctypes.c_int]
        L.gv_clear_track_states.argtypes = [vp]

        L.gv_set_dsp_params.argtypes = [vp, ctypes.POINTER(GvDspParams)]

        L.gv_live_note_on.argtypes = [vp, ctypes.c_int, ctypes.c_int]
        L.gv_live_note_off.argtypes = [vp, ctypes.c_int]
        L.gv_live_sustain.argtypes = [vp, ctypes.c_int]

        L.gv_get_state.argtypes = [vp, ctypes.POINTER(GvEngineState)]
        L.gv_render_wav.argtypes = [vp, ctypes.c_char_p, ctypes.c_int, ProgressCBType, vp]
        L.gv_render_wav.restype = ctypes.c_int

    def destroy(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.gv_destroy(self._ctx)
            self._ctx = None

    def __del__(self) -> None:
        self.destroy()

    # SoundFonts
    def load_soundfonts(self, gm_path: str, piano_path: str) -> bool:
        rc = self._lib.gv_load_soundfonts(
            self._ctx,
            gm_path.encode("utf-8") if gm_path else b"",
            piano_path.encode("utf-8") if piano_path else b"",
        )
        return rc == 0

    def set_piano_soundfont(self, piano_path: str) -> bool:
        return self._lib.gv_set_piano_soundfont(self._ctx, piano_path.encode("utf-8")) == 0

    def set_gm_soundfont(self, gm_path: str) -> bool:
        return self._lib.gv_set_gm_soundfont(self._ctx, gm_path.encode("utf-8")) == 0

    def set_force_piano(self, enabled: bool) -> None:
        self._lib.gv_set_force_piano(self._ctx, 1 if enabled else 0)

    # CLAP & VST3 Plugins
    def inspect_plugin_file(self, path: str) -> List[PluginEntry]:
        max_n = 128
        arr = (GvPluginInfo * max_n)()
        cnt = self._lib.gv_inspect_plugin(path.encode("utf-8"), arr, max_n)
        out: List[PluginEntry] = []
        for i in range(max(0, cnt)):
            it = arr[i]
            fmt = "CLAP" if it.format == 1 else "VST3"
            out.append(
                PluginEntry(
                    path=it.path.decode("utf-8", errors="replace"),
                    plugin_index=int(it.plugin_index),
                    id=it.id.decode("utf-8", errors="replace"),
                    name=it.name.decode("utf-8", errors="replace"),
                    vendor=it.vendor.decode("utf-8", errors="replace"),
                    format_str=fmt,
                    is_instrument=bool(it.is_instrument),
                    is_fx=bool(it.is_fx),
                )
            )
        return out

    def set_master_fx(self, path: str, plugin_index: int = 0) -> bool:
        return self._lib.gv_set_master_fx(
            self._ctx, path.encode("utf-8") if path else b"", int(plugin_index)
        ) == 0

    def get_master_fx_params(self) -> List[ParamInfo]:
        cnt = self._lib.gv_master_fx_param_count(self._ctx)
        res: List[ParamInfo] = []
        info = GvParamInfo()
        for i in range(cnt):
            if self._lib.gv_master_fx_param_info(self._ctx, i, ctypes.byref(info)) == 0:
                res.append(
                    ParamInfo(
                        id=int(info.id),
                        name=info.name.decode("utf-8", errors="replace"),
                        min_val=float(info.min_val),
                        max_val=float(info.max_val),
                        default_val=float(info.default_val),
                        current_val=float(info.current_val),
                    )
                )
        return res

    def set_master_fx_param(self, param_id: int, value: float) -> None:
        self._lib.gv_master_fx_set_param(self._ctx, int(param_id), float(value))

    def set_track_plugin(self, track: int, path: str, plugin_index: int = 0) -> bool:
        return self._lib.gv_set_track_plugin(
            self._ctx, int(track), path.encode("utf-8") if path else b"", int(plugin_index)
        ) == 0

    def get_track_plugin_params(self, track: int) -> List[ParamInfo]:
        cnt = self._lib.gv_track_plugin_param_count(self._ctx, int(track))
        res: List[ParamInfo] = []
        info = GvParamInfo()
        for i in range(cnt):
            if self._lib.gv_track_plugin_param_info(self._ctx, int(track), i, ctypes.byref(info)) == 0:
                res.append(
                    ParamInfo(
                        id=int(info.id),
                        name=info.name.decode("utf-8", errors="replace"),
                        min_val=float(info.min_val),
                        max_val=float(info.max_val),
                        default_val=float(info.default_val),
                        current_val=float(info.current_val),
                    )
                )
        return res

    def set_track_plugin_param(self, track: int, param_id: int, value: float) -> None:
        self._lib.gv_track_plugin_set_param(self._ctx, int(track), int(param_id), float(value))

    # Playback & Sequencer
    def load_events(self, events: List[MidiEvent], duration_sec: float) -> bool:
        n = len(events)
        arr = (GvMidiEvent * max(1, n))()
        for i, ev in enumerate(events):
            arr[i].time_sec = ev.time_sec
            arr[i].track = ev.track
            arr[i].status = ev.status
            arr[i].d1 = ev.d1
            arr[i].d2 = ev.d2
            arr[i].pad = 0
        return self._lib.gv_load_events(self._ctx, arr, n, float(duration_sec)) == 0

    def play(self) -> None:
        self._lib.gv_play(self._ctx)

    def pause(self) -> None:
        self._lib.gv_pause(self._ctx)

    def stop(self) -> None:
        self._lib.gv_stop(self._ctx)

    def seek(self, sec: float) -> None:
        self._lib.gv_seek(self._ctx, float(sec))

    def set_loop(self, enabled: bool) -> None:
        self._lib.gv_set_loop(self._ctx, 1 if enabled else 0)

    def set_ab_loop(self, enabled: bool, a_sec: float, b_sec: float) -> None:
        self._lib.gv_set_ab_loop(self._ctx, 1 if enabled else 0, float(a_sec), float(b_sec))

    def set_tempo_scale(self, scale: float) -> None:
        self._lib.gv_set_tempo_scale(self._ctx, float(scale))

    def set_transpose(self, semitones: int) -> None:
        self._lib.gv_set_transpose(self._ctx, int(semitones))

    def set_track_mute(self, track: int, muted: bool) -> None:
        self._lib.gv_set_track_mute(self._ctx, int(track), 1 if muted else 0)

    def set_track_solo(self, track: int, soloed: bool) -> None:
        self._lib.gv_set_track_solo(self._ctx, int(track), 1 if soloed else 0)

    def set_track_gain(self, track: int, gain: float) -> None:
        if hasattr(self._lib, "gv_set_track_gain"):
            self._lib.gv_set_track_gain(self._ctx, int(track), float(gain))

    def set_track_program(self, track: int, program: int) -> None:
        if hasattr(self._lib, "gv_set_track_program"):
            self._lib.gv_set_track_program(self._ctx, int(track), int(program))

    def clear_track_states(self) -> None:
        self._lib.gv_clear_track_states(self._ctx)

    def set_dsp_config(self, cfg: DspConfig) -> None:
        self._dsp = cfg
        c_params = cfg.to_c()
        self._lib.gv_set_dsp_params(self._ctx, ctypes.byref(c_params))

    def get_dsp_config(self) -> DspConfig:
        return self._dsp

    def live_note_on(self, pitch: int, velocity: int = 96) -> None:
        self._lib.gv_live_note_on(self._ctx, int(pitch), int(velocity))

    def live_note_off(self, pitch: int) -> None:
        self._lib.gv_live_note_off(self._ctx, int(pitch))

    def live_sustain(self, down: bool) -> None:
        self._lib.gv_live_sustain(self._ctx, 1 if down else 0)

    def poll_state(self) -> GvEngineState:
        self._lib.gv_get_state(self._ctx, ctypes.byref(self._state_buf))
        return self._state_buf

    def export_audio(
        self,
        out_path: str,
        fmt: str = "wav24",
        progress_cb: Optional[Callable[[float], None]] = None,
    ) -> None:
        def _cb(p: float, _ud: ctypes.c_void_p) -> None:
            if progress_cb:
                scale = 1.0 if fmt == "wav24" else 0.85
                progress_cb(max(0.0, min(1.0, p * scale)))

        c_cb = ProgressCBType(_cb) if progress_cb else ProgressCBType()

        if fmt == "wav24":
            rc = self._lib.gv_render_wav(self._ctx, out_path.encode("utf-8"), 24, c_cb, None)
            if rc != 0:
                raise RuntimeError(f"Offline WAV render failed (code {rc})")
            return

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = tf.name
        try:
            rc = self._lib.gv_render_wav(self._ctx, tmp_wav.encode("utf-8"), 24, c_cb, None)
            if rc != 0:
                raise RuntimeError(f"Offline WAV render failed (code {rc})")
            if progress_cb:
                progress_cb(0.90)

            if fmt == "flac":
                cmd = ["ffmpeg", "-y", "-i", tmp_wav, "-c:a", "flac", "-compression_level", "8", out_path]
            elif fmt == "mp3":
                cmd = ["ffmpeg", "-y", "-i", tmp_wav, "-c:a", "libmp3lame", "-b:a", "320k", out_path]
            else:
                raise ValueError(f"Unsupported export format: {fmt}")

            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg encoding failed: {proc.stderr[-300:]}")
            if progress_cb:
                progress_cb(1.0)
        finally:
            if os.path.exists(tmp_wav):
                os.remove(tmp_wav)


def discover_plugins(engine: EngineBridge) -> Tuple[List[PluginEntry], List[PluginEntry]]:
    """Scan local and system CLAP & VST3 directories, returning (instruments, fx_plugins)."""
    u_plug = user_plugins_dir()
    search_dirs = [
        os.path.join(PLUGINS_DIR, "clap"),
        os.path.join(PLUGINS_DIR, "vst3"),
        os.path.join(u_plug, "clap"),
        os.path.join(u_plug, "vst3"),
        os.path.expanduser("~/.clap"),
        os.path.expanduser("~/.vst3"),
    ]
    if sys.platform == "win32":
        common_pf = os.environ.get("COMMONPROGRAMFILES", r"C:\Program Files\Common Files")
        local_app = os.environ.get("LOCALAPPDATA", os.path.expanduser("~"))
        search_dirs.extend([
            os.path.join(common_pf, "VST3"),
            os.path.join(common_pf, "CLAP"),
            os.path.join(local_app, "Programs", "Common", "VST3"),
            os.path.join(local_app, "Programs", "Common", "CLAP"),
        ])
    else:
        search_dirs.extend([
            "/usr/local/lib/clap",
            "/usr/local/lib/vst3",
            "/usr/lib/clap",
            "/usr/lib/vst3",
        ])
    candidate_paths: List[str] = []
    seen_paths = set()
    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            full = os.path.realpath(os.path.join(d, fn))
            if full in seen_paths:
                continue
            low = fn.lower()
            if low.endswith(".clap") and os.path.isfile(full):
                seen_paths.add(full)
                candidate_paths.append(full)
            elif low.endswith(".vst3") and (os.path.isdir(full) or os.path.isfile(full)):
                seen_paths.add(full)
                candidate_paths.append(full)

    instruments: List[PluginEntry] = []
    fx_plugins: List[PluginEntry] = []

    for p in candidate_paths:
        try:
            entries = engine.inspect_plugin_file(p)
        except Exception:
            continue
        for ent in entries:
            if ent.is_instrument:
                instruments.append(ent)
            if ent.is_fx:
                fx_plugins.append(ent)

    def inst_rank(e: PluginEntry) -> Tuple[int, str]:
        n = e.name.lower()
        if "surge xt" in n and e.format_str == "CLAP":
            return (0, n)
        if "surge xt" in n:
            return (1, n)
        return (2, n)

    def fx_rank(e: PluginEntry) -> Tuple[int, str]:
        n = e.name.lower()
        if "dragonfly hall" in n and e.format_str == "CLAP":
            return (0, n)
        if "dragonfly room" in n and e.format_str == "CLAP":
            return (1, n)
        if "dragonfly plate" in n and e.format_str == "CLAP":
            return (2, n)
        if "dragonfly" in n and e.format_str == "CLAP":
            return (3, n)
        if "dragonfly" in n:
            return (4, n)
        if "surge xt effects" in n:
            return (5, n)
        return (6, n)

    instruments.sort(key=inst_rank)
    fx_plugins.sort(key=fx_rank)
    return instruments, fx_plugins


def load_user_settings() -> dict:
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_user_settings(data: dict) -> None:
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
