"""Studio Ultra two-stage Audio-to-MIDI worker: BS-RoFormer-SW 6-Stem + Dettato v2 + Ownership Filter."""

from __future__ import annotations

import argparse
import bisect
from collections import defaultdict
import contextlib
import gc
import io
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.signal as sps
import soundfile as sf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ai_transcriber.dereverb_and_mega import (  # noqa: E402
    dereverb_audio_bs_roformer,
    separate_53stems_low_vram,
)
from ai_transcriber.expressive_midi import (  # noqa: E402
    EXPRESSIVE_LEAD_ROLES,
    compute_stem_pan_cc10,
    detect_chroma_gaps,
    extract_pitch_bend_events,
    refine_note_offsets_from_analyzer,
)
from ai_transcriber.mix_balance import (  # noqa: E402
    MIX_PROFILES,
    calibrate_multitrack_mix,
    parse_role_gains_arg,
    perceptual_note_db,
    perceptual_stem_chunk_dbs,
)
from ai_transcriber.muscriptor_worker import (  # noqa: E402
    STYLE_CHOICES,
    _apply_playability_constraints,
    _apply_style_palette,
    _auto_batch,
    _collect,
    _configure_hf_token,
    _emit,
    _find_ai_python,
    _free_vram_mb,
    _has_hf_token,
    _load_quantized_muscriptor_model,
    _resolve_device_and_dtype,
    _resolve_quant_mode,
    _run_stem_separation,
)
from ai_transcriber.postprocess import NoteEvent, stitch_stuttered_notes  # noqa: E402

_MUSCRIPTOR_GROUP_TO_GM: Dict[str, Tuple[int, str, bool]] = {
    "acoustic_piano": (0, "Acoustic Piano", False),
    "electric_piano": (4, "Electric Piano", False),
    "chromatic_percussion": (11, "Vibraphone", False),
    "organ": (16, "Organ", False),
    "acoustic_guitar": (24, "Acoustic Guitar", False),
    "clean_electric_guitar": (26, "Clean Electric Guitar", False),
    "distorted_electric_guitar": (29, "Distorted Electric Guitar", False),
    "acoustic_bass": (32, "Acoustic Bass", False),
    "electric_bass": (33, "Electric Bass", False),
    "violin": (40, "Violin", False),
    "viola": (41, "Viola", False),
    "cello": (42, "Cello", False),
    "contrabass": (43, "Contrabass", False),
    "orchestral_harp": (46, "Orchestral Harp", False),
    "timpani": (47, "Timpani", False),
    "string_ensemble": (48, "String Ensemble 1", False),
    "synth_strings": (50, "Synth Strings", False),
    "voice": (53, "Lead Vocals", False),
    "orchestra_hit": (55, "Orchestra Hit", False),
    "trumpet": (56, "Trumpet", False),
    "trombone": (57, "Trombone", False),
    "tuba": (58, "Tuba", False),
    "french_horn": (60, "French Horn", False),
    "brass_section": (61, "Brass Section", False),
    "soprano_and_alto_sax": (65, "Alto Sax", False),
    "tenor_sax": (66, "Tenor Sax", False),
    "baritone_sax": (67, "Baritone Sax", False),
    "oboe": (68, "Oboe", False),
    "english_horn": (69, "English Horn", False),
    "bassoon": (70, "Bassoon", False),
    "clarinet": (71, "Clarinet", False),
    "flutes": (73, "Flute", False),
    "synth_lead": (81, "Synth Lead", False),
    "synth_pad": (89, "Warm Synth Pad", False),
    "drums": (0, "Drum Kit", True),
}


def _role_from_gm_prog(prog: int) -> str:
    p = int(prog)
    if p in (52, 53, 54):
        return "vocal"
    if 64 <= p <= 67:
        return "sax"
    if p in (40, 41):
        return "strings_solo"
    if p == 42:
        return "strings_low"
    if 68 <= p <= 79:
        return "woodwind"
    if p in (56, 59):
        return "brass_lead"
    if 57 <= p <= 61:
        return "brass"
    if 80 <= p <= 87:
        return "synth"
    if 24 <= p <= 31:
        return "guitar"
    if 32 <= p <= 39:
        return "bass"
    if 0 <= p <= 7:
        return "piano"
    return ""

CHUNK_SEC = 5.0
TARGET_SR = 16000
CHUNK_SAMPLES = int(round(CHUNK_SEC * TARGET_SR))
TICKS_PER_BEAT = 480

DRUM_KIT_CHOICES: Tuple[str, ...] = (
    "auto",
    "standard",
    "room",
    "power",
    "electronic",
    "808",
    "jazz",
    "brush",
    "orchestra",
)

VOCALS_MODE_CHOICES: Tuple[str, ...] = ("off", "leads-only", "full")

_DRUM_KIT_PROGRAMS: Dict[str, Tuple[int, str]] = {
    "standard": (0, "Drum Kit"),
    "room": (8, "Room Drum Kit"),
    "power": (16, "Power Drum Kit"),
    "electronic": (24, "Electronic Drum Kit"),
    "808": (25, "TR-808 Drum Kit"),
    "jazz": (32, "Jazz Drum Kit"),
    "brush": (40, "Brush Drum Kit"),
    "orchestra": (48, "Orchestra Kit"),
}

# Instrumental solo GM programs that BS-RoFormer may leak into the `vocals` stem
_RESCUABLE_LEAD_PROGRAMS = frozenset({
    40, 41, 42, 46, 56, 57, 59, 60, 61, 64, 65, 66, 67, 68, 69, 70, 71,
    72, 73, 74, 75, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87,
    104, 105, 106, 107, 109, 110, 111,
})


def _to_det_mono(arr: np.ndarray) -> np.ndarray:
    """Downmix stereo to mono without phase-canceling wide-panned out-of-phase instruments."""
    if arr.ndim == 1:
        return arr.astype(np.float32, copy=False)
    if arr.shape[1] == 1:
        return arr[:, 0].astype(np.float32, copy=False)
    l_ch = arr[:, 0].astype(np.float32, copy=False)
    r_ch = arr[:, 1].astype(np.float32, copy=False)
    mid = 0.5 * (l_ch + r_ch)
    side = 0.5 * (l_ch - r_ch)
    mid_rms = float(np.sqrt(np.mean(mid * mid) + 1e-16))
    side_rms = float(np.sqrt(np.mean(side * side) + 1e-16))
    if side_rms > 0.65 * mid_rms:
        blended = mid + 0.45 * side
        pk = float(np.max(np.abs(blended))) if blended.size else 0.0
        if pk > 0.98:
            blended = blended * np.float32(0.95 / pk)
        return blended.astype(np.float32, copy=False)
    return mid.astype(np.float32, copy=False)


def _resample_stereo(arr: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample 1D/2D audio cleanly to (N, 2) float32 stereo."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 1:
        a = np.stack([a, a], axis=1)
    elif a.shape[1] == 1:
        a = np.repeat(a, 2, axis=1)
    else:
        a = a[:, :2]
    if src_sr == dst_sr:
        return np.clip(a, -1.0, 1.0)
    g = math.gcd(int(src_sr), int(dst_sr))
    up, dn = int(dst_sr) // g, int(src_sr) // g
    cols = [sps.resample_poly(a[:, c], up, dn).astype(np.float32) for c in range(2)]
    return np.clip(np.stack(cols, axis=1), -1.0, 1.0)


def _resample_mono(arr: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    mono = _to_det_mono(arr)
    if src_sr == dst_sr:
        return np.clip(mono, -1.0, 1.0)
    g = math.gcd(int(src_sr), int(dst_sr))
    return np.clip(sps.resample_poly(mono, int(dst_sr) // g, int(src_sr) // g).astype(np.float32), -1.0, 1.0)


def _rms_dbfs(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-16))
    return 20.0 * math.log10(max(1e-7, r))


def _chunk_rms(mono: np.ndarray, num_chunks: int) -> List[float]:
    return [round(_rms_dbfs(mono[k * CHUNK_SAMPLES : (k + 1) * CHUNK_SAMPLES]), 2) for k in range(num_chunks)]


def _guitar_chunk_timbres(guitar_mono: np.ndarray, num_chunks: int) -> List[str]:
    """Classify each 5s guitar chunk as 'distorted', 'clean', or 'acoustic' from harmonic crunch & HF brightness."""
    n_fft = 2048
    hop = 512
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(TARGET_SR))
    all_lo, all_hi = int(np.searchsorted(freqs, 110.0)), int(np.searchsorted(freqs, 5500.0))
    hi_lo, hi_hi = int(np.searchsorted(freqs, 1400.0)), int(np.searchsorted(freqs, 5500.0))
    fl_lo, fl_hi = int(np.searchsorted(freqs, 500.0)), int(np.searchsorted(freqs, 4500.0))
    win = np.hanning(n_fft).astype(np.float32)

    out: List[str] = []
    for k in range(num_chunks):
        seg = guitar_mono[k * CHUNK_SAMPLES : (k + 1) * CHUNK_SAMPLES]
        if seg.size < n_fft:
            seg = np.pad(seg, (0, n_fft - seg.size))
        n_frames = 1 + (seg.size - n_fft) // hop
        frames = np.lib.stride_tricks.sliding_window_view(seg, n_fft)[::hop][:n_frames]
        spec = np.abs(np.fft.rfft(frames * win[None, :], axis=1)) + 1e-8
        tot_e = float(np.sqrt(np.mean(spec[:, all_lo:all_hi] ** 2)))
        hi_e = float(np.sqrt(np.mean(spec[:, hi_lo:hi_hi] ** 2)))
        hi_ratio = hi_e / max(1e-7, tot_e)
        band = spec[:, fl_lo:fl_hi]
        flatness = float(np.exp(np.mean(np.log(band)))) / max(1e-7, float(np.mean(band)))
        if (hi_ratio >= 0.36 and flatness >= 0.15) or hi_ratio >= 0.46:
            out.append("distorted")
        elif hi_ratio < 0.21 and flatness < 0.12:
            out.append("acoustic")
        else:
            out.append("clean")
    return out


class _HarmonicAnalyzer:
    """Dual-resolution stereo-max STFT harmonic evaluator at 16 kHz (8192-pt bass + 2048-pt mid/high)."""

    def __init__(self, audio_16k: np.ndarray):
        import torch

        self.n_fft = 2048
        self.n_fft_lo = 8192
        self.hop = 256
        arr = np.asarray(audio_16k, dtype=np.float32)

        def _compute_mag(n_fft: int) -> np.ndarray:
            win = torch.hann_window(n_fft)
            win_norm = max(1.0, float(win.sum().item()) * 0.5)
            if arr.ndim == 2 and arr.shape[1] >= 2 and arr.shape[0] >= n_fft:
                tl = torch.from_numpy(np.ascontiguousarray(arr[:, 0])).float()
                tr = torch.from_numpy(np.ascontiguousarray(arr[:, 1])).float()
                ml = torch.abs(torch.stft(tl, n_fft=n_fft, hop_length=self.hop, window=win, return_complex=True)).numpy()
                mr = torch.abs(torch.stft(tr, n_fft=n_fft, hop_length=self.hop, window=win, return_complex=True)).numpy()
                return np.maximum(ml, mr) / win_norm
            mono = arr.reshape(-1) if arr.ndim == 1 else arr[:, 0]
            t = torch.from_numpy(np.ascontiguousarray(mono)).float()
            if t.numel() >= n_fft:
                stft = torch.stft(t, n_fft=n_fft, hop_length=self.hop, window=win, return_complex=True)
                return torch.abs(stft).numpy() / win_norm
            return np.ones((n_fft // 2 + 1, 1), dtype=np.float32) * 1e-5

        self.mag = _compute_mag(self.n_fft)
        self.mag_lo = _compute_mag(self.n_fft_lo)
        self.n_bins, self.n_frames = self.mag.shape
        self.n_bins_lo, self.n_frames_lo = self.mag_lo.shape
        self.hz_per_bin = float(TARGET_SR) / float(self.n_fft)
        self.hz_per_bin_lo = float(TARGET_SR) / float(self.n_fft_lo)
        self.fps = float(TARGET_SR) / float(self.hop)

    def db(self, pitch: int, start_sec: float, dur_sec: float = 0.085) -> float:
        f0_hz = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        use_lo = f0_hz < 160.0 and self.n_frames_lo > 1
        mag = self.mag_lo if use_lo else self.mag
        n_bins = self.n_bins_lo if use_lo else self.n_bins
        n_frames = self.n_frames_lo if use_lo else self.n_frames
        hz_per_bin = self.hz_per_bin_lo if use_lo else self.hz_per_bin

        f0 = max(0, min(n_frames - 1, int(round(start_sec * self.fps))))
        f1 = max(f0 + 1, min(n_frames, int(math.ceil((start_sec + min(0.14, max(0.05, dur_sec))) * self.fps))))
        tot = 0.0
        for mult, w in ((1.0, 1.0), (2.0, 0.65), (3.0, 0.35)):
            hz = f0_hz * mult
            if hz >= 0.48 * TARGET_SR:
                continue
            kb = int(round(hz / hz_per_bin))
            if use_lo and mult == 1.0:
                b0 = max(1, min(n_bins - 1, kb))
                b1 = b0 + 1
            else:
                b0 = max(1, min(n_bins - 1, kb - 1))
                b1 = max(b0 + 1, min(n_bins, kb + 2))
            tot += w * float(np.mean(np.max(mag[b0:b1, f0:f1], axis=0)))
        return 20.0 * math.log10(max(1e-7, tot))

    def perceptual_db(self, pitch: int, start_sec: float, dur_sec: float = 0.09) -> float:
        return perceptual_note_db(self.mag, TARGET_SR, self.n_fft, self.hop, pitch, start_sec, dur_sec)


def _canonicalize_gm_program(
    prog: int,
    name: str,
    pitches: Sequence[int] = (),
    style: str = "auto",
) -> Tuple[int, str]:
    """Fix Dettato's default GM program quirks (44 Tremolo Strings, 80 Square Lead, 72 Piccolo, 88 New Age)."""
    p = int(prog) & 0x7F
    st = (style or "auto").strip().lower()
    if p == 44:
        return 48, "String Ensemble 1"
    if p == 80 and st != "chiptune":
        return 81, "Synth Lead"
    if p == 72 and (not pitches or statistics.median(pitches) <= 84.0):
        return 73, "Flute"
    if p == 88:
        return 89, "Warm Synth Pad"
    return p, name


def _select_drum_kit_program(
    drum_kit: str,
    style: str,
    drum_pairs: Sequence[Tuple[float, float, int, int]],
    last_info: Optional[dict],
    bass_sub_ratio: float,
) -> Tuple[int, str]:
    """Select an expressive GM/GS Bank-128 Drum Kit program matching genre & acoustic profile."""
    dk = (drum_kit or "auto").strip().lower()
    if dk in _DRUM_KIT_PROGRAMS:
        return _DRUM_KIT_PROGRAMS[dk]

    st = (style or "auto").strip().lower()
    info = last_info or {}
    if info.get("model") == "orchestral" or st == "orchestra":
        return 48, "Orchestra Kit"
    if st in ("edm", "chiptune"):
        return 25, "TR-808 Drum Kit"
    if st == "rock":
        return 16, "Power Drum Kit"
    if st == "jazz":
        return 32, "Jazz Drum Kit"
    if st == "acoustic":
        return 40, "Brush Drum Kit"

    claps = sum(1 for _o, _e, p, _v in drum_pairs if p in (39, 56, 75))
    snares = sum(1 for _o, _e, p, _v in drum_pairs if p in (38, 40))
    elec_ratio = claps / float(max(1, snares + claps))
    if st == "vpop" and (bass_sub_ratio >= 0.20 or elec_ratio >= 0.15):
        return 24, "Electronic Drum Kit"
    if bass_sub_ratio >= 0.30 and elec_ratio >= 0.18:
        return 24, "Electronic Drum Kit"
    return 0, "Drum Kit"


def _run_piano_booster(
    piano_44k_path: str,
    device: str,
    ai_python: Optional[str],
) -> Tuple[List[Tuple[float, float, int, int]], List[Tuple[float, int, int]]]:
    """Run Transkun v2 on isolated piano stem in ai_venv after Dettato releases GPU VRAM."""
    py = _find_ai_python(ai_python)
    if not py or not piano_44k_path or not os.path.isfile(piano_44k_path):
        return [], []
    helper = os.path.join(REPO_ROOT, "ai_transcriber", "piano_boost_helper.py")
    if not os.path.isfile(helper):
        return [], []
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_json = tf.name
    try:
        proc = subprocess.run(
            [py, helper, piano_44k_path, out_json, "--device", device],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=240,
        )
        if proc.returncode != 0 or not os.path.isfile(out_json):
            return [], []
        data = json.loads(Path(out_json).read_text(encoding="utf-8"))
        notes = [
            (float(s), max(float(s) + 0.02, float(e)), int(p), int(v))
            for s, e, p, v in data.get("notes", ())
        ]
        pedals = [
            (float(t), int(cc), int(val))
            for t, cc, val in data.get("pedals", ())
        ]
        return notes, pedals
    except Exception as exc:
        print(f"Warning: Transkun v2 piano booster skipped ({exc})", file=sys.stderr, flush=True)
        return [], []
    finally:
        if os.path.exists(out_json):
            try:
                os.remove(out_json)
            except OSError:
                pass


def _filter_octave_bleed(
    pairs: List[Tuple[float, float, int, int]],
    clean_level: str,
) -> List[Tuple[float, float, int, int]]:
    """Remove quiet short +12st harmonic ghost bleed above stronger fundamentals."""
    if clean_level == "off" or len(pairs) < 2:
        return pairs
    oct_margin = 26 if clean_level == "balanced" else 22
    oct_max_vel = 36 if clean_level == "balanced" else 44
    oct_max_dur = 0.14 if clean_level == "balanced" else 0.18
    ordered = sorted(pairs, key=lambda x: (x[0], x[2]))
    kept: List[Tuple[float, float, int, int]] = []
    for i, (on, off, p, v) in enumerate(ordered):
        is_ghost = False
        if v <= oct_max_vel and (off - on) <= oct_max_dur:
            for j in range(max(0, i - 12), min(len(ordered), i + 12)):
                if i == j:
                    continue
                on2, _off2, p2, v2 = ordered[j]
                if abs(on2 - on) > 0.022:
                    continue
                if p2 == p - 12 and v2 >= v + oct_margin:
                    is_ghost = True
                    break
        if not is_ghost:
            kept.append((on, off, p, v))
    return kept


def _decode_mix_wav_44k(input_audio: str, out_wav: str) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary not found in PATH")
    os.makedirs(os.path.dirname(out_wav), exist_ok=True)
    proc = subprocess.run(
        [ffmpeg, "-y", "-i", input_audio, "-ar", "44100", "-ac", "2", "-f", "wav", out_wav, "-loglevel", "error"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0 or not os.path.isfile(out_wav):
        raise RuntimeError(f"ffmpeg failed decoding {input_audio}: {proc.stderr[-300:]}")


def _separate_6stems_bs_roformer(mix_44k_wav: str, stem_dir: str, device: str) -> Optional[Dict[str, str]]:
    """Run BS-RoFormer-SW 6-stem isolation cleanly and release CUDA VRAM immediately afterward."""
    try:
        import torch
        from bs_roformer import BSRoformerSession
    except ImportError:
        return None

    in_dir = os.path.join(stem_dir, "_in")
    out_dir = os.path.join(stem_dir, "_out")
    os.makedirs(in_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    link_wav = os.path.join(in_dir, "mix.wav")
    if os.path.exists(link_wav):
        os.remove(link_wav)
    shutil.copyfile(mix_44k_wav, link_wav)

    dev_arg = "cuda" if (device == "cuda" or (device != "cpu" and torch.cuda.is_available())) else "cpu"
    with contextlib.redirect_stdout(sys.stderr):
        session = BSRoformerSession(device=dev_arg, progress=False)
        try:
            session.load()
            manifest = session.infer(in_dir, store_dir=out_dir, verbose=False, output_format="wav_s16")
            paths: Dict[str, str] = {}
            for item in manifest.outputs:
                paths[item.output_id.lower()] = item.output_path
            return paths if paths else None
        finally:
            try:
                session.close()
            except Exception:
                pass
            del session
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _run_pitched_on_active_spans(
    model,
    mono_16k: np.ndarray,
    ck_rms: Sequence[float],
    mix_ck: Sequence[float],
    min_db: float,
    min_rel_db: float,
) -> List[Tuple[float, float, int, int, str, int]]:
    """Run Dettato pitched() only over active 5s spans (bridging 1-chunk gaps) to save time on silent spans."""
    n_ck = min(len(ck_rms), len(mix_ck))
    act = [k for k in range(n_ck) if ck_rms[k] >= min_db and ck_rms[k] >= mix_ck[k] - min_rel_db]
    if not act:
        return []
    spans: List[Tuple[int, int]] = []
    s0 = prev = act[0]
    for k in act[1:]:
        if k - prev <= 2:
            prev = k
        else:
            spans.append((s0, prev))
            s0 = prev = k
    spans.append((s0, prev))

    out: List[Tuple[float, float, int, int, str, int]] = []
    for a, b in spans:
        i0 = a * CHUNK_SAMPLES
        i1 = min(mono_16k.shape[0], (b + 1) * CHUNK_SAMPLES)
        seg = mono_16k[i0:i1]
        if seg.shape[0] < TARGET_SR:
            continue
        t_off = float(a) * CHUNK_SEC
        _r, _rs, _ri, groups, _gi = model.pitched(seg)
        for g in groups:
            g_notes = np.asarray(g["notes"], np.float64)
            if len(g_notes) == 0:
                continue
            g_name = str(g["instrument"])
            g_prog = int(g["program"])
            for on_v, off_v, pt_v, vel_v in g_notes:
                on_abs = t_off + float(on_v)
                off_abs = t_off + max(float(on_v) + 0.02, float(off_v))
                out.append(
                    (
                        on_abs,
                        off_abs,
                        int(pt_v),
                        max(1, min(127, int(round(vel_v)))),
                        g_name,
                        g_prog,
                    )
                )
    return out


def _dettato_transcribe_stem_raw(model, mono_16k: np.ndarray, dev_str: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Dettato Stage 1 (Transcriber) + Stage 2 (EvidenceRepairer) on a pure isolated 16 kHz stem."""
    from dettato.evidence.features import MAX_S_1PASS
    from dettato.grouper import retune

    x = np.asarray(mono_16k, np.float32)
    if x.size < 1600:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
    _delta, _strength, shift, r = retune.ratio(x)
    y = retune.resample(x, r) if shift else x
    host = len(y) > MAX_S_1PASS * TARGET_SR and str(dev_str).startswith("cuda")
    maps, bufs = model.transcriber.run(
        y,
        hop_frac=0.25,
        batch=2,
        taps=("hidden",),
        sub_hop_frac=None,
        sub_taps=(),
        buf_device="cpu" if host else None,
    )
    rep, _res, _info = model.repairer.from_run(model.transcriber, maps, bufs.pop("hidden"))
    del maps, bufs
    on = np.asarray(rep["onset"], np.float64) * (float(r) if r != 1.0 else 1.0)
    off = np.asarray(rep["offset"], np.float64) * (float(r) if r != 1.0 else 1.0)
    off = np.maximum(off, on + 0.02)
    pitch = np.asarray(rep["pitch"], np.int64)
    return on, off, pitch


def _remap_other_track(
    name: str,
    prog: int,
    notes: np.ndarray,
    active_stems: Optional[Dict[str, bool]] = None,
) -> Tuple[int, str]:
    """Remap residual piano/guitar/bass stem bleed inside `other` while preserving EP, Harpsichord, Synth Bass & World Plucked."""
    p = int(prog)
    stems_act = active_stems or {}
    is_piano_bleed = (p <= 3) and stems_act.get("piano", True)
    is_guitar_bleed = (24 <= p <= 31) and stems_act.get("guitar", True)
    is_bass_bleed = (32 <= p <= 37) and stems_act.get("bass", True)
    if is_piano_bleed or is_guitar_bleed or is_bass_bleed:
        if len(notes) == 0:
            return 89, "Warm Synth Pad"
        on = np.sort(notes[:, 0])
        clusters, cur = 0, -1.0
        for ts in on:
            if cur < 0.0 or (ts - cur) > 0.035:
                clusters += 1
                cur = ts
        avg_poly = len(on) / float(max(1, clusters))
        med_dur = float(np.median(notes[:, 1] - notes[:, 0]))
        if avg_poly <= 1.35 and med_dur <= 0.65:
            return 81, "Synth Lead"
        if med_dur >= 0.55:
            return 48, "String Ensemble 1"
        return 89, "Warm Synth Pad"
    return p, name


def run_studio_hybrid(
    input_audio: str,
    output_midi: Optional[str] = None,
    device: str = "auto",
    style: str = "auto",
    playability: bool = True,
    clean_level: str = "balanced",
    split_hands: bool = True,
    include_vocals: bool = False,
    vocals_mode: str = "leads-only",
    drum_kit: str = "auto",
    separator: str = "auto",
    ai_python: Optional[str] = None,
    mix_profile: str = "auto",
    role_gains: Optional[str] = None,
    quality: str = "ultra",
    dereverb: str = "auto",
    ensemble: Optional[bool] = None,
    pitch_bend: Optional[bool] = None,
    json_progress: bool = False,
) -> dict:
    t0 = time.perf_counter()
    eff_quality = (quality or "ultra").strip().lower()
    if eff_quality not in ("ultra", "mastering"):
        eff_quality = "ultra"
    eff_dereverb = (dereverb or "auto").strip().lower()
    if eff_dereverb not in ("auto", "on", "off"):
        eff_dereverb = "auto"
    if eff_quality == "ultra" and dereverb == "auto":
        # Keep Studio Ultra fast by default unless user explicitly asks for dereverb=on or quality=mastering
        eff_dereverb = "off"
    eff_ensemble = (eff_quality == "mastering") if ensemble is None else bool(ensemble)
    eff_pitch_bend = (eff_quality == "mastering") if pitch_bend is None else bool(pitch_bend)

    if not output_midi:
        stem = os.path.splitext(input_audio)[0]
        suffix = "StudioMastering" if eff_quality == "mastering" else "StudioUltra"
        output_midi = f"{stem}_{suffix}.mid"

    eff_vocals_mode = (vocals_mode or "leads-only").strip().lower()
    if eff_vocals_mode not in VOCALS_MODE_CHOICES:
        eff_vocals_mode = "leads-only"
    if include_vocals:
        eff_vocals_mode = "full"

    import mido
    import torch
    from dettato import Dettato
    from muscriptor.events import NoteEndEvent, NoteStartEvent
    from muscriptor.utils.audio import load_audio
    from muscriptor.utils.beats import BAR_OFFSET_MARKER, BeatDetectionError, detect_grid
    from muscriptor.utils.midi import ExportOptions, resolve_grid, timeline_for

    dev_str, _dt, dev_lbl, _vram = _resolve_device_and_dtype(device, "small")
    dettato_dev = "cuda" if dev_str == "cuda" else "cpu"
    peak_vram_mb = 0.0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with tempfile.TemporaryDirectory() as tmpd:
        _emit(json_progress, 0.04, f"Decoding audio ({os.path.basename(input_audio)})...")
        mix_44k = os.path.join(tmpd, "mix_44k.wav")
        _decode_mix_wav_44k(input_audio, mix_44k)
        mix_arr, sr_m = sf.read(mix_44k, dtype="float32")
        # Preserve original stereo image before De-Reverb for accurate CC10 panning
        orig_mix_stereo_16k = _resample_stereo(mix_arr, sr_m, TARGET_SR)

        # Stage 0: Neural De-Reverb pre-cleaning (before separation & pitch AI)
        dereverb_meta: dict = {"applied": False, "reason": eff_dereverb}
        ai_mix_44k = mix_44k
        if eff_dereverb in ("auto", "on"):
            _emit(json_progress, 0.06, "Analyzing room reverb / tail smear (BS-RoFormer De-Reverb)...")
            try:
                dry_2xN, dereverb_meta = dereverb_audio_bs_roformer(
                    mix_arr.T if mix_arr.ndim == 2 else mix_arr,
                    sr=sr_m,
                    device=dev_str,
                    mode=eff_dereverb,
                )
                if dereverb_meta.get("applied"):
                    ai_mix_44k = os.path.join(tmpd, "mix_44k_dry.wav")
                    sf.write(ai_mix_44k, dry_2xN.T, sr_m, subtype="FLOAT")
                    mix_arr = dry_2xN.T
                    _emit(
                        json_progress,
                        0.09,
                        f"De-Reverb cleaned wet tail ({dereverb_meta.get('elapsed_s', 0)}s)...",
                    )
                if torch.cuda.is_available():
                    peak_vram_mb = max(peak_vram_mb, round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1))
            except Exception as exc:
                print(f"Warning: Neural De-Reverb skipped ({exc})", file=sys.stderr, flush=True)
                dereverb_meta = {"applied": False, "reason": f"error: {exc}"}

        mix_stereo_16k = _resample_stereo(mix_arr, sr_m, TARGET_SR)
        mix_16k = _resample_mono(mix_arr, sr_m, TARGET_SR)
        dur_sec = float(mix_16k.shape[0]) / float(TARGET_SR)
        num_chunks = max(1, int(math.ceil(dur_sec / CHUNK_SEC)))
        mix_ck = _chunk_rms(mix_16k, num_chunks)
        del mix_arr

        # Stage 1: 6-Stem Source Separation (BS-RoFormer-SW primary, optional Mega-53 sub-sep on `other`, HTDemucs_6s fallback)
        used_sep = "off"
        stem_mono_16k: Dict[str, np.ndarray] = {}
        stem_stereo_16k: Dict[str, np.ndarray] = {}
        mega_sub_stems: List[dict] = []
        drums_44k_path = ai_mix_44k
        piano_44k_path: Optional[str] = None
        sep_dir = os.path.join(tmpd, "sep")

        def _fit_16k(arr_m: np.ndarray, arr_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            n_tgt = mix_16k.shape[0]
            if arr_m.shape[0] < n_tgt:
                arr_m = np.pad(arr_m, (0, n_tgt - arr_m.shape[0]))
            else:
                arr_m = arr_m[:n_tgt]
            if arr_s.shape[0] < n_tgt:
                arr_s = np.pad(arr_s, ((0, n_tgt - arr_s.shape[0]), (0, 0)))
            else:
                arr_s = arr_s[:n_tgt]
            return arr_m, arr_s

        if separator in ("auto", "bs_roformer", "mega_53"):
            _emit(json_progress, 0.11, "Separating 6 isolated stems via BS-RoFormer-SW...")
            bs_paths = _separate_6stems_bs_roformer(ai_mix_44k, sep_dir, dev_str)
            if bs_paths and {"drums", "bass", "other"}.issubset(bs_paths.keys()):
                used_sep = "bs_roformer_6s"
                for sk in ("drums", "bass", "guitar", "piano", "other", "vocals"):
                    p = bs_paths.get(sk)
                    if p and os.path.isfile(p):
                        if sk == "drums":
                            drums_44k_path = p
                        elif sk == "piano":
                            piano_44k_path = p
                        s_arr, s_sr = sf.read(p, dtype="float32")
                        s_m = _resample_mono(s_arr, s_sr, TARGET_SR)
                        s_s = _resample_stereo(s_arr, s_sr, TARGET_SR)
                        stem_mono_16k[sk], stem_stereo_16k[sk] = _fit_16k(s_m, s_s)
                if torch.cuda.is_available():
                    peak_vram_mb = max(peak_vram_mb, round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1))

                # Pack B: Low-VRAM CPU-accumulated MVSep Mega 53-Stem sub-separation of `other` stem
                other_44k_p = bs_paths.get("other")
                if (
                    separator == "mega_53"
                    and other_44k_p
                    and os.path.isfile(other_44k_p)
                    and "other" in stem_mono_16k
                    and max(_chunk_rms(stem_mono_16k["other"], num_chunks), default=-120.0) >= -40.0
                ):
                    _emit(json_progress, 0.18, "Sub-separating `other` stem with MVSep Mega 53-Stem (CPU-accum low-VRAM)...")
                    try:
                        o_arr, o_sr = sf.read(other_44k_p, dtype="float32")
                        o_2xN = o_arr.T if o_arr.ndim == 2 else np.stack([o_arr, o_arr], axis=0)
                        raw_mega, mega_meta = separate_53stems_low_vram(o_2xN, sr=o_sr, device=dev_str)
                        for ms in raw_mega:
                            if ms.get("is_drum") or ms.get("is_vocal") or ms["role"] in ("drums", "vocal", "other"):
                                continue
                            ms_arr_nx2 = ms["audio_stereo"].T
                            ms_m, ms_s = _fit_16k(_resample_mono(ms_arr_nx2, o_sr, TARGET_SR), _resample_stereo(ms_arr_nx2, o_sr, TARGET_SR))
                            ms_ck = _chunk_rms(ms_m, num_chunks)
                            if max(ms_ck, default=-120.0) < -42.0:
                                continue
                            mega_sub_stems.append(
                                {
                                    "stem_name": ms["stem_name"],
                                    "gm_program": int(ms["gm_program"]),
                                    "role": ms["role"],
                                    "mono_16k": ms_m,
                                    "stereo_16k": ms_s,
                                    "ck": ms_ck,
                                }
                            )
                        if mega_sub_stems:
                            used_sep = "mega_53"
                        _emit(
                            json_progress,
                            0.24,
                            f"Mega 53-Stem isolated {len(mega_sub_stems)} active orchestral/lead sub-stems ({mega_meta.get('elapsed_s', 0)}s)...",
                        )
                        if torch.cuda.is_available():
                            peak_vram_mb = max(peak_vram_mb, round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1))
                    except Exception as exc:
                        print(f"Warning: Mega 53-Stem sub-separation skipped ({exc})", file=sys.stderr, flush=True)

        if used_sep == "off" and separator in ("auto", "htdemucs") and _find_ai_python(ai_python):
            _emit(json_progress, 0.14, "Separating 6 isolated stems via HTDemucs_6s fallback...")
            man = _run_stem_separation(ai_mix_44k, sep_dir, device=device, ai_python=ai_python, mode="6stem")
            if man and man.get("stems"):
                used_sep = "htdemucs_6s"
                for sk, meta in man["stems"].items():
                    sp = meta.get("path", "")
                    if sp and os.path.isfile(sp):
                        if sk == "piano":
                            piano_44k_path = sp
                        s_arr, s_sr = sf.read(sp, dtype="float32")
                        s_m = _resample_mono(s_arr, s_sr, TARGET_SR)
                        s_s = _resample_stereo(s_arr, s_sr, TARGET_SR)
                        stem_mono_16k[sk], stem_stereo_16k[sk] = _fit_16k(s_m, s_s)

        # Beat This! grid detection cleanly on original 16 kHz mix (preserves raw transients)
        _emit(json_progress, 0.26, "Detecting Beat This! tempo & bar-line grid...")
        mix_tensor = load_audio(mix_44k, target_sr=TARGET_SR)
        ai_mix_tensor = mix_tensor if ai_mix_44k == mix_44k else load_audio(ai_mix_44k, target_sr=TARGET_SR)
        beat_grid = None
        try:
            beat_grid = detect_grid(mix_tensor, TARGET_SR)
        except (BeatDetectionError, OSError, ImportError, RuntimeError) as exc:
            print(f"Warning: {exc}; falling back to placeholder tempo", file=sys.stderr)

        drum_last_info: dict = {}
        timpani_pairs: List[Tuple[float, float, int, int]] = []
        piano_pedals: List[Tuple[float, int, int]] = []
        muscriptor_notes_raw: List[Tuple[float, float, int, int, str, int, bool]] = []
        mega_notes_raw: List[Tuple[float, float, int, int, str, int, int]] = []

        if used_sep == "off":
            # Full-mix Dettato fallback when no separator available
            _emit(json_progress, 0.35, "Transcribing full mix via Dettato v2 (zero-separator mode)...")
            model = Dettato.from_pretrained(dettato_dev)
            res = model.transcribe(ai_mix_44k)
            drum_last_info = dict(getattr(model.drums, "last_info", {}) or {})
            raw_tracks = []
            for trk in res.tracks:
                if len(trk.notes) == 0:
                    continue
                pairs_sec = [(float(on), float(off), int(p), int(v)) for on, off, p, v in trk.notes]
                raw_tracks.append(
                    {
                        "name": "Drum Kit" if trk.is_drum else trk.name,
                        "program": 0 if trk.is_drum else int(trk.program),
                        "is_drum": bool(trk.is_drum),
                        "origin": "mix",
                        "pairs_sec": pairs_sec,
                    }
                )
            del model
            gc.collect()
            if torch.cuda.is_available():
                peak_vram_mb = max(peak_vram_mb, round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1))
                torch.cuda.empty_cache()
        else:
            stem_ck: Dict[str, List[float]] = {k: _chunk_rms(arr, num_chunks) for k, arr in stem_mono_16k.items()}
            v_ck = stem_ck.get("vocals", [-120.0] * num_chunks)
            d_ck = stem_ck.get("drums", [-120.0] * num_chunks)
            b_ck = stem_ck.get("bass", [-120.0] * num_chunks)
            g_ck = stem_ck.get("guitar", [-120.0] * num_chunks)
            p_ck = stem_ck.get("piano", [-120.0] * num_chunks)
            o_ck = stem_ck.get("other", [-120.0] * num_chunks)
            guitar_timbres = (
                _guitar_chunk_timbres(stem_mono_16k["guitar"], num_chunks)
                if "guitar" in stem_mono_16k
                else ["clean"] * num_chunks
            )
            piano_stem_active = ("piano" in stem_mono_16k) and max((p_ck[k] - mix_ck[k] for k in range(num_chunks)), default=-120.0) >= -15.5 and max(p_ck) >= -38.0
            active_stems_global = {
                "piano": piano_stem_active,
                "guitar": ("guitar" in stem_mono_16k) and max((g_ck[k] - mix_ck[k] for k in range(num_chunks)), default=-120.0) >= -17.0 and max(g_ck) >= -38.0,
                "bass": ("bass" in stem_mono_16k) and max((b_ck[k] - mix_ck[k] for k in range(num_chunks)), default=-120.0) >= -16.0 and max(b_ck) >= -38.0,
            }

            _emit(json_progress, 0.32, "Loading Dettato v2 (Full-Mix + Isolated Stem Engines + Drums)...")
            model = Dettato.from_pretrained(dettato_dev)
            drum_pairs: List[Tuple[float, float, int, int]] = []
            mix_notes_raw: List[Tuple[float, float, int, int, str, int]] = []
            other_notes_raw: List[Tuple[float, float, int, int, str, int]] = []
            voc_notes_raw: List[Tuple[float, float, int, int, str, int]] = []
            bass_boost_raw: Tuple[np.ndarray, np.ndarray, np.ndarray] = (
                np.zeros(0),
                np.zeros(0),
                np.zeros(0, dtype=np.int64),
            )
            guitar_boost_raw: Tuple[np.ndarray, np.ndarray, np.ndarray] = (
                np.zeros(0),
                np.zeros(0),
                np.zeros(0, dtype=np.int64),
            )
            piano_boost_notes: List[Tuple[float, float, int, int]] = []

            try:
                # Stage 2A: 44.1 kHz Drum Kit (always prefer isolated BS-RoFormer drums stem to eliminate guitar/piano bleed)
                if max((d_ck[k] - mix_ck[k] for k in range(num_chunks)), default=-120.0) >= -16.0 and max(d_ck) >= -36.0:
                    use_drum_path = drums_44k_path if drums_44k_path != mix_44k else mix_44k
                    _emit(
                        json_progress,
                        0.38,
                        f"Transcribing Drum Kit (44.1 kHz {'BS-RoFormer drums stem' if use_drum_path == drums_44k_path else 'full mix'})...",
                    )
                    d_arr, d_sr = sf.read(use_drum_path, dtype="float32")
                    d_mono44 = _to_det_mono(d_arr)
                    if d_sr != 44100:
                        d_mono44 = _resample_mono(d_mono44, d_sr, 44100)
                    d_hits = model.drums.transcribe(d_mono44)
                    drum_last_info = dict(getattr(model.drums, "last_info", {}) or {})
                    is_orch_drums = drum_last_info.get("model") == "orchestral"

                    for h in d_hits:
                        on = float(h["onset"])
                        off = max(on + 0.04, float(h["offset"]))
                        pitch = int(h["pitch"])
                        ck = max(0, min(num_chunks - 1, int(on // CHUNK_SEC)))
                        if d_ck[ck] < mix_ck[ck] - 20.0 or d_ck[ck] < -44.0:
                            continue
                        vel = max(1, min(127, int(round(float(h["velocity"]) * 127.0))))
                        if vel < 14:
                            continue
                        if pitch in (54, 69, 70, 82) and vel < 28 and d_ck[ck] < mix_ck[ck] - 12.0:
                            continue
                        if (is_orch_drums or h.get("is_drum") is False) and (41 <= pitch <= 53):
                            timpani_pairs.append((on, max(on + 0.08, off), pitch, vel))
                        else:
                            drum_pairs.append((on, off, pitch, vel))

                    # Rescue low-end Kick/Snare transients from full mix only if isolated stem missed them
                    ks_cnt = sum(1 for _o, _e, p, _v in drum_pairs if p in (35, 36, 38, 40))
                    if use_drum_path != mix_44k and ks_cnt < max(8, num_chunks):
                        m_arr, m_sr = sf.read(mix_44k, dtype="float32")
                        m_mono44 = _to_det_mono(m_arr)
                        if m_sr != 44100:
                            m_mono44 = _resample_mono(m_mono44, m_sr, 44100)
                        ks_existing: Dict[int, List[float]] = defaultdict(list)
                        for on_e, _off_e, p_e, _v_e in drum_pairs:
                            if p_e in (35, 36, 38, 40):
                                ks_existing[p_e].append(on_e)
                        for h in model.drums.transcribe(m_mono44):
                            pitch = int(h["pitch"])
                            if pitch not in (35, 36, 38, 40):
                                continue
                            on = float(h["onset"])
                            ck = max(0, min(num_chunks - 1, int(on // CHUNK_SEC)))
                            if d_ck[ck] < mix_ck[ck] - 16.0 or d_ck[ck] < -40.0:
                                continue
                            vel = max(1, min(127, int(round(float(h["velocity"]) * 127.0))))
                            if vel < 24:
                                continue
                            if any(abs(on - prev_on) <= 0.040 for prev_on in ks_existing.get(pitch, ())):
                                continue
                            off = max(on + 0.04, float(h["offset"]))
                            drum_pairs.append((on, off, pitch, vel))
                            ks_existing[pitch].append(on)

                # Stage 2B: Full-Mix Pitched Note Engine (preserves max chroma & uncorrupted mix harmonics)
                _emit(json_progress, 0.46, "Transcribing full-mix harmony & melody via Dettato v2...")
                _rep, _res, _ri, mix_groups, _gi = model.pitched(mix_16k)
                for g in mix_groups:
                    g_notes = np.asarray(g["notes"], np.float64)
                    if len(g_notes) == 0:
                        continue
                    g_name = str(g["instrument"])
                    g_prog = int(g["program"])
                    for on_v, off_v, pt_v, vel_v in g_notes:
                        mix_notes_raw.append(
                            (
                                float(on_v),
                                max(float(on_v) + 0.02, float(off_v)),
                                int(pt_v),
                                max(1, min(127, int(round(vel_v)))),
                                g_name,
                                g_prog,
                            )
                        )

                # Stage 2C: Surgical Bass Booster on isolated BS-RoFormer bass stem
                if active_stems_global["bass"]:
                    _emit(json_progress, 0.56, "Running Surgical Bass Booster (isolated bass stem)...")
                    bass_boost_raw = _dettato_transcribe_stem_raw(model, stem_mono_16k["bass"], dettato_dev)

                # Stage 2D: Surgical Guitar Booster on isolated BS-RoFormer guitar stem
                if active_stems_global["guitar"]:
                    _emit(json_progress, 0.63, "Running Climax-Guitar Booster (isolated guitar stem)...")
                    guitar_boost_raw = _dettato_transcribe_stem_raw(model, stem_mono_16k["guitar"], dettato_dev)

                # Stage 2E: Isolated `other` stem Dettato pitched + 73-instrument grouper (unmasked winds/strings/synths/brass)
                if (
                    "other" in stem_mono_16k
                    and max((o_ck[k] - mix_ck[k] for k in range(num_chunks)), default=-120.0) >= -18.0
                    and max(o_ck) >= -40.0
                ):
                    _emit(json_progress, 0.70, "Transcribing unmasked Strings, Winds, Brass & Synths (`other` stem)...")
                    other_notes_raw = _run_pitched_on_active_spans(
                        model,
                        stem_mono_16k["other"],
                        o_ck,
                        mix_ck,
                        min_db=-42.0,
                        min_rel_db=20.0,
                    )

                # Stage 2G: Isolated `vocals` stem booster (rescue leaked sax/violin/synth solos in leads-only, or full vocals)
                if (
                    eff_vocals_mode != "off"
                    and "vocals" in stem_mono_16k
                    and max((v_ck[k] - mix_ck[k] for k in range(num_chunks)), default=-120.0) >= -16.0
                    and max(v_ck) >= -38.0
                ):
                    _emit(json_progress, 0.77, "Checking `vocals` stem for solo instrument leads...")
                    raw_voc_spans = _run_pitched_on_active_spans(
                        model,
                        stem_mono_16k["vocals"],
                        v_ck,
                        mix_ck,
                        min_db=-38.0,
                        min_rel_db=16.0,
                    )
                    by_vg: Dict[Tuple[int, str], List[Tuple[float, float, int, int]]] = defaultdict(list)
                    for on_v, off_v, pt_v, vel_v, g_name, g_prog in raw_voc_spans:
                        by_vg[(g_prog, g_name)].append((on_v, off_v, pt_v, vel_v))
                    for (g_prog, g_name), g_list in by_vg.items():
                        is_singing = (g_prog in (52, 53, 54)) or ("voice" in g_name.lower())
                        if eff_vocals_mode == "leads-only":
                            if is_singing or len(g_list) < 6 or (g_prog not in _RESCUABLE_LEAD_PROGRAMS):
                                continue
                        elif eff_vocals_mode == "full" and is_singing:
                            g_prog = 53 if g_prog == 53 else 52
                            g_name = "Lead Vocals" if g_prog == 53 else "Choir / Backing"
                        for on_v, off_v, pt_v, vel_v in g_list:
                            voc_notes_raw.append((on_v, off_v, pt_v, vel_v, g_name, g_prog))

                # Stage 2E-Mega: Dedicated Dettato transcription on Mega 53-Stem `other` sub-stems
                if mega_sub_stems:
                    _emit(json_progress, 0.78, f"Transcribing {len(mega_sub_stems)} isolated Mega-53 sub-stems...")
                    for ms_idx, ms in enumerate(mega_sub_stems):
                        m_on, m_off, m_pt = _dettato_transcribe_stem_raw(model, ms["mono_16k"], dettato_dev)
                        for o, e, p in zip(m_on, m_off, m_pt):
                            mega_notes_raw.append(
                                (
                                    float(o),
                                    max(float(o) + 0.02, float(e)),
                                    int(p),
                                    88,
                                    ms["stem_name"],
                                    int(ms["gm_program"]),
                                    ms_idx,
                                )
                            )

                # Stage 2F fallback (if ai_python unavailable): Dettato piano stem booster while model is loaded
                if piano_stem_active and not (piano_44k_path and _find_ai_python(ai_python)):
                    p_on, p_off, p_pt = _dettato_transcribe_stem_raw(model, stem_mono_16k["piano"], dettato_dev)
                    piano_boost_notes = [
                        (float(o), max(float(o) + 0.02, float(e)), int(p), 90)
                        for o, e, p in zip(p_on, p_off, p_pt)
                    ]
            finally:
                del model
                gc.collect()
                if torch.cuda.is_available():
                    peak_vram_mb = max(peak_vram_mb, round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1))
                    torch.cuda.empty_cache()

            # Stage 2H: Dual-AI Ensemble (MuScriptor 1.3B sequential pass AFTER Dettato releases VRAM)
            if eff_ensemble:
                _configure_hf_token(None)
                if _has_hf_token():
                    _emit(json_progress, 0.80, "Dual-AI Ensemble: Loading MuScriptor 1.3B consensus engine...")
                    m_model = None
                    try:
                        q_mode = _resolve_quant_mode("auto", dev_str, _vram, "large", free_mb=_free_vram_mb())
                        m_model = _load_quantized_muscriptor_model("large", dev_str, q_mode)
                        m_bs = _auto_batch(4)

                        def _m_cb(done: int, tot: int) -> None:
                            _emit(
                                json_progress,
                                0.80 + 0.035 * (done / float(max(1, tot))),
                                f"Dual-AI Ensemble: MuScriptor 1.3B ({q_mode.upper()}) {done}/{tot}...",
                            )

                        m_events = _collect(m_model, ai_mix_tensor, None, m_bs, False, _m_cb)
                        starts_by_id = {id(ev): ev for ev in m_events if isinstance(ev, NoteStartEvent)}
                        for ev in m_events:
                            if not isinstance(ev, NoteEndEvent):
                                continue
                            s_ev = starts_by_id.get(id(ev.start_event))
                            if s_ev is None:
                                continue
                            g_key = str(getattr(s_ev, "instrument", "acoustic_piano") or "acoustic_piano")
                            gm_p, gm_name, gm_drm = _MUSCRIPTOR_GROUP_TO_GM.get(g_key, (89, g_key.replace("_", " ").title(), False))
                            on_t = float(s_ev.start_time)
                            off_t = max(on_t + 0.02, float(ev.end_time))
                            muscriptor_notes_raw.append((on_t, off_t, int(s_ev.pitch), 86, gm_name, int(gm_p), bool(gm_drm)))
                    except Exception as exc:
                        print(f"Warning: MuScriptor 1.3B ensemble pass skipped ({exc})", file=sys.stderr, flush=True)
                    finally:
                        if m_model is not None:
                            del m_model
                        gc.collect()
                        if torch.cuda.is_available():
                            peak_vram_mb = max(peak_vram_mb, round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1))
                            torch.cuda.empty_cache()

            # Stage 2F primary: Transkun v2 Piano Booster in ai_venv AFTER Dettato & MuScriptor release VRAM
            if piano_stem_active and piano_44k_path and _find_ai_python(ai_python):
                _emit(json_progress, 0.84, "Running Transkun v2 Piano Booster (isolated piano stem + pedals)...")
                piano_boost_notes, piano_pedals = _run_piano_booster(piano_44k_path, device=device, ai_python=ai_python)

        # Stage 3: Per-Note BS-RoFormer Harmonic Ownership Router + Booster Merge + Calibrated Velocity
        _emit(json_progress, 0.86, "Routing every note via dual-res stereo-max 6-stem ownership...")
        all_stem_keys = ("vocals", "bass", "guitar", "piano", "other")
        analyzers: Dict[str, _HarmonicAnalyzer] = {
            sk: _HarmonicAnalyzer(stem_stereo_16k[sk]) for sk in all_stem_keys if sk in stem_stereo_16k
        }
        mix_analyzer = _HarmonicAnalyzer(mix_stereo_16k)
        min_dur_sec = 0.020 if clean_level == "off" else (0.030 if clean_level == "balanced" else 0.045)

        owned_tracks = []
        mel_dbs: List[float] = []

        if used_sep == "off":
            for trk in raw_tracks:
                if trk["is_drum"]:
                    owned_tracks.append(trk)
                    continue
                kept_pairs = []
                for on, off, pitch, raw_v in trk["pairs_sec"]:
                    dur = max(0.015, off - on)
                    if dur < min_dur_sec:
                        continue
                    e_mix = mix_analyzer.db(pitch, on, dur)
                    if e_mix < -62.0:
                        continue
                    p_db = mix_analyzer.perceptual_db(pitch, on, dur)
                    mel_dbs.append(p_db)
                    kept_pairs.append((on, on + dur, pitch, p_db, raw_v))
                if kept_pairs:
                    bass_sub_ratio = (
                        sum(1 for _on, _off, p, _db, _rv in kept_pairs if p < 28) / float(max(1, len(kept_pairs)))
                        if (32 <= trk["program"] <= 39)
                        else 0.0
                    )
                    c_prog, c_name = _canonicalize_gm_program(
                        int(trk["program"]),
                        trk["name"],
                        [x[2] for x in kept_pairs],
                        style=style,
                    )
                    owned_tracks.append(
                        {
                            "name": c_name,
                            "program": c_prog,
                            "is_drum": False,
                            "origin": "mix",
                            "pairs_db": kept_pairs,
                            "bass_sub_ratio": bass_sub_ratio,
                        }
                    )
        else:
            if timpani_pairs:
                t_pairs_db = [
                    (on, off, p, mix_analyzer.perceptual_db(p, on, max(0.05, off - on)), v)
                    for on, off, p, v in timpani_pairs
                ]
                owned_tracks.append(
                    {
                        "name": "Timpani",
                        "program": 47,
                        "is_drum": False,
                        "origin": "drums",
                        "pairs_db": t_pairs_db,
                        "bass_sub_ratio": 0.0,
                    }
                )

            g_spec = {
                "distorted": (29, "Distorted Electric Guitar"),
                "clean": (26, "Clean Electric Guitar"),
                "acoustic": (24, "Acoustic Guitar"),
            }
            # Buckets keyed by (origin, prog, name); `other` notes keep raw grouper key for _remap_other_track
            stem_buckets: Dict[Tuple[str, int, str], List[Tuple[float, float, int, float, int]]] = defaultdict(list)
            other_raw_buckets: Dict[Tuple[int, str], List[Tuple[float, float, int, float, int]]] = defaultdict(list)
            novelty_by_stem: Dict[Tuple[str, int], List[float]] = defaultdict(list)

            def _has_near_stem_pitch(stem_tag: str, pitch: int, on: float, tol: float = 0.065) -> bool:
                for prev_on in novelty_by_stem.get((stem_tag, pitch), ()):
                    if abs(prev_on - on) <= tol:
                        return True
                return False

            def _pick_bass_id(g_prog: int, g_name: str, pitch: int) -> Tuple[int, str]:
                if g_prog in (32, 33, 34, 35, 36, 37, 38, 39):
                    return g_prog, g_name.replace("_", " ").title()
                if g_prog == 43:
                    return 43, "Contrabass"
                if pitch < 28:
                    return 38, "Synth Bass"
                return 33, "Electric Bass"

            def _pick_piano_id(g_prog: int, g_name: str) -> Tuple[int, str]:
                if g_prog in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21):
                    return g_prog, g_name.replace("_", " ").title()
                return 0, "Acoustic Piano"

            def _pick_guitar_id(g_prog: int, g_name: str, ck_idx: int) -> Tuple[int, str]:
                if g_prog in (46, 104, 105, 106, 107):
                    return g_prog, g_name.replace("_", " ").title()
                if g_prog in (24, 25):
                    return g_prog, "Acoustic Guitar (Steel)" if g_prog == 25 else "Acoustic Guitar"
                if g_prog in (26, 27, 28, 29, 30, 31):
                    gp, gn = g_spec[guitar_timbres[ck_idx]]
                    if guitar_timbres[ck_idx] == "acoustic" and g_prog in (26, 27, 28):
                        return g_prog, g_name.replace("_", " ").title()
                    return gp, gn
                return g_spec[guitar_timbres[ck_idx]]

            # Stage 3A: Route Dettato full-mix melodic notes (defer `other` winners so unmasked `other` grouper claims them first)
            mix_other_candidates: List[Tuple[float, float, int, float, int, str, int]] = []
            for on, off, pitch, raw_v, g_name, g_prog in mix_notes_raw:
                dur = max(0.015, off - on)
                if dur < min_dur_sec:
                    continue
                ck = max(0, min(num_chunks - 1, int(on // CHUNK_SEC)))
                note_floor_db = max(-64.0, mix_ck[ck] - 34.0)
                e_mix = mix_analyzer.db(pitch, on, dur)
                if e_mix < note_floor_db:
                    continue

                e_voc = analyzers["vocals"].db(pitch, on, dur) if "vocals" in analyzers else -120.0
                e_bass = analyzers["bass"].db(pitch, on, dur) if "bass" in analyzers else -120.0
                e_gtr = analyzers["guitar"].db(pitch, on, dur) if "guitar" in analyzers else -120.0
                e_pno = analyzers["piano"].db(pitch, on, dur) if "piano" in analyzers else -120.0
                e_oth = analyzers["other"].db(pitch, on, dur) if "other" in analyzers else -120.0

                voc_active = "vocals" in analyzers and v_ck[ck] >= mix_ck[ck] - 18.0 and v_ck[ck] >= -44.0
                bass_active = "bass" in analyzers and b_ck[ck] >= mix_ck[ck] - 18.0 and b_ck[ck] >= -44.0
                gtr_active = "guitar" in analyzers and g_ck[ck] >= mix_ck[ck] - 19.0 and g_ck[ck] >= -44.0
                pno_active = "piano" in analyzers and p_ck[ck] >= mix_ck[ck] - 15.5 and p_ck[ck] >= -42.0
                oth_active = "other" in analyzers and o_ck[ck] >= mix_ck[ck] - 20.0 and o_ck[ck] >= -44.0

                # Smart Vocal Gate: respect `off` / `leads-only` / `full`
                max_accomp = max(
                    e_bass if bass_active else -120.0,
                    e_gtr if gtr_active else -120.0,
                    e_pno if pno_active else -120.0,
                    e_oth if oth_active else -120.0,
                )
                if voc_active and 48 <= pitch <= 93 and e_voc >= -46.0 and e_voc >= max_accomp + 3.5:
                    if eff_vocals_mode == "full":
                        cal_db = 0.65 * analyzers["vocals"].perceptual_db(pitch, on, dur) + 0.35 * mix_analyzer.perceptual_db(pitch, on, dur)
                        mel_dbs.append(cal_db)
                        if g_prog not in (52, 53, 54) and g_prog in _RESCUABLE_LEAD_PROGRAMS:
                            stem_buckets[("vocals", g_prog, g_name.replace("_", " ").title())].append((on, on + dur, pitch, cal_db, raw_v))
                            novelty_by_stem[("vocals", pitch)].append(on)
                        else:
                            stem_buckets[("vocals", 53, "Lead Vocals")].append((on, on + dur, pitch, cal_db, raw_v))
                            novelty_by_stem[("vocals", pitch)].append(on)
                    elif eff_vocals_mode == "leads-only" and g_prog in _RESCUABLE_LEAD_PROGRAMS:
                        cal_db = 0.65 * analyzers["vocals"].perceptual_db(pitch, on, dur) + 0.35 * mix_analyzer.perceptual_db(pitch, on, dur)
                        mel_dbs.append(cal_db)
                        other_raw_buckets[(g_prog, g_name)].append((on, on + dur, pitch, cal_db, raw_v))
                        novelty_by_stem[("other", pitch)].append(on)
                    continue

                scores: Dict[str, float] = {}
                if bass_active and pitch <= 64:
                    scores["bass"] = e_bass + (2.0 if pitch <= 52 else 0.0)
                if gtr_active and 36 <= pitch <= 96:
                    scores["guitar"] = e_gtr
                if pno_active and 21 <= pitch <= 108:
                    scores["piano"] = e_pno
                if oth_active:
                    scores["other"] = e_oth

                # Soft fallback for fade-out tails where a stem is active globally even if below chunk gate
                if not scores and e_mix >= max(-58.0, mix_ck[ck] - 30.0):
                    if "bass" in analyzers and pitch <= 60:
                        scores["bass"] = e_bass + (2.0 if pitch <= 50 else 0.0)
                    if "guitar" in analyzers and 36 <= pitch <= 96:
                        scores["guitar"] = e_gtr
                    if "piano" in analyzers and max(p_ck) >= -38.0 and 21 <= pitch <= 108:
                        scores["piano"] = e_pno
                    if "other" in analyzers:
                        scores["other"] = e_oth

                if not scores:
                    continue

                winner = max(scores, key=lambda k: scores[k])
                # If full-mix labelled an orchestral/wind/brass/synth note but Piano barely beat `other`, respect `other`
                if (
                    winner == "piano"
                    and oth_active
                    and g_prog >= 40
                    and e_oth >= e_pno - 4.0
                ):
                    winner = "other"

                e_win = {"bass": e_bass, "guitar": e_gtr, "piano": e_pno, "other": e_oth}[winner]
                if e_win < note_floor_db and e_mix < max(-56.0, mix_ck[ck] - 28.0):
                    continue

                p_win = analyzers[winner].perceptual_db(pitch, on, dur) if winner in analyzers else e_win
                p_mix = mix_analyzer.perceptual_db(pitch, on, dur)
                cal_db = 0.65 * p_win + 0.35 * p_mix
                mel_dbs.append(cal_db)

                if winner == "bass":
                    novelty_by_stem[("bass", pitch)].append(on)
                    bp, bn = _pick_bass_id(g_prog, g_name, pitch)
                    stem_buckets[("bass", bp, bn)].append((on, on + dur, pitch, cal_db, raw_v))
                elif winner == "guitar":
                    novelty_by_stem[("guitar", pitch)].append(on)
                    gp, gn = _pick_guitar_id(g_prog, g_name, ck)
                    stem_buckets[("guitar", gp, gn)].append((on, on + dur, pitch, cal_db, raw_v))
                elif winner == "piano":
                    novelty_by_stem[("piano", pitch)].append(on)
                    pp, pn = _pick_piano_id(g_prog, g_name)
                    stem_buckets[("piano", pp, pn)].append((on, on + dur, pitch, cal_db, raw_v))
                else:
                    mix_other_candidates.append((on, on + dur, pitch, cal_db, raw_v, g_name, g_prog))

            # Stage 3B: Merge per-stem-novelty-checked Surgical Bass Booster notes
            b_on, b_off, b_pt = bass_boost_raw
            for o, e, p in zip(b_on, b_off, b_pt):
                on = float(o)
                off = float(e)
                pitch = int(p)
                dur = max(0.015, off - on)
                if dur < min_dur_sec or pitch > 60:
                    continue
                ck = max(0, min(num_chunks - 1, int(on // CHUNK_SEC)))
                if not ("bass" in analyzers and b_ck[ck] >= mix_ck[ck] - 18.0 and b_ck[ck] >= -44.0):
                    continue
                if _has_near_stem_pitch("bass", pitch, on, tol=0.075):
                    continue
                e_bass = analyzers["bass"].db(pitch, on, dur)
                e_mix = mix_analyzer.db(pitch, on, dur)
                if e_bass < max(-56.0, mix_ck[ck] - 30.0) or e_mix < max(-60.0, mix_ck[ck] - 34.0):
                    continue
                e_other = max(
                    analyzers[sk].db(pitch, on, dur)
                    for sk in ("vocals", "guitar", "piano", "other")
                    if sk in analyzers
                ) if any(sk in analyzers for sk in ("vocals", "guitar", "piano", "other")) else -120.0
                if e_bass < e_other - 3.0:
                    continue
                cal_db = 0.65 * analyzers["bass"].perceptual_db(pitch, on, dur) + 0.35 * mix_analyzer.perceptual_db(pitch, on, dur)
                mel_dbs.append(cal_db)
                bp, bn = (38, "Synth Bass") if pitch < 28 else (33, "Electric Bass")
                stem_buckets[("bass", bp, bn)].append((on, on + dur, pitch, cal_db, 90))
                novelty_by_stem[("bass", pitch)].append(on)

            # Stage 3C: Merge per-stem-novelty-checked Climax-Guitar Booster notes
            g_on, g_off, g_pt = guitar_boost_raw
            for o, e, p in zip(g_on, g_off, g_pt):
                on = float(o)
                off = float(e)
                pitch = int(p)
                dur = max(0.015, off - on)
                if dur < min_dur_sec or pitch < 38 or pitch > 96:
                    continue
                ck = max(0, min(num_chunks - 1, int(on // CHUNK_SEC)))
                if not ("guitar" in analyzers and g_ck[ck] >= mix_ck[ck] - 19.0 and g_ck[ck] >= -44.0):
                    continue
                if _has_near_stem_pitch("guitar", pitch, on, tol=0.070):
                    continue
                e_gtr = analyzers["guitar"].db(pitch, on, dur)
                e_mix = mix_analyzer.db(pitch, on, dur)
                if e_gtr < max(-56.0, mix_ck[ck] - 30.0) or e_mix < max(-60.0, mix_ck[ck] - 34.0):
                    continue
                e_other = max(
                    analyzers[sk].db(pitch, on, dur)
                    for sk in ("vocals", "bass", "piano", "other")
                    if sk in analyzers
                ) if any(sk in analyzers for sk in ("vocals", "bass", "piano", "other")) else -120.0
                if e_gtr < e_other - 3.0:
                    continue
                cal_db = 0.65 * analyzers["guitar"].perceptual_db(pitch, on, dur) + 0.35 * mix_analyzer.perceptual_db(pitch, on, dur)
                mel_dbs.append(cal_db)
                gp, gn = g_spec[guitar_timbres[ck]]
                stem_buckets[("guitar", gp, gn)].append((on, on + dur, pitch, cal_db, 90))
                novelty_by_stem[("guitar", pitch)].append(on)

            # Stage 3D: Unmasked `other` stem Dettato 73-instrument detections (claim BEFORE full-mix `other` fallback!)
            for on, off, pitch, raw_v, g_name, g_prog in other_notes_raw:
                dur = max(0.015, off - on)
                if dur < min_dur_sec:
                    continue
                ck = max(0, min(num_chunks - 1, int(on // CHUNK_SEC)))
                if not ("other" in analyzers and o_ck[ck] >= mix_ck[ck] - 20.0 and o_ck[ck] >= -44.0):
                    continue
                if _has_near_stem_pitch("other", pitch, on, tol=0.065):
                    continue
                e_oth = analyzers["other"].db(pitch, on, dur)
                e_mix = mix_analyzer.db(pitch, on, dur)
                if e_oth < max(-58.0, mix_ck[ck] - 32.0) or e_mix < max(-62.0, mix_ck[ck] - 34.0):
                    continue
                e_comp = max(
                    analyzers[sk].db(pitch, on, dur)
                    for sk in ("vocals", "bass", "guitar", "piano")
                    if sk in analyzers
                ) if any(sk in analyzers for sk in ("vocals", "bass", "guitar", "piano")) else -120.0
                # Allow distinct orchestral/wind/brass/synth/plucked instruments slightly wider overlap tolerance
                is_bleed_prog = (g_prog <= 3) or (24 <= g_prog <= 37)
                bleed_margin = 2.5 if is_bleed_prog else 5.0
                if e_oth < e_comp - bleed_margin:
                    continue
                cal_db = 0.65 * analyzers["other"].perceptual_db(pitch, on, dur) + 0.35 * mix_analyzer.perceptual_db(pitch, on, dur)
                mel_dbs.append(cal_db)
                other_raw_buckets[(g_prog, g_name)].append((on, on + dur, pitch, cal_db, raw_v))
                novelty_by_stem[("other", pitch)].append(on)

            # Stage 3D-mix: Fill any remaining `other` notes from Stage 3A not covered by unmasked `other` grouper
            for on, off, pitch, cal_db, raw_v, g_name, g_prog in mix_other_candidates:
                if _has_near_stem_pitch("other", pitch, on, tol=0.065):
                    continue
                other_raw_buckets[(g_prog, g_name)].append((on, off, pitch, cal_db, raw_v))
                novelty_by_stem[("other", pitch)].append(on)

            # Stage 3E: Merge Transkun v2 / Dettato isolated Piano Booster notes
            for on, off, pitch, raw_v in piano_boost_notes:
                dur = max(0.015, off - on)
                if dur < min_dur_sec or pitch < 21 or pitch > 108:
                    continue
                ck = max(0, min(num_chunks - 1, int(on // CHUNK_SEC)))
                if not ("piano" in analyzers and p_ck[ck] >= mix_ck[ck] - 16.0 and p_ck[ck] >= -42.0):
                    continue
                if _has_near_stem_pitch("piano", pitch, on, tol=0.055):
                    continue
                e_pno = analyzers["piano"].db(pitch, on, dur)
                e_mix = mix_analyzer.db(pitch, on, dur)
                if e_pno < max(-58.0, mix_ck[ck] - 30.0) or e_mix < max(-62.0, mix_ck[ck] - 34.0):
                    continue
                e_comp = max(
                    analyzers[sk].db(pitch, on, dur)
                    for sk in ("vocals", "bass", "guitar", "other")
                    if sk in analyzers
                ) if any(sk in analyzers for sk in ("vocals", "bass", "guitar", "other")) else -120.0
                if e_pno < e_comp - 2.5:
                    continue
                cal_db = 0.65 * analyzers["piano"].perceptual_db(pitch, on, dur) + 0.35 * mix_analyzer.perceptual_db(pitch, on, dur)
                mel_dbs.append(cal_db)
                stem_buckets[("piano", 0, "Acoustic Piano")].append((on, on + dur, pitch, cal_db, raw_v))
                novelty_by_stem[("piano", pitch)].append(on)

            # Stage 3F: Merge isolated `vocals` stem rescued solo leads / singing vocals
            for on, off, pitch, raw_v, g_name, g_prog in voc_notes_raw:
                dur = max(0.015, off - on)
                if dur < min_dur_sec:
                    continue
                ck = max(0, min(num_chunks - 1, int(on // CHUNK_SEC)))
                if not ("vocals" in analyzers and v_ck[ck] >= mix_ck[ck] - 18.0 and v_ck[ck] >= -44.0):
                    continue
                is_lead_rescue = g_prog not in (52, 53, 54)
                stem_tag = "other" if is_lead_rescue else "vocals"
                if _has_near_stem_pitch(stem_tag, pitch, on, tol=0.065):
                    continue
                e_voc = analyzers["vocals"].db(pitch, on, dur)
                e_mix = mix_analyzer.db(pitch, on, dur)
                if e_voc < max(-58.0, mix_ck[ck] - 32.0) or e_mix < max(-62.0, mix_ck[ck] - 34.0):
                    continue
                cal_db = 0.65 * analyzers["vocals"].perceptual_db(pitch, on, dur) + 0.35 * mix_analyzer.perceptual_db(pitch, on, dur)
                mel_dbs.append(cal_db)
                if is_lead_rescue:
                    other_raw_buckets[(g_prog, g_name)].append((on, on + dur, pitch, cal_db, raw_v))
                else:
                    stem_buckets[("vocals", g_prog, g_name)].append((on, on + dur, pitch, cal_db, raw_v))
                novelty_by_stem[(stem_tag, pitch)].append(on)

            # Stage 3F-Mega: Merge Mega 53-Stem `other` sub-stem detections (exact timbre ownership)
            if mega_notes_raw and mega_sub_stems:
                mega_analyzers = [_HarmonicAnalyzer(ms["stereo_16k"]) for ms in mega_sub_stems]
                for on, off, pitch, raw_v, s_name, s_prog, ms_idx in mega_notes_raw:
                    dur = max(0.015, off - on)
                    if dur < min_dur_sec:
                        continue
                    ms = mega_sub_stems[ms_idx]
                    ck = max(0, min(num_chunks - 1, int(on // CHUNK_SEC)))
                    if ms["ck"][ck] < -44.0 or ms["ck"][ck] < mix_ck[ck] - 24.0:
                        continue
                    if _has_near_stem_pitch("other", pitch, on, tol=0.085):
                        continue
                    e_ms = mega_analyzers[ms_idx].db(pitch, on, dur)
                    e_mix = mix_analyzer.db(pitch, on, dur)
                    if e_ms < max(-50.0, mix_ck[ck] - 24.0) or e_mix < max(-56.0, mix_ck[ck] - 28.0):
                        continue
                    e_comp = max(
                        analyzers[sk].db(pitch, on, dur)
                        for sk in ("vocals", "bass", "guitar", "piano")
                        if sk in analyzers
                    ) if any(sk in analyzers for sk in ("vocals", "bass", "guitar", "piano")) else -120.0
                    if e_ms < e_comp - 3.0:
                        continue
                    cal_db = 0.65 * mega_analyzers[ms_idx].perceptual_db(pitch, on, dur) + 0.35 * mix_analyzer.perceptual_db(pitch, on, dur)
                    mel_dbs.append(cal_db)
                    other_raw_buckets[(s_prog, s_name)].append((on, on + dur, pitch, cal_db, raw_v))
                    novelty_by_stem[("other", pitch)].append(on)

            # Stage 3F-Ensemble: Precision-first MuScriptor 1.3B consensus + silent-gap rescue
            stem_any_onsets: Dict[str, List[float]] = defaultdict(list)
            for (orig_b, _pb, _nb), plist in stem_buckets.items():
                for on_b, _of, _pt, _db, _rv in plist:
                    stem_any_onsets[orig_b].append(on_b)
            for plist in other_raw_buckets.values():
                for on_b, _of, _pt, _db, _rv in plist:
                    stem_any_onsets["other"].append(on_b)
            for k_on in stem_any_onsets:
                stem_any_onsets[k_on].sort()

            def _has_stem_activity_near(sk_tag: str, t_on: float, win_s: float = 0.25) -> bool:
                arr_t = stem_any_onsets.get(sk_tag)
                if not arr_t:
                    return False
                pos = bisect.bisect_left(arr_t, t_on - win_s)
                return pos < len(arr_t) and arr_t[pos] <= t_on + win_s

            muscriptor_mel_idx: Dict[int, List[float]] = defaultdict(list)
            muscriptor_drm_idx: Dict[int, List[float]] = defaultdict(list)
            for on_m, off_m, p_m, raw_vm, g_name_m, g_prog_m, is_drm_m in muscriptor_notes_raw:
                if is_drm_m:
                    muscriptor_drm_idx[p_m].append(on_m)
                    continue
                muscriptor_mel_idx[p_m].append(on_m)
                dur = max(0.015, off_m - on_m)
                if dur < max(min_dur_sec, 0.08):
                    continue
                ck = max(0, min(num_chunks - 1, int(on_m // CHUNK_SEC)))
                e_mix = mix_analyzer.db(p_m, on_m, dur)
                if e_mix < max(-42.0, mix_ck[ck] - 18.0):
                    continue
                if any(_has_near_stem_pitch(tag, p_m, on_m, tol=0.120) for tag in ("bass", "guitar", "piano", "other", "vocals")):
                    continue
                # Route rescued note through exact stem ownership verification
                stem_scores = {
                    sk: analyzers[sk].db(p_m, on_m, dur)
                    for sk in ("bass", "guitar", "piano", "other", "vocals")
                    if sk in analyzers
                }
                winner_sk = max(stem_scores, key=lambda k: stem_scores[k]) if stem_scores else "other"
                winner_db = stem_scores.get(winner_sk, e_mix)
                if winner_db < max(-36.0, mix_ck[ck] - 14.0):
                    continue
                # Rescue ONLY in true silent-phrase gaps where the winning stem has no Dettato notes within +-0.75s
                if _has_stem_activity_near(winner_sk, on_m, win_s=0.75):
                    continue
                an_win = analyzers[winner_sk] if winner_sk in analyzers else mix_analyzer
                prom = winner_db - max(an_win.db(p_m - 1, on_m, dur), an_win.db(p_m + 1, on_m, dur))
                if prom < 5.0:
                    continue
                if winner_sk == "vocals":
                    if eff_vocals_mode == "off":
                        continue
                    if eff_vocals_mode == "leads-only" and g_prog_m not in _RESCUABLE_LEAD_PROGRAMS:
                        continue
                cal_db = 0.65 * an_win.perceptual_db(p_m, on_m, dur) + 0.35 * mix_analyzer.perceptual_db(p_m, on_m, dur)
                mel_dbs.append(cal_db)
                if winner_sk == "other" or (winner_sk == "vocals" and eff_vocals_mode == "leads-only"):
                    other_raw_buckets[(g_prog_m, g_name_m)].append((on_m, on_m + dur, p_m, cal_db, raw_vm))
                    novelty_by_stem[("other", p_m)].append(on_m)
                else:
                    stem_buckets[(winner_sk, g_prog_m, g_name_m)].append((on_m, on_m + dur, p_m, cal_db, raw_vm))
                    novelty_by_stem[(winner_sk, p_m)].append(on_m)

            # Consensus drum velocity boost ONLY (keep isolated 44.1 kHz BS-RoFormer drum hits intact)
            if muscriptor_drm_idx and drum_pairs:
                boosted_drums = []
                for on_d, off_d, p_d, v_d in drum_pairs:
                    if any(abs(on_d - tm) <= 0.045 for tm in muscriptor_drm_idx.get(p_d, ())):
                        v_d = min(127, v_d + 6)
                    boosted_drums.append((on_d, off_d, p_d, v_d))
                drum_pairs = boosted_drums

            # Fold tiny minor guitar sub-buckets (<15 notes) into the dominant guitar timbre cleanly
            gtr_keys = [k for k in stem_buckets if k[0] == "guitar"]
            if len(gtr_keys) > 1:
                dom_gk = max(gtr_keys, key=lambda k: len(stem_buckets[k]))
                for gk in gtr_keys:
                    if gk != dom_gk and len(stem_buckets[gk]) < 15:
                        stem_buckets[dom_gk].extend(stem_buckets.pop(gk))

            # Remap residual bleed inside `other` ONLY when the corresponding dedicated stem actually produced notes
            produced_stems = {
                "piano": sum(len(v) for k, v in stem_buckets.items() if k[0] == "piano") >= 6,
                "guitar": sum(len(v) for k, v in stem_buckets.items() if k[0] == "guitar") >= 6,
                "bass": sum(len(v) for k, v in stem_buckets.items() if k[0] == "bass") >= 4,
            }
            for (raw_prog, raw_name), pairs_db in other_raw_buckets.items():
                if not pairs_db:
                    continue
                arr_o = np.asarray([(o, e, p, rv) for (o, e, p, _db, rv) in pairs_db], dtype=np.float64)
                prog_o, name_o = _remap_other_track(
                    raw_name.replace("_", " ").title(),
                    raw_prog,
                    arr_o,
                    active_stems=produced_stems,
                )
                stem_buckets[("other", prog_o, name_o)].extend(pairs_db)

            # Canonicalize GM programs (fix 44->48, 80->81, 72->73, 88->89) and merge strictly by GM program
            _preferred_names: Dict[int, str] = {
                0: "Acoustic Piano",
                4: "Electric Piano",
                24: "Acoustic Guitar",
                25: "Acoustic Guitar (Steel)",
                26: "Clean Electric Guitar",
                29: "Distorted Electric Guitar",
                32: "Acoustic Bass",
                33: "Electric Bass",
                38: "Synth Bass",
                48: "String Ensemble 1",
                52: "Choir / Backing",
                53: "Lead Vocals",
                61: "Brass Section",
                73: "Flute",
                81: "Synth Lead",
                89: "Warm Synth Pad",
            }
            canon_buckets: Dict[int, List[Tuple[float, float, int, float, int]]] = defaultdict(list)
            canon_names: Dict[int, str] = {}
            canon_origins: Dict[int, str] = {}
            for (origin, prog_b, name_b), pairs_db in stem_buckets.items():
                if not pairs_db:
                    continue
                cp, cn = _canonicalize_gm_program(prog_b, name_b, [x[2] for x in pairs_db], style=style)
                canon_buckets[cp].extend(pairs_db)
                if cp not in canon_names:
                    canon_names[cp] = _preferred_names.get(cp, cn)
                    canon_origins[cp] = origin

            for prog_c, raw_pairs_db in canon_buckets.items():
                raw_pairs_db.sort(key=lambda x: (x[0], x[2]))
                # Deduplicate same-pitch notes merged across origins within 30ms
                dedup_db: List[Tuple[float, float, int, float, int]] = []
                last_by_p: Dict[int, int] = {}
                for item in raw_pairs_db:
                    on_i, off_i, p_i, db_i, rv_i = item
                    if muscriptor_notes_raw:
                        confirmed = any(abs(on_i - tm) <= 0.090 for tm in muscriptor_mel_idx.get(p_i, ()))
                        if confirmed:
                            db_i = min(-1.0, db_i + 1.5)
                            rv_i = min(127, rv_i + 6)
                        elif (off_i - on_i) < 0.065 and db_i < -36.0 and rv_i < 44:
                            # Weak-ghost consensus prune: short faint unconfirmed outlier
                            continue
                    prev_idx = last_by_p.get(p_i)
                    if prev_idx is not None and (on_i - dedup_db[prev_idx][0]) <= 0.030:
                        po, pf, pp, pd, pr = dedup_db[prev_idx]
                        dedup_db[prev_idx] = (po, max(pf, off_i), pp, max(pd, db_i), max(pr, rv_i))
                        continue
                    last_by_p[p_i] = len(dedup_db)
                    dedup_db.append((on_i, off_i, p_i, db_i, rv_i))
                bass_sub_ratio = (
                    sum(1 for _on, _off, p, _db, _rv in dedup_db if p < 28) / float(max(1, len(dedup_db)))
                    if (32 <= prog_c <= 39)
                    else 0.0
                )
                owned_tracks.append(
                    {
                        "name": canon_names[prog_c],
                        "program": int(prog_c),
                        "is_drum": False,
                        "origin": canon_origins[prog_c],
                        "pairs_db": dedup_db,
                        "bass_sub_ratio": bass_sub_ratio,
                    }
                )

            # Stage 3G: Chroma Gap-Repair via Transkun v2 on active harmonic gaps (Studio Mastering)
            if eff_quality == "mastering" and _find_ai_python(ai_python):
                all_curr_notes = [
                    (int(p), int(rv), float(on), float(off))
                    for trk in owned_tracks
                    if not trk["is_drum"]
                    for (on, off, p, _dbv, rv) in trk["pairs_db"]
                ]
                chroma_gaps = detect_chroma_gaps(mix_16k, all_curr_notes, sr=TARGET_SR)
                if chroma_gaps:
                    _emit(json_progress, 0.88, f"Repairing {len(chroma_gaps)} chroma harmonic gap(s) via Transkun v2...")
                    # Extract only missing harmonic spans from dry 44.1 kHz mix into one concatenated temp clip
                    mix_gap_src, gap_sr = sf.read(ai_mix_44k, dtype="float32")
                    gap_chunks = []
                    gap_map: List[Tuple[float, float, float]] = []
                    cur_cat_s = 0.0
                    max_gap_budget_s = 45.0
                    for gs, ge in chroma_gaps[:8]:
                        if cur_cat_s >= max_gap_budget_s:
                            break
                        s_pad = max(0.0, gs - 0.35)
                        e_pad = min(dur_sec, ge + 0.35)
                        i0 = int(round(s_pad * gap_sr))
                        i1 = min(mix_gap_src.shape[0], int(round(e_pad * gap_sr)))
                        if i1 - i0 < int(0.3 * gap_sr):
                            continue
                        seg = mix_gap_src[i0:i1]
                        seg_dur = float(seg.shape[0]) / float(gap_sr)
                        gap_chunks.append(seg)
                        gap_map.append((cur_cat_s, cur_cat_s + seg_dur, s_pad))
                        cur_cat_s += seg_dur
                    del mix_gap_src
                    gap_notes_all: List[Tuple[float, float, int, int]] = []
                    if gap_chunks:
                        gap_wav = os.path.join(tmpd, "chroma_gaps_44k.wav")
                        sf.write(gap_wav, np.concatenate(gap_chunks, axis=0), gap_sr, subtype="FLOAT")
                        del gap_chunks
                        raw_gap_notes, _ = _run_piano_booster(gap_wav, device=device, ai_python=ai_python)
                        for gn_on, gn_off, gn_p, gn_v in raw_gap_notes:
                            for cs, ce, orig_off in gap_map:
                                if cs <= gn_on < ce:
                                    shift = orig_off - cs
                                    gap_notes_all.append((gn_on + shift, min(dur_sec, gn_off + shift), gn_p, gn_v))
                                    break
                    rescued_gap_db: List[Tuple[float, float, int, float, int]] = []
                    for g_on, g_off, g_p, g_v in gap_notes_all:
                        if not any(gs <= g_on <= ge for gs, ge in chroma_gaps):
                            continue
                        dur = max(0.03, g_off - g_on)
                        ck = max(0, min(num_chunks - 1, int(g_on // CHUNK_SEC)))
                        if mix_analyzer.db(g_p, g_on, dur) < max(-56.0, mix_ck[ck] - 28.0):
                            continue
                        if any(abs(g_on - n_on) <= 0.070 for n_p, _nv, n_on, _nf in all_curr_notes if n_p == g_p):
                            continue
                        p_db = mix_analyzer.perceptual_db(g_p, g_on, dur)
                        rescued_gap_db.append((g_on, g_on + dur, g_p, p_db, g_v))
                    if rescued_gap_db:
                        piano_trk = next((t for t in owned_tracks if not t["is_drum"] and int(t["program"]) <= 1), None)
                        if piano_trk is not None:
                            piano_trk["pairs_db"].extend(rescued_gap_db)
                            piano_trk["pairs_db"].sort(key=lambda x: (x[0], x[2]))
                        else:
                            owned_tracks.append(
                                {
                                    "name": "Acoustic Piano (Chroma Rescue)",
                                    "program": 0,
                                    "is_drum": False,
                                    "origin": "piano",
                                    "pairs_db": rescued_gap_db,
                                    "bass_sub_ratio": 0.0,
                                }
                            )

            if drum_pairs:
                bass_sub_global = max(
                    (float(t.get("bass_sub_ratio", 0.0)) for t in owned_tracks if 32 <= int(t.get("program", 0)) <= 39),
                    default=0.0,
                )
                d_prog, d_name = _select_drum_kit_program(
                    drum_kit=drum_kit,
                    style=style,
                    drum_pairs=drum_pairs,
                    last_info=drum_last_info,
                    bass_sub_ratio=bass_sub_global,
                )
                owned_tracks.append(
                    {
                        "name": d_name,
                        "program": d_prog,
                        "is_drum": True,
                        "origin": "drums",
                        "pairs_sec": drum_pairs,
                        "pairs_db": [(on, off, p, float(v), v) for on, off, p, v in drum_pairs],
                    }
                )

        # Perceptual multi-instrument mix calibration (per-track CC7, section CC11, balanced velocities)
        stem_perc_chunks = {
            sk: perceptual_stem_chunk_dbs(arr, TARGET_SR, CHUNK_SEC)
            for sk, arr in stem_mono_16k.items()
        }
        for trk in owned_tracks:
            if trk.get("is_drum") and "pairs_db" not in trk:
                trk["pairs_db"] = [(on, off, p, float(v), v) for on, off, p, v in trk.get("pairs_sec", ())]
            trk["pairs_sec_db"] = trk.get("pairs_db", [])

        calibrate_multitrack_mix(
            owned_tracks,
            stem_perc_chunks=stem_perc_chunks,
            chunk_sec=CHUNK_SEC,
            mix_profile=mix_profile,
            role_gains_db=parse_role_gains_arg(role_gains),
        )
        # Build origin->audio maps for offset refinement, stereo CC10 panning & pitch bend
        origin_mono_map: Dict[str, np.ndarray] = dict(stem_mono_16k)
        origin_stereo_map: Dict[str, np.ndarray] = {k: v.T for k, v in stem_stereo_16k.items()}
        for ms in mega_sub_stems:
            origin_mono_map.setdefault(ms["role"], ms["mono_16k"])
            origin_stereo_map.setdefault(ms["role"], ms["stereo_16k"].T)
        mix_stereo_2xN = orig_mix_stereo_16k.T
        fcpe_model_handle = None

        for trk in owned_tracks:
            pairs_sec = [
                (on, off, p, vel)
                for (on, off, p, _dbv, _rv), vel in zip(trk["pairs_sec_db"], trk["calibrated_vels"])
            ]
            if not trk["is_drum"] and clean_level != "off" and pairs_sec:
                nev = [NoteEvent(on, off, p, v) for on, off, p, v in pairs_sec]
                stitched = stitch_stuttered_notes(nev, program=int(trk["program"]), is_drum=False)
                pairs_sec = _filter_octave_bleed(
                    [(n.start, n.end, n.pitch, n.velocity) for n in stitched],
                    clean_level=clean_level,
                )

            origin_k = str(trk.get("origin") or "other")
            prog_t = int(trk.get("program", 0))
            role_t = _role_from_gm_prog(prog_t)
            ref_mono = origin_mono_map.get(origin_k) if origin_k in origin_mono_map else (origin_mono_map.get(role_t) if role_t in origin_mono_map else mix_16k)
            ref_stereo = origin_stereo_map.get(origin_k) if origin_k in origin_stereo_map else (origin_stereo_map.get(role_t) if role_t in origin_stereo_map else mix_stereo_2xN)

            if eff_quality == "mastering" and not trk["is_drum"] and pairs_sec:
                pvonoff = [(p, v, on, off) for on, off, p, v in pairs_sec]
                refined = refine_note_offsets_from_analyzer(pvonoff, ref_mono, sr=TARGET_SR)
                pairs_sec = [(on, off, p, v) for p, v, on, off in refined]

            # Keep kick/drums & low bass anchored center; naturally pan stereo instruments via CC10
            if trk["is_drum"] or (32 <= prog_t <= 39):
                trk["cc10"] = 64
            else:
                pvonoff_pan = [(p, v, on, off) for on, off, p, v in pairs_sec]
                trk["cc10"] = compute_stem_pan_cc10(ref_stereo, pvonoff_pan, sr=TARGET_SR)

            if eff_pitch_bend and not trk["is_drum"] and role_t in EXPRESSIVE_LEAD_ROLES and len(pairs_sec) >= 4:
                pvonoff_pb = [(p, v, on, off) for on, off, p, v in pairs_sec]
                pb_events, fcpe_model_handle = extract_pitch_bend_events(
                    ref_mono,
                    TARGET_SR,
                    pvonoff_pb,
                    role=role_t,
                    device=dettato_dev,
                    fcpe_model=fcpe_model_handle,
                )
                trk["pb_sec"] = pb_events
            else:
                trk["pb_sec"] = []

            trk["pairs_sec"] = pairs_sec

        if fcpe_model_handle is not None:
            del fcpe_model_handle
            gc.collect()
            if torch.cuda.is_available():
                peak_vram_mb = max(peak_vram_mb, round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1))
                torch.cuda.empty_cache()

        # Stage 4: Quantize timestamps onto Beat This! timeline, Playability, Style Palette & Export
        _emit(json_progress, 0.92, "Aligning Beat This! tempo grid & writing multi-track MIDI...")
        all_onsets = [on for trk in owned_tracks for (on, _off, _p, _v) in trk["pairs_sec"]]
        if beat_grid is not None and all_onsets:
            beat_grid = beat_grid.with_onset_delay(all_onsets)
        export_opts = ExportOptions()
        grid = resolve_grid(beat_grid, export_opts, all_onsets)
        delay = float(grid.onset_delay)
        earliest = min([-delay] + [o - delay for o in all_onsets]) if all_onsets else -delay
        timeline = timeline_for(grid, earliest)
        tempo_changes = timeline.tempo_changes(TICKS_PER_BEAT)
        bar_offset_s = float(-timeline.seconds_at(0.0))
        bpm = round(float(grid.bpm), 1)

        # Build inverse tick -> sec lookup for _apply_playability_constraints & _apply_style_palette
        segs: List[Tuple[int, float, int]] = []
        cur_t, cur_s, cur_us = 0, 0.0, int(tempo_changes[0][1]) if tempo_changes else 500000
        for tk, us in tempo_changes:
            if tk > cur_t:
                cur_s += ((tk - cur_t) / float(TICKS_PER_BEAT)) * (cur_us / 1_000_000.0)
                cur_t = tk
            segs.append((tk, cur_s, int(us)))
            cur_us = int(us)
        seg_tks = [s[0] for s in segs]

        def tick_to_sec(tk: int) -> float:
            i = max(0, bisect.bisect_right(seg_tks, tk) - 1)
            st, ss, us = segs[i]
            return ss + ((tk - st) / float(TICKS_PER_BEAT)) * (us / 1_000_000.0)

        def sec_to_tick(t_sec: float) -> int:
            return max(0, int(round(timeline.beats_at(t_sec - delay) * TICKS_PER_BEAT)))

        note_tracks = []
        for trk in owned_tracks:
            tick_pairs = []
            for on, off, p, v in trk["pairs_sec"]:
                ts = sec_to_tick(on)
                te = sec_to_tick(off) if not trk["is_drum"] else (ts + max(1, round(TICKS_PER_BEAT / 32)))
                tick_pairs.append((ts, max(ts + 1, te), p, v))
            if playability:
                tick_pairs = _apply_playability_constraints(tick_pairs, trk["program"], trk["is_drum"], tick_to_sec)
            if tick_pairs:
                note_tracks.append(
                    {
                        "name": trk["name"],
                        "program": trk["program"],
                        "is_drum": trk["is_drum"],
                        "pairs": tick_pairs,
                        "bass_sub_ratio": trk.get("bass_sub_ratio", 0.0),
                        "cc7": int(trk.get("cc7", 100)),
                        "cc10": int(trk.get("cc10", 64)),
                        "cc11_sec": list(trk.get("cc11_sec") or ()),
                        "pb_sec": list(trk.get("pb_sec") or ()),
                    }
                )

        note_tracks = _apply_style_palette(note_tracks, style=style, tick_to_sec=tick_to_sec)

        # Ensure melodic tracks fit cleanly within the 15 standard melodic MIDI channels without collisions
        mel_only = [t for t in note_tracks if not t["is_drum"]]
        drm_only = [t for t in note_tracks if t["is_drum"]]
        while len(mel_only) > 15:
            smallest = min(mel_only, key=lambda x: len(x["pairs"]))
            mel_only.remove(smallest)
            target_t = max(mel_only, key=lambda x: len(x["pairs"]))
            target_t["pairs"].extend(smallest["pairs"])
            target_t["pairs"].sort(key=lambda x: (x[0], x[2]))
        note_tracks = mel_only + drm_only

        piano_pedal_ticks = [
            (sec_to_tick(t_s), int(cc), int(val))
            for t_s, cc, val in piano_pedals
        ]

        out_mid = mido.MidiFile(type=1, ticks_per_beat=TICKS_PER_BEAT)
        m_trk = mido.MidiTrack()
        meta_events: List[Tuple[int, mido.MetaMessage]] = [
            (0, mido.MetaMessage("marker", text=f"{BAR_OFFSET_MARKER}{bar_offset_s:.6f}", time=0))
        ]
        if grid.beats_per_bar:
            meta_events.append((0, mido.MetaMessage("time_signature", numerator=int(grid.beats_per_bar), denominator=4, time=0)))
        for tk, us in tempo_changes:
            meta_events.append((int(tk), mido.MetaMessage("set_tempo", tempo=int(us), time=0)))
        meta_events.sort(key=lambda x: x[0])
        pt = 0
        for tk, msg in meta_events:
            d = max(0, tk - pt)
            pt = tk
            m_trk.append(msg.copy(time=d))
        m_trk.append(mido.MetaMessage("end_of_track", time=0))
        out_mid.tracks.append(m_trk)

        mel_channels = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15]
        mel_i = 0
        can_split_piano_ch = len(mel_only) < len(mel_channels)
        total_notes = 0
        written_tracks = 0
        attached_pedals = False

        def _emit_track(
            name: str,
            ch: int,
            prog: int,
            is_drum: bool,
            pairs: List[Tuple[int, int, int, int]],
            cc7: int = 100,
            cc10: int = 64,
            cc11_sec: Optional[List[Tuple[float, int]]] = None,
            pedals_tk: Optional[List[Tuple[int, int, int]]] = None,
            pb_sec: Optional[List[Tuple[float, int]]] = None,
        ) -> None:
            nonlocal total_notes, written_tracks
            if not pairs:
                return
            trk = mido.MidiTrack()
            trk.append(mido.MetaMessage("track_name", name=name, time=0))
            if is_drum:
                if prog > 0:
                    trk.append(mido.Message("program_change", channel=9, program=prog & 0x7F, time=0))
            else:
                trk.append(mido.Message("program_change", channel=ch, program=prog & 0x7F, time=0))
            trk.append(mido.Message("control_change", channel=ch, control=7, value=max(1, min(127, int(cc7))), time=0))
            trk.append(mido.Message("control_change", channel=ch, control=10, value=max(0, min(127, int(cc10))), time=0))
            raw: List[Tuple[int, int, mido.Message]] = []
            if cc11_sec:
                for s_pt, c11_val in cc11_sec:
                    tk_c = sec_to_tick(float(s_pt))
                    raw.append((tk_c, 1, mido.Message("control_change", channel=ch, control=11, value=max(1, min(127, int(c11_val))), time=0)))
            if pb_sec and not is_drum:
                for pb_t, pb_val14 in pb_sec:
                    tk_pb = sec_to_tick(float(pb_t))
                    signed_pb = max(-8192, min(8191, int(pb_val14) - 8192))
                    raw.append((tk_pb, 1, mido.Message("pitchwheel", channel=ch, pitch=signed_pb, time=0)))
            if pedals_tk and not is_drum:
                for tk_p, cc_p, val_p in pedals_tk:
                    raw.append((max(0, tk_p), 1, mido.Message("control_change", channel=ch, control=cc_p & 0x7F, value=max(0, min(127, val_p)), time=0)))
            for ts, te, p, vel in pairs:
                total_notes += 1
                raw.append((ts, 2, mido.Message("note_on", channel=ch, note=p, velocity=vel, time=0)))
                raw.append((te, 0, mido.Message("note_off", channel=ch, note=p, velocity=0, time=0)))
            raw.sort(key=lambda x: (x[0], x[1]))
            pt_l = 0
            for t_abs, _o, msg in raw:
                d = max(0, t_abs - pt_l)
                pt_l = t_abs
                trk.append(msg.copy(time=d))
            trk.append(mido.MetaMessage("end_of_track", time=0))
            out_mid.tracks.append(trk)
            written_tracks += 1

        for t in note_tracks:
            cc7_t = int(t.get("cc7", 100))
            cc10_t = int(t.get("cc10", 64))
            cc11_t = t.get("cc11_sec") or []
            pb_t = t.get("pb_sec") or []
            if t["is_drum"]:
                _emit_track(t["name"] or "Drum Kit", 9, int(t.get("program", 0)), True, t["pairs"], cc7=cc7_t, cc10=64, cc11_sec=cc11_t)
                continue
            ch = mel_channels[mel_i % len(mel_channels)]
            mel_i += 1
            prog = t["program"]
            use_peds = None
            if prog <= 1 and piano_pedal_ticks and not attached_pedals:
                use_peds = piano_pedal_ticks
                attached_pedals = True
            if split_hands and prog <= 1:
                rh = [p for p in t["pairs"] if p[2] >= 60]
                lh = [p for p in t["pairs"] if p[2] < 60]
                if rh and lh:
                    if can_split_piano_ch:
                        ch_lh = mel_channels[mel_i % len(mel_channels)]
                        mel_i += 1
                    else:
                        ch_lh = ch
                    _emit_track(
                        "Piano Right Hand" if len(t["name"]) < 20 else f"{t['name']} (RH)",
                        ch, prog, False, rh, cc7=min(127, cc7_t + 4), cc10=cc10_t, cc11_sec=cc11_t, pedals_tk=use_peds,
                    )
                    _emit_track(
                        "Piano Left Hand" if len(t["name"]) < 20 else f"{t['name']} (LH)",
                        ch_lh, prog, False, lh, cc7=max(48, cc7_t - 6), cc10=cc10_t, cc11_sec=cc11_t,
                    )
                elif rh:
                    _emit_track(
                        "Piano Right Hand" if len(t["name"]) < 20 else f"{t['name']} (RH)",
                        ch, prog, False, rh, cc7=cc7_t, cc10=cc10_t, cc11_sec=cc11_t, pedals_tk=use_peds,
                    )
                elif lh:
                    _emit_track(
                        "Piano Left Hand" if len(t["name"]) < 20 else f"{t['name']} (LH)",
                        ch, prog, False, lh, cc7=cc7_t, cc10=cc10_t, cc11_sec=cc11_t, pedals_tk=use_peds,
                    )
            else:
                _emit_track(t["name"].title(), ch, prog, False, t["pairs"], cc7=cc7_t, cc10=cc10_t, cc11_sec=cc11_t, pedals_tk=use_peds, pb_sec=pb_t)

        out_abs = os.path.abspath(output_midi)
        os.makedirs(os.path.dirname(out_abs) or ".", exist_ok=True)
        buf = io.BytesIO()
        out_mid.save(file=buf)
        Path(out_abs).write_bytes(buf.getvalue())

    elapsed = time.perf_counter() - t0
    summary = {
        "type": "done",
        "progress": 1.0,
        "output_midi": os.path.abspath(output_midi),
        "notes": total_notes,
        "tracks": written_tracks,
        "bpm": bpm,
        "duration_sec": round(dur_sec, 2),
        "elapsed_sec": round(elapsed, 2),
        "device": f"{dev_lbl} • {used_sep}",
        "separator": used_sep,
        "peak_vram_mb": peak_vram_mb,
        "playability": bool(playability),
        "style": style,
        "vocals_mode": eff_vocals_mode,
        "drum_kit": drum_kit,
        "quality": eff_quality,
        "dereverb": dereverb_meta.get("applied", False),
        "ensemble": eff_ensemble,
        "pitch_bend": eff_pitch_bend,
        "mega_53_stems": len(mega_sub_stems),
        "model": (
            f"Studio-Mastering ({used_sep} + Dettato + MuScriptor)"
            if eff_quality == "mastering"
            else f"Studio-Ultra (BS-RoFormer + Dettato v2)"
        ),
    }
    if json_progress:
        print(json.dumps(summary), flush=True)
    else:
        print(
            f"Done in {elapsed:.2f}s via {summary['model']} ({used_sep}) on {dev_lbl}: "
            f"{total_notes} notes, {written_tracks} tracks, {bpm} BPM -> {summary['output_midi']}",
            flush=True,
        )
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="grandvirtuoso-studio-ultra",
        description="GrandVirtuoso Studio Ultra / Studio Mastering Audio-to-MIDI Worker",
    )
    parser.add_argument("input_audio")
    parser.add_argument("output_midi", nargs="?", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--style", choices=list(STYLE_CHOICES), default="auto")
    parser.add_argument("--playability", choices=["on", "off"], default="on")
    parser.add_argument("--clean", choices=["off", "balanced", "strict"], default="balanced")
    parser.add_argument("--split-hands", dest="split_hands", action="store_true", default=True)
    parser.add_argument("--no-split-hands", dest="split_hands", action="store_false")
    parser.add_argument("--include-vocals", action="store_true", default=False)
    parser.add_argument("--vocals-mode", choices=list(VOCALS_MODE_CHOICES), default="leads-only")
    parser.add_argument("--drum-kit", choices=list(DRUM_KIT_CHOICES), default="auto")
    parser.add_argument("--separator", choices=["auto", "bs_roformer", "mega_53", "htdemucs", "off"], default="auto")
    parser.add_argument("--ai-python", default=None)
    parser.add_argument("--mix-profile", choices=list(MIX_PROFILES), default="auto")
    parser.add_argument("--role-gains", default=None, help="Optional per-role dB/% adjustments e.g. 'guitar=+3,strings_pad=-4'")
    parser.add_argument("--quality", choices=["ultra", "mastering"], default="ultra")
    parser.add_argument("--dereverb", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--ensemble", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--pitch-bend", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--json-progress", action="store_true")
    args = parser.parse_args(argv)

    ens_arg = None if args.ensemble == "auto" else (args.ensemble == "on")
    pb_arg = None if args.pitch_bend == "auto" else (args.pitch_bend == "on")

    try:
        run_studio_hybrid(
            input_audio=args.input_audio,
            output_midi=args.output_midi,
            device=args.device,
            style=args.style,
            playability=(args.playability == "on"),
            clean_level=args.clean,
            split_hands=args.split_hands,
            include_vocals=args.include_vocals,
            vocals_mode=args.vocals_mode,
            drum_kit=args.drum_kit,
            separator=args.separator,
            ai_python=args.ai_python,
            mix_profile=args.mix_profile,
            role_gains=args.role_gains,
            quality=args.quality,
            dereverb=args.dereverb,
            ensemble=ens_arg,
            pitch_bend=pb_arg,
            json_progress=args.json_progress,
        )
        return 0
    except Exception as exc:
        if args.json_progress:
            print(json.dumps({"type": "error", "error": str(exc)}), flush=True)
        else:
            print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
