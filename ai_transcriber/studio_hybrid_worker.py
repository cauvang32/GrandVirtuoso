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
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.signal as sps
import soundfile as sf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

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
    _emit,
    _find_ai_python,
    _resolve_device_and_dtype,
    _run_stem_separation,
)

CHUNK_SEC = 5.0
TARGET_SR = 16000
CHUNK_SAMPLES = int(round(CHUNK_SEC * TARGET_SR))
TICKS_PER_BEAT = 480


def _resample_mono(arr: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    mono = arr.mean(axis=1).astype(np.float32) if arr.ndim > 1 else arr.astype(np.float32)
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
    """Window-normalized STFT harmonic energy evaluator at 16 kHz for ownership filtering & velocity."""

    def __init__(self, mono_16k: np.ndarray):
        import torch

        t = torch.from_numpy(mono_16k).float()
        self.n_fft = 2048
        self.hop = 256
        win = torch.hann_window(self.n_fft)
        win_norm = max(1.0, float(win.sum().item()) * 0.5)
        if t.numel() >= self.n_fft:
            stft = torch.stft(t, n_fft=self.n_fft, hop_length=self.hop, window=win, return_complex=True)
            self.mag = torch.abs(stft).numpy() / win_norm
        else:
            self.mag = np.ones((self.n_fft // 2 + 1, 1), dtype=np.float32) * 1e-5
        self.n_bins, self.n_frames = self.mag.shape
        self.hz_per_bin = float(TARGET_SR) / float(self.n_fft)
        self.fps = float(TARGET_SR) / float(self.hop)

    def db(self, pitch: int, start_sec: float, dur_sec: float = 0.085) -> float:
        f0 = max(0, min(self.n_frames - 1, int(round(start_sec * self.fps))))
        f1 = max(f0 + 1, min(self.n_frames, int(math.ceil((start_sec + min(0.14, max(0.05, dur_sec))) * self.fps))))
        f0_hz = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        tot = 0.0
        for mult, w in ((1.0, 1.0), (2.0, 0.65), (3.0, 0.35)):
            hz = f0_hz * mult
            if hz >= 0.48 * TARGET_SR:
                continue
            kb = int(round(hz / self.hz_per_bin))
            b0 = max(1, min(self.n_bins - 1, kb - 1))
            b1 = max(b0 + 1, min(self.n_bins, kb + 2))
            tot += w * float(np.mean(np.max(self.mag[b0:b1, f0:f1], axis=0)))
        return 20.0 * math.log10(max(1e-7, tot))

    def perceptual_db(self, pitch: int, start_sec: float, dur_sec: float = 0.09) -> float:
        return perceptual_note_db(self.mag, TARGET_SR, self.n_fft, self.hop, pitch, start_sec, dur_sec)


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


def _remap_other_track(name: str, prog: int, notes: np.ndarray) -> Tuple[int, str]:
    """Prevent Dettato's grouper inside the residual `other` stem from mislabeling synths/winds as Piano/Bass/Guitar."""
    p = int(prog)
    if p <= 7 or (24 <= p <= 39):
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
            return 48, "String Ensemble"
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
    separator: str = "auto",
    ai_python: Optional[str] = None,
    mix_profile: str = "auto",
    role_gains: Optional[str] = None,
    json_progress: bool = False,
) -> dict:
    t0 = time.perf_counter()
    if not output_midi:
        stem = os.path.splitext(input_audio)[0]
        output_midi = f"{stem}_StudioUltra.mid"

    import mido
    import torch
    from dettato import Dettato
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
        mix_16k = _resample_mono(mix_arr, sr_m, TARGET_SR)
        dur_sec = float(mix_16k.shape[0]) / float(TARGET_SR)
        num_chunks = max(1, int(math.ceil(dur_sec / CHUNK_SEC)))
        mix_ck = _chunk_rms(mix_16k, num_chunks)
        del mix_arr

        # Stage 1: 6-Stem Source Separation (BS-RoFormer-SW primary, HTDemucs_6s fallback)
        used_sep = "off"
        stem_mono_16k: Dict[str, np.ndarray] = {}
        drums_44k_path = mix_44k
        sep_dir = os.path.join(tmpd, "sep")

        if separator in ("auto", "bs_roformer"):
            _emit(json_progress, 0.08, "Separating 6 isolated stems via BS-RoFormer-SW...")
            bs_paths = _separate_6stems_bs_roformer(mix_44k, sep_dir, dev_str)
            if bs_paths and {"drums", "bass", "other"}.issubset(bs_paths.keys()):
                used_sep = "bs_roformer_6s"
                for sk in ("drums", "bass", "guitar", "piano", "other", "vocals"):
                    p = bs_paths.get(sk)
                    if p and os.path.isfile(p):
                        if sk == "drums":
                            drums_44k_path = p
                        s_arr, s_sr = sf.read(p, dtype="float32")
                        s_m = _resample_mono(s_arr, s_sr, TARGET_SR)
                        if s_m.shape[0] < mix_16k.shape[0]:
                            s_m = np.pad(s_m, (0, mix_16k.shape[0] - s_m.shape[0]))
                        else:
                            s_m = s_m[: mix_16k.shape[0]]
                        stem_mono_16k[sk] = s_m

        if used_sep == "off" and separator in ("auto", "htdemucs") and _find_ai_python(ai_python):
            _emit(json_progress, 0.10, "Separating 6 isolated stems via HTDemucs_6s fallback...")
            man = _run_stem_separation(mix_44k, sep_dir, device=device, ai_python=ai_python, mode="6stem")
            if man and man.get("stems"):
                used_sep = "htdemucs_6s"
                for sk, meta in man["stems"].items():
                    sp = meta.get("path", "")
                    if sp and os.path.isfile(sp):
                        s_arr, s_sr = sf.read(sp, dtype="float32")
                        s_m = _resample_mono(s_arr, s_sr, TARGET_SR)
                        if s_m.shape[0] < mix_16k.shape[0]:
                            s_m = np.pad(s_m, (0, mix_16k.shape[0] - s_m.shape[0]))
                        else:
                            s_m = s_m[: mix_16k.shape[0]]
                        stem_mono_16k[sk] = s_m

        # Beat This! grid detection cleanly on original 16 kHz mix
        _emit(json_progress, 0.28, "Detecting Beat This! tempo & bar-line grid...")
        mix_tensor = load_audio(mix_44k, target_sr=TARGET_SR)
        beat_grid = None
        try:
            beat_grid = detect_grid(mix_tensor, TARGET_SR)
        except (BeatDetectionError, OSError, ImportError, RuntimeError) as exc:
            print(f"Warning: {exc}; falling back to placeholder tempo", file=sys.stderr)

        if used_sep == "off":
            # Full-mix Dettato fallback when no separator available
            _emit(json_progress, 0.35, "Transcribing full mix via Dettato v2 (zero-separator mode)...")
            model = Dettato.from_pretrained(dettato_dev)
            res = model.transcribe(mix_44k)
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

            _emit(json_progress, 0.34, "Loading Dettato v2 (Full-Mix Pitched + Repairer + Drums)...")
            model = Dettato.from_pretrained(dettato_dev)
            drum_pairs: List[Tuple[float, float, int, int]] = []
            mix_notes_raw: List[Tuple[float, float, int, int, str, int]] = []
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

            try:
                # Stage 2A: 44.1 kHz Drum Kit (use BS-RoFormer drums stem on vocal-heavy tracks, else clean full mix)
                if max((d_ck[k] - mix_ck[k] for k in range(num_chunks)), default=-120.0) >= -16.0 and max(d_ck) >= -36.0:
                    vocal_heavy = sum(1 for k in range(num_chunks) if v_ck[k] >= mix_ck[k] - 10.0) >= max(1, num_chunks // 3)
                    use_drum_path = drums_44k_path if (vocal_heavy and drums_44k_path != mix_44k) else mix_44k
                    _emit(
                        json_progress,
                        0.40,
                        f"Transcribing Drum Kit (44.1 kHz {'BS-RoFormer drums stem' if use_drum_path == drums_44k_path else 'full mix'})...",
                    )
                    d_arr, d_sr = sf.read(use_drum_path, dtype="float32")
                    d_mono44 = d_arr.mean(axis=1).astype(np.float32) if d_arr.ndim > 1 else d_arr.astype(np.float32)
                    if d_sr != 44100:
                        d_mono44 = _resample_mono(d_mono44, d_sr, 44100)
                    for h in model.drums.transcribe(d_mono44):
                        on = float(h["onset"])
                        off = max(on + 0.04, float(h["offset"]))
                        ck = max(0, min(num_chunks - 1, int(on // CHUNK_SEC)))
                        if d_ck[ck] < mix_ck[ck] - 20.0 or d_ck[ck] < -44.0:
                            continue
                        vel = max(1, min(127, int(round(float(h["velocity"]) * 127.0))))
                        if vel < 14:
                            continue
                        drum_pairs.append((on, off, int(h["pitch"]), vel))

                # Stage 2B: Full-Mix Pitched Note Engine (preserves max chroma & uncorrupted mix harmonics)
                _emit(json_progress, 0.50, "Transcribing clean full-mix harmony & melody via Dettato v2...")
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
                if (
                    "bass" in stem_mono_16k
                    and max((b_ck[k] - mix_ck[k] for k in range(num_chunks)), default=-120.0) >= -16.0
                    and max(b_ck) >= -36.0
                ):
                    _emit(json_progress, 0.64, "Running Surgical Bass Booster (BS-RoFormer bass stem)...")
                    bass_boost_raw = _dettato_transcribe_stem_raw(model, stem_mono_16k["bass"], dettato_dev)

                # Stage 2D: Surgical Guitar Booster on isolated BS-RoFormer guitar stem
                if (
                    "guitar" in stem_mono_16k
                    and max((g_ck[k] - mix_ck[k] for k in range(num_chunks)), default=-120.0) >= -17.0
                    and max(g_ck) >= -38.0
                ):
                    _emit(json_progress, 0.74, "Running Climax-Guitar Booster (BS-RoFormer guitar stem)...")
                    guitar_boost_raw = _dettato_transcribe_stem_raw(model, stem_mono_16k["guitar"], dettato_dev)
            finally:
                del model
                gc.collect()
                if torch.cuda.is_available():
                    peak_vram_mb = max(peak_vram_mb, round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1))
                    torch.cuda.empty_cache()

        # Stage 3: Per-Note BS-RoFormer Harmonic Ownership Router + Booster Merge + Calibrated Velocity
        _emit(json_progress, 0.84, "Routing every note via BS-RoFormer 6-stem harmonic ownership...")
        all_stem_keys = ("vocals", "bass", "guitar", "piano", "other")
        analyzers: Dict[str, _HarmonicAnalyzer] = {
            sk: _HarmonicAnalyzer(stem_mono_16k[sk]) for sk in all_stem_keys if sk in stem_mono_16k
        }
        mix_analyzer = _HarmonicAnalyzer(mix_16k)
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
                    if e_mix < -55.0:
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
                    owned_tracks.append(
                        {
                            "name": trk["name"],
                            "program": int(trk["program"]),
                            "is_drum": False,
                            "origin": "mix",
                            "pairs_db": kept_pairs,
                            "bass_sub_ratio": bass_sub_ratio,
                        }
                    )
        else:
            if drum_pairs:
                owned_tracks.append(
                    {
                        "name": "Drum Kit",
                        "program": 0,
                        "is_drum": True,
                        "origin": "drums",
                        "pairs_sec": drum_pairs,
                        "pairs_db": [(on, off, p, float(v), v) for on, off, p, v in drum_pairs],
                    }
                )

            g_spec = {
                "distorted": (29, "Distorted Electric Guitar"),
                "clean": (26, "Clean Electric Guitar"),
                "acoustic": (24, "Acoustic Guitar"),
            }
            # Buckets keyed by (origin, prog_or_bucket, name_or_tag); `other` notes keep raw grouper key for _remap_other_track
            stem_buckets: Dict[Tuple[str, int, str], List[Tuple[float, float, int, float, int]]] = defaultdict(list)
            other_raw_buckets: Dict[Tuple[int, str], List[Tuple[float, float, int, float, int]]] = defaultdict(list)
            novelty_by_pitch: Dict[int, List[float]] = defaultdict(list)

            def _has_near_pitch(pitch: int, on: float, tol: float = 0.085) -> bool:
                for prev_on in novelty_by_pitch.get(pitch, ()):
                    if abs(prev_on - on) <= tol:
                        return True
                return False

            # Stage 3A: Route every Dettato full-mix melodic note to the physical stem owning its pitch + time
            for on, off, pitch, raw_v, g_name, g_prog in mix_notes_raw:
                dur = max(0.015, off - on)
                if dur < min_dur_sec:
                    continue
                e_mix = mix_analyzer.db(pitch, on, dur)
                if e_mix < -56.0:
                    continue
                ck = max(0, min(num_chunks - 1, int(on // CHUNK_SEC)))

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

                # Lead Vocal gate (only triggers when isolated vocal stem decisively beats all accompaniment stems)
                max_accomp = max(
                    e_bass if bass_active else -120.0,
                    e_gtr if gtr_active else -120.0,
                    e_pno if pno_active else -120.0,
                    e_oth if oth_active else -120.0,
                )
                if voc_active and 48 <= pitch <= 93 and e_voc >= -46.0 and e_voc >= max_accomp + 3.5:
                    if include_vocals:
                        cal_db = 0.65 * analyzers["vocals"].perceptual_db(pitch, on, dur) + 0.35 * mix_analyzer.perceptual_db(pitch, on, dur)
                        mel_dbs.append(cal_db)
                        stem_buckets[("vocals", 53, "Lead Vocals")].append((on, on + dur, pitch, cal_db, raw_v))
                        novelty_by_pitch[pitch].append(on)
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
                if not scores and e_mix >= -50.0:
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
                e_win = {"bass": e_bass, "guitar": e_gtr, "piano": e_pno, "other": e_oth}[winner]
                if e_win < -56.0 and e_mix < -51.0:
                    continue

                p_win = analyzers[winner].perceptual_db(pitch, on, dur) if winner in analyzers else e_win
                p_mix = mix_analyzer.perceptual_db(pitch, on, dur)
                cal_db = 0.65 * p_win + 0.35 * p_mix
                mel_dbs.append(cal_db)
                novelty_by_pitch[pitch].append(on)

                if winner == "bass":
                    stem_buckets[("bass", 33, "Electric Bass")].append((on, on + dur, pitch, cal_db, raw_v))
                elif winner == "guitar":
                    gp, gn = g_spec[guitar_timbres[ck]]
                    stem_buckets[("guitar", gp, gn)].append((on, on + dur, pitch, cal_db, raw_v))
                elif winner == "piano":
                    stem_buckets[("piano", 0, "Acoustic Piano")].append((on, on + dur, pitch, cal_db, raw_v))
                else:
                    other_raw_buckets[(g_prog, g_name)].append((on, on + dur, pitch, cal_db, raw_v))

            # Stage 3B: Merge novelty-checked Surgical Bass Booster notes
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
                if _has_near_pitch(pitch, on, tol=0.090):
                    continue
                e_bass = analyzers["bass"].db(pitch, on, dur)
                e_mix = mix_analyzer.db(pitch, on, dur)
                if e_bass < -48.0 or e_mix < -54.0:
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
                stem_buckets[("bass", 33, "Electric Bass")].append((on, on + dur, pitch, cal_db, 90))
                novelty_by_pitch[pitch].append(on)

            # Stage 3C: Merge novelty-checked Climax-Guitar Booster notes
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
                if _has_near_pitch(pitch, on, tol=0.085):
                    continue
                e_gtr = analyzers["guitar"].db(pitch, on, dur)
                e_mix = mix_analyzer.db(pitch, on, dur)
                if e_gtr < -48.0 or e_mix < -54.0:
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
                novelty_by_pitch[pitch].append(on)

            # Fold tiny minor guitar sub-buckets (<15 notes) into the dominant guitar timbre cleanly
            gtr_keys = [k for k in stem_buckets if k[0] == "guitar"]
            if len(gtr_keys) > 1:
                dom_gk = max(gtr_keys, key=lambda k: len(stem_buckets[k]))
                for gk in gtr_keys:
                    if gk != dom_gk and len(stem_buckets[gk]) < 15:
                        stem_buckets[dom_gk].extend(stem_buckets.pop(gk))

            # Remap residual `other` groups so synths/strings inside `other` aren't mislabeled as Piano/Guitar/Bass
            for (raw_prog, raw_name), pairs_db in other_raw_buckets.items():
                if not pairs_db:
                    continue
                arr_o = np.asarray([(o, e, p, rv) for (o, e, p, _db, rv) in pairs_db], dtype=np.float64)
                prog_o, name_o = _remap_other_track(raw_name.replace("_", " ").title(), raw_prog, arr_o)
                stem_buckets[("other", prog_o, name_o)].extend(pairs_db)

            for (origin, prog_b, name_b), pairs_db in stem_buckets.items():
                if not pairs_db:
                    continue
                pairs_db.sort(key=lambda x: (x[0], x[2]))
                bass_sub_ratio = (
                    sum(1 for _on, _off, p, _db, _rv in pairs_db if p < 28) / float(max(1, len(pairs_db)))
                    if (32 <= prog_b <= 39)
                    else 0.0
                )
                owned_tracks.append(
                    {
                        "name": name_b,
                        "program": int(prog_b),
                        "is_drum": False,
                        "origin": origin,
                        "pairs_db": pairs_db,
                        "bass_sub_ratio": bass_sub_ratio,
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
        for trk in owned_tracks:
            trk["pairs_sec"] = [
                (on, off, p, vel)
                for (on, off, p, _dbv, _rv), vel in zip(trk["pairs_sec_db"], trk["calibrated_vels"])
            ]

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
                        "cc11_sec": list(trk.get("cc11_sec") or ()),
                    }
                )

        note_tracks = _apply_style_palette(note_tracks, style=style, tick_to_sec=tick_to_sec)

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
        total_notes = 0
        written_tracks = 0

        def _emit_track(
            name: str,
            ch: int,
            prog: int,
            is_drum: bool,
            pairs: List[Tuple[int, int, int, int]],
            cc7: int = 100,
            cc11_sec: Optional[List[Tuple[float, int]]] = None,
        ) -> None:
            nonlocal total_notes, written_tracks
            if not pairs:
                return
            trk = mido.MidiTrack()
            trk.append(mido.MetaMessage("track_name", name=name, time=0))
            if not is_drum:
                trk.append(mido.Message("program_change", channel=ch, program=prog & 0x7F, time=0))
            trk.append(mido.Message("control_change", channel=ch, control=7, value=max(1, min(127, int(cc7))), time=0))
            raw: List[Tuple[int, int, mido.Message]] = []
            if cc11_sec:
                for s_pt, c11_val in cc11_sec:
                    tk_c = sec_to_tick(float(s_pt))
                    raw.append((tk_c, 1, mido.Message("control_change", channel=ch, control=11, value=max(1, min(127, int(c11_val))), time=0)))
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
            cc11_t = t.get("cc11_sec") or []
            if t["is_drum"]:
                _emit_track("Drum Kit", 9, 0, True, t["pairs"], cc7=cc7_t, cc11_sec=cc11_t)
                continue
            ch = mel_channels[mel_i % len(mel_channels)]
            mel_i += 1
            prog = t["program"]
            if split_hands and prog <= 1:
                rh = [p for p in t["pairs"] if p[2] >= 60]
                lh = [p for p in t["pairs"] if p[2] < 60]
                if rh and lh:
                    ch_lh = mel_channels[mel_i % len(mel_channels)]
                    mel_i += 1
                    _emit_track(
                        "Piano Right Hand" if len(t["name"]) < 20 else f"{t['name']} (RH)",
                        ch, prog, False, rh, cc7=min(127, cc7_t + 4), cc11_sec=cc11_t,
                    )
                    _emit_track(
                        "Piano Left Hand" if len(t["name"]) < 20 else f"{t['name']} (LH)",
                        ch_lh, prog, False, lh, cc7=max(48, cc7_t - 6), cc11_sec=cc11_t,
                    )
                elif rh:
                    _emit_track(
                        "Piano Right Hand" if len(t["name"]) < 20 else f"{t['name']} (RH)",
                        ch, prog, False, rh, cc7=cc7_t, cc11_sec=cc11_t,
                    )
                elif lh:
                    _emit_track(
                        "Piano Left Hand" if len(t["name"]) < 20 else f"{t['name']} (LH)",
                        ch, prog, False, lh, cc7=cc7_t, cc11_sec=cc11_t,
                    )
            else:
                _emit_track(t["name"].title(), ch, prog, False, t["pairs"], cc7=cc7_t, cc11_sec=cc11_t)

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
        "model": "Studio-Ultra (BS-RoFormer + Dettato v2)",
    }
    if json_progress:
        print(json.dumps(summary), flush=True)
    else:
        print(
            f"Done in {elapsed:.2f}s via Studio Ultra ({used_sep}) on {dev_lbl}: "
            f"{total_notes} notes, {written_tracks} tracks, {bpm} BPM -> {summary['output_midi']}",
            flush=True,
        )
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="grandvirtuoso-studio-ultra",
        description="GrandVirtuoso Studio Ultra (BS-RoFormer-SW 6-Stem + Dettato v2) Audio-to-MIDI Worker",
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
    parser.add_argument("--separator", choices=["auto", "bs_roformer", "htdemucs", "off"], default="auto")
    parser.add_argument("--ai-python", default=None)
    parser.add_argument("--mix-profile", choices=list(MIX_PROFILES), default="auto")
    parser.add_argument("--role-gains", default=None, help="Optional per-role dB/% adjustments e.g. 'guitar=+3,strings_pad=-4'")
    parser.add_argument("--json-progress", action="store_true")
    args = parser.parse_args(argv)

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
            separator=args.separator,
            ai_python=args.ai_python,
            mix_profile=args.mix_profile,
            role_gains=args.role_gains,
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
