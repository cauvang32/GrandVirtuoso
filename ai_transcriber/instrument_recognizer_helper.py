"""Per-chunk hybrid instrument recognizer executed in ai_venv for MuScriptor 1.3B."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
import math
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional

import numpy as np
import scipy.signal as sps
import soundfile as sf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ai_transcriber.engines import transcribe_yourmt3_multi  # noqa: E402
from ai_transcriber.separator import (  # noqa: E402
    decode_audio_ffmpeg,
    rms_dbfs,
    separate_stems_htdemucs_6s,
)

CHUNK_SEC = 5.0
TARGET_SR = 16000
CHUNK_SAMPLES = int(round(CHUNK_SEC * TARGET_SR))


def map_gm_to_muscriptor_group(program: int, is_drum: bool) -> Optional[str]:
    """Map General MIDI (program, is_drum) onto canonical MT3_FULL_PLUS group names."""
    if is_drum:
        return "drums"
    p = int(program)
    if p in (0, 1, 3, 6, 7):
        return "acoustic_piano"
    if p in (2, 4, 5):
        return "electric_piano"
    if 8 <= p <= 15:
        return "chromatic_percussion"
    if 16 <= p <= 23:
        return "organ"
    if p in (24, 25):
        return "acoustic_guitar"
    if p in (26, 27, 28):
        return "clean_electric_guitar"
    if p in (29, 30, 31):
        return "distorted_electric_guitar"
    if p in (32, 35):
        return "acoustic_bass"
    if p in (33, 34, 36, 37, 38, 39):
        return "electric_bass"
    if p == 40:
        return "violin"
    if p == 41:
        return "viola"
    if p == 42:
        return "cello"
    if p == 43:
        return "contrabass"
    if p == 46:
        return "orchestral_harp"
    if p == 47:
        return "timpani"
    if p in (44, 45, 48, 49):
        return "string_ensemble"
    if p in (50, 51):
        return "synth_strings"
    if p in (52, 53, 54):
        return "voice"
    if p == 55:
        return "orchestra_hit"
    if p in (56, 59):
        return "trumpet"
    if p == 57:
        return "trombone"
    if p == 58:
        return "tuba"
    if p == 60:
        return "french_horn"
    if p in (61, 62, 63):
        return "brass_section"
    if p in (64, 65):
        return "soprano_and_alto_sax"
    if p == 66:
        return "tenor_sax"
    if p == 67:
        return "baritone_sax"
    if p == 68:
        return "oboe"
    if p == 69:
        return "english_horn"
    if p == 70:
        return "bassoon"
    if p == 71:
        return "clarinet"
    if 72 <= p <= 79:
        return "flutes"
    if 80 <= p <= 87:
        return "synth_lead"
    if 88 <= p <= 95:
        return "synth_pad"
    if p in (98, 100, 103):
        return "synth_lead"
    if 96 <= p <= 103:
        return "synth_pad"
    if p in (104, 105, 106):
        return "acoustic_guitar"
    if p == 107:
        return "orchestral_harp"
    if p == 108:
        return "chromatic_percussion"
    if p in (109, 111):
        return "oboe"
    if p == 110:
        return "violin"
    if 112 <= p <= 115:
        return "chromatic_percussion"
    if 116 <= p <= 119:
        return "timpani"
    return None


def _compute_chunk_acoustic_stats(wav: np.ndarray, sr: int, num_chunks: int) -> tuple[List[float], List[float]]:
    """Compute fast per-5s-chunk low-bass RMS (35..140 Hz) and broadband onset flux."""
    mono = wav.mean(axis=1).astype(np.float32) if wav.ndim > 1 else wav.astype(np.float32)
    chunk_samples = int(round(CHUNK_SEC * sr))
    n_fft = 2048
    hop = 512
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    b_lo = int(np.searchsorted(freqs, 35.0))
    b_hi = int(np.searchsorted(freqs, 140.0))
    p_lo = int(np.searchsorted(freqs, 60.0))
    p_hi = int(np.searchsorted(freqs, 6000.0))
    win = np.hanning(n_fft).astype(np.float32)

    bass_rms_list: List[float] = []
    flux_list: List[float] = []
    for k in range(num_chunks):
        seg = mono[k * chunk_samples : (k + 1) * chunk_samples]
        if seg.size < n_fft:
            seg = np.pad(seg, (0, n_fft - seg.size))
        n_frames = 1 + (seg.size - n_fft) // hop
        frames = np.lib.stride_tricks.sliding_window_view(seg, n_fft)[::hop][:n_frames]
        spec = np.abs(np.fft.rfft(frames * win[None, :], axis=1)) / (float(win.sum()) * 0.5)
        bass_e = float(np.sqrt(np.mean(spec[:, b_lo:b_hi] ** 2) + 1e-12))
        bass_db = round(20.0 * math.log10(max(1e-7, bass_e)), 2)
        hi_spec = spec[:, p_lo:p_hi]
        if hi_spec.shape[0] > 1:
            diff = np.maximum(0.0, hi_spec[1:] - hi_spec[:-1])
            flux = round(float(np.percentile(np.mean(diff, axis=1), 90)), 5)
        else:
            flux = 0.0
        bass_rms_list.append(bass_db)
        flux_list.append(flux)
    return bass_rms_list, flux_list


def _resample_audio(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample 1D/2D audio cleanly via polyphase filtering."""
    arr = wav.astype(np.float32)
    if src_sr == dst_sr:
        return np.clip(arr, -1.0, 1.0)
    g = math.gcd(int(src_sr), int(dst_sr))
    up, dn = int(dst_sr) // g, int(src_sr) // g
    if arr.ndim == 1:
        return np.clip(sps.resample_poly(arr, up, dn).astype(np.float32), -1.0, 1.0)
    cols = [sps.resample_poly(arr[:, c], up, dn).astype(np.float32) for c in range(arr.shape[1])]
    return np.clip(np.stack(cols, axis=1), -1.0, 1.0)


def _to_mono_16k(wav: np.ndarray, src_sr: int) -> np.ndarray:
    mono = wav.mean(axis=1).astype(np.float32) if wav.ndim > 1 else wav.astype(np.float32)
    return _resample_audio(mono, src_sr, TARGET_SR)


def _chunk_rms_list(mono: np.ndarray, num_chunks: int) -> List[float]:
    return [round(rms_dbfs(mono[k * CHUNK_SAMPLES : (k + 1) * CHUNK_SAMPLES]), 2) for k in range(num_chunks)]


def _compute_guitar_distorted_chunks(guitar_mono: np.ndarray, num_chunks: int) -> List[bool]:
    """Detect whether active guitar chunks have distorted spectral crunch vs clean timbre."""
    n_fft = 2048
    hop = 512
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(TARGET_SR))
    all_lo, all_hi = int(np.searchsorted(freqs, 120.0)), int(np.searchsorted(freqs, 5500.0))
    hi_lo, hi_hi = int(np.searchsorted(freqs, 1400.0)), int(np.searchsorted(freqs, 5500.0))
    fl_lo, fl_hi = int(np.searchsorted(freqs, 500.0)), int(np.searchsorted(freqs, 4500.0))
    win = np.hanning(n_fft).astype(np.float32)

    out: List[bool] = []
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
        geom = float(np.exp(np.mean(np.log(band))))
        arith = float(np.mean(band))
        flatness = geom / max(1e-7, arith)
        out.append(bool((hi_ratio >= 0.38 and flatness >= 0.16) or hi_ratio >= 0.48))
    return out


def analyze_instruments(
    input_audio: str,
    output_json: str,
    device: str = "auto",
    stem_dir: Optional[str] = None,
) -> dict:
    """Detect per-5s-chunk active instruments & physical HTDemucs_6s stem evidence."""
    wav_44k, sr_44k = decode_audio_ffmpeg(input_audio, target_sr=44100)
    wav_16k = _resample_audio(wav_44k, sr_44k, TARGET_SR)
    mix_mono = wav_16k.mean(axis=1).astype(np.float32) if wav_16k.ndim > 1 else wav_16k.astype(np.float32)
    duration_sec = float(mix_mono.shape[0]) / float(TARGET_SR)
    num_chunks = max(1, int(math.ceil(duration_sec / CHUNK_SEC)))

    mix_chunk_rms = _chunk_rms_list(mix_mono, num_chunks)
    stem_chunk_rms: Dict[str, List[float]] = {}
    piano_absent_chunks: List[bool] = [False] * num_chunks
    guitar_distorted_chunks: List[bool] = [False] * num_chunks
    stem_wav_paths: Dict[str, str] = {}

    try:
        demucs_stems = separate_stems_htdemucs_6s(wav_44k, sr_44k, device=device, shifts=1)
        target_len = mix_mono.shape[0]
        if stem_dir:
            os.makedirs(stem_dir, exist_ok=True)
        for s_name in ("drums", "bass", "guitar", "piano", "other", "vocals"):
            if s_name not in demucs_stems:
                continue
            s_arr, s_sr = demucs_stems[s_name]
            s_mono = _to_mono_16k(s_arr, s_sr)
            if s_mono.shape[0] < target_len:
                s_mono = np.pad(s_mono, (0, target_len - s_mono.shape[0]))
            else:
                s_mono = s_mono[:target_len]
            stem_chunk_rms[s_name] = _chunk_rms_list(s_mono, num_chunks)
            if s_name == "guitar":
                guitar_distorted_chunks = _compute_guitar_distorted_chunks(s_mono, num_chunks)
            if stem_dir and s_name in ("drums", "bass", "guitar"):
                out_wav = os.path.join(stem_dir, f"{s_name}.wav")
                sf.write(out_wav, s_mono, TARGET_SR, subtype="PCM_16")
                stem_wav_paths[s_name] = out_wav
        del demucs_stems

        if all(k in stem_chunk_rms for k in ("drums", "bass", "guitar", "piano", "other")):
            d_ck = stem_chunk_rms["drums"]
            b_ck = stem_chunk_rms["bass"]
            g_ck = stem_chunk_rms["guitar"]
            p_ck = stem_chunk_rms["piano"]
            o_ck = stem_chunk_rms["other"]
            piano_absent_chunks = []
            for k in range(num_chunks):
                piano_rel = p_ck[k] - mix_chunk_rms[k]
                other_active = max(d_ck[k], b_ck[k], g_ck[k], o_ck[k]) >= mix_chunk_rms[k] - 12.0
                piano_absent = bool(
                    other_active and (piano_rel < -15.5 or (p_ck[k] < -44.0 and mix_chunk_rms[k] > -30.0))
                )
                piano_absent_chunks.append(piano_absent)
    except Exception as exc:
        print(f"Warning: HTDemucs_6s energy scan skipped ({exc})", file=sys.stderr, flush=True)
    finally:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    del wav_44k
    stems = transcribe_yourmt3_multi(wav_16k, TARGET_SR, device=device)

    chunk_counts: List[Dict[str, int]] = [defaultdict(int) for _ in range(num_chunks)]
    chunk_durs: List[Dict[str, float]] = [defaultdict(float) for _ in range(num_chunks)]
    song_counts: Dict[str, int] = defaultdict(int)

    for stem in stems:
        group = map_gm_to_muscriptor_group(stem.program, stem.is_drum)
        if not group:
            continue
        for note in stem.notes:
            s = float(note.start)
            e = max(s + 0.02, float(note.end))
            c0 = max(0, min(num_chunks - 1, int(math.floor(s / CHUNK_SEC))))
            c1 = max(c0, min(num_chunks - 1, int(math.floor(max(s, e - 1e-4) / CHUNK_SEC))))
            song_counts[group] += 1
            chunk_counts[c0][group] += 1
            for ck in range(c0, c1 + 1):
                cs = ck * CHUNK_SEC
                ce = cs + CHUNK_SEC
                overlap = max(0.0, min(e, ce) - max(s, cs))
                if overlap > 0.0:
                    chunk_durs[ck][group] += overlap

    min_song_notes = 6 if duration_sec >= 25.0 else 2
    valid_insts = {inst for inst, cnt in song_counts.items() if cnt >= min_song_notes}
    filtered_song_counts = {inst: int(cnt) for inst, cnt in sorted(song_counts.items()) if inst in valid_insts}

    raw_active: List[Dict[str, float]] = [dict() for _ in range(num_chunks)]
    for k in range(num_chunks):
        for inst in valid_insts:
            cnt = chunk_counts[k].get(inst, 0)
            dur = chunk_durs[k].get(inst, 0.0)
            in_prev = k > 0 and chunk_counts[k - 1].get(inst, 0) >= 1
            in_next = k + 1 < num_chunks and chunk_counts[k + 1].get(inst, 0) >= 1
            if cnt >= 2 or dur >= 0.45 or (cnt >= 1 and in_prev and in_next):
                raw_active[k][inst] = float(cnt) + dur

    # Smooth 1-chunk look-ahead/behind when adjacent chunk has strong activity (>=4 notes)
    smoothed_active: List[Dict[str, float]] = [dict(d) for d in raw_active]
    for k in range(num_chunks):
        for inst in valid_insts:
            if inst in smoothed_active[k]:
                continue
            prev_strong = k > 0 and chunk_counts[k - 1].get(inst, 0) >= 4
            next_strong = k + 1 < num_chunks and chunk_counts[k + 1].get(inst, 0) >= 4
            if prev_strong or next_strong:
                adj_score = 0.5 * (
                    chunk_counts[k - 1].get(inst, 0) if k > 0 else 0
                ) + 0.5 * (
                    chunk_counts[k + 1].get(inst, 0) if k + 1 < num_chunks else 0
                )
                if adj_score > 0.0:
                    smoothed_active[k][inst] = float(adj_score)

    chunk_prompts: List[List[str]] = []
    for k in range(num_chunks):
        ranked = sorted(smoothed_active[k].items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        chunk_prompts.append([inst for inst, _score in ranked])

    out_chunk_counts: List[Dict[str, int]] = []
    for k in range(num_chunks):
        out_chunk_counts.append({inst: int(cnt) for inst, cnt in sorted(chunk_counts[k].items()) if inst in valid_insts and cnt > 0})

    bass_rms_db, onset_flux = _compute_chunk_acoustic_stats(mix_mono, TARGET_SR, num_chunks)

    payload = {
        "duration_sec": round(duration_sec, 3),
        "num_chunks": num_chunks,
        "song_counts": filtered_song_counts,
        "chunk_counts": out_chunk_counts,
        "chunk_prompts": chunk_prompts,
        "chunk_bass_rms_db": bass_rms_db,
        "chunk_onset_flux": onset_flux,
        "mix_chunk_rms": mix_chunk_rms,
        "stem_chunk_rms": stem_chunk_rms,
        "piano_absent_chunks": piano_absent_chunks,
        "guitar_distorted_chunks": guitar_distorted_chunks,
        "stem_wav_paths": stem_wav_paths,
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_json)) or ".", exist_ok=True)
    Path(output_json).write_text(json.dumps(payload), encoding="utf-8")
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Hybrid per-chunk instrument recognizer (HTDemucs_6s + YourMT3+)")
    parser.add_argument("input_audio")
    parser.add_argument("output_json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--stem-dir", default=None)
    args = parser.parse_args(argv)
    try:
        analyze_instruments(args.input_audio, args.output_json, device=args.device, stem_dir=args.stem_dir)
        return 0
    except Exception as exc:
        print(f"Instrument recognizer error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
