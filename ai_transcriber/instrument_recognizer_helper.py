"""Per-chunk hybrid instrument recognizer executed in ai_venv for MuScriptor 1.3B."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys
from typing import Dict, List, Optional

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ai_transcriber.engines import transcribe_yourmt3_multi  # noqa: E402
from ai_transcriber.separator import decode_audio_ffmpeg  # noqa: E402

CHUNK_SEC = 5.0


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


def analyze_instruments(input_audio: str, output_json: str, device: str = "auto") -> dict:
    """Detect per-5s-chunk active instruments on full mix via YourMT3+ and acoustic stats."""
    wav, sr = decode_audio_ffmpeg(input_audio, target_sr=16000)
    duration_sec = float(wav.shape[0]) / float(max(1, sr))
    num_chunks = max(1, int(math.ceil(duration_sec / CHUNK_SEC)))

    stems = transcribe_yourmt3_multi(wav, sr, device=device)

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
        ranked = sorted(smoothed_active[k].items(), key=lambda kv: (-kv[1], kv[0]))[:6]
        chunk_prompts.append([inst for inst, _score in ranked])

    out_chunk_counts: List[Dict[str, int]] = []
    for k in range(num_chunks):
        out_chunk_counts.append({inst: int(cnt) for inst, cnt in sorted(chunk_counts[k].items()) if inst in valid_insts and cnt > 0})

    bass_rms_db, onset_flux = _compute_chunk_acoustic_stats(wav, sr, num_chunks)

    payload = {
        "duration_sec": round(duration_sec, 3),
        "num_chunks": num_chunks,
        "song_counts": filtered_song_counts,
        "chunk_counts": out_chunk_counts,
        "chunk_prompts": chunk_prompts,
        "chunk_bass_rms_db": bass_rms_db,
        "chunk_onset_flux": onset_flux,
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_json)) or ".", exist_ok=True)
    Path(output_json).write_text(json.dumps(payload), encoding="utf-8")
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Hybrid per-chunk instrument recognizer (YourMT3+)")
    parser.add_argument("input_audio")
    parser.add_argument("output_json")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    try:
        analyze_instruments(args.input_audio, args.output_json, device=args.device)
        return 0
    except Exception as exc:
        print(f"Instrument recognizer error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
