"""Neural Beat & Downbeat Tracking (CPJKU Beat This! Transformer) + MIDI Beat Grid."""

from __future__ import annotations

import bisect
import math
import os
import statistics
import tempfile
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from ai_transcriber.gpu_info import clear_accelerator_cache, resolve_compute_profile
from ai_transcriber.separator import decode_audio_ffmpeg


@dataclass
class BeatGrid:
    beat_times: List[float]
    downbeat_times: List[float]
    time_sig_num: int
    time_sig_den: int
    avg_bpm: float
    source: str

    def sec_to_beat(self, sec: float) -> float:
        """Convert absolute seconds into continuous beat units (0.0 = Bar 1 Beat 1)."""
        bt = self.beat_times
        if not bt:
            return max(0.0, sec * (self.avg_bpm / 60.0))
        if len(bt) == 1:
            return max(0.0, (sec - bt[0]) * (self.avg_bpm / 60.0))

        if sec <= bt[0]:
            dt = max(0.15, bt[1] - bt[0])
            return max(0.0, (sec - bt[0]) / dt)
        if sec >= bt[-1]:
            dt = max(0.15, bt[-1] - bt[-2])
            return float(len(bt) - 1) + (sec - bt[-1]) / dt

        idx = bisect.bisect_right(bt, sec) - 1
        idx = max(0, min(len(bt) - 2, idx))
        t0 = bt[idx]
        t1 = bt[idx + 1]
        frac = (sec - t0) / max(1e-4, t1 - t0)
        return float(idx) + frac


def _pad_grid_to_start(
    beats: List[float],
    downbeats: List[float],
    time_sig_num: int,
    first_note_sec: float = 0.0,
) -> List[float]:
    """Ensure beat 0.0 sits at a clean downbeat at or before first_note_sec."""
    if not beats:
        return []
    beats = sorted(beats)
    if downbeats:
        db0 = min(downbeats)
        # Snap start to first downbeat
        start_idx = min(range(len(beats)), key=lambda i: abs(beats[i] - db0))
        beats = beats[start_idx:]

    if len(beats) >= 2:
        med_dt = statistics.median(
            max(0.2, beats[i + 1] - beats[i]) for i in range(min(32, len(beats) - 1))
        )
    else:
        med_dt = 0.5

    # Prepend full bars if notes occur before beats[0]
    while beats[0] > max(0.0, first_note_sec + 0.05):
        new_bar = [beats[0] - med_dt * (time_sig_num - k) for k in range(time_sig_num)]
        # Stop if prepending goes too far negative
        if new_bar[0] < -med_dt * time_sig_num:
            break
        beats = new_bar + beats
    return beats


def track_beats_cuda(
    audio_path: str,
    device: str = "auto",
    first_note_sec: float = 0.0,
    preferred_time_sig: Optional[Tuple[int, int]] = None,
) -> BeatGrid:
    """Run CPJKU Beat This! ISMIR 2024 Transformer on best available GPU / Integrated GPU / CPU."""
    from beat_this.inference import Audio2Beats

    profile = resolve_compute_profile(device)
    use_dev = profile["torch_device"]
    audio_stereo, sr = decode_audio_ffmpeg(audio_path, target_sr=22050)
    mono = np.ascontiguousarray(0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1]), dtype=np.float32)

    used_cpu_fallback = profile["is_cpu"]
    a2b = None
    try:
        a2b = Audio2Beats(checkpoint_path="final0", device=use_dev)
        beats_arr, downbeats_arr = a2b(mono, sr)
    except Exception:
        if use_dev != "cpu":
            del a2b
            clear_accelerator_cache(profile["backend"])
            used_cpu_fallback = True
            a2b = Audio2Beats(checkpoint_path="final0", device="cpu")
            beats_arr, downbeats_arr = a2b(mono, sr)
        else:
            raise

    beats = [float(x) for x in beats_arr]
    downbeats = [float(x) for x in downbeats_arr]

    # Free accelerator memory
    del a2b
    clear_accelerator_cache(profile["backend"])

    if len(beats) < 2:
        pref_num = preferred_time_sig[0] if (preferred_time_sig and preferred_time_sig[0] in (2, 3, 4)) else 4
        # Fallback uniform grid at 120 BPM
        dur = max(4.0, float(len(mono)) / float(sr))
        n_b = int(math.ceil(dur * 2.0)) + 4
        return BeatGrid(
            beat_times=[i * 0.5 for i in range(n_b)],
            downbeat_times=[i * 0.5 * pref_num for i in range((n_b // pref_num) + 1)],
            time_sig_num=pref_num,
            time_sig_den=4,
            avg_bpm=120.0,
            source="Fallback Grid",
        )

    # Infer meter cleanly: never flip 4/4 into 2/4 just because Beat This! marks half-bar downbeats
    counts: List[int] = []
    if len(downbeats) >= 3:
        for k in range(len(downbeats) - 1):
            c = sum(1 for b in beats if downbeats[k] - 0.08 <= b < downbeats[k + 1] - 0.08)
            if 2 <= c <= 6:
                counts.append(c)

    med_c = int(round(statistics.median(counts))) if counts else 4
    if preferred_time_sig and preferred_time_sig[0] in (2, 3, 4):
        ts_num = int(preferred_time_sig[0])
    else:
        ts_num = 4
        if len(counts) >= 3 and (sum(1 for c in counts if c == 3) / float(len(counts))) >= 0.70:
            ts_num = 3

    if ts_num == 4 and med_c == 2 and len(downbeats) >= 4:
        # Downsample half-bar downbeats so barlines align to true 4-beat measures
        downbeats = downbeats[::2]

    intervals = [beats[i + 1] - beats[i] for i in range(len(beats) - 1) if 0.2 <= (beats[i + 1] - beats[i]) <= 1.5]
    avg_dt = statistics.median(intervals) if intervals else 0.5
    avg_bpm = round(60.0 / avg_dt, 1)
    while avg_bpm < 60.0:
        avg_bpm *= 2.0
    while avg_bpm > 180.0:
        avg_bpm *= 0.5

    padded_beats = _pad_grid_to_start(beats, downbeats, ts_num, first_note_sec=first_note_sec)
    src = f"Beat This! ({'CPU' if used_cpu_fallback else profile['display_label']})"
    return BeatGrid(
        beat_times=padded_beats,
        downbeat_times=downbeats,
        time_sig_num=ts_num,
        time_sig_den=4,
        avg_bpm=round(avg_bpm, 1),
        source=src,
    )


def _is_midi_click_aligned(parsed_midi) -> bool:
    """Heuristic: returns True if MIDI notes already align tightly to its internal bar_times."""
    if not parsed_midi.notes or len(parsed_midi.bar_times) < 4:
        return False
    bt = [b[0] for b in parsed_midi.bar_times]
    sample = parsed_midi.notes[:200]
    aligned = 0
    for n in sample:
        idx = bisect.bisect_right(bt, n.start) - 1
        idx = max(0, min(len(bt) - 2, idx))
        dt = max(1e-4, bt[idx + 1] - bt[idx])
        frac = (n.start - bt[idx]) / dt
        # Distance to nearest 1/16th beat
        dist_16th = abs(frac * 4.0 - round(frac * 4.0))
        if dist_16th < 0.18:
            aligned += 1
    return (aligned / len(sample)) >= 0.72


def build_beat_grid(
    parsed_midi,
    audio_path: Optional[str] = None,
    use_gpu_beats: bool = True,
    device: str = "auto",
) -> BeatGrid:
    """Select best BeatGrid: Beat This! on audio (or rendered MIDI if unaligned), else MIDI tempo grid."""
    first_note_sec = min((n.start for n in parsed_midi.notes), default=0.0)
    pref_ts = parsed_midi.time_sig if getattr(parsed_midi, "has_explicit_time_sig", False) else None

    if audio_path and os.path.isfile(audio_path) and use_gpu_beats:
        return track_beats_cuda(audio_path, device=device, first_note_sec=first_note_sec, preferred_time_sig=pref_ts)

    # Check if MIDI itself is rubato/unaligned (e.g. from AI transcription without --audio)
    if use_gpu_beats and not _is_midi_click_aligned(parsed_midi):
        try:
            from grandvirtuoso.engine_bridge import EngineBridge, discover_soundfonts

            p_sfs, gm_sfs = discover_soundfonts()
            if p_sfs:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tmp_wav = tf.name
                eng = EngineBridge()
                try:
                    eng.load_soundfonts(gm_sfs[0][1] if gm_sfs else "", p_sfs[0][1])
                    eng.load_events(parsed_midi.events, parsed_midi.duration_sec)
                    eng.export_audio(tmp_wav, "wav24")
                finally:
                    eng.destroy()
                try:
                    return track_beats_cuda(tmp_wav, device=device, first_note_sec=first_note_sec, preferred_time_sig=pref_ts)
                finally:
                    if os.path.exists(tmp_wav):
                        os.remove(tmp_wav)
        except Exception:
            pass

    # Exact MIDI Tempo & Time Signature grid
    ts_num, ts_den = parsed_midi.time_sig
    if ts_num not in (2, 3, 4, 6):
        ts_num = 4
    bt = [b[0] for b in parsed_midi.bar_times]
    db = [b[0] for b in parsed_midi.bar_times if b[1]]
    if len(bt) < 2:
        bpm = max(40.0, min(220.0, float(parsed_midi.initial_bpm)))
        step = 60.0 / bpm
        n_b = int(math.ceil(max(4.0, parsed_midi.duration_sec) / step)) + 4
        bt = [i * step for i in range(n_b)]
        db = [i * step * ts_num for i in range((n_b // ts_num) + 1)]
    return BeatGrid(
        beat_times=bt,
        downbeat_times=db,
        time_sig_num=ts_num,
        time_sig_den=4 if ts_den != 8 else 4,
        avg_bpm=float(parsed_midi.initial_bpm),
        source="MIDI Tempo Grid",
    )
