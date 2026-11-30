"""Musical post-processing: ghost-note cleanup, hand splitting, BPM detection, and SMF writer."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import mido
import numpy as np


@dataclass
class NoteEvent:
    start: float
    end: float
    pitch: int
    velocity: int


@dataclass
class PedalEvent:
    time: float
    cc: int     # 64 = sustain, 67 = soft
    value: int  # 0..127


@dataclass
class StemTranscription:
    name: str
    program: int
    channel: int
    notes: List[NoteEvent] = field(default_factory=list)
    pedals: List[PedalEvent] = field(default_factory=list)
    is_piano: bool = False


def clean_notes(notes: List[NoteEvent], clean_level: str = "balanced") -> List[NoteEvent]:
    """Filter ghost artifacts, harmonic overtone bleed, micro-glitches, and overlaps."""
    if not notes:
        return []

    valid = [
        NoteEvent(
            start=max(0.0, float(n.start)),
            end=max(float(n.start) + 0.015, float(n.end)),
            pitch=max(0, min(127, int(n.pitch))),
            velocity=max(1, min(127, int(n.velocity))),
        )
        for n in notes
        if 21 <= int(n.pitch) <= 108 and float(n.end) > float(n.start) + 0.010
    ]
    valid.sort(key=lambda n: (n.start, n.pitch))

    if clean_level == "off":
        return valid

    min_dur = 0.032 if clean_level == "balanced" else 0.045
    min_vel = 16 if clean_level == "balanced" else 24
    oct_margin = 26 if clean_level == "balanced" else 22
    oct_max_vel = 34 if clean_level == "balanced" else 42
    oct_max_dur = 0.13 if clean_level == "balanced" else 0.17

    filtered = [n for n in valid if (n.end - n.start) >= min_dur and n.velocity >= min_vel]

    # Deduplicate rapid accidental re-triggers of the same pitch within 30ms
    deduped: List[NoteEvent] = []
    last_by_pitch: Dict[int, int] = {}
    for n in filtered:
        prev_idx = last_by_pitch.get(n.pitch)
        if prev_idx is not None:
            prev = deduped[prev_idx]
            if (n.start - prev.start) < 0.030:
                if n.velocity > prev.velocity:
                    deduped[prev_idx] = n
                continue
        last_by_pitch[n.pitch] = len(deduped)
        deduped.append(n)

    # Suppress quiet octave (+12 st) harmonic ghost bleed
    final_notes: List[NoteEvent] = []
    for i, n in enumerate(deduped):
        is_ghost = False
        if n.velocity <= oct_max_vel and (n.end - n.start) <= oct_max_dur:
            # Look backward & forward slightly around n.start
            for j in range(max(0, i - 12), min(len(deduped), i + 12)):
                if i == j:
                    continue
                other = deduped[j]
                if abs(other.start - n.start) > 0.022:
                    continue
                if other.pitch == n.pitch - 12 and other.velocity >= n.velocity + oct_margin:
                    is_ghost = True
                    break
        if not is_ghost:
            final_notes.append(n)

    # Clamp same-pitch overlaps cleanly
    last_idx_p: Dict[int, int] = {}
    for i, n in enumerate(final_notes):
        pi = last_idx_p.get(n.pitch)
        if pi is not None:
            prev = final_notes[pi]
            if prev.end > n.start - 0.008:
                prev.end = max(prev.start + 0.015, n.start - 0.008)
        last_idx_p[n.pitch] = i

    return final_notes


def split_piano_hands(notes: List[NoteEvent]) -> Tuple[List[NoteEvent], List[NoteEvent]]:
    """Split solo piano notes dynamically into (Right Hand, Left Hand)."""
    if not notes:
        return [], []

    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    rh: List[NoteEvent] = []
    lh: List[NoteEvent] = []

    rh_centroid = 68.0  # G#4
    lh_centroid = 49.0  # C#3

    # Cluster notes in 35ms windows
    clusters: List[List[NoteEvent]] = []
    cur: List[NoteEvent] = []
    t0 = -1.0
    for n in ordered:
        if not cur or (n.start - t0) <= 0.035:
            if not cur:
                t0 = n.start
            cur.append(n)
        else:
            clusters.append(cur)
            cur = [n]
            t0 = n.start
    if cur:
        clusters.append(cur)

    for cl in clusters:
        cl.sort(key=lambda n: n.pitch)
        if len(cl) >= 2 and (cl[-1].pitch - cl[0].pitch) > 12:
            # Find largest pitch gap near middle register to split hands cleanly
            best_split = 1
            best_score = -1e9
            for k in range(1, len(cl)):
                gap = cl[k].pitch - cl[k - 1].pitch
                mid = 0.5 * (cl[k].pitch + cl[k - 1].pitch)
                score = gap - 0.25 * abs(mid - 60.0)
                if score > best_score:
                    best_score = score
                    best_split = k
            l_part = cl[:best_split]
            r_part = cl[best_split:]
            lh.extend(l_part)
            rh.extend(r_part)
            lh_centroid = 0.7 * lh_centroid + 0.3 * (sum(x.pitch for x in l_part) / len(l_part))
            rh_centroid = 0.7 * rh_centroid + 0.3 * (sum(x.pitch for x in r_part) / len(r_part))
        else:
            mean_p = sum(x.pitch for x in cl) / len(cl)
            # Bias slightly toward Middle C=60 boundary + hand centroids
            d_r = abs(mean_p - rh_centroid) + (6.0 if mean_p < 56 else 0.0)
            d_l = abs(mean_p - lh_centroid) + (6.0 if mean_p > 64 else 0.0)
            if d_r <= d_l:
                rh.extend(cl)
                rh_centroid = 0.8 * rh_centroid + 0.2 * mean_p
            else:
                lh.extend(cl)
                lh_centroid = 0.8 * lh_centroid + 0.2 * mean_p

    return rh, lh


def estimate_bpm(audio_mono: np.ndarray, sr: int) -> float:
    """Estimate musical BPM folded into 65..175 range."""
    try:
        import librosa

        tempo, _ = librosa.beat.beat_track(y=audio_mono, sr=sr)
        if isinstance(tempo, np.ndarray):
            bpm = float(tempo.flat[0]) if tempo.size > 0 else 120.0
        else:
            bpm = float(tempo)
        if not math.isfinite(bpm) or bpm <= 10.0:
            return 120.0
        while bpm < 65.0:
            bpm *= 2.0
        while bpm > 175.0:
            bpm *= 0.5
        return round(bpm, 1)
    except Exception:
        return 120.0


def _build_track(
    name: str,
    channel: int,
    program: int,
    notes: List[NoteEvent],
    pedals: List[PedalEvent],
    tempo_us: int,
    ticks_per_beat: int,
) -> mido.MidiTrack:
    trk = mido.MidiTrack()
    trk.append(mido.MetaMessage("track_name", name=name, time=0))
    trk.append(mido.Message("program_change", channel=channel, program=program, time=0))

    raw_msgs: List[Tuple[int, int, mido.Message]] = []  # (tick, order, msg)

    def sec_to_tick(sec: float) -> int:
        return max(0, int(round(mido.second2tick(max(0.0, sec), ticks_per_beat, tempo_us))))

    for p in pedals:
        t = sec_to_tick(p.time)
        raw_msgs.append((t, 1, mido.Message("control_change", channel=channel, control=p.cc, value=p.value, time=0)))

    for n in notes:
        ts = sec_to_tick(n.start)
        te = max(ts + 1, sec_to_tick(n.end))
        raw_msgs.append((ts, 2, mido.Message("note_on", channel=channel, note=n.pitch, velocity=n.velocity, time=0)))
        raw_msgs.append((te, 0, mido.Message("note_off", channel=channel, note=n.pitch, velocity=0, time=0)))

    raw_msgs.sort(key=lambda x: (x[0], x[1]))
    prev_tick = 0
    for tick, _ord, msg in raw_msgs:
        delta = max(0, tick - prev_tick)
        prev_tick = tick
        trk.append(msg.copy(time=delta))

    trk.append(mido.MetaMessage("end_of_track", time=0))
    return trk


def write_midi_file(
    out_path: str,
    stems: List[StemTranscription],
    bpm: float = 120.0,
    split_hands: bool = True,
) -> int:
    """Write cleaned StemTranscriptions to a Standard MIDI File (Format 1, 480 PPQ). Returns note count."""
    ticks_per_beat = 480
    tempo_us = mido.bpm2tempo(max(30.0, min(260.0, bpm)))

    mid = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)

    # Meta tempo track
    meta_trk = mido.MidiTrack()
    meta_trk.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    meta_trk.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    meta_trk.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_trk)

    total_notes = 0
    for st in stems:
        if not st.notes:
            continue
        total_notes += len(st.notes)
        if st.is_piano and split_hands:
            rh, lh = split_piano_hands(st.notes)
            if rh:
                mid.tracks.append(
                    _build_track("Piano Right Hand", st.channel, st.program, rh, st.pedals, tempo_us, ticks_per_beat)
                )
            if lh:
                # Avoid duplicate pedals if RH already holds them; keep CC64 on LH only if RH was empty
                lh_pedals = [] if rh else st.pedals
                mid.tracks.append(
                    _build_track("Piano Left Hand", st.channel, st.program, lh, lh_pedals, tempo_us, ticks_per_beat)
                )
        else:
            mid.tracks.append(
                _build_track(st.name, st.channel, st.program, st.notes, st.pedals, tempo_us, ticks_per_beat)
            )

    mid.save(out_path)
    return total_notes
