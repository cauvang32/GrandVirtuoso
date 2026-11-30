"""Virtuoso Human Pianist Engine: organic chord roll, voicing, phrase dynamics, legato, and smart auto-pedal."""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .midi_parser import MidiEvent, MidiNote, ParsedMidi


@dataclass
class HumanizeConfig:
    enabled: bool = True
    amount: float = 0.65          # 0.0 .. 1.0 overall timing & dynamic nuance
    melody_voicing: float = 0.70  # 0.0 .. 1.0 top-voice prominence vs inner harmony
    auto_pedal_mode: str = "auto" # "auto", "always", "off"
    legato_amount: float = 0.50   # 0.0 .. 1.0 natural key overlap


def _clamp_vel(v: float) -> int:
    return max(1, min(127, int(round(v))))


def _is_piano_program(prog: int) -> bool:
    return 0 <= prog <= 5


def humanize_midi_events(
    parsed: ParsedMidi,
    cfg: HumanizeConfig,
    force_piano: bool = False,
) -> List[MidiEvent]:
    """Transform parsed MIDI events into expressive, non-mechanical performance events."""
    if not cfg.enabled:
        return list(parsed.events)

    # Deterministic seed per song so playback & export match identically
    seed_bytes = hashlib.sha256(parsed.filepath.encode("utf-8", errors="ignore")).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "little"))

    amt = max(0.0, min(1.0, cfg.amount))
    voicing = max(0.0, min(1.0, cfg.melody_voicing))
    legato = max(0.0, min(1.0, cfg.legato_amount))

    # Map track -> program to distinguish piano tracks from orchestral/drum tracks
    track_progs: Dict[int, int] = {t.index: t.program for t in parsed.tracks}
    track_channels: Dict[int, int] = {t.index: t.channel for t in parsed.tracks}

    # Count original CC64 sustain pedal events
    orig_cc64_count = sum(
        1 for ev in parsed.events if (ev.status & 0xF0) == 0xB0 and ev.d1 == 64
    )
    use_auto_pedal = (
        cfg.auto_pedal_mode == "always"
        or (cfg.auto_pedal_mode == "auto" and orig_cc64_count < 4)
    )

    # 1. Keep all non-note events (optionally stripping sparse/absent CC64 if auto-pedal replaces it)
    out_events: List[MidiEvent] = []
    for ev in parsed.events:
        st = ev.status & 0xF0
        if st in (0x80, 0x90):
            continue
        if st == 0xB0 and ev.d1 == 64 and use_auto_pedal:
            continue
        out_events.append(MidiEvent(ev.time_sec, ev.track, ev.status, ev.d1, ev.d2))

    notes = parsed.notes
    if not notes:
        out_events.sort(key=lambda e: e.time_sec)
        return out_events

    # Detect flat/quantized velocity MIDIs (common in Synthesia tutorials & basic transcriptions)
    melodic_vels = [n.velocity for n in notes if n.channel != 9]
    flat_velocity = False
    if melodic_vels:
        uniq = len(set(melodic_vels))
        mean_v = sum(melodic_vels) / len(melodic_vels)
        std_v = math.sqrt(sum((v - mean_v) ** 2 for v in melodic_vels) / len(melodic_vels))
        if uniq <= 6 or std_v < 7.0:
            flat_velocity = True

    # Precompute next note start per (channel, pitch) so legato extension never overlaps a re-strike
    pitch_notes: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, n in enumerate(notes):
        pitch_notes[(n.channel, n.pitch)].append(idx)

    next_start_for_idx: Dict[int, float] = {}
    for _key, idxs in pitch_notes.items():
        for k in range(len(idxs) - 1):
            next_start_for_idx[idxs[k]] = notes[idxs[k + 1]].start

    # Group non-drum notes into near-simultaneous chord clusters (18ms window) per track
    by_track: Dict[int, List[Tuple[int, MidiNote]]] = defaultdict(list)
    for idx, n in enumerate(notes):
        by_track[n.track].append((idx, n))

    # Downbeat times for subtle metric emphasis
    bar_starts = [bt for bt, is_bar in parsed.bar_times if is_bar]
    import bisect

    def near_bar_boost(t: float) -> float:
        if not bar_starts:
            return 0.0
        pos = bisect.bisect_left(bar_starts, t)
        d = 99.0
        if pos < len(bar_starts):
            d = min(d, abs(bar_starts[pos] - t))
        if pos > 0:
            d = min(d, abs(t - bar_starts[pos - 1]))
        if d < 0.045:
            return 4.5
        return 0.0

    # Store per-note adjustments
    adj_start: Dict[int, float] = {}
    adj_end: Dict[int, float] = {}
    adj_vel: Dict[int, int] = {}

    last_hit_same_pitch: Dict[Tuple[int, int], Tuple[float, int]] = {}
    piano_note_timeline: List[Tuple[float, float, int, int]] = []  # (start, end, pitch, channel)

    for trk_idx, items in by_track.items():
        ch_guess = track_channels.get(trk_idx, items[0][1].channel)
        prog = track_progs.get(trk_idx, 0)
        is_drum = (ch_guess == 9) and not force_piano
        is_piano = (not is_drum) and (force_piano or _is_piano_program(prog))

        # Cluster into chords within 0.018s
        clusters: List[List[Tuple[int, MidiNote]]] = []
        cur_cluster: List[Tuple[int, MidiNote]] = []
        cluster_t = -1.0
        for idx, n in items:
            if not cur_cluster or (n.start - cluster_t) <= 0.018:
                if not cur_cluster:
                    cluster_t = n.start
                cur_cluster.append((idx, n))
            else:
                clusters.append(cur_cluster)
                cur_cluster = [(idx, n)]
                cluster_t = n.start
        if cur_cluster:
            clusters.append(cur_cluster)

        for cluster in clusters:
            # Sort ascending by pitch
            cluster.sort(key=lambda pair: pair[1].pitch)
            m = len(cluster)

            # Organic phrase arch (~9s period) + gentle metric pulse
            t_ref = cluster[0][1].start
            phrase_wave = math.sin(2.0 * math.pi * t_ref / 9.2 + 0.4) * 9.5 + math.sin(2.0 * math.pi * t_ref / 23.0) * 5.0
            bar_boost = near_bar_boost(t_ref)

            for pos_in_chord, (idx, n) in enumerate(cluster):
                if is_drum:
                    # Subtle micro-timing & anti-machine-gun on drums only
                    dt = rng.gauss(0.0, 0.0018 * amt)
                    dv = rng.gauss(0.0, 2.5 * amt)
                    s = max(0.0, n.start + dt)
                    e = max(s + 0.02, n.end + dt)
                    adj_start[idx] = s
                    adj_end[idx] = e
                    adj_vel[idx] = _clamp_vel(n.velocity + dv)
                    continue

                # Timing micro-humanization
                if m >= 2 and is_piano:
                    # Slight natural pianist roll (top note crisp, inner notes gently staggered)
                    if pos_in_chord == m - 1:
                        dt = rng.gauss(0.0, 0.0020 * amt)
                    elif pos_in_chord == 0:
                        dt = rng.uniform(-0.002, 0.003) * amt
                    else:
                        dt = (0.0025 + 0.0032 * (m - 1 - pos_in_chord)) * amt + rng.uniform(0.0, 0.0025 * amt)
                else:
                    dt = rng.gauss(0.0, 0.0032 * amt)

                s = max(0.0, n.start + dt)

                # Velocity expression
                v = float(n.velocity)
                if flat_velocity:
                    # Compress excessive 110+ robotic hits down into musical mezzo-forte center, then shape
                    v = 68.0 + (v - 75.0) * 0.45 + phrase_wave * (0.45 + 0.55 * amt) + bar_boost * amt
                else:
                    v += phrase_wave * (0.25 * amt) + bar_boost * (0.35 * amt)

                # Melody voicing inside polyphonic chords
                if m >= 2:
                    if pos_in_chord == m - 1:
                        v += 8.5 * voicing
                    elif pos_in_chord == 0:
                        v += 2.0 * voicing
                    else:
                        v -= (7.0 + 1.5 * min(3, m - 2)) * voicing

                # Anti-machine-gun for rapid repeated same-pitch notes
                prev = last_hit_same_pitch.get((n.channel, n.pitch))
                if prev is not None and (s - prev[0]) < 0.35:
                    step_sign = -1.0 if prev[1] > 0 else 1.0
                    v += step_sign * (3.5 * amt)
                    flip = 1 if prev[1] <= 0 else -1
                else:
                    flip = 1
                last_hit_same_pitch[(n.channel, n.pitch)] = (s, flip)

                # Subtle organic finger variance
                v += rng.gauss(0.0, 2.4 * amt)
                vel_final = _clamp_vel(v)

                # Legato key overlap (clamped safely before next strike of same key)
                raw_dur = max(0.025, n.end - n.start)
                extra_legato = (0.015 + 0.028 * legato) if (is_piano or raw_dur >= 0.12) else 0.008 * legato
                e = s + raw_dur + extra_legato
                nxt = next_start_for_idx.get(idx)
                if nxt is not None:
                    e = min(e, max(s + 0.02, nxt - 0.011))

                adj_start[idx] = s
                adj_end[idx] = e
                adj_vel[idx] = vel_final

                if is_piano:
                    piano_note_timeline.append((s, e, n.pitch, n.channel))

    # Emit humanized Note On / Note Off events
    for idx, n in enumerate(notes):
        s = adj_start.get(idx, n.start)
        e = adj_end.get(idx, n.end)
        v = adj_vel.get(idx, n.velocity)
        ch = n.channel & 0x0F
        out_events.append(MidiEvent(s, n.track, 0x90 | ch, n.pitch, v))
        out_events.append(MidiEvent(e, n.track, 0x80 | ch, n.pitch, 0))

    # 2. Smart Harmonic Auto-Sustain Pedal for Piano channels
    if use_auto_pedal and piano_note_timeline:
        piano_note_timeline.sort(key=lambda x: (x[0], x[2]))
        piano_channels = sorted({x[3] & 0x0F for x in piano_note_timeline})

        # Group piano notes into harmonic slices (~140ms) to detect bass/harmony changes
        slices: List[Tuple[float, int]] = []  # (time, lowest_pitch)
        cur_t = piano_note_timeline[0][0]
        cur_low = piano_note_timeline[0][2]
        for s, _e, p, _ch in piano_note_timeline[1:]:
            if s - cur_t <= 0.14:
                if p < cur_low:
                    cur_low = p
            else:
                slices.append((cur_t, cur_low))
                cur_t = s
                cur_low = p
        slices.append((cur_t, cur_low))

        first_t = slices[0][0]
        for ch in piano_channels:
            out_events.append(MidiEvent(max(0.0, first_t), -1, 0xB0 | ch, 64, 127))

        last_pedal_t = first_t
        last_bass = slices[0][1]
        for st_t, low_p in slices[1:]:
            elapsed = st_t - last_pedal_t
            bass_changed = abs(low_p - last_bass) >= 2 and elapsed >= 0.42
            too_long = elapsed >= 2.25
            if bass_changed or too_long:
                # Syncopated pianist re-pedal: lift cleanly then re-depress
                lift_t = max(0.0, st_t + 0.004)
                down_t = lift_t + 0.046
                for ch in piano_channels:
                    out_events.append(MidiEvent(lift_t, -1, 0xB0 | ch, 64, 0))
                    out_events.append(MidiEvent(down_t, -1, 0xB0 | ch, 64, 127))
                last_pedal_t = down_t
                last_bass = low_p

        end_t = max(x[1] for x in piano_note_timeline) + 0.08
        for ch in piano_channels:
            out_events.append(MidiEvent(end_t, -1, 0xB0 | ch, 64, 0))

    # Sort cleanly: Note-off before CC before Note-on at identical timestamps
    def sort_key(ev: MidiEvent) -> Tuple[float, int]:
        st = ev.status & 0xF0
        if st == 0x80 or (st == 0x90 and ev.d2 == 0):
            p = 0
        elif st in (0xC0, 0xB0, 0xE0):
            p = 1
        else:
            p = 2
        return (ev.time_sec, p)

    out_events.sort(key=sort_key)
    return out_events
