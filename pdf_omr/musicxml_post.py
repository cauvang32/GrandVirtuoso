"""Bar-Locked Precision MusicXML to Standard MIDI File Converter."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import mido

_DYNAMIC_VELOCITIES: Dict[str, int] = {
    "pppp": 24,
    "ppp": 32,
    "pp": 44,
    "p": 56,
    "mp": 68,
    "mf": 80,
    "f": 94,
    "ff": 108,
    "fff": 120,
    "ffff": 126,
    "sfz": 112,
    "fp": 98,
    "rfz": 108,
}

_SHARPS_TO_MAJOR_KEY: Dict[int, str] = {
    -7: "Cb",
    -6: "Gb",
    -5: "Db",
    -4: "Ab",
    -3: "Eb",
    -2: "Bb",
    -1: "F",
    0: "C",
    1: "G",
    2: "D",
    3: "A",
    4: "E",
    5: "B",
    6: "F#",
    7: "C#",
}

_INST_KEYWORD_TO_GM: Tuple[Tuple[str, int], ...] = (
    ("electric piano", 4),
    ("rhodes", 4),
    ("harpsichord", 6),
    ("organ", 19),
    ("nylon", 24),
    ("acoustic guitar", 25),
    ("electric guitar", 27),
    ("guitar", 24),
    ("bass", 33),
    ("violin", 40),
    ("viola", 41),
    ("cello", 42),
    ("contrabass", 43),
    ("harp", 46),
    ("timpani", 47),
    ("strings", 48),
    ("choir", 52),
    ("voice", 53),
    ("soprano", 53),
    ("alto", 53),
    ("tenor", 53),
    ("trumpet", 56),
    ("trombone", 57),
    ("tuba", 58),
    ("horn", 60),
    ("brass", 61),
    ("sax", 65),
    ("oboe", 68),
    ("bassoon", 70),
    ("clarinet", 71),
    ("piccolo", 72),
    ("flute", 73),
    ("synth", 81),
    ("piano", 0),
)


@dataclass
class _ExtractedNote:
    start_ql: float
    end_ql: float
    pitch: int
    velocity: int


def _instrument_name_to_gm(name: str) -> Optional[int]:
    low = (name or "").strip().lower()
    if not low:
        return None
    for kw, prog in _INST_KEYWORD_TO_GM:
        if kw in low:
            return prog
    return None


def _flatten_staves(score) -> List[Tuple[str, int, List]]:
    """Extract individual ordered staves as (label, gm_program, list_of_measures)."""
    from music21 import clef, instrument, layout, stream

    raw_staves: List[Tuple[str, int, List, float]] = []

    parts = list(score.parts)
    if not parts:
        ms = list(score.getElementsByClass(stream.Measure))
        raw_staves.append(("Grand Piano", 0, ms if ms else [score], 60.0))
    else:
        for idx, part in enumerate(parts):
            sub_staves = list(part.getElementsByClass(stream.PartStaff))
            if not sub_staves:
                sub_staves = [part]
            inst_obj = part.getInstrument(returnDefault=False)
            inst_name = (
                (inst_obj.instrumentName or "") if isinstance(inst_obj, instrument.Instrument) else ""
            ) or (getattr(part, "partName", "") or "")
            gm_hint = _instrument_name_to_gm(inst_name)

            for s_idx, st in enumerate(sub_staves):
                ms = list(st.getElementsByClass(stream.Measure))
                if not ms:
                    ms = [st]
                # Estimate pitch centroid / initial clef for RH vs LH disambiguation
                pitches = [
                    p.midi
                    for n in st.recurse().notes
                    for p in (n.pitches if hasattr(n, "pitches") else [n.pitch])
                ]
                centroid = sum(pitches) / len(pitches) if pitches else (66.0 if s_idx == 0 else 48.0)
                first_clef = st.recurse().getElementsByClass(clef.Clef).first()
                if isinstance(first_clef, clef.BassClef) and gm_hint is None and not pitches:
                    centroid = 48.0
                label = inst_name.strip() or f"Staff {len(raw_staves) + 1}"
                prog = 0 if gm_hint is None else gm_hint
                raw_staves.append((label, prog, ms, centroid))

    # Auto-detect Piano Grand Staff (common for HOMR OMR two-staff piano exports)
    has_piano_group = any(isinstance(g, layout.StaffGroup) for g in score.recurse())
    if len(raw_staves) == 2:
        p0_unknown_or_piano = raw_staves[0][1] == 0
        p1_unknown_or_piano = raw_staves[1][1] == 0
        if (p0_unknown_or_piano and p1_unknown_or_piano) or has_piano_group:
            ordered_idx = sorted([0, 1], key=lambda k: raw_staves[k][3], reverse=True)
            out: List[Tuple[str, int, List]] = []
            for rank, k in enumerate(ordered_idx):
                name = "Piano Right Hand" if rank == 0 else "Piano Left Hand"
                out.append((name, 0, raw_staves[k][2]))
            return out

    return [(lbl, prog, ms) for lbl, prog, ms, _ in raw_staves]


def _extract_global_meta(score, bpm_override: Optional[float]) -> Tuple[float, Tuple[int, int], int]:
    """Return (bpm, (num, den), key_sharps)."""
    from music21 import key, meter, tempo

    bpm = 100.0
    mm = score.recurse().getElementsByClass(tempo.MetronomeMark).first()
    if mm is not None:
        try:
            qbpm = mm.getQuarterBPM()
            if qbpm is not None and 20.0 <= float(qbpm) <= 280.0:
                bpm = float(qbpm)
        except Exception:
            pass
    if bpm_override is not None and bpm_override > 0:
        bpm = float(bpm_override)
    bpm = round(max(30.0, min(260.0, bpm)), 1)

    ts_pair = (4, 4)
    ts = score.recurse().getElementsByClass(meter.TimeSignature).first()
    if ts is not None and ts.numerator and ts.denominator:
        ts_pair = (int(ts.numerator), int(ts.denominator))

    key_sharps = 0
    ks = score.recurse().getElementsByClass(key.KeySignature).first()
    if ks is not None:
        key_sharps = max(-7, min(7, int(ks.sharps)))

    return bpm, ts_pair, key_sharps


def _tie_kind(obj) -> Optional[str]:
    t = getattr(obj, "tie", None)
    return getattr(t, "type", None) if t is not None else None


def musicxml_to_precision_midi(
    xml_path: str,
    out_midi_path: str,
    bpm_override: Optional[float] = None,
    split_hands: bool = True,
) -> dict:
    """Convert MusicXML (.musicxml/.mxl) into a bar-locked Format-1 Standard MIDI File."""
    from music21 import articulations, chord, converter, dynamics, meter, note

    if not os.path.isfile(xml_path):
        raise FileNotFoundError(f"MusicXML file not found: {xml_path}")

    score = converter.parse(xml_path, forceSource=True)
    bpm, init_ts, init_sharps = _extract_global_meta(score, bpm_override)
    staves = _flatten_staves(score)

    ppq = 480
    tempo_us = mido.bpm2tempo(bpm)
    n_bars = max((len(ms) for _, _, ms in staves), default=0)

    staff_notes: List[List[_ExtractedNote]] = [[] for _ in staves]
    cur_vel: List[int] = [84 if i == 0 else 72 for i in range(len(staves))]
    open_ties: Dict[Tuple[int, int], _ExtractedNote] = {}

    cur_ts_ql = (4.0 * float(init_ts[0])) / float(max(1, init_ts[1]))
    bar_start_ql = 0.0

    for bar_idx in range(n_bars):
        # Update meter if any staff defines a TimeSignature in this bar
        for _, _, ms in staves:
            if bar_idx < len(ms):
                ts_here = ms[bar_idx].getElementsByClass(meter.TimeSignature).first()
                if ts_here is not None and ts_here.numerator and ts_here.denominator:
                    cur_ts_ql = (4.0 * float(ts_here.numerator)) / float(ts_here.denominator)
                    break

        # Detect genuine pickup/anacrusis measure (only bar 0 if ALL staves agree it is shorter)
        bar_ql = cur_ts_ql
        if bar_idx == 0 and n_bars > 1:
            longest_content = 0.0
            for _, _, ms in staves:
                if bar_idx < len(ms):
                    m0 = ms[bar_idx]
                    m_dur = float(getattr(m0.barDuration, "quarterLength", 0.0) or m0.duration.quarterLength or 0.0)
                    for el in m0.recurse().notesAndRests:
                        longest_content = max(longest_content, float(el.offset) + float(el.quarterLength))
                    longest_content = max(longest_content, min(cur_ts_ql, m_dur))
            if 0.25 <= longest_content < cur_ts_ql - 0.15:
                bar_ql = longest_content

        # Extract every note inside this locked bar window [bar_start_ql, bar_start_ql + bar_ql]
        for st_idx, (lbl, _prog, ms) in enumerate(staves):
            if bar_idx >= len(ms):
                continue
            meas = ms[bar_idx]
            is_rh = "right" in lbl.lower()

            # Collect dynamic changes sorted by measure offset
            dyn_marks: List[Tuple[float, int]] = []
            for d_el in meas.recurse().getElementsByClass(dynamics.Dynamic):
                v_dyn = _DYNAMIC_VELOCITIES.get((d_el.value or "").strip().lower())
                if v_dyn is not None:
                    dyn_marks.append((float(d_el.offset), v_dyn))
            dyn_marks.sort(key=lambda x: x[0])
            dyn_pos = 0

            # Flatten voices safely inside this measure
            elems = sorted(
                meas.recurse().notes,
                key=lambda el: float(el.getOffsetInHierarchy(meas)),
            )
            for el in elems:
                try:
                    local_off = float(el.getOffsetInHierarchy(meas))
                except Exception:
                    local_off = float(getattr(el, "offset", 0.0))
                local_off = max(0.0, min(max(0.0, bar_ql - 0.05), local_off))

                while dyn_pos < len(dyn_marks) and dyn_marks[dyn_pos][0] <= local_off + 1e-4:
                    cur_vel[st_idx] = dyn_marks[dyn_pos][1]
                    dyn_pos += 1

                raw_dur = max(0.08, float(getattr(el, "quarterLength", 0.25) or 0.25))
                end_local = min(bar_ql, local_off + raw_dur)
                dur_clamped = max(0.06, end_local - local_off)

                # Articulation & phrasing adjustments
                art_list = getattr(el, "articulations", []) or []
                is_staccato = any(isinstance(a, articulations.Staccato) for a in art_list)
                is_accent = any(
                    isinstance(a, (articulations.Accent, articulations.StrongAccent)) for a in art_list
                )
                is_tenuto = any(isinstance(a, articulations.Tenuto) for a in art_list)

                vel = cur_vel[st_idx]
                if is_rh and len(staves) >= 2:
                    vel += 6
                if local_off < 0.08:
                    vel += 5
                if is_accent:
                    vel += 14
                vel = max(24, min(124, vel))

                if isinstance(el, note.Note):
                    pitched = [(int(el.pitch.midi), _tie_kind(el))]
                elif isinstance(el, chord.Chord):
                    c_tie = _tie_kind(el)
                    pitched = [
                        (int(n_sub.pitch.midi), _tie_kind(n_sub) or c_tie)
                        for n_sub in el.notes
                    ]
                else:
                    continue

                g_start = bar_start_ql + local_off
                for midi_pitch, t_kind in pitched:
                    midi_pitch = max(21, min(108, midi_pitch))
                    if t_kind is None:
                        eff_dur = dur_clamped
                        if is_staccato:
                            eff_dur = max(0.06, eff_dur * 0.55)
                        elif is_tenuto:
                            eff_dur = eff_dur * 0.98
                        else:
                            eff_dur = max(0.06, eff_dur * 0.94)
                        g_end = g_start + eff_dur
                    else:
                        g_end = bar_start_ql + end_local

                    t_key = (st_idx, midi_pitch)
                    if t_kind == "start":
                        prev = open_ties.pop(t_key, None)
                        if prev is not None:
                            staff_notes[st_idx].append(prev)
                        open_ties[t_key] = _ExtractedNote(g_start, max(g_start + 0.06, g_end), midi_pitch, vel)
                    elif t_kind == "continue":
                        prev = open_ties.get(t_key)
                        if prev is not None:
                            prev.end_ql = max(prev.end_ql, g_end)
                            prev.velocity = max(prev.velocity, vel)
                        else:
                            open_ties[t_key] = _ExtractedNote(g_start, max(g_start + 0.06, g_end), midi_pitch, vel)
                    elif t_kind == "stop":
                        prev = open_ties.pop(t_key, None)
                        if prev is not None:
                            prev.end_ql = max(prev.end_ql, g_end)
                            staff_notes[st_idx].append(prev)
                        else:
                            staff_notes[st_idx].append(_ExtractedNote(g_start, max(g_start + 0.06, g_end), midi_pitch, vel))
                    else:
                        staff_notes[st_idx].append(_ExtractedNote(g_start, max(g_start + 0.06, g_end), midi_pitch, vel))

            # Advance any trailing dynamic change defined later in the bar
            while dyn_pos < len(dyn_marks):
                cur_vel[st_idx] = dyn_marks[dyn_pos][1]
                dyn_pos += 1

        bar_start_ql += bar_ql

    # Flush any dangling ties
    for (st_idx, _p), hanging in open_ties.items():
        staff_notes[st_idx].append(hanging)
    open_ties.clear()

    # Build Format 1 MIDI file
    mid = mido.MidiFile(type=1, ticks_per_beat=ppq)
    meta_trk = mido.MidiTrack()
    meta_trk.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
    meta_trk.append(
        mido.MetaMessage("time_signature", numerator=init_ts[0], denominator=init_ts[1], time=0)
    )
    meta_trk.append(
        mido.MetaMessage("key_signature", key=_SHARPS_TO_MAJOR_KEY.get(init_sharps, "C"), time=0)
    )
    meta_trk.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_trk)

    total_notes = 0
    written_tracks = 0
    melodic_channels = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15]

    for st_idx, (lbl, prog, _ms) in enumerate(staves):
        notes = sorted(staff_notes[st_idx], key=lambda n: (n.start_ql, n.pitch))
        if not notes:
            continue

        # Convert quarter-lengths to MIDI ticks and prevent same-pitch overlaps
        tick_notes: List[Tuple[int, int, int, int]] = []
        last_by_pitch: Dict[int, int] = {}
        for n in notes:
            ts_tk = max(0, int(round(n.start_ql * ppq)))
            te_tk = max(ts_tk + 24, int(round(n.end_ql * ppq)))
            prev_i = last_by_pitch.get(n.pitch)
            if prev_i is not None:
                ps, pe, pp, pv = tick_notes[prev_i]
                if pe > ts_tk - 8:
                    tick_notes[prev_i] = (ps, max(ps + 16, ts_tk - 8), pp, pv)
                    if ts_tk <= ps + 8:
                        continue
            last_by_pitch[n.pitch] = len(tick_notes)
            tick_notes.append((ts_tk, te_tk, n.pitch, n.velocity))

        if not split_hands and len(staves) == 2 and prog == 0:
            lbl = "Grand Piano"

        ch = melodic_channels[written_tracks % len(melodic_channels)]
        trk = mido.MidiTrack()
        trk.append(mido.MetaMessage("track_name", name=lbl, time=0))
        trk.append(mido.Message("program_change", channel=ch, program=prog, time=0))

        msgs: List[Tuple[int, int, mido.Message]] = []
        for ts_tk, te_tk, pitch, vel in tick_notes:
            msgs.append((ts_tk, 1, mido.Message("note_on", channel=ch, note=pitch, velocity=vel, time=0)))
            msgs.append((te_tk, 0, mido.Message("note_off", channel=ch, note=pitch, velocity=0, time=0)))
        msgs.sort(key=lambda x: (x[0], x[1]))

        prev_tk = 0
        for tk, _ord, msg in msgs:
            trk.append(msg.copy(time=max(0, tk - prev_tk)))
            prev_tk = tk
        trk.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(trk)

        total_notes += len(tick_notes)
        written_tracks += 1

    out_dir = os.path.dirname(os.path.abspath(out_midi_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    mid.save(out_midi_path)

    return {
        "notes": total_notes,
        "tracks": written_tracks,
        "measures": n_bars,
        "bpm": bpm,
        "key": _SHARPS_TO_MAJOR_KEY.get(init_sharps, "C"),
        "time_sig": f"{init_ts[0]}/{init_ts[1]}",
    }
