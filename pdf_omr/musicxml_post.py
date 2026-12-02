"""Bar-Locked Precision MusicXML to Standard MIDI File Converter."""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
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

_SHARPS_TO_MINOR_KEY: Dict[int, str] = {
    -7: "Abm",
    -6: "Ebm",
    -5: "Bbm",
    -4: "Fm",
    -3: "Cm",
    -2: "Gm",
    -1: "Dm",
    0: "Am",
    1: "Em",
    2: "Bm",
    3: "F#m",
    4: "C#m",
    5: "G#m",
    6: "D#m",
    7: "A#m",
}

# Krumhansl-Kessler tonal pitch-class profiles (starting at tonic)
_KS_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
_KS_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)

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
        for _idx, part in enumerate(parts):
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


def _extract_xml_tempo_and_pedals(
    xml_path: str,
) -> Tuple[Optional[float], Dict[int, float], Dict[int, List[Tuple[float, bool]]]]:
    """Parse raw MusicXML <sound tempo> directions and <pedal> markings directly by 0-based measure index."""
    init_bpm: Optional[float] = None
    bar_tempos: Dict[int, float] = {}
    bar_pedals: Dict[int, List[Tuple[float, bool]]] = {}

    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return init_bpm, bar_tempos, bar_pedals

    parts = root.findall("part")
    if not parts:
        return init_bpm, bar_tempos, bar_pedals

    # Scan part 0 for tempo markings; scan all parts for pedal markings
    for p_idx, part in enumerate(parts):
        cur_div = 1.0
        for m_idx, meas in enumerate(part.findall("measure")):
            div_txt = meas.findtext("./attributes/divisions")
            if div_txt:
                try:
                    cur_div = max(1.0, float(div_txt))
                except ValueError:
                    pass

            cur_pos_div = 0.0
            for ch in meas:
                tag = ch.tag
                if tag == "direction":
                    if p_idx == 0:
                        snd = ch.find("sound")
                        bpm_val = None
                        if snd is not None and snd.attrib.get("tempo"):
                            try:
                                bpm_val = float(snd.attrib["tempo"])
                            except ValueError:
                                bpm_val = None
                        if bpm_val is None:
                            pm = ch.findtext("./direction-type/metronome/per-minute")
                            bu = (ch.findtext("./direction-type/metronome/beat-unit") or "quarter").lower()
                            if pm:
                                try:
                                    raw_v = float(pm)
                                    mult = {"half": 2.0, "eighth": 0.5}.get(bu, 1.0)
                                    if ch.find("./direction-type/metronome/beat-unit-dot") is not None:
                                        mult *= 1.5
                                    bpm_val = raw_v * mult
                                except ValueError:
                                    bpm_val = None
                        if bpm_val is not None and 25.0 <= bpm_val <= 280.0:
                            if m_idx == 0 and init_bpm is None:
                                init_bpm = bpm_val
                            else:
                                bar_tempos[m_idx] = bpm_val
                    ped = ch.find("./direction-type/pedal")
                    if ped is not None:
                        ptype = (ped.attrib.get("type") or "").lower()
                        q_off = max(0.0, cur_pos_div / cur_div)
                        if ptype in ("start", "continue"):
                            bar_pedals.setdefault(m_idx, []).append((q_off, True))
                        elif ptype == "stop":
                            bar_pedals.setdefault(m_idx, []).append((q_off, False))
                        elif ptype == "change":
                            bar_pedals.setdefault(m_idx, []).append((q_off, False))
                            bar_pedals.setdefault(m_idx, []).append((q_off + 0.02, True))
                elif tag == "backup":
                    try:
                        cur_pos_div = max(0.0, cur_pos_div - float(ch.findtext("duration") or 0))
                    except ValueError:
                        pass
                elif tag == "forward":
                    try:
                        cur_pos_div += float(ch.findtext("duration") or 0)
                    except ValueError:
                        pass
                elif tag == "note" and ch.find("chord") is None:
                    try:
                        cur_pos_div += float(ch.findtext("duration") or 0)
                    except ValueError:
                        pass

    return init_bpm, bar_tempos, bar_pedals


def _extract_global_meta(
    score,
    bpm_override: Optional[float],
    xml_init_bpm: Optional[float],
    time_sig_hint: Optional[Tuple[int, int]] = None,
) -> Tuple[float, Tuple[int, int], int, Optional[str]]:
    """Return (bpm, (num, den), key_sharps, explicit_xml_mode)."""
    from music21 import key, meter, tempo

    bpm = 100.0
    if xml_init_bpm is not None and 25.0 <= xml_init_bpm <= 280.0:
        bpm = float(xml_init_bpm)
    else:
        mm = score.recurse().getElementsByClass(tempo.MetronomeMark).first()
        if mm is not None:
            try:
                qbpm = mm.getQuarterBPM()
                if qbpm is not None and 25.0 <= float(qbpm) <= 280.0:
                    bpm = float(qbpm)
            except Exception:
                pass
    if bpm_override is not None and bpm_override > 0:
        bpm = float(bpm_override)
    bpm = round(max(30.0, min(260.0, bpm)), 1)

    ts_pair = time_sig_hint if time_sig_hint else (4, 4)
    ts = score.recurse().getElementsByClass(meter.TimeSignature).first()
    if ts is not None and ts.numerator and ts.denominator:
        ts_pair = (int(ts.numerator), int(ts.denominator))

    key_sharps = 0
    explicit_mode: Optional[str] = None
    ks = score.recurse().getElementsByClass(key.KeySignature).first()
    if ks is not None:
        key_sharps = max(-7, min(7, int(ks.sharps)))
        m_val = getattr(ks, "mode", None)
        if isinstance(m_val, str) and m_val.lower() in ("major", "minor"):
            explicit_mode = m_val.lower()

    return bpm, ts_pair, key_sharps, explicit_mode


def _pearson(vec_a: List[float], vec_b: List[float]) -> float:
    n = len(vec_a)
    ma = sum(vec_a) / n
    mb = sum(vec_b) / n
    num = sum((a - ma) * (b - mb) for a, b in zip(vec_a, vec_b))
    da = math.sqrt(sum((a - ma) ** 2 for a in vec_a))
    db = math.sqrt(sum((b - mb) ** 2 for b in vec_b))
    if da <= 1e-12 or db <= 1e-12:
        return 0.0
    return num / (da * db)


def _detect_key_and_mode(
    init_sharps: int,
    staff_notes: List[List[_ExtractedNote]],
    key_override: Optional[Tuple[int, str, str]] = None,
    key_hint: Optional[Tuple[int, str, str]] = None,
    mode_hint: Optional[str] = None,
    explicit_xml_mode: Optional[str] = None,
) -> Tuple[str, str]:
    """Resolve (midi_key_sig_str, full_human_label) accurately distinguishing Major vs Minor."""
    if key_override is not None:
        fifths, mode, _ = key_override
        fifths = max(-7, min(7, int(fifths)))
        if mode == "minor":
            short = _SHARPS_TO_MINOR_KEY.get(fifths, "Am")
            return short, f"{short[:-1]} Minor"
        short = _SHARPS_TO_MAJOR_KEY.get(fifths, "C")
        return short, f"{short} Major"

    sharps = max(-7, min(7, int(init_sharps)))

    def _fmt(mode: str) -> Tuple[str, str]:
        if mode == "minor":
            short = _SHARPS_TO_MINOR_KEY.get(sharps, "Am")
            return short, f"{short[:-1]} Minor"
        short = _SHARPS_TO_MAJOR_KEY.get(sharps, "C")
        return short, f"{short} Major"

    # Explicit printed header key ('E Minor', 'F Major') when fifths agrees
    if key_hint is not None and key_hint[0] == sharps and key_hint[1] in ("major", "minor"):
        return _fmt(key_hint[1])

    if explicit_xml_mode in ("major", "minor"):
        return _fmt(explicit_xml_mode)

    if mode_hint in ("major", "minor"):
        return _fmt(mode_hint)

    # Krumhansl-Schmuckler comparison between the relative Major and relative Minor pair
    all_notes = [n for notes in staff_notes for n in notes]
    if not all_notes:
        return _fmt("major")

    pc_weights = [0.0] * 12
    for n in all_notes:
        dur = max(0.05, n.end_ql - n.start_ql)
        # Bass and sustained harmony anchor tonality slightly more reliably than passing embellishments
        w = dur * (1.25 if n.pitch < 60 else 1.0)
        pc_weights[n.pitch % 12] += w

    maj_pc = (sharps * 7) % 12
    min_pc = (maj_pc - 3) % 12

    maj_profile = [_KS_MAJOR[(pc - maj_pc) % 12] for pc in range(12)]
    min_profile = [_KS_MINOR[(pc - min_pc) % 12] for pc in range(12)]

    maj_score = _pearson(pc_weights, maj_profile)
    min_score = _pearson(pc_weights, min_profile)

    # Leading-tone harmonic minor clue (raised 7th scale degree vs natural relative minor 7th)
    total_w = max(1e-6, sum(pc_weights))
    raised_7th = (min_pc - 1) % 12
    min_score += min(0.08, (pc_weights[raised_7th] / total_w) * 1.4)

    # Final bass tonic cadence tiebreaker (songs strongly resolve to tonic in the closing measure)
    max_start = max(n.start_ql for n in all_notes)
    ending_bass = [n for n in all_notes if n.start_ql >= max(0.0, max_start - 4.0) and n.pitch < 64]
    if ending_bass:
        last_bass = min(ending_bass, key=lambda n: (-round(n.start_ql, 1), n.pitch))
        last_pc = last_bass.pitch % 12
        if last_pc == min_pc:
            min_score += 0.08
        elif last_pc == maj_pc:
            maj_score += 0.08

    chosen_mode = "minor" if min_score > maj_score + 0.02 else "major"
    return _fmt(chosen_mode)


def _tie_kind(obj) -> Optional[str]:
    t = getattr(obj, "tie", None)
    return getattr(t, "type", None) if t is not None else None


def musicxml_to_precision_midi(
    xml_path: str,
    out_midi_path: str,
    bpm_override: Optional[float] = None,
    split_hands: bool = True,
    key_hint: Optional[Tuple[int, str, str]] = None,
    mode_hint: Optional[str] = None,
    key_override: Optional[Tuple[int, str, str]] = None,
    time_sig_hint: Optional[Tuple[int, int]] = None,
) -> dict:
    """Convert MusicXML (.musicxml/.mxl) into a bar-locked Format-1 Standard MIDI File."""
    from music21 import articulations, chord, converter, dynamics, meter, note, tempo

    if not os.path.isfile(xml_path):
        raise FileNotFoundError(f"MusicXML file not found: {xml_path}")

    xml_init_bpm, raw_bar_tempos, raw_bar_pedals = _extract_xml_tempo_and_pedals(xml_path)

    score = converter.parse(xml_path, forceSource=True)
    bpm, init_ts, init_sharps, explicit_xml_mode = _extract_global_meta(
        score, bpm_override, xml_init_bpm, time_sig_hint=time_sig_hint
    )
    staves = _flatten_staves(score)

    ppq = 480
    n_bars = max((len(ms) for _, _, ms in staves), default=0)

    staff_notes: List[List[_ExtractedNote]] = [[] for _ in staves]
    cur_vel: List[int] = [84 if i == 0 else 72 for i in range(len(staves))]
    open_ties: Dict[Tuple[int, int], _ExtractedNote] = {}

    cur_ts = init_ts
    cur_ts_ql = (4.0 * float(init_ts[0])) / float(max(1, init_ts[1]))
    cur_bpm = bpm
    bar_start_ql = 0.0

    # Scheduled meta events: (tick, kind_order, MetaMessage)
    meta_events: List[Tuple[int, int, mido.MetaMessage]] = [
        (0, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0)),
        (0, 1, mido.MetaMessage("time_signature", numerator=init_ts[0], denominator=init_ts[1], time=0)),
    ]
    pedal_events: List[Tuple[int, bool]] = []

    for bar_idx in range(n_bars):
        bar_tick = max(0, int(round(bar_start_ql * ppq)))

        # Emit mid-piece TimeSignature changes when staves switch meter
        for _, _, ms in staves:
            if bar_idx < len(ms):
                ts_here = ms[bar_idx].getElementsByClass(meter.TimeSignature).first()
                if ts_here is not None and ts_here.numerator and ts_here.denominator:
                    new_ts = (int(ts_here.numerator), int(ts_here.denominator))
                    if new_ts != cur_ts:
                        cur_ts = new_ts
                        cur_ts_ql = (4.0 * float(new_ts[0])) / float(max(1, new_ts[1]))
                        if bar_idx > 0:
                            meta_events.append(
                                (
                                    bar_tick,
                                    1,
                                    mido.MetaMessage(
                                        "time_signature",
                                        numerator=new_ts[0],
                                        denominator=new_ts[1],
                                        time=0,
                                    ),
                                )
                            )
                    break

        # Emit mid-piece Tempo changes (ignored only when user explicitly overrode BPM)
        if bpm_override is None and bar_idx > 0:
            bar_bpm: Optional[float] = raw_bar_tempos.get(bar_idx)
            if bar_bpm is None and staves and bar_idx < len(staves[0][2]):
                mm_here = staves[0][2][bar_idx].getElementsByClass(tempo.MetronomeMark).first()
                if mm_here is not None:
                    try:
                        q_val = mm_here.getQuarterBPM()
                        if q_val is not None and 25.0 <= float(q_val) <= 280.0:
                            bar_bpm = float(q_val)
                    except Exception:
                        pass
            if bar_bpm is not None and abs(bar_bpm - cur_bpm) >= 1.0:
                cur_bpm = round(max(30.0, min(260.0, bar_bpm)), 1)
                meta_events.append(
                    (bar_tick, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(cur_bpm), time=0))
                )

        # Detect genuine pickup/anacrusis measure (bar 0 only if all staves agree it's shorter)
        bar_ql = cur_ts_ql
        if bar_idx == 0 and n_bars > 1:
            longest_content = 0.0
            for _, _, ms in staves:
                if bar_idx < len(ms):
                    m0 = ms[bar_idx]
                    m_dur = float(getattr(m0.barDuration, "quarterLength", 0.0) or m0.duration.quarterLength or 0.0)
                    for el in m0.recurse().notesAndRests:
                        el_dur = float(getattr(el, "quarterLength", 0.0) or 0.0)
                        longest_content = max(longest_content, float(el.offset) + el_dur)
                    longest_content = max(longest_content, min(cur_ts_ql, m_dur))
            if 0.25 <= longest_content < cur_ts_ql - 0.15:
                bar_ql = longest_content

        # Record any sustain pedal markings in this bar
        for q_off, down in raw_bar_pedals.get(bar_idx, []):
            clamped_q = max(0.0, min(bar_ql - 0.01, q_off))
            pedal_events.append((max(0, int(round((bar_start_ql + clamped_q) * ppq))), down))

        # Extract every note inside this locked bar window [bar_start_ql, bar_start_ql + bar_ql]
        for st_idx, (lbl, _prog, ms) in enumerate(staves):
            if bar_idx >= len(ms):
                continue
            meas = ms[bar_idx]
            is_rh = "right" in lbl.lower()

            dyn_marks: List[Tuple[float, int]] = []
            for d_el in meas.recurse().getElementsByClass(dynamics.Dynamic):
                v_dyn = _DYNAMIC_VELOCITIES.get((d_el.value or "").strip().lower())
                if v_dyn is not None:
                    dyn_marks.append((float(d_el.offset), v_dyn))
            dyn_marks.sort(key=lambda x: x[0])
            dyn_pos = 0

            elems = sorted(
                meas.recurse().notes,
                key=lambda el: float(el.getOffsetInHierarchy(meas)),
            )

            # Collect raw (local_off, raw_dur, element) so we can proportionally normalize overfull OMR bars
            parsed_elems: List[Tuple[float, float, object]] = []
            max_raw_end = 0.0
            for el in elems:
                try:
                    local_off = float(el.getOffsetInHierarchy(meas))
                except Exception:
                    local_off = float(getattr(el, "offset", 0.0))
                raw_q = float(getattr(el, "quarterLength", 0.0) or 0.0)
                is_grace = bool(getattr(getattr(el, "duration", None), "isGrace", False)) or raw_q <= 1e-4
                raw_dur = 0.08 if is_grace else max(0.08, raw_q)
                parsed_elems.append((max(0.0, local_off), raw_dur, el))
                if not is_grace:
                    max_raw_end = max(max_raw_end, max(0.0, local_off) + raw_dur)

            # Proportionally compress moderately overfull OMR bars instead of clustering at bar_ql - 0.05
            time_scale = 1.0
            if bar_ql + 0.12 < max_raw_end <= bar_ql * 1.65:
                time_scale = bar_ql / max_raw_end

            for raw_off, raw_dur, el in parsed_elems:
                local_off = max(0.0, min(max(0.0, bar_ql - 0.04), raw_off * time_scale))
                scaled_dur = max(0.06, raw_dur * time_scale)

                while dyn_pos < len(dyn_marks) and dyn_marks[dyn_pos][0] * time_scale <= local_off + 1e-4:
                    cur_vel[st_idx] = dyn_marks[dyn_pos][1]
                    dyn_pos += 1

                end_local = min(bar_ql, local_off + scaled_dur)
                dur_clamped = max(0.06, end_local - local_off)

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
                    sub_ties = [(_tie_kind(n_sub) or c_tie) for n_sub in el.notes]
                    has_any_tie = any(t in ("stop", "continue") for t in sub_ties)
                    pitched = []
                    for n_sub, t_k in zip(el.notes, sub_ties):
                        pm = int(n_sub.pitch.midi)
                        # Propagate partial tie inside same-pitch chord continuation
                        if t_k is None and has_any_tie:
                            prev_open = open_ties.get((st_idx, max(21, min(108, pm))))
                            if prev_open is not None and abs(prev_open.end_ql - (bar_start_ql + local_off)) <= 0.08:
                                t_k = "stop"
                        pitched.append((pm, t_k))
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

            while dyn_pos < len(dyn_marks):
                cur_vel[st_idx] = dyn_marks[dyn_pos][1]
                dyn_pos += 1

        bar_start_ql += bar_ql

    # Flush any dangling ties
    for (st_idx, _p), hanging in open_ties.items():
        staff_notes[st_idx].append(hanging)
    open_ties.clear()

    midi_key_str, key_label = _detect_key_and_mode(
        init_sharps,
        staff_notes,
        key_override=key_override,
        key_hint=key_hint,
        mode_hint=mode_hint,
        explicit_xml_mode=explicit_xml_mode,
    )
    meta_events.append((0, 2, mido.MetaMessage("key_signature", key=midi_key_str, time=0)))
    meta_events.sort(key=lambda x: (x[0], x[1]))

    # Build Format 1 MIDI file
    mid = mido.MidiFile(type=1, ticks_per_beat=ppq)
    meta_trk = mido.MidiTrack()
    prev_meta_tk = 0
    for tk, _ord, msg in meta_events:
        meta_trk.append(msg.copy(time=max(0, tk - prev_meta_tk)))
        prev_meta_tk = tk
    meta_trk.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_trk)

    total_notes = 0
    written_tracks = 0
    melodic_channels = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15]

    for st_idx, (lbl, prog, _ms) in enumerate(staves):
        notes = sorted(staff_notes[st_idx], key=lambda n: (n.start_ql, n.pitch))
        if not notes:
            continue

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
            msgs.append((ts_tk, 2, mido.Message("note_on", channel=ch, note=pitch, velocity=vel, time=0)))
            msgs.append((te_tk, 0, mido.Message("note_off", channel=ch, note=pitch, velocity=0, time=0)))

        # Emit any recognized sustain pedal (CC64) markings on the first piano track
        if written_tracks == 0 and pedal_events:
            for p_tk, is_down in pedal_events:
                msgs.append(
                    (
                        p_tk,
                        1,
                        mido.Message("control_change", channel=ch, control=64, value=127 if is_down else 0, time=0),
                    )
                )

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
        "key": midi_key_str,
        "key_label": key_label,
        "time_sig": f"{init_ts[0]}/{init_ts[1]}",
    }
