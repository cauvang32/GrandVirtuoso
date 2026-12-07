"""Publication-Grade LilyPond 2.24.4 Sheet Music Engraver & MusicXML Exporter."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .beat_tracker import BeatGrid
from .guitar_tab import TabTuning
from .playability import DifficultyConfig, compute_chord_fingerings
from .quantizer import LilyItem, MeasureVoices
from .theory import KeyInfo, midi_to_lily_pitch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LILYPOND_EXE = "lilypond.exe" if sys.platform == "win32" else "lilypond"
_VENDOR_LILYPOND = os.path.join(PROJECT_ROOT, "vendor", "lilypond", "bin", _LILYPOND_EXE)


def find_lilypond_bin() -> str:
    """Resolve LilyPond 2.24.4 executable from bundled vendor, per-user downloads, or system PATH."""
    if os.path.isfile(_VENDOR_LILYPOND):
        return _VENDOR_LILYPOND
    override = os.environ.get("GRANDVIRTUOSO_DATA_DIR")
    if override:
        user_data = os.path.abspath(override)
    elif sys.platform == "win32":
        user_data = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "GrandVirtuoso")
    else:
        user_data = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "grandvirtuoso")
    user_lp = os.path.join(user_data, "vendor", "lilypond", "bin", _LILYPOND_EXE)
    if os.path.isfile(user_lp):
        return user_lp
    return shutil.which("lilypond") or _VENDOR_LILYPOND


LILYPOND_BIN = find_lilypond_bin()


@dataclass
class StaffSpec:
    name: str
    short_name: str
    clef: str                  # "treble", "bass", "treble_8", "bass_8"
    measures: List[MeasureVoices]
    is_right_hand: bool = True
    is_piano_part: bool = False
    tab_tuning: Optional[TabTuning] = None
    show_tab: bool = False
    tab_only: bool = False


def _sanitize_ly_str(s: str) -> str:
    s = s.replace("\\", "").replace('"', "'").replace("\n", " ").strip()
    return re.sub(r"\s+", " ", s)


def _attach_annotations(
    measures: List[MeasureVoices],
    grid_div: int,
    beats_per_bar: int,
    dynamics_by_tick: Optional[Dict[int, str]],
    pedals_by_tick: Optional[Dict[int, str]],
    enable_fingerings: bool,
    is_right_hand: bool,
) -> None:
    """Attach dynamics, sustain pedals, and fingerings cleanly to non-rest LilyItems."""
    bar_ticks = beats_per_bar * grid_div
    all_note_items: List[Tuple[int, LilyItem]] = []
    for m in measures:
        base = m.measure_idx * bar_ticks
        for it in m.voice1:
            if not it.is_rest:
                all_note_items.append((base + it.start_tick, it))
        if m.voice2:
            for it in m.voice2:
                if not it.is_rest:
                    all_note_items.append((base + it.start_tick, it))

    if not all_note_items:
        return

    all_note_items.sort(key=lambda x: x[0])

    # Fingerings
    if enable_fingerings:
        for _tk, it in all_note_items:
            it.fingerings = compute_chord_fingerings(it.pitches, is_right_hand)

    # Dynamics: snap each dynamic to the nearest note at or after its tick
    if dynamics_by_tick:
        for d_tk, d_cmd in sorted(dynamics_by_tick.items()):
            for n_tk, it in all_note_items:
                if n_tk >= d_tk:
                    if it.dynamic is None:
                        it.dynamic = d_cmd
                    break

    # Pedals: attach to nearest note and guarantee balanced \sustainOn -> \sustainOff
    if pedals_by_tick:
        sustain_open = False
        for p_tk, p_cmd in sorted(pedals_by_tick.items()):
            want_on = (p_cmd == "\\sustainOn")
            if want_on == sustain_open:
                continue
            target_it: Optional[LilyItem] = None
            for n_tk, it in all_note_items:
                if n_tk >= p_tk and it.pedal is None:
                    target_it = it
                    break
            if target_it is None:
                # Fallback to last note if pedal off occurs after final onset
                for _n_tk, it in reversed(all_note_items):
                    if it.pedal is None:
                        target_it = it
                        break
            if target_it is not None:
                target_it.pedal = p_cmd
                sustain_open = want_on

        if sustain_open:
            # Close sustain cleanly on final note
            for _n_tk, it in reversed(all_note_items):
                if it.pedal is None:
                    it.pedal = "\\sustainOff"
                    break


def _sanitize_ties(measures: List[MeasureVoices]) -> None:
    """Ensure '~' tie is only emitted when the following item in the same voice is a note sharing a pitch."""
    def clean_stream(stream_getter) -> None:
        flat: List[LilyItem] = []
        for m in measures:
            seq = stream_getter(m)
            if seq:
                flat.extend(seq)
        for i, it in enumerate(flat):
            if not it.is_tied:
                continue
            if it.is_rest or i + 1 >= len(flat):
                it.is_tied = False
                continue
            nxt = flat[i + 1]
            if nxt.is_rest or not (set(it.pitches) & set(nxt.pitches)):
                it.is_tied = False

    clean_stream(lambda m: m.voice1)
    clean_stream(lambda m: m.voice2)


def _format_item(it: LilyItem, use_flats: bool, hide_rests: bool = False, emit_strings: bool = False) -> str:
    if it.is_rest:
        if hide_rests:
            return f"s{it.dur_token}"
        if it.is_full_bar_rest:
            return f"R{it.dur_token}"
        return f"r{it.dur_token}"

    if len(it.pitches) == 1:
        p_str = midi_to_lily_pitch(it.pitches[0], use_flats)
        s_str = f"\\{it.tab_strings[0]}" if (emit_strings and it.tab_strings and len(it.tab_strings) == 1) else ""
        f_str = f"-{it.fingerings[0]}" if (it.fingerings and len(it.fingerings) == 1) else ""
        tok = f"{p_str}{it.dur_token}{s_str}{f_str}"
    else:
        parts = []
        for idx, p in enumerate(it.pitches):
            ps = midi_to_lily_pitch(p, use_flats)
            if emit_strings and it.tab_strings and idx < len(it.tab_strings):
                ps += f"\\{it.tab_strings[idx]}"
            if it.fingerings and idx < len(it.fingerings):
                ps += f"-{it.fingerings[idx]}"
            parts.append(ps)
        tok = f"<{' '.join(parts)}>{it.dur_token}"

    if it.is_tied:
        tok += "~"
    if it.dynamic:
        tok += it.dynamic
    if it.pedal:
        tok += it.pedal
    return tok


def _render_staff_music(
    measures: List[MeasureVoices],
    use_flats: bool,
    is_tab: bool = False,
    emit_strings: bool = False,
) -> str:
    lines: List[str] = []
    voice2_ctx = "TabVoice" if is_tab else "Voice"
    for m in measures:
        if m.voice2 is None:
            v1_str = " ".join(_format_item(it, use_flats, emit_strings=emit_strings) for it in m.voice1)
            lines.append(f"  {v1_str} | % bar {m.measure_idx + 1}")
        else:
            v1_str = " ".join(_format_item(it, use_flats, emit_strings=emit_strings) for it in m.voice1)
            v2_str = " ".join(_format_item(it, use_flats, hide_rests=True, emit_strings=emit_strings) for it in m.voice2)
            lines.append(
                f"  << {{ \\voiceOne {v1_str} }} \\new {voice2_ctx} {{ \\voiceTwo {v2_str} }} >> \\oneVoice | % bar {m.measure_idx + 1}"
            )
    return "\n".join(lines)


def generate_lilypond_source(
    title: str,
    subtitle: str,
    key_info: KeyInfo,
    beat_grid: BeatGrid,
    staves: List[StaffSpec],
    cfg: DifficultyConfig,
    chords_by_bar: Optional[List[str]] = None,
    dynamics_by_tick: Optional[Dict[int, str]] = None,
    pedals_by_tick: Optional[Dict[int, str]] = None,
    enable_fingerings: bool = False,
) -> str:
    """Build a complete, clean LilyPond 2.24.4 source file string."""
    safe_title = _sanitize_ly_str(title) or "GrandVirtuoso Score"
    safe_sub = _sanitize_ly_str(subtitle)
    bpm_int = max(30, min(260, int(round(beat_grid.avg_bpm))))
    staff_size = 20 if cfg.grid_div == 2 else 18.5

    # Annotate & sanitize each staff
    piano_rh: Optional[StaffSpec] = None
    piano_lh: Optional[StaffSpec] = None
    other_staves: List[StaffSpec] = []

    for st in staves:
        _sanitize_ties(st.measures)
        if st.is_piano_part and st.is_right_hand:
            _attach_annotations(
                st.measures, cfg.grid_div, beat_grid.time_sig_num,
                dynamics_by_tick, None, enable_fingerings, True
            )
            piano_rh = st
        elif st.is_piano_part and not st.is_right_hand:
            _attach_annotations(
                st.measures, cfg.grid_div, beat_grid.time_sig_num,
                None, pedals_by_tick, enable_fingerings, False
            )
            piano_lh = st
        else:
            _attach_annotations(
                st.measures, cfg.grid_div, beat_grid.time_sig_num,
                dynamics_by_tick if not other_staves and not piano_rh else None,
                None, False, True
            )
            other_staves.append(st)

    header_block = f"""\\version "2.24.4"

#(set-global-staff-size {staff_size})

\\header {{
  title = "{safe_title}"
  subtitle = "{safe_sub}"
  tagline = "Engraved offline by GrandVirtuoso Studio"
}}

\\paper {{
  #(set-paper-size "a4")
  top-margin = 14\\mm
  bottom-margin = 14\\mm
  left-margin = 14\\mm
  right-margin = 14\\mm
  system-system-spacing.basic-distance = #14
  score-system-spacing.basic-distance = #16
  ragged-last-bottom = ##t
}}
"""

    global_setup = (
        f"  \\key {key_info.lily_tonic} \\{key_info.lily_mode}\n"
        f"  \\time {beat_grid.time_sig_num}/{beat_grid.time_sig_den}\n"
        f"  \\tempo 4 = {bpm_int}\n"
    )

    score_parts: List[str] = []

    if chords_by_bar:
        chord_lines = []
        for idx in range(0, len(chords_by_bar), 4):
            chord_lines.append("    " + " | ".join(chords_by_bar[idx : idx + 4]))
        score_parts.append(
            "  \\new ChordNames {\n    \\chordmode {\n"
            + "\n".join(chord_lines)
            + "\n    }\n  }"
        )

    if piano_rh or piano_lh:
        p_blocks: List[str] = []
        if piano_rh:
            rh_body = _render_staff_music(piano_rh.measures, key_info.use_flats)
            p_blocks.append(
                f'    \\new Staff = "right" {{\n      \\clef {piano_rh.clef}\n{global_setup}{rh_body}\n      \\bar "|."\n    }}'
            )
        if piano_lh:
            lh_body = _render_staff_music(piano_lh.measures, key_info.use_flats)
            p_blocks.append(
                f'    \\new Staff = "left" {{\n      \\clef {piano_lh.clef}\n{global_setup}{lh_body}\n      \\bar "|."\n    }}'
            )
        score_parts.append(
            '  \\new PianoStaff \\with {\n    instrumentName = "Piano"\n    shortInstrumentName = "Pno."\n  } <<\n'
            + "\n".join(p_blocks)
            + "\n  >>"
        )

    tab_setup = (
        f"  \\time {beat_grid.time_sig_num}/{beat_grid.time_sig_den}\n"
        f"  \\tempo 4 = {bpm_int}\n"
    )
    for st in other_staves:
        s_name = _sanitize_ly_str(st.name)
        s_short = _sanitize_ly_str(st.short_name)
        if st.show_tab and st.tab_tuning is not None:
            tuning_decl = f"\\stringTuning <{st.tab_tuning.lily_string_tuning}>"
            tab_body = _render_staff_music(st.measures, key_info.use_flats, is_tab=True, emit_strings=True)
            if st.tab_only:
                score_parts.append(
                    f'  \\new TabStaff \\with {{\n    instrumentName = "{s_name}"\n    shortInstrumentName = "{s_short}"\n'
                    f'    stringTunings = {tuning_decl}\n    \\tabFullNotation\n  }} {{\n'
                    f'    \\clef moderntab\n{tab_setup}{tab_body}\n    \\bar "|."\n  }}'
                )
            else:
                staff_body = _render_staff_music(st.measures, key_info.use_flats, is_tab=False, emit_strings=True)
                score_parts.append(
                    f'  \\new StaffGroup <<\n'
                    f'    \\new Staff \\with {{\n      instrumentName = "{s_name}"\n      shortInstrumentName = "{s_short}"\n    }} {{\n'
                    f'      \\omit StringNumber\n      \\clef {st.clef}\n{global_setup}{staff_body}\n      \\bar "|."\n    }}\n'
                    f'    \\new TabStaff \\with {{\n      stringTunings = {tuning_decl}\n      \\tabFullNotation\n    }} {{\n'
                    f'      \\clef moderntab\n{tab_setup}{tab_body}\n      \\bar "|."\n    }}\n'
                    f'  >>'
                )
        else:
            body = _render_staff_music(st.measures, key_info.use_flats)
            score_parts.append(
                f'  \\new Staff \\with {{\n    instrumentName = "{s_name}"\n    shortInstrumentName = "{s_short}"\n  }} {{\n'
                f'    \\clef {st.clef}\n{global_setup}{body}\n    \\bar "|."\n  }}'
            )

    score_block = (
        "\\score {\n  <<\n"
        + "\n".join(score_parts)
        + "\n  >>\n  \\layout {\n    \\context {\n      \\Score\n      \\override SpacingSpanner.common-shortest-duration = #(ly:make-moment 1/16)\n    }\n  }\n}\n"
    )

    return header_block + "\n" + score_block


def compile_lilypond_to_pdf(ly_source: str, out_pdf_path: str) -> str:
    """Write .ly next to out_pdf_path (or temp) and compile to PDF with LilyPond 2.24.4."""
    lp_bin = find_lilypond_bin()
    if not os.path.isfile(lp_bin):
        raise FileNotFoundError(
            f"LilyPond binary missing: {lp_bin}. Install via GrandVirtuoso -> Get Add-ons."
        )

    out_abs = os.path.abspath(out_pdf_path)
    out_dir = os.path.dirname(out_abs)
    os.makedirs(out_dir, exist_ok=True)
    base_no_ext = os.path.splitext(out_abs)[0]
    ly_path = base_no_ext + ".ly"

    with open(ly_path, "w", encoding="utf-8") as f:
        f.write(ly_source)

    cmd = [lp_bin, "--pdf", "-dno-point-and-click", "-o", base_no_ext, ly_path]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0 or not os.path.isfile(out_abs):
        raise RuntimeError(f"LilyPond failed (rc={proc.returncode}):\n{proc.stderr[-800:]}")

    # Clean up intermediate .ly so user gets clean PDF
    if os.path.exists(ly_path):
        os.remove(ly_path)
    return out_abs


def export_musicxml(
    title: str,
    key_info: KeyInfo,
    beat_grid: BeatGrid,
    staves: List[StaffSpec],
    cfg: DifficultyConfig,
    out_xml_path: str,
) -> str:
    """Export quantized playable score to editable MusicXML via music21."""
    from music21 import articulations as m21_art
    from music21 import chord as m21_chord
    from music21 import clef as m21_clef
    from music21 import key as m21_key
    from music21 import metadata, meter, note as m21_note, stream, tempo, tie

    score = stream.Score()
    score.metadata = metadata.Metadata(title=title)

    quarter_per_tick = 1.0 / float(cfg.grid_div)
    k_name = key_info.display_name.split()[0]
    if key_info.mode == "minor":
        k_name = k_name.lower()

    for st in staves:
        part = stream.Part()
        part.partName = st.name
        part.partAbbreviation = st.short_name

        for m_idx, mv in enumerate(st.measures):
            meas = stream.Measure(number=m_idx + 1)
            if m_idx == 0:
                if "bass" in st.clef:
                    meas.append(m21_clef.BassClef())
                else:
                    meas.append(m21_clef.TrebleClef())
                meas.append(m21_key.Key(k_name, key_info.mode))
                meas.append(meter.TimeSignature(f"{beat_grid.time_sig_num}/{beat_grid.time_sig_den}"))
                meas.append(tempo.MetronomeMark(number=round(beat_grid.avg_bpm)))

            def add_voice_items(container, items: List[LilyItem]) -> None:
                prev_tied = False
                for it in items:
                    qlen = it.dur_ticks * quarter_per_tick
                    if it.is_rest:
                        r = m21_note.Rest(quarterLength=qlen)
                        container.append(r)
                        prev_tied = False
                    elif len(it.pitches) == 1:
                        n = m21_note.Note(it.pitches[0], quarterLength=qlen)
                        if it.tab_strings and it.tab_frets:
                            n.articulations.append(m21_art.StringIndication(int(it.tab_strings[0])))
                            n.articulations.append(m21_art.FretIndication(int(it.tab_frets[0])))
                        if prev_tied and it.is_tied:
                            n.tie = tie.Tie("continue")
                        elif prev_tied:
                            n.tie = tie.Tie("stop")
                        elif it.is_tied:
                            n.tie = tie.Tie("start")
                        container.append(n)
                        prev_tied = it.is_tied
                    else:
                        if it.tab_strings and it.tab_frets and len(it.tab_strings) == len(it.pitches):
                            c_notes = []
                            for idx_p, p in enumerate(it.pitches):
                                cn = m21_note.Note(p, quarterLength=qlen)
                                cn.articulations.append(m21_art.StringIndication(int(it.tab_strings[idx_p])))
                                cn.articulations.append(m21_art.FretIndication(int(it.tab_frets[idx_p])))
                                c_notes.append(cn)
                            c = m21_chord.Chord(c_notes, quarterLength=qlen)
                        else:
                            c = m21_chord.Chord(it.pitches, quarterLength=qlen)
                        if prev_tied and it.is_tied:
                            c.tie = tie.Tie("continue")
                        elif prev_tied:
                            c.tie = tie.Tie("stop")
                        elif it.is_tied:
                            c.tie = tie.Tie("start")
                        container.append(c)
                        prev_tied = it.is_tied

            if mv.voice2 is None:
                add_voice_items(meas, mv.voice1)
            else:
                v1 = stream.Voice(id="1")
                v2 = stream.Voice(id="2")
                add_voice_items(v1, mv.voice1)
                add_voice_items(v2, mv.voice2)
                meas.append(v1)
                meas.append(v2)

            part.append(meas)
        score.append(part)

    os.makedirs(os.path.dirname(os.path.abspath(out_xml_path)), exist_ok=True)
    score.write("musicxml", fp=out_xml_path)
    return os.path.abspath(out_xml_path)
