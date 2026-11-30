"""CLI & streaming JSON worker: MIDI (+ optional Audio for Beat This! CUDA) -> Playable Sheet PDF."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ai_transcriber.postprocess import NoteEvent, PedalEvent, clean_notes  # noqa: E402
from grandvirtuoso.midi_parser import ParsedMidi, parse_midi  # noqa: E402
from sheet_engraver.beat_tracker import build_beat_grid  # noqa: E402
from sheet_engraver.lilypond_gen import (  # noqa: E402
    StaffSpec,
    compile_lilypond_to_pdf,
    export_musicxml,
    generate_lilypond_source,
)
from sheet_engraver.playability import (  # noqa: E402
    DIFFICULTIES,
    assign_hands_playable,
    extract_dynamics_by_tick,
    extract_pedals_by_tick,
    reduce_to_playable_piano,
)
from sheet_engraver.quantizer import quantize_staff_to_measures, strip_trailing_silence  # noqa: E402
from sheet_engraver.theory import detect_chords_by_bar, detect_key  # noqa: E402


def _emit(json_mode: bool, progress: float, stage: str) -> None:
    if json_mode:
        print(json.dumps({"type": "progress", "progress": round(progress, 3), "stage": stage}), flush=True)
    else:
        print(f"[{int(progress * 100):3d}%] {stage}", flush=True)


def _extract_pedals_from_parsed(parsed: ParsedMidi) -> List[PedalEvent]:
    return [
        PedalEvent(time=e.time_sec, cc=e.d1, value=e.d2)
        for e in parsed.events
        if (e.status & 0xF0) == 0xB0 and e.d1 in (64, 67)
    ]


def _pick_clef_for_notes(notes: List[NoteEvent], program: int) -> str:
    if program in (32, 33, 34, 35, 36, 37, 38, 39, 43):
        return "bass_8"
    if 24 <= program <= 31:
        return "treble_8"
    if notes:
        avg_p = sum(n.pitch for n in notes) / len(notes)
        if avg_p < 52:
            return "bass"
    return "treble"


def _short_inst_name(name: str) -> str:
    words = [w for w in name.replace("/", " ").split() if w]
    if not words:
        return "Inst."
    return words[0][:4] + "."


def generate_sheet_pdf(
    input_midi: str,
    output_pdf: Optional[str] = None,
    audio_path: Optional[str] = None,
    difficulty: str = "standard",
    layout: str = "auto",
    use_gpu_beats: bool = True,
    show_chords: bool = True,
    show_pedals: bool = True,
    show_fingerings: bool = False,
    save_musicxml: bool = False,
    title: Optional[str] = None,
    device: str = "auto",
    json_progress: bool = False,
) -> dict:
    t0 = time.perf_counter()
    if not os.path.isfile(input_midi):
        raise FileNotFoundError(f"MIDI file not found: {input_midi}")

    if not output_pdf:
        output_pdf = os.path.splitext(input_midi)[0] + "_Sheet.pdf"

    cfg = DIFFICULTIES.get(difficulty, DIFFICULTIES["standard"])
    _emit(json_progress, 0.08, f"Parsing MIDI ({os.path.basename(input_midi)})...")
    parsed = parse_midi(input_midi)

    melodic_notes = [
        NoteEvent(n.start, n.end, n.pitch, n.velocity)
        for n in parsed.notes
        if n.channel != 9
    ]
    if not melodic_notes:
        raise RuntimeError("No melodic notes found in MIDI file.")

    _emit(json_progress, 0.22, "Computing beat grid & barlines (Beat This! neural alignment)...")
    beat_grid = build_beat_grid(parsed, audio_path=audio_path, use_gpu_beats=use_gpu_beats, device=device)

    _emit(json_progress, 0.42, "Analyzing key signature, enharmonics & harmony...")
    key_info = detect_key(melodic_notes, midi_key_sig=getattr(parsed, "key_sig", None))

    max_beat = max(beat_grid.sec_to_beat(n.end) for n in melodic_notes)
    num_bars = max(1, int(math.ceil(max_beat / float(beat_grid.time_sig_num))))
    max_tick = num_bars * beat_grid.time_sig_num * cfg.grid_div

    # Decide layout: piano-reduction vs multi-instrument full-score
    non_drum_tracks = [t for t in parsed.tracks if t.channel != 9]
    has_non_piano = any(t.program > 5 for t in non_drum_tracks)
    resolved_layout = layout
    if layout == "auto":
        resolved_layout = "full-score" if (has_non_piano and len(non_drum_tracks) >= 2) else "piano-reduction"

    staves: List[StaffSpec] = []
    pedals = _extract_pedals_from_parsed(parsed) if show_pedals else []
    pedals_by_tick = extract_pedals_by_tick(pedals, beat_grid, cfg.grid_div, max_tick) if pedals else None
    dynamics_by_tick = extract_dynamics_by_tick(melodic_notes, beat_grid, cfg.grid_div)

    _emit(json_progress, 0.56, "Optimizing human hand spans & clean rhythms...")
    if resolved_layout == "piano-reduction":
        # Check if source already has piano-only tracks vs multi-instrument reduction
        if has_non_piano:
            rh_notes, lh_notes = reduce_to_playable_piano(melodic_notes, beat_grid, cfg)
        else:
            # Build gentle track hints if MIDI has 2 tracks (RH/LH)
            track_hints: Dict[int, int] = {}
            piano_note_objs: List[NoteEvent] = []
            if len(non_drum_tracks) == 2:
                avg0 = sum(n.pitch for n in parsed.notes if n.track == non_drum_tracks[0].index) / max(1, non_drum_tracks[0].note_count)
                avg1 = sum(n.pitch for n in parsed.notes if n.track == non_drum_tracks[1].index) / max(1, non_drum_tracks[1].note_count)
                rh_trk = non_drum_tracks[0].index if avg0 >= avg1 else non_drum_tracks[1].index
                for n in parsed.notes:
                    if n.channel == 9:
                        continue
                    ne = NoteEvent(n.start, n.end, n.pitch, n.velocity)
                    piano_note_objs.append(ne)
                    track_hints[id(ne)] = 0 if n.track == rh_trk else 1
                rh_notes, lh_notes = assign_hands_playable(piano_note_objs, beat_grid, cfg, track_hints=track_hints)
            else:
                rh_notes, lh_notes = assign_hands_playable(melodic_notes, beat_grid, cfg)

        rh_notes = clean_notes(rh_notes, clean_level="balanced")
        lh_notes = clean_notes(lh_notes, clean_level="balanced")
        rh_meas = quantize_staff_to_measures(rh_notes, beat_grid, cfg, num_bars, is_right_hand=True)
        lh_meas = quantize_staff_to_measures(lh_notes, beat_grid, cfg, num_bars, is_right_hand=False)

        staves.append(StaffSpec("Right Hand", "RH", "treble", rh_meas, is_right_hand=True, is_piano_part=True))
        staves.append(StaffSpec("Left Hand", "LH", "bass", lh_meas, is_right_hand=False, is_piano_part=True))
    else:
        # Full Score: combine piano tracks into a PianoStaff, and keep each non-piano track on its own staff
        piano_trk_ids = {t.index for t in non_drum_tracks if t.program <= 5}
        if piano_trk_ids:
            p_notes = [NoteEvent(n.start, n.end, n.pitch, n.velocity) for n in parsed.notes if n.track in piano_trk_ids]
            rh_n, lh_n = assign_hands_playable(p_notes, beat_grid, cfg)
            rh_n = clean_notes(rh_n, clean_level="balanced")
            lh_n = clean_notes(lh_n, clean_level="balanced")
            staves.append(
                StaffSpec(
                    "Right Hand", "RH", "treble",
                    quantize_staff_to_measures(rh_n, beat_grid, cfg, num_bars, True),
                    is_right_hand=True, is_piano_part=True,
                )
            )
            staves.append(
                StaffSpec(
                    "Left Hand", "LH", "bass",
                    quantize_staff_to_measures(lh_n, beat_grid, cfg, num_bars, False),
                    is_right_hand=False, is_piano_part=True,
                )
            )

        by_trk: Dict[int, List[NoteEvent]] = defaultdict(list)
        for n in parsed.notes:
            if n.channel != 9 and n.track not in piano_trk_ids:
                by_trk[n.track].append(NoteEvent(n.start, n.end, n.pitch, n.velocity))

        for t in non_drum_tracks:
            if t.index in piano_trk_ids:
                continue
            t_notes = clean_notes(by_trk.get(t.index, []), clean_level="balanced")
            if not t_notes:
                continue
            disp_name = t.name if not t.name.startswith("Track ") else t.instrument_name
            clef = _pick_clef_for_notes(t_notes, t.program)
            meas = quantize_staff_to_measures(t_notes, beat_grid, cfg, num_bars, is_right_hand=("treble" in clef))
            staves.append(
                StaffSpec(disp_name, _short_inst_name(disp_name), clef, meas, is_right_hand=("treble" in clef), is_piano_part=False)
            )

    chords_by_bar = (
        detect_chords_by_bar(melodic_notes, beat_grid.sec_to_beat, beat_grid.time_sig_num, num_bars, key_info)
        if show_chords
        else None
    )

    # Trim any all-rest trailing measures before engraving PDF
    num_bars, chords_by_bar = strip_trailing_silence(staves, chords_by_bar)

    score_title = title or parsed.title
    subtitle = (
        f"{key_info.display_name}  •  {beat_grid.time_sig_num}/{beat_grid.time_sig_den}  •  "
        f"{cfg.name}  •  Beat Grid: {beat_grid.source}"
    )

    _emit(json_progress, 0.76, "Engraving vector PDF with LilyPond 2.24.4...")
    ly_src = generate_lilypond_source(
        title=score_title,
        subtitle=subtitle,
        key_info=key_info,
        beat_grid=beat_grid,
        staves=staves,
        cfg=cfg,
        chords_by_bar=chords_by_bar,
        dynamics_by_tick=dynamics_by_tick,
        pedals_by_tick=pedals_by_tick,
        enable_fingerings=show_fingerings,
    )
    pdf_out = compile_lilypond_to_pdf(ly_src, output_pdf)

    xml_out = None
    if save_musicxml:
        _emit(json_progress, 0.90, "Exporting editable MusicXML...")
        xml_path = os.path.splitext(pdf_out)[0] + ".musicxml"
        xml_out = export_musicxml(score_title, key_info, beat_grid, staves, cfg, xml_path)

    elapsed = time.perf_counter() - t0
    summary = {
        "type": "done",
        "progress": 1.0,
        "output_pdf": pdf_out,
        "output_musicxml": xml_out,
        "bars": num_bars,
        "key": key_info.display_name,
        "time_sig": f"{beat_grid.time_sig_num}/{beat_grid.time_sig_den}",
        "bpm": beat_grid.avg_bpm,
        "beat_source": beat_grid.source,
        "difficulty": cfg.name,
        "layout": resolved_layout,
        "elapsed_sec": round(elapsed, 2),
    }
    if json_progress:
        print(json.dumps(summary), flush=True)
    else:
        print(
            f"Engraved {num_bars} bars ({key_info.display_name}, {beat_grid.avg_bpm} BPM, {cfg.name}) "
            f"in {elapsed:.2f}s -> {pdf_out}",
            flush=True,
        )
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="grandvirtuoso-sheet",
        description="GrandVirtuoso AI Human-Playable Sheet Music PDF Engraver (Auto GPU / iGPU / CPU)",
    )
    parser.add_argument("input_midi", help="Input MIDI file (.mid, .midi)")
    parser.add_argument("output_pdf", nargs="?", help="Output PDF path (.pdf)")
    parser.add_argument("--audio", default=None, help="Optional source audio for Beat This! neural barline alignment")
    parser.add_argument("--difficulty", choices=["standard", "easy", "virtuoso"], default="standard")
    parser.add_argument("--layout", choices=["auto", "piano-reduction", "full-score"], default="auto")
    parser.add_argument("--gpu-beats", dest="gpu_beats", action="store_true", default=True)
    parser.add_argument("--no-gpu-beats", dest="gpu_beats", action="store_false")
    parser.add_argument("--chords", dest="chords", action="store_true", default=True)
    parser.add_argument("--no-chords", dest="chords", action="store_false")
    parser.add_argument("--pedals", dest="pedals", action="store_true", default=True)
    parser.add_argument("--no-pedals", dest="pedals", action="store_false")
    parser.add_argument("--fingerings", dest="fingerings", action="store_true", default=False)
    parser.add_argument("--no-fingerings", dest="fingerings", action="store_false")
    parser.add_argument("--musicxml", action="store_true", default=False)
    parser.add_argument("--title", default=None)
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "igpu", "xpu", "directml", "mps", "cpu"],
        default="auto",
    )
    parser.add_argument("--json-progress", action="store_true")

    args = parser.parse_args(argv)
    try:
        generate_sheet_pdf(
            input_midi=args.input_midi,
            output_pdf=args.output_pdf,
            audio_path=args.audio,
            difficulty=args.difficulty,
            layout=args.layout,
            use_gpu_beats=args.gpu_beats,
            show_chords=args.chords,
            show_pedals=args.pedals,
            show_fingerings=args.fingerings,
            save_musicxml=args.musicxml,
            title=args.title,
            device=args.device,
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
