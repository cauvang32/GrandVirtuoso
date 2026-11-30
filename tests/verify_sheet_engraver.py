"""End-to-end verification suite for GrandVirtuoso Playable Sheet Music PDF Studio."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import wave
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from ai_transcriber.postprocess import NoteEvent
from grandvirtuoso.midi_parser import parse_midi
from sheet_engraver.beat_tracker import build_beat_grid
from sheet_engraver.generate_sheet import generate_sheet_pdf
from sheet_engraver.playability import DIFFICULTIES, assign_hands_playable

SOLO_MIDI = "/home/quocanh/Documents/MIDI/Memories_of_Kindness_piano_clean_v3.mid"
MULTI_MIDI = "/home/quocanh/Documents/MIDI/7_years_-_Lukas_Graham_(Piano-Voice-Guitar).mid"
AI_CLI = "/home/quocanh/.local/bin/grandvirtuoso-ai"
SHEET_CLI = "/home/quocanh/.local/bin/grandvirtuoso-sheet"


def _assert_valid_pdf(path: str, min_bytes: int = 15000) -> None:
    assert os.path.isfile(path), f"Missing PDF: {path}"
    size = os.path.getsize(path)
    assert size >= min_bytes, f"PDF too small ({size} bytes): {path}"
    with open(path, "rb") as f:
        hdr = f.read(5)
    assert hdr == b"%PDF-", f"Invalid PDF header {hdr!r} in {path}"


def _max_simultaneous_span_and_polyphony(notes: list[NoteEvent], grid, grid_div: int) -> tuple[int, int]:
    by_tick: dict[int, list[NoteEvent]] = defaultdict(list)
    for n in notes:
        t = max(0, int(round(grid.sec_to_beat(n.start) * grid_div)))
        by_tick[t].append(n)
    max_span = 0
    max_poly = 0
    for grp in by_tick.values():
        pitches = sorted({n.pitch for n in grp})
        if len(pitches) > max_poly:
            max_poly = len(pitches)
        if len(pitches) >= 2:
            max_span = max(max_span, pitches[-1] - pitches[0])
    return max_span, max_poly


def test_solo_piano_difficulties(work_dir: str) -> str:
    print("[1/3] Testing Solo Piano PDF engraving (standard / easy / virtuoso)...")
    assert os.path.isfile(SOLO_MIDI), f"Missing sample MIDI: {SOLO_MIDI}"

    # Verify ergonomic hand-span & polyphony invariants directly
    parsed = parse_midi(SOLO_MIDI)
    melodic = [NoteEvent(n.start, n.end, n.pitch, n.velocity) for n in parsed.notes if n.channel != 9]
    grid = build_beat_grid(parsed, audio_path=None, use_gpu_beats=False)

    for diff_key, max_span_limit, max_poly_limit in [
        ("standard", 14, 4),
        ("easy", 12, 2),
        ("virtuoso", 16, 5),
    ]:
        cfg = DIFFICULTIES[diff_key]
        rh, lh = assign_hands_playable(melodic, grid, cfg)
        assert len(rh) > 50 and len(lh) > 50, f"Too few notes assigned in {diff_key}"
        for hand_name, hand_notes in [("RH", rh), ("LH", lh)]:
            sp, poly = _max_simultaneous_span_and_polyphony(hand_notes, grid, cfg.grid_div)
            assert sp <= max_span_limit, f"{diff_key} {hand_name} span {sp} > {max_span_limit}"
            assert poly <= max_poly_limit, f"{diff_key} {hand_name} poly {poly} > {max_poly_limit}"
        print(f"  - Invariants OK for '{diff_key}': RH={len(rh)} notes, LH={len(lh)} notes")

    std_pdf = ""
    for diff_key in ("standard", "easy", "virtuoso"):
        out_pdf = os.path.join(work_dir, f"Memories_{diff_key}.pdf")
        res = generate_sheet_pdf(
            input_midi=SOLO_MIDI,
            output_pdf=out_pdf,
            difficulty=diff_key,
            layout="auto",
            use_gpu_beats=False,
            show_chords=True,
            show_pedals=True,
            show_fingerings=(diff_key == "easy"),
        )
        _assert_valid_pdf(out_pdf, min_bytes=15000)
        print(
            f"  - PDF '{diff_key}' OK ({os.path.getsize(out_pdf)//1024} KB, "
            f"{res['bars']} bars, {res['key']}, {res['elapsed_sec']}s)"
        )
        if diff_key == "standard":
            std_pdf = out_pdf
    return std_pdf


def _synthesize_test_mp3(mp3_path: str, duration_sec: float = 15.0) -> None:
    """Create a clean 15s 120 BPM C-major piano-like progression MP3."""
    sr = 44100
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False, dtype=np.float32)
    sig = np.zeros_like(t)

    # 4-bar chord progression at 120 BPM (2.0s per bar): C - Am - F - G, repeated
    chords = [
        [48, 60, 64, 67, 72],
        [45, 57, 60, 64, 69],
        [41, 53, 57, 60, 65],
        [43, 55, 59, 62, 67],
    ]
    melody = [72, 74, 76, 72, 69, 72, 74, 69, 65, 69, 72, 69, 67, 71, 74, 72]

    # Bass chords every half note (1.0s)
    for step in range(int(duration_sec / 1.0)):
        start_s = 0.25 + step * 1.0
        if start_s >= duration_sec - 0.3:
            break
        chord = chords[(step // 2) % len(chords)]
        i0 = int(start_s * sr)
        dur = min(int(0.9 * sr), len(sig) - i0)
        tt = np.arange(dur, dtype=np.float32) / sr
        env = np.exp(-3.2 * tt) * (1.0 - np.exp(-180.0 * tt))
        for p in chord[:4]:
            f0 = 440.0 * (2.0 ** ((p - 69) / 12.0))
            sig[i0 : i0 + dur] += 0.14 * env * (np.sin(2 * np.pi * f0 * tt) + 0.25 * np.sin(4 * np.pi * f0 * tt))

    # Melody every quarter note (0.5s)
    for step in range(int(duration_sec / 0.5)):
        start_s = 0.25 + step * 0.5
        if start_s >= duration_sec - 0.2:
            break
        p = melody[step % len(melody)]
        i0 = int(start_s * sr)
        dur = min(int(0.45 * sr), len(sig) - i0)
        tt = np.arange(dur, dtype=np.float32) / sr
        env = np.exp(-4.5 * tt) * (1.0 - np.exp(-200.0 * tt))
        f0 = 440.0 * (2.0 ** ((p - 69) / 12.0))
        sig[i0 : i0 + dur] += 0.22 * env * (np.sin(2 * np.pi * f0 * tt) + 0.3 * np.sin(4 * np.pi * f0 * tt))

    peak = float(np.max(np.abs(sig))) or 1.0
    pcm = (np.clip(sig / peak * 0.85, -1.0, 1.0) * 32767.0).astype(np.int16)
    wav_path = mp3_path + ".wav"
    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", wav_path, "-b:a", "192k", mp3_path],
        check=True,
    )
    os.remove(wav_path)


def test_rtx4060_mp3_to_sheet_pipeline(work_dir: str) -> None:
    print("[2/3] Testing RTX 4060 end-to-end MP3 -> AI MIDI -> Playable Sheet PDF + MusicXML...")
    mp3_path = os.path.join(work_dir, "rtx4060_piano_test.mp3")
    mid_path = os.path.join(work_dir, "rtx4060_piano_test.mid")
    pdf_path = os.path.join(work_dir, "rtx4060_piano_test_Sheet.pdf")
    xml_path = os.path.join(work_dir, "rtx4060_piano_test_Sheet.musicxml")

    _synthesize_test_mp3(mp3_path, duration_sec=15.0)
    subprocess.run(
        [AI_CLI, mp3_path, mid_path, "--mode", "solo"],
        check=True,
    )
    assert os.path.isfile(mid_path) and os.path.getsize(mid_path) > 100, "AI MIDI failed"

    proc = subprocess.run(
        [
            SHEET_CLI,
            mid_path,
            pdf_path,
            "--audio",
            mp3_path,
            "--difficulty",
            "standard",
            "--musicxml",
            "--json-progress",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    import json
    done_obj = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            obj = json.loads(line)
            if obj.get("type") == "done":
                done_obj = obj
    assert done_obj is not None, f"Missing done JSON event:\n{proc.stdout}\n{proc.stderr}"
    beat_src = done_obj.get("beat_source", "")
    assert "RTX 4060" in beat_src or "Beat This!" in beat_src, (
        f"Expected Beat This! RTX 4060 beat source, got {beat_src!r}\n{proc.stdout}"
    )
    _assert_valid_pdf(pdf_path, min_bytes=10000)
    assert os.path.isfile(xml_path) and os.path.getsize(xml_path) > 500, "Missing MusicXML"
    print(
        f"  - RTX 4060 MP3->MIDI->Sheet PDF+MusicXML OK "
        f"(PDF {os.path.getsize(pdf_path)//1024} KB, XML {os.path.getsize(xml_path)//1024} KB)"
    )


def test_multi_instrument_layouts(work_dir: str) -> None:
    print("[3/3] Testing Multi-Instrument MIDI (full-score & piano-reduction)...")
    assert os.path.isfile(MULTI_MIDI), f"Missing multi-instrument MIDI: {MULTI_MIDI}"

    for layout in ("full-score", "piano-reduction"):
        out_pdf = os.path.join(work_dir, f"7_years_{layout}.pdf")
        res = generate_sheet_pdf(
            input_midi=MULTI_MIDI,
            output_pdf=out_pdf,
            difficulty="standard",
            layout=layout,
            use_gpu_beats=False,
            show_chords=True,
            show_pedals=True,
        )
        _assert_valid_pdf(out_pdf, min_bytes=15000)
        assert res["layout"] == layout, f"Expected layout {layout}, got {res['layout']}"
        print(
            f"  - Layout '{layout}' OK ({os.path.getsize(out_pdf)//1024} KB, "
            f"{res['bars']} bars, {res['elapsed_sec']}s)"
        )


def main() -> int:
    work_dir = tempfile.mkdtemp(prefix="gv_sheet_verify_")
    keep_preview = os.environ.get("GV_KEEP_PREVIEW_PDF", "").strip()
    try:
        std_pdf = test_solo_piano_difficulties(work_dir)
        if keep_preview and std_pdf:
            shutil.copy2(std_pdf, keep_preview)
            print(f"  - Saved preview PDF to {keep_preview}")
        test_rtx4060_mp3_to_sheet_pipeline(work_dir)
        test_multi_instrument_layouts(work_dir)
        print("ALL SHEET ENGRAVER VERIFICATION TESTS PASSED!")
        return 0
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
