#!/usr/bin/env python3
"""Verification Suite for AI PDF Sheet Music -> Bar-Locked MIDI & MusicXML (pdf_omr)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import mido

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pdf_omr.musicxml_post import musicxml_to_precision_midi  # noqa: E402
from pdf_omr.omr_to_midi import _merge_page_musicxmls  # noqa: E402
from pdf_omr.sheet_metadata import SheetMetadata  # noqa: E402

OMR_CLI = "/home/quocanh/.local/bin/grandvirtuoso-omr"
SHEET_CLI = "/home/quocanh/.local/bin/grandvirtuoso-sheet"
GT_MIDI = "/home/quocanh/Documents/MIDI/Memories_of_Kindness_piano_clean_v3.mid"


def _note_ticks(track: mido.MidiTrack):
    """Extract [(start_tick, end_tick, pitch, velocity), ...] from a Mido track."""
    abs_t = 0
    opens = {}
    out = []
    for msg in track:
        abs_t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            opens.setdefault(msg.note, []).append((abs_t, msg.velocity))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if opens.get(msg.note):
                st, vel = opens[msg.note].pop(0)
                out.append((st, abs_t, msg.note, vel))
    return sorted(out)


def verify_bar_locking_ties_and_dynamics() -> None:
    print("=== 1. Testing Bar-Locked MusicXML->MIDI Invariants (Ties, Sync, Key/Time Sig, Dynamics) ===")
    sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN"
  "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano RH</part-name></score-part>
    <score-part id="P2"><part-name>Piano LH</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>-3</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <direction><direction-type><dynamics><pp/></dynamics></direction-type></direction>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>8</duration><type>half</type></note>
      <note>
        <pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch>
        <duration>8</duration><type>half</type>
        <tie type="start"/>
      </note>
    </measure>
    <measure number="2">
      <note>
        <pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch>
        <duration>8</duration><type>half</type>
        <tie type="stop"/>
      </note>
      <direction><direction-type><dynamics><ff/></dynamics></direction-type></direction>
      <note>
        <pitch><step>E</step><alter>-1</alter><octave>5</octave></pitch>
        <duration>8</duration><type>half</type>
        <notations><articulations><staccato/></articulations></notations>
      </note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes>
        <divisions>4</divisions>
        <key><fifths>-3</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
      </attributes>
      <!-- Intentionally missing beat 4 (only 3 quarter-beats) to simulate an OMR missed rest! -->
      <note><pitch><step>E</step><alter>-1</alter><octave>3</octave></pitch><duration>12</duration><type>half</type><dot/></note>
    </measure>
    <measure number="2">
      <note><pitch><step>B</step><alter>-1</alter><octave>2</octave></pitch><duration>16</duration><type>whole</type></note>
    </measure>
  </part>
</score-partwise>
"""
    with tempfile.TemporaryDirectory() as td:
        xml_p = os.path.join(td, "test_omr.musicxml")
        mid_p = os.path.join(td, "test_omr.mid")
        with open(xml_p, "w", encoding="utf-8") as f:
            f.write(sample_xml)

        meta = musicxml_to_precision_midi(xml_p, mid_p, bpm_override=120.0)
        assert meta["key"] == "Eb", f"Expected Eb key sig, got {meta['key']}"
        assert meta["time_sig"] == "4/4", f"Expected 4/4, got {meta['time_sig']}"
        assert meta["bpm"] == 120.0

        mf = mido.MidiFile(mid_p)
        key_msgs = [m for m in mf.tracks[0] if m.type == "key_signature"]
        ts_msgs = [m for m in mf.tracks[0] if m.type == "time_signature"]
        assert key_msgs and key_msgs[0].key == "Eb"
        assert ts_msgs and (ts_msgs[0].numerator, ts_msgs[0].denominator) == (4, 4)

        rh_notes = _note_ticks(mf.tracks[1])
        lh_notes = _note_ticks(mf.tracks[2])

        # Verify tied Bb4 (pitch 70) across bar 1 beat 3 -> bar 2 beat 3 merged into 1 single 4-beat note
        bb_notes = [n for n in rh_notes if n[2] == 70]
        assert len(bb_notes) == 1, f"Expected 1 tied Bb4 note, got {bb_notes}"
        assert bb_notes[0][0] == 960 and bb_notes[0][1] == 2880, f"Unexpected tied span: {bb_notes[0]}"

        # Verify dynamics + staccato: G4 (pp) vel << Eb5 (ff) vel, Eb5 shortened by staccato
        g4 = next(n for n in rh_notes if n[2] == 67)
        eb5 = next(n for n in rh_notes if n[2] == 75)
        assert eb5[3] >= g4[3] + 40, f"Expected ff > pp velocity contrast, got pp={g4[3]} ff={eb5[3]}"
        assert (eb5[1] - eb5[0]) <= 600, f"Expected staccato half-note shortening (<600 ticks), got {eb5[1]-eb5[0]}"

        # Verify cross-staff bar locking: even though LH bar 1 only had 3 beats, LH bar 2 MUST start at exact beat 5 (tick 1920)!
        lh_bar2 = lh_notes[1]
        assert lh_bar2[0] == 1920, f"LH bar 2 drifted to tick {lh_bar2[0]} instead of 1920!"
        print("  Unit checks OK: Eb Major 4/4, tie=1920 ticks, pp/ff dynamics, bar2 lock=1920 ticks")


def verify_minor_key_detection() -> None:
    print("\n=== 2. Testing Relative Minor Key Detection (E Minor vs G Major) ===")
    em_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
        <key><fifths>1</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
      </attributes>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><type>quarter</type><staff>1</staff></note>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>2</duration><type>quarter</type><staff>1</staff></note>
      <note><pitch><step>B</step><octave>4</octave></pitch><duration>2</duration><type>quarter</type><staff>1</staff></note>
      <note><pitch><step>D</step><alter>1</alter><octave>5</octave></pitch><duration>2</duration><type>quarter</type><staff>1</staff></note>
      <backup><duration>8</duration></backup>
      <note><pitch><step>E</step><octave>3</octave></pitch><duration>4</duration><type>half</type><staff>2</staff></note>
      <note><pitch><step>B</step><octave>2</octave></pitch><duration>4</duration><type>half</type><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>8</duration><type>whole</type><staff>1</staff></note>
      <backup><duration>8</duration></backup>
      <note><pitch><step>E</step><octave>2</octave></pitch><duration>8</duration><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    with tempfile.TemporaryDirectory() as td:
        xml_p = os.path.join(td, "em.musicxml")
        mid_p = os.path.join(td, "em.mid")
        with open(xml_p, "w", encoding="utf-8") as f:
            f.write(em_xml)
        meta = musicxml_to_precision_midi(xml_p, mid_p, bpm_override=92.0)
        assert meta["key"] == "Em", f"Expected Em (not G!), got {meta}"
        assert meta["key_label"] == "E Minor", f"Expected E Minor, got {meta}"
        mf = mido.MidiFile(mid_p)
        k_msgs = [m for m in mf.tracks[0] if m.type == "key_signature"]
        assert k_msgs and k_msgs[0].key == "Em"
        print("  Minor Key Check OK: detected 'Em' (E Minor) from 1-sharp score.")


def verify_multipage_merger_divisions_and_stray_key_repair() -> None:
    print("\n=== 3. Testing Multi-Page Merger (Divisions Change & Stray Key Repair) ===")
    def _page_xml(div: int, fifths: int, step: str = "B", include_time: bool = True) -> str:
        t_xml = "<time><beats>4</beats><beat-type>4</beat-type></time>" if include_time else ""
        return f"""<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>{div}</divisions>
        <key><fifths>{fifths}</fifths></key>
        {t_xml}
        <clef number="1"><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>{step}</step><octave>4</octave></pitch><duration>{div * 4}</duration></note>
    </measure>
  </part>
</score-partwise>"""

    with tempfile.TemporaryDirectory() as td:
        p1, p2, p3 = os.path.join(td, "p1.musicxml"), os.path.join(td, "p2.musicxml"), os.path.join(td, "p3.musicxml")
        merged = os.path.join(td, "merged.musicxml")
        with open(p1, "w") as f:
            f.write(_page_xml(4, -1, "C"))
        with open(p2, "w") as f:
            f.write(_page_xml(8, -1, "C"))
        # Page 3 switches back to div=4 AND has stray fifths=0 on a B4 note (should become Bb4!)
        with open(p3, "w") as f:
            f.write(_page_xml(4, 0, "B"))

        _merge_page_musicxmls([p1, p2, p3], merged, sheet_meta=SheetMetadata(bpm=167.0, key_fifths=-1, key_mode="minor"))
        root = ET.parse(merged).getroot()
        ms = root.find("part").findall("measure")
        assert len(ms) == 3
        assert ms[1].findtext("./attributes/divisions") == "8", "Page 2 div=8 should be preserved"
        assert ms[2].findtext("./attributes/divisions") == "4", "Page 3 div=4 MUST NOT be stripped after div=8!"
        assert ms[2].find("./attributes/key") is None, "Repaired matching key should be deduplicated on Page 3"
        assert ms[2].findtext("note/pitch/alter") == "-1", "Stray key repair must flatten B->Bb on Page 3!"

        mid_p = os.path.join(td, "merged.mid")
        meta = musicxml_to_precision_midi(merged, mid_p)
        assert meta["bpm"] == 167.0, f"Expected injected 167 BPM from XML, got {meta['bpm']}"
        mf = mido.MidiFile(mid_p)
        b_notes = _note_ticks(mf.tracks[1])
        assert b_notes[2][2] == 70, f"Expected repaired Bb4 (MIDI 70), got {b_notes[2][2]}"
        assert (b_notes[2][1] - b_notes[2][0]) > 1600, f"Expected full whole-note length on Page 3, got {b_notes[2]}"
        print("  Multi-page Merger OK: Page 2 div=8 -> Page 3 div=4 preserved, stray key repaired (B->Bb), 167 BPM embedded.")


def verify_real_pdf_roundtrip() -> None:
    print("\n=== 4. Testing Real Multi-Page Piano PDF -> HOMR Neural OMR -> Auto Tempo & Key MIDI ===")
    with tempfile.TemporaryDirectory() as td:
        src_mid = os.path.join(td, "clip.mid")
        mf_gt = mido.MidiFile(GT_MIDI)
        ppq = mf_gt.ticks_per_beat
        # Keep first 16 beats (~12s at 80 BPM) so LilyPond engraves ~4 crisp bars
        max_tick = ppq * 16
        mf_clip = mido.MidiFile(type=1, ticks_per_beat=ppq)
        for trk in mf_gt.tracks:
            ntrk = mido.MidiTrack()
            acc = 0
            for msg in trk:
                acc += msg.time
                if acc > max_tick and not msg.is_meta:
                    continue
                if msg.is_meta and msg.type == "end_of_track":
                    continue
                ntrk.append(msg.copy())
            ntrk.append(mido.MetaMessage("end_of_track", time=0))
            mf_clip.tracks.append(ntrk)
        mf_clip.save(src_mid)

        pdf_p = os.path.join(td, "clip_Sheet.pdf")
        subprocess.run([SHEET_CLI, src_mid, pdf_p, "--difficulty", "standard"], check=True)
        assert os.path.isfile(pdf_p) and os.path.getsize(pdf_p) > 5000

        out_mid = os.path.join(td, "recognized_OMR.mid")
        out_xml = os.path.join(td, "recognized_OMR.musicxml")
        proc = subprocess.run(
            [OMR_CLI, pdf_p, out_mid, "--musicxml", "--device", "auto", "--json-progress"],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        summary = json.loads(proc.stdout.strip().splitlines()[-1])

        assert os.path.isfile(out_mid) and os.path.getsize(out_mid) > 100
        assert os.path.isfile(out_xml) and os.path.getsize(out_xml) > 500
        assert 78.0 <= float(summary["bpm"]) <= 82.0, f"Expected ~80 BPM auto-detected from sheet, got {summary}"
        assert summary["key"] == "B", f"Expected B Major key, got {summary}"

        mf_out = mido.MidiFile(out_mid)
        rec_pitches = []
        for trk in mf_out.tracks[1:]:
            rec_pitches.extend(n[2] for n in _note_ticks(trk))

        src_pitches = []
        for trk in mf_clip.tracks:
            for msg in trk:
                if msg.type == "note_on" and msg.velocity > 0:
                    src_pitches.append(msg.note)

        overlap = len(set(rec_pitches) & set(src_pitches)) / max(1, len(set(src_pitches)))
        print(
            f"  Round-trip PDF->MIDI OK: tracks={len(mf_out.tracks)-1}, notes={len(rec_pitches)}, "
            f"bpm={summary['bpm']} ({summary['bpm_source']}), key={summary['key_label']}, "
            f"unique_pitch_overlap={overlap:.2f}, MusicXML={os.path.getsize(out_xml)//1024} KB"
        )
        assert len(rec_pitches) >= 12, f"Expected >= 12 recognized notes, got {len(rec_pitches)}"
        assert overlap >= 0.50, f"Expected >= 0.50 pitch overlap on clean engraved PDF, got {overlap:.2f}"


def main() -> int:
    verify_bar_locking_ties_and_dynamics()
    verify_minor_key_detection()
    verify_multipage_merger_divisions_and_stray_key_repair()
    verify_real_pdf_roundtrip()
    print("\nALL PDF-TO-MIDI (HOMR OMR) VERIFICATION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
