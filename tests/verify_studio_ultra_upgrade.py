#!/usr/bin/env python3
"""Comprehensive Verification & Benchmark Suite for Studio Ultra & Complete Instrument Kit."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from typing import Dict, List, Tuple

import mido
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

MUS_PY = os.path.join(REPO_ROOT, "muscriptor_venv", "bin", "python")
AI_PY = os.path.join(REPO_ROOT, "ai_venv", "bin", "python")
STUDIO_WORKER = os.path.join(REPO_ROOT, "ai_transcriber", "studio_hybrid_worker.py")


def run_unit_checks() -> None:
    """Verify GM 0..127 coverage, 4096-pt stereo-max analyzer, GM canonization, drum kits, and tempo map."""
    print("=== 1. Unit Verification (34-Family Kit, Analyzer, Canonization, Tempo Map) ===")
    from ai_transcriber.instrument_recognizer_helper import map_gm_to_muscriptor_group
    from ai_transcriber.instruments import TARGET_BY_KEY, TARGET_INSTRUMENTS, program_to_instrument_key
    from ai_transcriber.postprocess import NoteEvent, StemTranscription, write_midi_file
    from ai_transcriber.studio_hybrid_worker import (
        _HarmonicAnalyzer,
        _canonicalize_gm_program,
        _remap_other_track,
        _select_drum_kit_program,
    )

    assert len(TARGET_INSTRUMENTS) >= 32, f"Expected >= 32 instrument specs, got {len(TARGET_INSTRUMENTS)}"
    for p in range(128):
        k = program_to_instrument_key(p, False)
        assert k in TARGET_BY_KEY, f"GM {p} mapped to unknown key {k}"
        if 96 <= p <= 127:
            assert k != "synth_lead", f"GM {p} should not dump into synth_lead (got {k})"
        if p <= 119:
            grp = map_gm_to_muscriptor_group(p, False)
            assert grp is not None, f"map_gm_to_muscriptor_group({p}) returned None"
    assert program_to_instrument_key(0, True) == "drums"
    assert map_gm_to_muscriptor_group(0, True) == "drums"

    # Dual-resolution stereo-max analyzer: low-bass semitone separation & inverted-phase stereo resilience
    sr = 16000
    t = np.arange(int(sr * 1.0), dtype=np.float32) / float(sr)
    f_e1 = 440.0 * (2.0 ** ((28 - 69) / 12.0))  # 41.20 Hz
    sig_e1 = 0.5 * np.sin(2.0 * np.pi * f_e1 * t) + 0.25 * np.sin(4.0 * np.pi * f_e1 * t)
    an_e1 = _HarmonicAnalyzer(sig_e1)
    db_28 = an_e1.db(28, 0.35, 0.2)
    db_29 = an_e1.db(29, 0.35, 0.2)
    assert db_28 > db_29 + 3.0, f"Dual-res analyzer failed E1 vs F1 separation: db28={db_28:.1f}, db29={db_29:.1f}"

    f_c2 = 440.0 * (2.0 ** ((36 - 69) / 12.0))  # 65.41 Hz
    sig_c2 = 0.5 * np.sin(2.0 * np.pi * f_c2 * t)
    an_c2 = _HarmonicAnalyzer(sig_c2)
    assert an_c2.db(36, 0.35, 0.2) > an_c2.db(37, 0.35, 0.2) + 5.0

    # Wide-panned out-of-phase A4 (440 Hz): L = +sin, R = -sin -> (L+R)/2 would cancel, stereo-max must detect!
    sig_a4 = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo_oop = np.stack([sig_a4, -sig_a4], axis=1)
    an_oop = _HarmonicAnalyzer(stereo_oop)
    db_69 = an_oop.db(69, 0.25, 0.2)
    assert db_69 > -15.0, f"Stereo-max failed inverted-phase detection: db69={db_69:.1f}"

    # GM canonization
    assert _canonicalize_gm_program(44, "String Ensemble", [60, 64])[0] == 48
    assert _canonicalize_gm_program(80, "Synth Lead", [72], style="auto")[0] == 81
    assert _canonicalize_gm_program(80, "Synth Lead", [72], style="chiptune")[0] == 80
    assert _canonicalize_gm_program(72, "Flutes", [74, 76])[0] == 73
    assert _canonicalize_gm_program(72, "Piccolo", [88, 91])[0] == 72
    assert _canonicalize_gm_program(88, "New Age", [60])[0] == 89

    # _remap_other_track preserves EP, Harpsichord, Harp, Koto, Synth Bass; remaps bleed only when stem active
    dummy_notes = np.array([[0.0, 0.4, 60, 80], [0.5, 0.9, 64, 80]], dtype=np.float64)
    assert _remap_other_track("Electric Piano", 4, dummy_notes, {"piano": True})[0] == 4
    assert _remap_other_track("Harpsichord", 6, dummy_notes, {"piano": True})[0] == 6
    assert _remap_other_track("Harp", 46, dummy_notes, {"guitar": True})[0] == 46
    assert _remap_other_track("Koto", 107, dummy_notes, {"guitar": True})[0] == 107
    assert _remap_other_track("Synth Bass", 38, dummy_notes, {"bass": True})[0] == 38
    assert _remap_other_track("Piano", 0, dummy_notes, {"piano": False})[0] == 0
    assert _remap_other_track("Piano", 0, dummy_notes, {"piano": True})[0] != 0

    # Drum kit selector
    assert _select_drum_kit_program("auto", "orchestra", [], {"model": "orchestral"}, 0.0)[0] == 48
    assert _select_drum_kit_program("auto", "edm", [], {}, 0.3)[0] == 25
    assert _select_drum_kit_program("auto", "vpop", [(0.0, 0.1, 39, 90), (0.5, 0.6, 38, 90)], {}, 0.3)[0] == 24
    assert _select_drum_kit_program("auto", "rock", [], {}, 0.0)[0] == 16
    assert _select_drum_kit_program("auto", "jazz", [], {}, 0.0)[0] == 32
    assert _select_drum_kit_program("auto", "acoustic", [], {}, 0.0)[0] == 40
    assert _select_drum_kit_program("auto", "auto", [(0.0, 0.1, 36, 90), (0.5, 0.6, 38, 90)], {}, 0.0)[0] == 0

    # Variable BeatGrid tempo-map export + zero channel collisions for 15 melodic stems + drums
    class _DummyGrid:
        beat_times = [0.0, 0.5, 1.0, 1.55, 2.1, 2.65]
        downbeat_times = [0.0, 2.1]
        time_sig_num = 4
        time_sig_den = 4
        avg_bpm = 115.0

    with tempfile.TemporaryDirectory() as tmpd:
        out_m = os.path.join(tmpd, "test_15ch.mid")
        stems = [
            StemTranscription(f"Inst_{i}", i * 5, 0, [NoteEvent(0.2 * i, 0.2 * i + 0.4, 60 + (i % 12), 85)])
            for i in range(15)
        ] + [StemTranscription("Drum Kit", 0, 9, [NoteEvent(0.0, 0.1, 36, 100)], is_drum=True)]
        write_midi_file(out_m, stems, bpm=115.0, split_hands=False, beat_grid=_DummyGrid())
        mid = mido.MidiFile(out_m)
        tempo_msgs = [m for m in mid.tracks[0] if m.type == "set_tempo"]
        assert len(tempo_msgs) >= 2, f"Expected variable tempo events from BeatGrid, got {len(tempo_msgs)}"
        ch_progs: Dict[int, set] = {}
        for trk in mid.tracks[1:]:
            progs = {m.program for m in trk if m.type == "program_change"}
            chs = {m.channel for m in trk if m.type == "note_on"}
            for ch in chs:
                if ch != 9:
                    ch_progs.setdefault(ch, set()).update(progs)
        for ch, ps in ch_progs.items():
            assert len(ps) <= 1, f"Channel {ch} collision across programs: {ps}"

    print("  All unit checks PASSED!")


def _build_synthetic_9inst_midi(path: str, dur_sec: float = 16.0) -> Tuple[List[Tuple[float, int]], List[Tuple[float, int]]]:
    """Create a rich 9-instrument synthetic ground-truth MIDI and return (mel_gt, drum_gt)."""
    mid = mido.MidiFile(type=1, ticks_per_beat=480)
    mt = mido.MidiTrack()
    mt.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))  # 120 BPM (0.5s/beat)
    mt.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(mt)

    mel_gt: List[Tuple[float, int]] = []
    drum_gt: List[Tuple[float, int]] = []

    def add_track(name: str, ch: int, prog: int, notes: List[Tuple[float, float, int, int]], is_drum: bool = False):
        trk = mido.MidiTrack()
        trk.append(mido.MetaMessage("track_name", name=name, time=0))
        if not is_drum:
            trk.append(mido.Message("program_change", channel=ch, program=prog, time=0))
        raw = []
        for s, e, p, v in notes:
            if is_drum:
                drum_gt.append((s, p))
            else:
                mel_gt.append((s, p))
            ts = int(round(s * 960))
            te = max(ts + 24, int(round(e * 960)))
            raw.append((ts, 1, mido.Message("note_on", channel=ch, note=p, velocity=v, time=0)))
            raw.append((te, 0, mido.Message("note_off", channel=ch, note=p, velocity=0, time=0)))
        raw.sort(key=lambda x: (x[0], x[1]))
        pt = 0
        for tk, _o, msg in raw:
            trk.append(msg.copy(time=tk - pt))
            pt = tk
        trk.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(trk)

    # 1. Grand Piano (low-mid block chords on beats 1 & 3)
    piano_n = []
    chords = [(48, 55, 60), (53, 57, 60), (55, 59, 62), (48, 55, 60)]
    for b in range(int(dur_sec)):
        if b % 2 == 0:
            for p in chords[(b // 2) % len(chords)]:
                piano_n.append((float(b), float(b) + 0.85, p, 84))
    add_track("Grand Piano", 0, 0, piano_n)

    # 2. Electric Piano (off-beat Rhodes chords in bars without Brass)
    ep_n = []
    for b in range(int(dur_sec)):
        if b % 2 == 1:
            for p in (64, 67, 71):
                ep_n.append((b + 0.25, b + 0.85, p, 82))
    add_track("Electric Piano", 1, 4, ep_n)

    # 3. Acoustic Guitar (clean arpeggio in mid-register)
    gtr_n = []
    arp = [52, 55, 59, 62]
    for i in range(int(dur_sec * 2)):
        s = i * 0.5
        gtr_n.append((s, s + 0.40, arp[i % 4], 84))
    add_track("Acoustic Guitar", 2, 24, gtr_n)

    # 4. Electric Bass (steady root-5th bass line)
    bass_n = []
    b_pitches = [36, 43, 41, 43, 43, 38, 36, 40]
    for i in range(int(dur_sec * 2)):
        s = i * 0.5
        bass_n.append((s, s + 0.45, b_pitches[i % len(b_pitches)], 92))
    add_track("Electric Bass", 3, 33, bass_n)

    # 5. Violin solo (upper register 0..8s)
    vln_n = [(0.5 * i, 0.5 * i + 0.45, 76 + (i % 5) * 2, 96) for i in range(16)]
    add_track("Violin", 4, 40, vln_n)

    # 6. Flute solo (high register 8..15.5s)
    flt_n = [(8.0 + 0.5 * i, 8.0 + 0.5 * i + 0.42, 84 + (i % 4) * 2, 94) for i in range(15)]
    add_track("Flute", 5, 73, flt_n)

    # 7. Brass Section (punches on beats 2 & 4 in octave 4-5)
    brs_n = []
    for k in range(int(dur_sec // 2)):
        s = k * 2.0 + 1.0
        for p in (65, 69, 72):
            brs_n.append((s, s + 0.45, p, 90))
    add_track("Brass Section", 6, 61, brs_n)

    # 8. Synth Pad (long sustained low-mid fifths)
    pad_n = []
    for k in range(4):
        s = k * 4.0
        for p in (48, 55):
            pad_n.append((s, s + 3.8, p, 70))
    add_track("Synth Pad", 7, 89, pad_n)

    # 9. Drum Kit (Kick 36, Snare 38, Closed Hat 42, Crash 49)
    drm_n = []
    for b in range(int(dur_sec * 2)):
        s = b * 0.5
        if b % 2 == 0:
            drm_n.append((s, s + 0.1, 36, 105))
        else:
            drm_n.append((s, s + 0.1, 38, 100))
        drm_n.append((s, s + 0.08, 42, 80))
        drm_n.append((s + 0.25, s + 0.33, 42, 72))
        if b % 8 == 0:
            drm_n.append((s, s + 0.2, 49, 98))
    add_track("Drum Kit", 9, 0, drm_n, is_drum=True)

    mid.save(path)
    return mel_gt, drum_gt


def _match_onset_f1(gt: List[Tuple[float, int]], est: List[Tuple[float, int]], tol: float = 0.070) -> Tuple[float, float, float]:
    used = set()
    tp = 0
    for ts, p in sorted(gt):
        best_j = -1
        best_dt = tol
        for j, (es, ep) in enumerate(est):
            if j in used or ep != p:
                continue
            dt = abs(es - ts)
            if dt <= best_dt:
                best_dt = dt
                best_j = j
        if best_j >= 0:
            used.add(best_j)
            tp += 1
    prec = tp / float(max(1, len(est)))
    rec = tp / float(max(1, len(gt)))
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def run_synthetic_9inst_benchmark() -> None:
    """Render 9-instrument ground-truth mix and benchmark upgraded Studio Ultra."""
    print("\n=== 2. Synthetic 9-Instrument Ground-Truth Studio Ultra Benchmark ===")
    from grandvirtuoso.engine_bridge import EngineBridge, discover_soundfonts
    from grandvirtuoso.midi_parser import parse_midi

    piano_sfs, gm_sfs = discover_soundfonts()
    hq_gm = next((p for _n, p in gm_sfs if "MuseScore_General_HQ" in p), gm_sfs[0][1])
    sal_p = next((p for _n, p in piano_sfs if "Salamander" in p), piano_sfs[0][1])

    with tempfile.TemporaryDirectory() as tmpd:
        gt_mid = os.path.join(tmpd, "gt_9inst.mid")
        wav_p = os.path.join(tmpd, "gt_9inst.wav")
        out_mid = os.path.join(tmpd, "out_studio_ultra.mid")

        mel_gt, drum_gt = _build_synthetic_9inst_midi(gt_mid, dur_sec=16.0)
        pm_gt = parse_midi(gt_mid)

        eng = EngineBridge()
        try:
            eng.load_soundfonts(hq_gm, sal_p)
            eng.load_events(pm_gt.events, pm_gt.duration_sec)
            eng.export_audio(wav_p, "wav24")
        finally:
            eng.destroy()

        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                MUS_PY,
                STUDIO_WORKER,
                wav_p,
                out_mid,
                "--ai-python",
                AI_PY,
                "--vocals-mode",
                "leads-only",
                "--json-progress",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        dt = time.perf_counter() - t0
        summary = {}
        for line in proc.stdout.splitlines():
            try:
                msg = json.loads(line)
                if msg.get("type") == "done":
                    summary = msg
            except Exception:
                pass

        pm_est = parse_midi(out_mid)
        est_mel = [(n.start, n.pitch) for n in pm_est.notes if n.channel != 9]
        est_drm = [(n.start, n.pitch) for n in pm_est.notes if n.channel == 9]
        mp, mr, mf1 = _match_onset_f1(mel_gt, est_mel, tol=0.075)
        dp, dr, df1 = _match_onset_f1(drum_gt, est_drm, tol=0.075)

        ch_progs: Dict[int, set] = {}
        for trk in pm_est.tracks:
            if trk.channel != 9:
                ch_progs.setdefault(trk.channel, set()).add(trk.program)
        progs_out = sorted({trk.program for trk in pm_est.tracks if trk.channel != 9})

        print(f"  Elapsed: {dt:.2f}s | Peak VRAM: {summary.get('peak_vram_mb')} MB | Tracks: {len(pm_est.tracks)}")
        print(f"  Melodic P={mp:.3f} R={mr:.3f} F1={mf1:.3f} (GT={len(mel_gt)}, Est={len(est_mel)})")
        print(f"  Drums   P={dp:.3f} R={dr:.3f} F1={df1:.3f} (GT={len(drum_gt)}, Est={len(est_drm)})")
        print(f"  GM Programs detected: {progs_out}")
        for trk in pm_est.tracks:
            print(f"    trk[{trk.index}] ch={trk.channel:2d} prog={trk.program:3d} ({trk.instrument_name:26s}) notes={trk.note_count}")

        assert float(summary.get("peak_vram_mb", 0.0)) < 6800.0, f"Peak VRAM too high: {summary.get('peak_vram_mb')}"
        assert 44 not in progs_out, "GM 44 Tremolo Strings bug persisted"
        assert 80 not in progs_out, "GM 80 Square Lead bug persisted"
        assert all(len(ps) == 1 for ps in ch_progs.values()), f"Channel collision: {ch_progs}"
        assert len(pm_est.tracks) >= 5, f"Too few tracks detected: {len(pm_est.tracks)}"
        assert mf1 >= 0.45, f"Melodic F1 unexpectedly low: {mf1:.3f}"
        assert df1 >= 0.75, f"Drum F1 unexpectedly low: {df1:.3f}"


def _analyze_midi_stats(path: str) -> dict:
    from grandvirtuoso.midi_parser import parse_midi

    pm = parse_midi(path)
    n_sec = max(1, int(math.ceil(pm.duration_sec)))
    mel_cov = [0] * n_sec
    drm_p = Counter()
    for n in pm.notes:
        s = max(0, min(n_sec - 1, int(n.start)))
        e = max(s, min(n_sec - 1, int(n.end)))
        if n.channel == 9:
            drm_p[n.pitch] += 1
        else:
            for k in range(s, e + 1):
                mel_cov[k] += 1
    silent_pct = 100.0 * sum(1 for x in mel_cov if x == 0) / float(n_sec)
    progs = sorted({t.program for t in pm.tracks if t.channel != 9})
    return {
        "notes": len(pm.notes),
        "tracks": len(pm.tracks),
        "silent_pct": round(silent_pct, 2),
        "progs": progs,
        "drum_top": dict(drm_p.most_common(8)),
        "track_list": [(t.channel, t.program, t.instrument_name, t.note_count) for t in pm.tracks],
    }


def run_real_song_regression() -> None:
    """Compare upgraded Studio Ultra against existing *_AI.mid baselines on real songs."""
    print("\n=== 3. Real-Song Regression Comparison (outputs written to /tmp) ===")
    cases = [
        (
            "/home/quocanh/Music/Adam Downloads/Mitsukiyo/Blue Archive 3rd Anniversary (Original Soundtrack)/13 - Aoharu Band Arrange.m4a",
            "/home/quocanh/Music/Adam Downloads/Mitsukiyo/Blue Archive 3rd Anniversary (Original Soundtrack)/13 - Aoharu Band Arrange_AI.mid",
            "/tmp/gv_verify_aoharu.mid",
        ),
        (
            "/home/quocanh/Music/Adam Downloads/TINH HÀ ＂SAY HI＂/TINH HÀ ＂SAY HI＂, TẬP 4 - EP/05 - THẾ GIỚI CỦA ANH (feat. Dương Domic, WEAN, CONGB, buitruonglinh & Van Toan).m4a",
            "/home/quocanh/Music/Adam Downloads/TINH HÀ ＂SAY HI＂/TINH HÀ ＂SAY HI＂, TẬP 4 - EP/05 - THẾ GIỚI CỦA ANH (feat. Dương Domic, WEAN, CONGB, buitruonglinh & Van Toan)_AI.mid",
            "/tmp/gv_verify_the_gioi_cua_anh.mid",
        ),
    ]
    for src_aud, base_mid, tmp_out in cases:
        if not (os.path.isfile(src_aud) and os.path.isfile(base_mid)):
            print(f"  Skipping missing file: {src_aud}")
            continue
        base_st = _analyze_midi_stats(base_mid)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                MUS_PY,
                STUDIO_WORKER,
                src_aud,
                tmp_out,
                "--ai-python",
                AI_PY,
                "--vocals-mode",
                "leads-only",
                "--json-progress",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        dt = time.perf_counter() - t0
        summary = {}
        for line in proc.stdout.splitlines():
            try:
                msg = json.loads(line)
                if msg.get("type") == "done":
                    summary = msg
            except Exception:
                pass
        new_st = _analyze_midi_stats(tmp_out)
        print(f"\n  SONG: {os.path.basename(src_aud)} ({dt:.1f}s, peak_vram={summary.get('peak_vram_mb')} MB)")
        print(f"    BEFORE: tracks={base_st['tracks']} notes={base_st['notes']} silent_mel={base_st['silent_pct']}% progs={base_st['progs']} drums={base_st['drum_top']}")
        print(f"    AFTER : tracks={new_st['tracks']} notes={new_st['notes']} silent_mel={new_st['silent_pct']}% progs={new_st['progs']} drums={new_st['drum_top']}")
        for row in new_st["track_list"]:
            print(f"      ch={row[0]:2d} prog={row[1]:3d} {row[2]:28s} notes={row[3]}")
        assert 44 not in new_st["progs"], "GM 44 persisted in real song"
        assert 80 not in new_st["progs"], "GM 80 persisted in real song"
        assert float(summary.get("peak_vram_mb", 0.0)) < 6800.0, f"Peak VRAM too high: {summary.get('peak_vram_mb')}"


if __name__ == "__main__":
    run_unit_checks()
    run_synthetic_9inst_benchmark()
    if "--real" in sys.argv:
        run_real_song_regression()
