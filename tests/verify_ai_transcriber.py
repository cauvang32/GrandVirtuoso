#!/usr/bin/env python3
"""RTX 4060 AI Audio-to-MIDI Benchmark & Ground-Truth Note Onset F1 Verification."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from typing import List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grandvirtuoso.engine_bridge import ACOUSTIC_PRESETS, EngineBridge, discover_soundfonts  # noqa: E402
from grandvirtuoso.midi_parser import parse_midi  # noqa: E402

AI_CLI = "/home/quocanh/.local/bin/grandvirtuoso-ai"


def compute_onset_f1(ref_notes, est_notes, tol_sec: float = 0.055) -> Tuple[float, float, float]:
    """Compute note onset precision, recall, and F1 within tol_sec matching pitch & onset."""
    ref_sorted = sorted(ref_notes, key=lambda n: (n.start, n.pitch))
    est_sorted = sorted(est_notes, key=lambda n: (n.start, n.pitch))
    used_est = set()
    tp = 0
    for rn in ref_sorted:
        best_j = -1
        best_dt = tol_sec
        for j, en in enumerate(est_sorted):
            if j in used_est:
                continue
            if en.pitch != rn.pitch:
                continue
            dt = abs(en.start - rn.start)
            if dt <= best_dt:
                best_dt = dt
                best_j = j
        if best_j >= 0:
            used_est.add(best_j)
            tp += 1
    prec = tp / max(1, len(est_sorted))
    rec = tp / max(1, len(ref_sorted))
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def main() -> int:
    print("=== 1. Rendering 15s Ground-Truth Piano MP3 (320k) ===")
    piano_sfs, gm_sfs = discover_soundfonts()
    salamander = next(p for _, p in piano_sfs if "salamander" in p.lower())
    gt_midi = "/home/quocanh/Documents/MIDI/Memories_of_Kindness_piano_clean_v3.mid"
    pm_gt = parse_midi(gt_midi)
    clip_dur = 15.0
    gt_clip_events = [e for e in pm_gt.events if e.time_sec <= clip_dur]
    gt_clip_notes = [n for n in pm_gt.notes if n.start <= clip_dur - 0.15]

    with tempfile.TemporaryDirectory() as tmpd:
        piano_mp3 = os.path.join(tmpd, "piano_test.mp3")
        eng = EngineBridge()
        try:
            eng.load_soundfonts(gm_sfs[0][1], salamander)
            eng.set_dsp_config(ACOUSTIC_PRESETS["Recital Room"])
            eng.load_events(gt_clip_events, clip_dur)
            eng.export_audio(piano_mp3, "mp3")
        finally:
            eng.destroy()
        print(f"  Rendered MP3: {os.path.getsize(piano_mp3) / 1024:.1f} KB, GT notes={len(gt_clip_notes)}")

        # 2. Solo Piano Mode (Transkun v2 on RTX 4060)
        print("\n=== 2. Testing 'solo' (Transkun v2 on RTX 4060) ===")
        mid_solo = os.path.join(tmpd, "out_solo.mid")
        t0 = time.perf_counter()
        subprocess.run([AI_CLI, piano_mp3, mid_solo, "--mode", "solo", "--device", "cuda"], check=True)
        dt_solo = time.perf_counter() - t0
        pm_solo = parse_midi(mid_solo)
        prec, rec, f1 = compute_onset_f1(gt_clip_notes, pm_solo.notes)
        cc64_n = sum(1 for e in pm_solo.events if (e.status & 0xF0) == 0xB0 and e.d1 == 64)
        uniq_vel = len({n.velocity for n in pm_solo.notes})
        print(f"  Solo Transkun v2 ({dt_solo:.2f}s): notes={len(pm_solo.notes)} tracks={len(pm_solo.tracks)} CC64={cc64_n} uniq_vel={uniq_vel} | P={prec:.3f} R={rec:.3f} F1={f1:.3f}")
        assert f1 >= 0.85, f"Solo F1 too low: {f1:.3f}"
        assert len(pm_solo.tracks) == 2, f"Expected L/R split tracks, got {len(pm_solo.tracks)}"
        assert uniq_vel >= 15, f"Expected expressive velocities, got {uniq_vel}"

        # 3. Ultra-Accurate Dual-AI Ensemble Mode (Transkun v2 + ByteDance on RTX 4060)
        print("\n=== 3. Testing 'ensemble' (Transkun v2 + ByteDance on RTX 4060) ===")
        mid_ens = os.path.join(tmpd, "out_ensemble.mid")
        t0 = time.perf_counter()
        subprocess.run([AI_CLI, piano_mp3, mid_ens, "--mode", "ensemble", "--device", "cuda"], check=True)
        dt_ens = time.perf_counter() - t0
        pm_ens = parse_midi(mid_ens)
        ep, er, ef1 = compute_onset_f1(gt_clip_notes, pm_ens.notes)
        ens_cc64 = sum(1 for e in pm_ens.events if (e.status & 0xF0) == 0xB0 and e.d1 == 64)
        print(f"  Dual-AI Ensemble ({dt_ens:.2f}s): notes={len(pm_ens.notes)} CC64={ens_cc64} | P={ep:.3f} R={er:.3f} F1={ef1:.3f}")
        assert ef1 >= 0.85, f"Ensemble F1 too low: {ef1:.3f}"

        # Also test pedal detection on a pedaled piano MIDI
        pm_ped = parse_midi("/home/quocanh/Documents/MIDI/Blue Archive, Where All Miracles Begin..mid")
        ped_mp3 = os.path.join(tmpd, "pedaled_test.mp3")
        eng_p = EngineBridge()
        try:
            eng_p.load_soundfonts(gm_sfs[0][1], salamander)
            eng_p.load_events([e for e in pm_ped.events if e.time_sec <= 12.0], 12.0)
            eng_p.export_audio(ped_mp3, "mp3")
        finally:
            eng_p.destroy()
        mid_ped = os.path.join(tmpd, "out_ped.mid")
        subprocess.run([AI_CLI, ped_mp3, mid_ped, "--mode", "ensemble", "--device", "cuda"], check=True)
        pm_ped_out = parse_midi(mid_ped)
        ped_cc64 = sum(1 for e in pm_ped_out.events if (e.status & 0xF0) == 0xB0 and e.d1 == 64)
        print(f"  Pedaled Clip Ensemble: notes={len(pm_ped_out.notes)} CC64={ped_cc64}")
        assert ped_cc64 >= 2, f"Expected ByteDance/Ensemble sustain pedal events, got {ped_cc64}"

        # 4. Song -> Piano Only Mode (Demucs htdemucs_6s + Transkun v2 on RTX 4060)
        print("\n=== 4. Testing 'song-piano' (Demucs 6-Stem + Transkun v2 on RTX 4060) ===")
        mid_sp = os.path.join(tmpd, "out_song_piano.mid")
        subprocess.run([AI_CLI, piano_mp3, mid_sp, "--mode", "song-piano", "--device", "cuda"], check=True)
        pm_sp = parse_midi(mid_sp)
        print(f"  Song-Piano (Demucs + Transkun): notes={len(pm_sp.notes)} tracks={len(pm_sp.tracks)}")
        assert len(pm_sp.notes) > 20

        # 5. Multi-Instrument Mode (Demucs 6-Stem + Multi-Stem Transcription on RTX 4060)
        print("\n=== 5. Testing 'multi' (Demucs 6-Stem Multi-Instrument on RTX 4060) ===")
        multi_mp3 = os.path.join(tmpd, "multi_test.mp3")
        pm_multi_gt = parse_midi("/home/quocanh/Documents/MIDI/Re_Aoharu_–_Nor_[Blue_Archive_4th_PV_Orchestra]-1.mid")
        eng2 = EngineBridge()
        try:
            eng2.load_soundfonts(gm_sfs[0][1], piano_sfs[0][1])
            eng2.load_events([e for e in pm_multi_gt.events if e.time_sec <= 10.0], 10.0)
            eng2.export_audio(multi_mp3, "mp3")
        finally:
            eng2.destroy()

        mid_multi = os.path.join(tmpd, "out_multi.mid")
        subprocess.run([AI_CLI, multi_mp3, mid_multi, "--mode", "multi", "--device", "cuda"], check=True)
        pm_multi = parse_midi(mid_multi)
        print(f"  Multi-Instrument AI: notes={len(pm_multi.notes)} tracks={[(t.name, t.instrument_name, t.note_count) for t in pm_multi.tracks]}")
        assert len(pm_multi.notes) > 30 and len(pm_multi.tracks) >= 2

    print("\nALL RTX 4060 AI TRANSCRIPTION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
