#!/usr/bin/env python3
"""GPU / Auto Hardware AI Audio-to-MIDI Benchmark & Ground-Truth Note Onset F1 Verification."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from typing import List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grandvirtuoso.engine_bridge import ACOUSTIC_PRESETS, EngineBridge, discover_soundfonts  # noqa: E402
from grandvirtuoso.midi_parser import MidiEvent, parse_midi  # noqa: E402

AI_CLI = "/home/quocanh/.local/bin/grandvirtuoso-ai"
SHEET_CLI = "/home/quocanh/.local/bin/grandvirtuoso-sheet"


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
    from ai_transcriber.gpu_info import get_gpu_info, resolve_compute_profile

    hw = get_gpu_info()
    assert "auto_profile" in hw, "Missing auto_profile in get_gpu_info()"
    for req in ("auto", "igpu", "cpu"):
        prof = resolve_compute_profile(req)
        assert prof["backend"] in ("cuda", "rocm", "xpu", "directml", "mps", "cpu")
        assert prof["tier"] in ("high", "medium", "integrated", "cpu")
        assert prof["yourmt3_bsz"] >= 1
    print(f"=== Hardware Profile (auto): {resolve_compute_profile('auto')['badge_text']} ===")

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

        # 2. Solo Piano Mode (Transkun v2 with Auto Compute Profile)
        print("\n=== 2. Testing 'solo' (Transkun v2 — Auto Hardware) ===")
        mid_solo = os.path.join(tmpd, "out_solo.mid")
        t0 = time.perf_counter()
        subprocess.run([AI_CLI, piano_mp3, mid_solo, "--mode", "solo", "--device", "auto"], check=True)
        dt_solo = time.perf_counter() - t0
        pm_solo = parse_midi(mid_solo)
        prec, rec, f1 = compute_onset_f1(gt_clip_notes, pm_solo.notes)
        cc64_n = sum(1 for e in pm_solo.events if (e.status & 0xF0) == 0xB0 and e.d1 == 64)
        uniq_vel = len({n.velocity for n in pm_solo.notes})
        print(f"  Solo Transkun v2 ({dt_solo:.2f}s): notes={len(pm_solo.notes)} tracks={len(pm_solo.tracks)} CC64={cc64_n} uniq_vel={uniq_vel} | P={prec:.3f} R={rec:.3f} F1={f1:.3f}")
        assert f1 >= 0.85, f"Solo F1 too low: {f1:.3f}"
        assert len(pm_solo.tracks) == 2, f"Expected L/R split tracks, got {len(pm_solo.tracks)}"
        assert uniq_vel >= 15, f"Expected expressive velocities, got {uniq_vel}"

        # 3. Ultra-Accurate Dual-AI Ensemble Mode (Transkun v2 + ByteDance Auto)
        print("\n=== 3. Testing 'ensemble' (Transkun v2 + ByteDance — Auto Hardware) ===")
        mid_ens = os.path.join(tmpd, "out_ensemble.mid")
        t0 = time.perf_counter()
        subprocess.run([AI_CLI, piano_mp3, mid_ens, "--mode", "ensemble", "--device", "auto"], check=True)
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
        subprocess.run([AI_CLI, ped_mp3, mid_ped, "--mode", "ensemble", "--device", "auto"], check=True)
        pm_ped_out = parse_midi(mid_ped)
        ped_cc64 = sum(1 for e in pm_ped_out.events if (e.status & 0xF0) == 0xB0 and e.d1 == 64)
        print(f"  Pedaled Clip Ensemble: notes={len(pm_ped_out.notes)} CC64={ped_cc64}")
        assert ped_cc64 >= 2, f"Expected ByteDance/Ensemble sustain pedal events, got {ped_cc64}"

        # 4. Song -> Piano Only Mode (Demucs htdemucs_6s + Transkun v2 Auto)
        print("\n=== 4. Testing 'song-piano' (Demucs 6-Stem + Transkun v2 — Auto Hardware) ===")
        mid_sp = os.path.join(tmpd, "out_song_piano.mid")
        subprocess.run([AI_CLI, piano_mp3, mid_sp, "--mode", "song-piano", "--device", "auto"], check=True)
        pm_sp = parse_midi(mid_sp)
        print(f"  Song-Piano (Demucs + Transkun): notes={len(pm_sp.notes)} tracks={len(pm_sp.tracks)}")
        assert len(pm_sp.notes) > 20

        # 5. Multi-Instrument Mode (YourMT3+ YPTF.MoE+Multi Auto)
        print("\n=== 5. Testing 'multi' on Orchestra Mix (YourMT3+ MoE — Auto Hardware) ===")
        multi_mp3 = os.path.join(tmpd, "multi_test.mp3")
        pm_multi_gt = parse_midi("/home/quocanh/Documents/MIDI/Re_Aoharu_–_Nor_[Blue_Archive_4th_PV_Orchestra]-1.mid")
        eng2 = EngineBridge()
        try:
            eng2.load_soundfonts(gm_sfs[0][1], piano_sfs[0][1])
            eng2.load_events([e for e in pm_multi_gt.events if e.time_sec <= 12.0], 12.0)
            eng2.export_audio(multi_mp3, "mp3")
        finally:
            eng2.destroy()

        mid_multi = os.path.join(tmpd, "out_multi.mid")
        t0 = time.perf_counter()
        subprocess.run([AI_CLI, multi_mp3, mid_multi, "--mode", "multi", "--device", "auto"], check=True)
        dt_multi = time.perf_counter() - t0
        pm_multi = parse_midi(mid_multi)
        print(f"  Orchestra Multi-AI ({dt_multi:.2f}s): notes={len(pm_multi.notes)} tracks={[(t.name, t.instrument_name, t.channel, t.note_count) for t in pm_multi.tracks]}")
        assert len(pm_multi.notes) > 40 and len(pm_multi.tracks) >= 2

        # 6. Full-Band Benchmark (Piano + Acoustic Guitar + Electric Bass + Strings + Drums)
        print("\n=== 6. Full-Band Multi-Instrument Benchmark (Piano + Guitar + Bass + Strings + Drums) ===")
        band_events: List[MidiEvent] = []
        gt_melodic_starts: List[Tuple[float, int]] = []
        # Programs
        band_events.append(MidiEvent(0.0, 0, 0xC0, 0, 0))   # Ch 0: Acoustic Grand Piano
        band_events.append(MidiEvent(0.0, 1, 0xC1, 24, 0))  # Ch 1: Acoustic Guitar
        band_events.append(MidiEvent(0.0, 2, 0xC2, 33, 0))  # Ch 2: Electric Bass
        band_events.append(MidiEvent(0.0, 3, 0xC3, 48, 0))  # Ch 3: Strings

        chords = [
            (48, [60, 64, 67]),  # C
            (45, [57, 60, 64]),  # Am
            (41, [53, 57, 60]),  # F
            (43, [55, 59, 62]),  # G
        ]
        # 10 bars @ 120 BPM = 20.0s (2.0s/bar, 0.5s/beat)
        for bar in range(10):
            t_bar = bar * 2.0
            bass_p, triad = chords[bar % 4]
            # Strings pad: whole-bar chord
            for p in triad:
                band_events.append(MidiEvent(t_bar, 3, 0x93, p, 72))
                band_events.append(MidiEvent(t_bar + 1.85, 3, 0x83, p, 0))
            # Electric bass on beats 1 and 3 with varied dynamic accent
            for b_idx, vel_b in ((0, 102), (2, 82)):
                tb = t_bar + b_idx * 0.5
                band_events.append(MidiEvent(tb, 2, 0x92, bass_p, vel_b))
                band_events.append(MidiEvent(tb + 0.42, 2, 0x82, bass_p, 0))
                gt_melodic_starts.append((tb, bass_p))
            # Piano melody/chords on beats 1, 2, 3, 4
            for b_idx in range(4):
                tp = t_bar + b_idx * 0.5
                p_mel = triad[b_idx % len(triad)] + 12
                vel_p = 104 if (b_idx % 2 == 0) else 72
                band_events.append(MidiEvent(tp, 0, 0x90, p_mel, vel_p))
                band_events.append(MidiEvent(tp + 0.42, 0, 0x80, p_mel, 0))
                gt_melodic_starts.append((tp, p_mel))
            # Acoustic guitar off-beat arpeggio notes
            for b_idx in range(4):
                tg = t_bar + b_idx * 0.5 + 0.25
                p_g = triad[(b_idx + 1) % len(triad)]
                band_events.append(MidiEvent(tg, 1, 0x91, p_g, 84))
                band_events.append(MidiEvent(tg + 0.22, 1, 0x81, p_g, 0))
                gt_melodic_starts.append((tg, p_g))
            # Full rock/pop drum kit pattern on Ch 9: Kick 36, Snare 38, Hi-Hat 42
            for step in range(8):
                td = t_bar + step * 0.25
                # Closed Hi-Hat every 8th
                band_events.append(MidiEvent(td, 4, 0x99, 42, 76 if step % 2 == 0 else 58))
                band_events.append(MidiEvent(td + 0.12, 4, 0x89, 42, 0))
                if step in (0, 4):
                    band_events.append(MidiEvent(td, 4, 0x99, 36, 108))
                    band_events.append(MidiEvent(td + 0.15, 4, 0x89, 36, 0))
                if step in (2, 6):
                    band_events.append(MidiEvent(td, 4, 0x99, 38, 102))
                    band_events.append(MidiEvent(td + 0.15, 4, 0x89, 38, 0))

        band_events.sort(key=lambda e: e.time_sec)
        band_mp3 = os.path.join(tmpd, "full_band.mp3")
        eng3 = EngineBridge()
        try:
            eng3.load_soundfonts(gm_sfs[0][1], piano_sfs[0][1])
            eng3.set_dsp_config(ACOUSTIC_PRESETS["Recital Room"])
            eng3.load_events(band_events, 20.5)
            eng3.export_audio(band_mp3, "mp3")
        finally:
            eng3.destroy()

        band_mid = os.path.join(tmpd, "full_band_AI.mid")
        t0 = time.perf_counter()
        subprocess.run([AI_CLI, band_mp3, band_mid, "--mode", "multi", "--device", "auto"], check=True)
        dt_band = time.perf_counter() - t0
        pm_band = parse_midi(band_mid)

        import statistics
        vels = [n.velocity for n in pm_band.notes]
        vel_std = statistics.pstdev(vels) if len(vels) >= 2 else 0.0
        has_drum_track = any(t.channel == 9 for t in pm_band.tracks)
        melodic_est = [n for n in pm_band.notes if n.channel != 9]
        # Compute pitch+onset recall against ground truth melodic notes (within 80ms)
        matched = 0
        used_est = set()
        for t_ref, p_ref in gt_melodic_starts:
            for j, en in enumerate(melodic_est):
                if j not in used_est and en.pitch == p_ref and abs(en.start - t_ref) <= 0.080:
                    used_est.add(j)
                    matched += 1
                    break
        mel_recall = matched / max(1, len(gt_melodic_starts))
        print(
            f"  Full-Band YourMT3+ MoE ({dt_band:.2f}s): total_notes={len(pm_band.notes)}, "
            f"tracks={[(t.name, t.program, t.channel, t.note_count) for t in pm_band.tracks]}, "
            f"vel_std={vel_std:.2f}, mel_recall={mel_recall:.3f}, bpm={pm_band.initial_bpm}"
        )
        assert len(pm_band.tracks) >= 3, f"Expected >= 3 tracks in full-band transcription, got {len(pm_band.tracks)}"
        assert has_drum_track, "Expected Drum Kit track on MIDI channel 9!"
        assert vel_std >= 5.0, f"Expected reconstructed dynamic velocities (std >= 5.0), got {vel_std:.2f}"
        assert mel_recall >= 0.45, f"Full-band melodic recall too low: {mel_recall:.3f}"

        # Verify downstream playable Sheet PDF generation on the multi-instrument AI MIDI
        band_pdf = os.path.join(tmpd, "full_band_Sheet.pdf")
        subprocess.run([SHEET_CLI, band_mid, band_pdf, "--layout", "full-score"], check=True)
        assert os.path.isfile(band_pdf) and os.path.getsize(band_pdf) > 10000, "Failed multi-instrument Sheet PDF"
        print(f"  Full-Band Sheet PDF OK ({os.path.getsize(band_pdf)//1024} KB)")

    print("\nALL GPU / AUTO AI TRANSCRIPTION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
