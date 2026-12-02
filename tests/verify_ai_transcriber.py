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


def _verify_general_postprocess_unit() -> None:
    """Verify general-purpose stutter stitching, track consolidation & pure sub-bass tracking."""
    import numpy as np
    from ai_transcriber.engines import _extract_sub_bass_notes
    from ai_transcriber.instruments import consolidate_scattered_tracks, is_auto_instrument_selection, parse_instrument_selection
    from ai_transcriber.postprocess import NoteEvent, StemTranscription, stitch_stuttered_notes

    assert is_auto_instrument_selection("auto")
    assert is_auto_instrument_selection("auto-detect")
    assert is_auto_instrument_selection(["auto"])
    assert not is_auto_instrument_selection("piano")
    assert parse_instrument_selection("piano") == ["piano"]

    print("=== 0. General-Purpose Stutter-Stitcher, Anti-Scatter & Sub-Bass Unit Checks ===")
    # 0a. Stutter-stitcher collapses 12x55ms rapid fragments separated by 8ms gaps on Synth Lead & Strings
    stuttered_lead = [
        NoteEvent(start=1.0 + i * 0.063, end=1.0 + i * 0.063 + 0.055, pitch=67, velocity=86)
        for i in range(12)
    ]
    stitched_lead = stitch_stuttered_notes(stuttered_lead, program=81, is_drum=False)
    assert len(stitched_lead) == 1, f"Expected 1 stitched Synth Lead note, got {len(stitched_lead)}"
    assert (stitched_lead[0].end - stitched_lead[0].start) >= 0.70

    stuttered_str = [
        NoteEvent(start=2.0 + i * 0.065, end=2.0 + i * 0.065 + 0.055, pitch=60, velocity=74)
        for i in range(10)
    ]
    stitched_str = stitch_stuttered_notes(stuttered_str, program=48, is_drum=False)
    assert len(stitched_str) == 1, f"Expected 1 stitched Strings note, got {len(stitched_str)}"

    # Deliberately spaced 150ms notes and drum hits must remain separate
    spaced = [NoteEvent(0.0, 0.08, 67, 90), NoteEvent(0.23, 0.31, 67, 90)]
    assert len(stitch_stuttered_notes(spaced, program=81, is_drum=False)) == 2
    assert len(stitch_stuttered_notes(stuttered_lead, program=0, is_drum=True)) == 12

    # 0b. Scatter consolidation merges tiny GM fragments into <= 8 melodic tracks + drums
    def _mk_notes(count: int, p_base: int) -> List[NoteEvent]:
        return [NoteEvent(0.2 * i, 0.2 * i + 0.15, p_base + (i % 4), 80) for i in range(count)]

    frag_stems = [
        StemTranscription("Grand Piano", 0, 0, _mk_notes(220, 60), is_piano=True),
        StemTranscription("Synth Lead", 80, 1, _mk_notes(180, 72)),
        StemTranscription("Strings & Ensemble", 48, 2, _mk_notes(160, 55)),
        StemTranscription("Electric Guitar", 30, 3, _mk_notes(120, 52)),
        StemTranscription("Electric Bass", 33, 4, _mk_notes(90, 36)),
        StemTranscription("Celesta", 8, 5, _mk_notes(25, 76)),
        StemTranscription("Drawbar Organ", 16, 6, _mk_notes(20, 64)),
        StemTranscription("Alto Sax", 65, 7, _mk_notes(24, 67)),
        StemTranscription("Trumpet", 56, 8, _mk_notes(22, 69)),
        StemTranscription("Nylon Guitar", 24, 10, _mk_notes(22, 57)),
        StemTranscription("Tiny Bleed", 11, 11, _mk_notes(6, 79)),
        StemTranscription("Drum Kit", 0, 9, _mk_notes(150, 36), is_drum=True),
    ]
    consolidated = consolidate_scattered_tracks(frag_stems, max_melodic_tracks=8)
    mel_cons = [s for s in consolidated if not s.is_drum]
    drum_cons = [s for s in consolidated if s.is_drum]
    assert len(drum_cons) == 1, "Drums must remain intact after scatter consolidation"
    assert len(mel_cons) <= 8, f"Expected <= 8 melodic tracks after consolidation, got {len(mel_cons)}"
    assert any(32 <= s.program <= 39 for s in mel_cons), "Primary Bass lost in consolidation"
    assert any(s.program <= 1 for s in mel_cons), "Primary Piano lost in consolidation"
    assert all(s.program != 80 for s in mel_cons), "Program 80 Square Lead should polish to 81 Sawtooth"

    # 0c. Sub-bass tracker picks up pure low-frequency sine+triangle EDM bass (F1, G1, A1, E1) from 0.0s
    sr = 44100
    seg_s = 1.5
    pitches_hz = [(29, 43.6535), (31, 48.9994), (33, 55.0), (28, 41.2034)]
    parts = []
    for _p, f_hz in pitches_hz:
        t = np.arange(int(sr * seg_s), dtype=np.float32) / float(sr)
        sig = 0.65 * np.sin(2.0 * np.pi * f_hz * t) + 0.18 * np.sin(4.0 * np.pi * f_hz * t)
        # Gentle 15ms edge fade
        fade = min(len(sig) // 4, int(0.015 * sr))
        sig[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        sig[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
        parts.append(sig)
    mono_sub = np.concatenate(parts)
    stereo_sub = np.stack([mono_sub, mono_sub], axis=1)
    sub_notes = _extract_sub_bass_notes(stereo_sub, sr)
    assert len(sub_notes) >= 4, f"Expected >= 4 sub-bass notes, got {len(sub_notes)}"
    assert sub_notes[0].start < 0.35, f"Sub-bass missed early onset: start={sub_notes[0].start:.2f}s"
    detected_pitches = {n.pitch for n in sub_notes}
    for exp_p, _ in pitches_hz:
        assert exp_p in detected_pitches, f"Expected sub-bass MIDI pitch {exp_p}, got {detected_pitches}"
    print(f"  Unit checks OK: lead 12->1, tracks 11->{len(mel_cons)} mel + drums, sub-bass={len(sub_notes)} notes {sorted(detected_pitches)}")


def _verify_arranger_unit() -> None:
    """Verify zero-silence full-song Piano Cover and single-instrument role arrangements."""
    import numpy as np
    from ai_transcriber.arranger import (
        arrange_piano_cover,
        arrange_to_instrument,
        compute_active_coverage,
    )
    from ai_transcriber.instruments import TARGET_BY_KEY
    from ai_transcriber.postprocess import NoteEvent, PedalEvent

    print("=== 0d. Full-Song Piano Cover & Single-Instrument Arranger Unit Checks ===")
    sr = 16000
    dur = 8.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    sig = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    audio_stereo = np.stack([sig, sig], axis=1)

    # Vocals present in 0..3.5s, silent in 3.5..8.0s (instrumental solo bridge)
    vocal_notes = [
        NoteEvent(0.0 + i * 0.5, 0.45 + i * 0.5, 72 + (i % 4), 92)
        for i in range(7)
    ]
    # Instrumental melody in 3.5..8.0s + chordal pad + some clashing notes on top of vocals
    other_notes = [
        NoteEvent(0.0 + i * 0.5, 0.48 + i * 0.5, 64, 70)
        for i in range(16)
    ] + [
        NoteEvent(0.0 + i * 0.5, 0.48 + i * 0.5, 73 + (i % 4), 85)  # minor-2nd clash above vocals in 0..3.5s!
        for i in range(7)
    ] + [
        NoteEvent(3.5 + i * 0.5, 3.96 + i * 0.5, 76 + (i % 3), 90)
        for i in range(9)
    ]
    bass_notes = [NoteEvent(0.0 + i * 1.0, 0.95 + i * 1.0, 36 + (i % 3) * 2, 84) for i in range(6)]
    transkun_notes = [
        NoteEvent(0.0 + i * 0.5, 0.45 + i * 0.5, 60 + (i % 5) * 2, 76)
        for i in range(16)
    ]
    pedals = [PedalEvent(0.0, 64, 127), PedalEvent(4.0, 64, 0)]

    piano_stem = arrange_piano_cover(
        vocal_notes=vocal_notes,
        bass_notes=bass_notes,
        other_notes=other_notes,
        transkun_notes=transkun_notes,
        transkun_pedals=pedals,
        drumless_audio=audio_stereo,
        sr=sr,
    )
    cov_piano = compute_active_coverage(piano_stem.notes, audio_stereo, sr)
    assert cov_piano >= 0.90, f"Expected >=0.90 piano active coverage, got {cov_piano:.2f}"
    # Verify vocal melody preserved
    voc_hits = sum(
        1 for vn in vocal_notes if any(n.pitch == vn.pitch and abs(n.start - vn.start) <= 0.05 for n in piano_stem.notes)
    )
    assert voc_hits == len(vocal_notes), f"Vocal melody recall {voc_hits}/{len(vocal_notes)} < 1.0"
    # Verify instrumental bridge 4..8s filled cleanly
    bridge_notes = [n for n in piano_stem.notes if 4.0 <= n.start <= 7.8]
    assert len(bridge_notes) >= 6, f"Expected bridge filled cleanly, got {len(bridge_notes)}"
    # Check max simultaneous notes never explodes
    for ts in np.arange(0.1, 7.9, 0.25):
        sim = [n for n in piano_stem.notes if n.start <= ts < n.end]
        assert len(sim) <= 8, f"Too dense polyphony at {ts:.2f}s: {len(sim)}"
        # Verify no minor-2nd clash against active vocal pitch in 0..3.4s
        if ts < 3.4:
            act_v = [vn.pitch for vn in vocal_notes if vn.start <= ts < vn.end]
            if act_v:
                vp = act_v[0]
                assert all(abs(sn.pitch - vp) != 1 for sn in sim), f"Minor-2nd clash near {ts:.2f}s vs vocal {vp}: {[s.pitch for s in sim]}"

    # Test single non-piano targets: Winds (monophonic), Acoustic Guitar (polyphonic <=5), Bass (monophonic)
    flute_stem = arrange_to_instrument(
        TARGET_BY_KEY["winds"], vocal_notes, bass_notes, other_notes, transkun_notes, [], drumless_audio=audio_stereo, sr=sr
    )
    assert compute_active_coverage(flute_stem.notes, audio_stereo, sr) >= 0.90
    for i in range(1, len(flute_stem.notes)):
        assert flute_stem.notes[i].start >= flute_stem.notes[i - 1].end - 0.002, "Winds arrangement must be monophonic"

    gtr_stem = arrange_to_instrument(
        TARGET_BY_KEY["acoustic_guitar"], vocal_notes, bass_notes, other_notes, transkun_notes, [], drumless_audio=audio_stereo, sr=sr
    )
    assert compute_active_coverage(gtr_stem.notes, audio_stereo, sr) >= 0.90
    assert gtr_stem.program == 24 and not gtr_stem.is_piano

    bass_stem = arrange_to_instrument(
        TARGET_BY_KEY["bass"], vocal_notes, bass_notes, other_notes, transkun_notes, [], drumless_audio=audio_stereo, sr=sr
    )
    assert compute_active_coverage(bass_stem.notes, audio_stereo, sr) >= 0.85
    assert bass_stem.program == 33
    print(
        f"  Arranger checks OK: piano_cov={cov_piano:.2f} ({len(piano_stem.notes)} notes), "
        f"flute={len(flute_stem.notes)}, guitar={len(gtr_stem.notes)}, bass={len(bass_stem.notes)}"
    )


def main() -> int:
    from ai_transcriber.gpu_info import get_gpu_info, resolve_compute_profile

    _verify_general_postprocess_unit()
    _verify_arranger_unit()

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

        # 7. Dense 172 BPM Electronic-Orchestral Anime-Style Benchmark (Blue Archive PV style)
        print("\n=== 7. Dense 172 BPM Electronic-Orchestral Mix (Ultra-Studio HTDemucs_ft + YourMT3+ MoE) ===")
        elec_events: List[MidiEvent] = []
        gt_elec_mel: List[Tuple[float, int]] = []
        elec_events.append(MidiEvent(0.0, 0, 0xC0, 81, 0))   # Ch 0: Saw Synth Lead
        elec_events.append(MidiEvent(0.0, 1, 0xC1, 4, 0))    # Ch 1: Electric Piano
        elec_events.append(MidiEvent(0.0, 2, 0xC2, 30, 0))   # Ch 2: Distortion Guitar
        elec_events.append(MidiEvent(0.0, 3, 0xC3, 38, 0))   # Ch 3: Synth Bass 1
        elec_events.append(MidiEvent(0.0, 4, 0xC4, 48, 0))   # Ch 4: Strings

        # 172 BPM => 1 beat = 0.3488s, 1 bar = 1.3953s -> 10 bars ~ 14.0s
        step_16 = 60.0 / 172.0 / 4.0
        step_8 = 60.0 / 172.0 / 2.0
        beat_sec = 60.0 / 172.0
        progs = [
            (41, [65, 69, 72]),  # F
            (43, [67, 71, 74]),  # G
            (40, [64, 67, 71]),  # Em
            (45, [69, 72, 76]),  # Am
        ]
        lead_arp = [76, 79, 81, 84, 81, 79, 76, 74]
        for bar in range(10):
            tb = bar * 4.0 * beat_sec
            b_root, triad = progs[bar % 4]
            # Strings sustain bar chord
            for p in triad:
                elec_events.append(MidiEvent(tb, 4, 0x94, p, 70))
                elec_events.append(MidiEvent(tb + 3.8 * beat_sec, 4, 0x84, p, 0))
            # Electric piano syncopated chords
            for b in (0.0, 1.5, 3.0):
                tep = tb + b * beat_sec
                for p in triad[:2]:
                    elec_events.append(MidiEvent(tep, 1, 0x91, p, 82))
                    elec_events.append(MidiEvent(tep + 0.45 * beat_sec, 1, 0x81, p, 0))
            # Driving Synth Bass on 8ths
            for s8 in range(8):
                tbs = tb + s8 * step_8
                pb = b_root + (12 if s8 % 2 == 1 else 0)
                elec_events.append(MidiEvent(tbs, 3, 0x93, pb, 102 if s8 % 2 == 0 else 86))
                elec_events.append(MidiEvent(tbs + step_8 * 0.85, 3, 0x83, pb, 0))
                gt_elec_mel.append((tbs, pb))
            # Bright Saw Synth Lead 8th arpeggios
            for s8 in range(8):
                tl = tb + s8 * step_8
                pl = lead_arp[s8 % len(lead_arp)]
                elec_events.append(MidiEvent(tl, 0, 0x90, pl, 98))
                elec_events.append(MidiEvent(tl + step_8 * 0.82, 0, 0x80, pl, 0))
                gt_elec_mel.append((tl, pl))
            # Distortion Guitar power chords on 1 & 3
            for bd in (0.0, 2.0):
                tdg = tb + bd * beat_sec
                for pg in (b_root + 12, b_root + 19):
                    elec_events.append(MidiEvent(tdg, 2, 0x92, pg, 92))
                    elec_events.append(MidiEvent(tdg + 1.5 * beat_sec, 2, 0x82, pg, 0))
            # Dense 16th Electronic Drums: kick on beats, snare 2/4, 16th hats
            for s16 in range(16):
                td = tb + s16 * step_16
                elec_events.append(MidiEvent(td, 5, 0x99, 42, 74 if s16 % 2 == 0 else 54))
                elec_events.append(MidiEvent(td + 0.06, 5, 0x89, 42, 0))
                if s16 % 4 == 0:
                    elec_events.append(MidiEvent(td, 5, 0x99, 36, 112))
                    elec_events.append(MidiEvent(td + 0.08, 5, 0x89, 36, 0))
                if s16 in (4, 12):
                    elec_events.append(MidiEvent(td, 5, 0x99, 38, 108))
                    elec_events.append(MidiEvent(td + 0.08, 5, 0x89, 38, 0))

        elec_events.sort(key=lambda e: e.time_sec)
        elec_mp3 = os.path.join(tmpd, "dense_electronic.mp3")
        eng4 = EngineBridge()
        try:
            eng4.load_soundfonts(gm_sfs[0][1], piano_sfs[0][1])
            eng4.set_dsp_config(ACOUSTIC_PRESETS["Recital Room"])
            eng4.load_events(elec_events, 14.5)
            eng4.export_audio(elec_mp3, "mp3")
        finally:
            eng4.destroy()

        elec_mid = os.path.join(tmpd, "dense_electronic_AI.mid")
        t0 = time.perf_counter()
        subprocess.run([AI_CLI, elec_mp3, elec_mid, "--mode", "multi", "--device", "auto"], check=True)
        dt_elec = time.perf_counter() - t0
        pm_elec = parse_midi(elec_mid)

        e_vels = [n.velocity for n in pm_elec.notes]
        e_vel_std = statistics.pstdev(e_vels) if len(e_vels) >= 2 else 0.0
        has_e_drum = any(t.channel == 9 for t in pm_elec.tracks)
        has_e_bass = any(t.channel != 9 and 32 <= t.program <= 39 for t in pm_elec.tracks)
        mel_e_est = [n for n in pm_elec.notes if n.channel != 9]
        matched_e = 0
        used_e = set()
        for t_ref, p_ref in gt_elec_mel:
            for j, en in enumerate(mel_e_est):
                if j not in used_e and en.pitch == p_ref and abs(en.start - t_ref) <= 0.090:
                    used_e.add(j)
                    matched_e += 1
                    break
        e_recall = matched_e / max(1, len(gt_elec_mel))
        print(
            f"  Ultra-Studio Dense Electronic ({dt_elec:.2f}s): notes={len(pm_elec.notes)}, "
            f"tracks={[(t.name, t.program, t.channel, t.note_count) for t in pm_elec.tracks]}, "
            f"vel_std={e_vel_std:.2f}, mel_recall={e_recall:.3f}, bpm={pm_elec.initial_bpm}"
        )
        assert len(pm_elec.tracks) >= 4, f"Expected >= 4 tracks on dense electronic mix, got {len(pm_elec.tracks)}"
        assert has_e_drum, "Expected Channel 9 Drums in dense electronic transcription!"
        assert has_e_bass, "Expected Bass / Synth Bass in dense electronic transcription!"
        assert e_vel_std >= 5.0, f"Expected dynamic velocities, got {e_vel_std:.2f}"
        assert e_recall >= 0.45, f"Dense electronic melodic recall too low: {e_recall:.3f}"

        # 8. Target Instrument Set List Tests
        print("\n=== 8. Testing Target Instrument Set List (--mode target --instruments ...) ===")
        # 8a. Default Piano extraction from dense mix
        t_piano_mid = os.path.join(tmpd, "target_piano.mid")
        subprocess.run(
            [AI_CLI, elec_mp3, t_piano_mid, "--mode", "target", "--instruments", "piano", "--arrange", "--device", "auto"],
            check=True,
        )
        pm_tp = parse_midi(t_piano_mid)
        assert len(pm_tp.notes) > 15 and all(t.channel != 9 and t.program <= 15 for t in pm_tp.tracks), (
            f"Target piano tracks unexpected: {[(t.name, t.program, t.channel) for t in pm_tp.tracks]}"
        )
        print(f"  - Target 'piano': {len(pm_tp.notes)} notes, tracks={[(t.name, t.program) for t in pm_tp.tracks]}")

        # 8b. Electronic subset: bass + drums
        t_sub_mid = os.path.join(tmpd, "target_bass_drums.mid")
        subprocess.run(
            [AI_CLI, elec_mp3, t_sub_mid, "--mode", "target", "--instruments", "bass,drums", "--device", "auto"],
            check=True,
        )
        pm_ts = parse_midi(t_sub_mid)
        assert any(t.channel == 9 for t in pm_ts.tracks), "Missing drums in bass,drums target!"
        assert any(32 <= t.program <= 39 for t in pm_ts.tracks), "Missing bass in bass,drums target!"
        assert not any(t.channel != 9 and t.program <= 5 for t in pm_ts.tracks), "Unexpected piano in bass,drums target!"
        print(f"  - Target 'bass,drums': {len(pm_ts.notes)} notes, tracks={[(t.name, t.program, t.channel) for t in pm_ts.tracks]}")

        # 8c. Arrange solo piano clip into Electric Guitar (even though piano_mp3 has no guitar)
        t_arr_mid = os.path.join(tmpd, "target_arranged_eguitar.mid")
        subprocess.run(
            [AI_CLI, piano_mp3, t_arr_mid, "--mode", "target", "--instruments", "electric_guitar", "--arrange", "--device", "auto"],
            check=True,
        )
        pm_ta = parse_midi(t_arr_mid)
        assert len(pm_ta.notes) > 20 and any(28 <= t.program <= 31 for t in pm_ta.tracks), (
            f"Expected arranged Electric Guitar (prog 30), got {[(t.name, t.program) for t in pm_ta.tracks]}"
        )
        print(f"  - Target 'electric_guitar --arrange': {len(pm_ta.notes)} notes, tracks={[(t.name, t.program) for t in pm_ta.tracks]}")

    print("\nALL GPU / AUTO AI TRANSCRIPTION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
