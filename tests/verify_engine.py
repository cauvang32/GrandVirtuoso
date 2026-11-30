#!/usr/bin/env python3
"""Comprehensive verification suite for GrandVirtuoso audio engine, parser, DSP, and export."""

from __future__ import annotations

import glob
import math
import os
import struct
import sys
import tempfile
import wave

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grandvirtuoso.engine_bridge import (  # noqa: E402
    ACOUSTIC_PRESETS,
    EngineBridge,
    discover_soundfonts,
)
from grandvirtuoso.midi_parser import parse_midi  # noqa: E402


def verify_wav_audio(wav_path: str) -> dict:
    with wave.open(wav_path, "rb") as w:
        ch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        nf = w.getnframes()
        raw = w.readframes(nf)

    assert ch == 2, f"Expected stereo, got {ch}"
    assert sw == 3, f"Expected 24-bit (3 bytes), got {sw}"
    assert sr == 48000, f"Expected 48000 Hz, got {sr}"
    assert nf > 48000, f"Too few frames rendered: {nf}"

    # Decode 24-bit signed little-endian PCM
    peak_l = 0.0
    peak_r = 0.0
    sq_l = 0.0
    sq_r = 0.0
    diff_sq = 0.0
    total_samples = nf
    stride = 6

    for i in range(0, len(raw), stride):
        b = raw[i : i + 6]
        vl = int.from_bytes(b[0:3], "little", signed=True) / 8388608.0
        vr = int.from_bytes(b[3:6], "little", signed=True) / 8388608.0
        assert math.isfinite(vl) and math.isfinite(vr), "Non-finite sample detected!"
        peak_l = max(peak_l, abs(vl))
        peak_r = max(peak_r, abs(vr))
        sq_l += vl * vl
        sq_r += vr * vr
        d = vl - vr
        diff_sq += d * d

    rms_l = math.sqrt(sq_l / total_samples)
    rms_r = math.sqrt(sq_r / total_samples)
    rms_diff = math.sqrt(diff_sq / total_samples)
    peak_db = 20.0 * math.log10(max(1e-9, max(peak_l, peak_r)))
    rms_db = 20.0 * math.log10(max(1e-9, 0.5 * (rms_l + rms_r)))

    return {
        "frames": nf,
        "duration_sec": nf / sr,
        "peak_l": peak_l,
        "peak_r": peak_r,
        "peak_db": peak_db,
        "rms_db": rms_db,
        "stereo_diff_rms": rms_diff,
    }


def main() -> int:
    print("=== 1. Discovering SoundFonts ===")
    sfs, gm_sfs = discover_soundfonts()
    gm_path = gm_sfs[0][1] if gm_sfs else sfs[0][1]
    for label, path in sfs:
        sz_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  SoundFont: {label} -> {path} ({sz_mb:.1f} MB)")
    assert len(sfs) >= 1, "No SoundFonts found!"
    piano_path = sfs[0][1]

    print("\n=== 2. Parsing all user MIDI files ===")
    midi_files = sorted(glob.glob("/home/quocanh/Documents/MIDI/*.mid"))
    assert len(midi_files) > 0, "No MIDI files found in /home/quocanh/Documents/MIDI"
    parsed_list = []
    for mf in midi_files:
        pm = parse_midi(mf)
        assert pm.duration_sec > 0.5, f"Invalid duration for {mf}: {pm.duration_sec}"
        assert len(pm.notes) > 0, f"No notes parsed for {mf}"
        assert len(pm.events) > 0, f"No events parsed for {mf}"
        parsed_list.append(pm)
        print(f"  OK: {os.path.basename(mf)} | {pm.duration_sec:.1f}s | {pm.initial_bpm:.0f} BPM | {len(pm.notes)} notes | {len(pm.tracks)} tracks")
    print(f"  Parsed {len(parsed_list)}/{len(midi_files)} MIDI files cleanly.")

    print("\n=== 3. Initializing Native Engine & Loading SoundFonts ===")
    eng = EngineBridge()
    try:
        for label, path in sfs:
            ok = eng.load_soundfonts(gm_path, path)
            assert ok, f"Failed to load SoundFont: {path}"
            print(f"  Loaded OK: {label}")

        # Reload primary Salamander/top piano SF
        assert eng.load_soundfonts(gm_path, piano_path)

        # Pick a piano piece
        target_pm = next(
            (p for p in parsed_list if "Memories_of_Kindness_piano_clean_v3" in p.filepath),
            parsed_list[0],
        )
        print(f"\n=== 4. Testing Sequencer, Presets, Seek, Transpose, Live Audition on {os.path.basename(target_pm.filepath)} ===")
        assert eng.load_events(target_pm.events, target_pm.duration_sec)

        for pname, cfg in ACOUSTIC_PRESETS.items():
            eng.set_dsp_config(cfg)
            print(f"  Applied preset: {pname}")

        eng.set_dsp_config(ACOUSTIC_PRESETS["Concert Hall (Carnegie)"])
        eng.set_force_piano(True)
        eng.set_transpose(2)
        eng.set_tempo_scale(1.1)
        eng.seek(10.0)
        st = eng.poll_state()
        assert abs(st.current_time - 10.0) < 0.25, f"Seek mismatch: {st.current_time}"
        eng.set_transpose(0)
        eng.set_tempo_scale(1.0)
        eng.set_force_piano(False)

        eng.live_sustain(True)
        eng.live_note_on(60, 100)
        eng.live_note_off(60)
        eng.live_sustain(False)

        print("\n=== 5. Testing Studio Offline Render (24-bit / 48 kHz WAV + FLAC) ===")
        # Trim events to first 10 seconds for fast full-DSP audio quality verification
        clip_events = [e for e in target_pm.events if e.time_sec <= 10.0]
        assert eng.load_events(clip_events, 10.0)

        with tempfile.TemporaryDirectory() as tmpd:
            wav_out = os.path.join(tmpd, "test_master.wav")
            flac_out = os.path.join(tmpd, "test_master.flac")
            eng.export_audio(wav_out, "wav24")
            metrics = verify_wav_audio(wav_out)
            print(f"  WAV Metrics: {metrics}")
            assert metrics["peak_db"] < -0.15, f"Limiter failed, peak too hot: {metrics['peak_db']} dBFS"
            assert -38.0 < metrics["rms_db"] < -5.0, f"Unexpected RMS level: {metrics['rms_db']} dBFS"
            assert metrics["stereo_diff_rms"] > 1e-4, "Output appears mono instead of stereo!"

            eng.export_audio(flac_out, "flac")
            assert os.path.isfile(flac_out) and os.path.getsize(flac_out) > 50_000
            print(f"  FLAC Export OK: {os.path.getsize(flac_out) / 1024:.1f} KB")

        print("\nALL VERIFICATION CHECKS PASSED!")
    finally:
        eng.destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
