#!/usr/bin/env python3
"""Comprehensive v2 verification: SoundFonts, CLAP/VST3 plugins, Humanizer, and 24-bit studio export."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import wave

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grandvirtuoso.engine_bridge import (  # noqa: E402
    ACOUSTIC_PRESETS,
    EngineBridge,
    discover_plugins,
    discover_soundfonts,
)
from grandvirtuoso.humanizer import HumanizeConfig, humanize_midi_events  # noqa: E402
from grandvirtuoso.midi_parser import MidiEvent, parse_midi  # noqa: E402


def verify_wav(wav_path: str) -> dict:
    with wave.open(wav_path, "rb") as w:
        ch = w.getnchannels()
        sw = w.getsampwidth()
        sr = w.getframerate()
        nf = w.getnframes()
        raw = w.readframes(nf)

    assert ch == 2 and sw == 3 and sr == 48000 and nf > 24000
    pk_l = pk_r = sq_l = sq_r = diff_sq = 0.0
    for i in range(0, len(raw), 6):
        b = raw[i : i + 6]
        vl = int.from_bytes(b[0:3], "little", signed=True) / 8388608.0
        vr = int.from_bytes(b[3:6], "little", signed=True) / 8388608.0
        assert math.isfinite(vl) and math.isfinite(vr)
        pk_l = max(pk_l, abs(vl))
        pk_r = max(pk_r, abs(vr))
        sq_l += vl * vl
        sq_r += vr * vr
        d = vl - vr
        diff_sq += d * d

    rms_db = 20.0 * math.log10(max(1e-9, 0.5 * (math.sqrt(sq_l / nf) + math.sqrt(sq_r / nf))))
    peak_db = 20.0 * math.log10(max(1e-9, max(pk_l, pk_r)))
    return {
        "frames": nf,
        "peak_db": round(peak_db, 2),
        "rms_db": round(rms_db, 2),
        "stereo_diff_rms": round(math.sqrt(diff_sq / nf), 5),
    }


def main() -> int:
    print("=== 1. Discovering SoundFonts ===")
    piano_sfs, gm_sfs = discover_soundfonts()
    print(f"  Piano SoundFonts ({len(piano_sfs)}):")
    for lbl, p in piano_sfs:
        print(f"    - {lbl} ({os.path.getsize(p) / 1048576:.1f} MB)")
    print(f"  GM SoundFonts ({len(gm_sfs)}):")
    for lbl, p in gm_sfs:
        print(f"    - {lbl} ({os.path.getsize(p) / 1048576:.1f} MB)")

    assert any("balwin" in p.lower() for _, p in piano_sfs), "Baldwin Monarch SF2 missing!"
    assert any("salamander" in p.lower() for _, p in piano_sfs), "Salamander SF2 missing!"
    assert any("musescore_general_hq" in p.lower() for _, p in gm_sfs), "MuseScore General HQ SF2 missing!"

    eng = EngineBridge()
    try:
        print("\n=== 2. Scanning Bundled CLAP & VST3 Plugins ===")
        insts, fxs = discover_plugins(eng)
        print(f"  Instruments found: {[p.display_name for p in insts]}")
        print(f"  FX plugins found ({len(fxs)}): {[p.display_name for p in fxs[:8]]}...")
        assert any("surge xt" in p.name.lower() and p.format_str == "CLAP" for p in insts)
        assert any("surge xt" in p.name.lower() and p.format_str == "VST3" for p in insts)
        assert any("dragonfly hall" in p.name.lower() and p.format_str == "CLAP" for p in fxs)
        assert any("dragonfly hall" in p.name.lower() and p.format_str == "VST3" for p in fxs)

        print("\n=== 3. Testing Virtuoso Humanizer on Flat/Dry Piano MIDI ===")
        dry_midi_path = "/home/quocanh/Documents/MIDI/Memories_of_Kindness_White_Notes_exact.mid"
        pm_dry = parse_midi(dry_midi_path)
        orig_cc64 = sum(1 for e in pm_dry.events if (e.status & 0xF0) == 0xB0 and e.d1 == 64)
        orig_vels = {e.d2 for e in pm_dry.events if (e.status & 0xF0) == 0x90 and e.d2 > 0}
        hum_events = humanize_midi_events(pm_dry, HumanizeConfig(), force_piano=False)
        hum_cc64 = sum(1 for e in hum_events if (e.status & 0xF0) == 0xB0 and e.d1 == 64)
        hum_vels = {e.d2 for e in hum_events if (e.status & 0xF0) == 0x90 and e.d2 > 0}
        print(f"  Original: CC64={orig_cc64}, unique_vel={len(orig_vels)}")
        print(f"  Humanized: CC64={hum_cc64}, unique_vel={len(hum_vels)}")
        assert hum_cc64 >= 20, "Auto-pedal did not generate sustain events!"
        assert len(hum_vels) >= 20, "Humanizer did not diversify flat velocities!"

        print("\n=== 4. Testing CLAP & VST3 Master FX + Offline Render ===")
        assert eng.load_soundfonts(gm_sfs[0][1], piano_sfs[0][1])
        eng.set_dsp_config(ACOUSTIC_PRESETS["Concert Hall (Carnegie)"])

        df_clap = next(p for p in fxs if "dragonfly hall" in p.name.lower() and p.format_str == "CLAP")
        df_vst3 = next(p for p in fxs if "dragonfly hall" in p.name.lower() and p.format_str == "VST3")

        assert eng.set_master_fx(df_clap.path, df_clap.plugin_index)
        clap_params = eng.get_master_fx_params()
        print(f"  Dragonfly CLAP params ({len(clap_params)}): {[p.name for p in clap_params[:6]]}")
        assert len(clap_params) >= 4
        eng.set_master_fx_param(clap_params[0].id, clap_params[0].default_val)

        # Render humanized dry piano MIDI with Baldwin Monarch + Dragonfly Hall CLAP
        clip_hum = [e for e in hum_events if e.time_sec <= 12.0]
        assert eng.load_events(clip_hum, 12.0)
        with tempfile.TemporaryDirectory() as tmpd:
            wav1 = os.path.join(tmpd, "piano_clap_fx.wav")
            flac1 = os.path.join(tmpd, "piano_clap_fx.flac")
            eng.export_audio(wav1, "wav24")
            m1 = verify_wav(wav1)
            print(f"  Piano (Baldwin + Humanizer + Dragonfly CLAP) WAV: {m1}")
            assert m1["peak_db"] < -0.10 and -38.0 < m1["rms_db"] < -5.0 and m1["stereo_diff_rms"] > 1e-4
            eng.export_audio(flac1, "flac")
            assert os.path.getsize(flac1) > 40_000

            # Test VST3 Master FX
            assert eng.set_master_fx(df_vst3.path, df_vst3.plugin_index)
            vst3_params = eng.get_master_fx_params()
            print(f"  Dragonfly VST3 params ({len(vst3_params)}): {[p.name for p in vst3_params[:6]]}")
            assert len(vst3_params) >= 4
            wav2 = os.path.join(tmpd, "piano_vst3_fx.wav")
            eng.export_audio(wav2, "wav24")
            m2 = verify_wav(wav2)
            print(f"  Piano (Dragonfly VST3 FX) WAV: {m2}")
            assert m2["peak_db"] < -0.10 and -38.0 < m2["rms_db"] < -5.0

            # Test multi-instrument orchestral MIDI (36 tracks!) with MuseScore HQ Lossless + Dragonfly CLAP
            assert eng.set_master_fx(df_clap.path, df_clap.plugin_index)
            pm_multi = parse_midi("/home/quocanh/Documents/MIDI/Re_Aoharu_–_Nor_[Blue_Archive_4th_PV_Orchestra]-1.mid")
            multi_ev = [e for e in humanize_midi_events(pm_multi, HumanizeConfig()) if e.time_sec <= 12.0]
            assert eng.load_events(multi_ev, 12.0)
            wav3 = os.path.join(tmpd, "multi_inst.wav")
            eng.export_audio(wav3, "wav24")
            m3 = verify_wav(wav3)
            print(f"  Multi-Instrument Orchestra (Baldwin + MuseScore HQ + Dragonfly CLAP) WAV: {m3}")
            assert m3["peak_db"] < -0.10 and -38.0 < m3["rms_db"] < -5.0

            print("\n=== 5. Testing CLAP & VST3 Instrument Hosting (Surge XT) ===")
            surge_clap = next(p for p in insts if "surge xt" in p.name.lower() and p.format_str == "CLAP")
            surge_vst3 = next(p for p in insts if "surge xt" in p.name.lower() and p.format_str == "VST3")

            test_notes = [
                MidiEvent(0.05, 0, 0x90, 60, 100),
                MidiEvent(0.05, 0, 0x90, 64, 95),
                MidiEvent(0.05, 0, 0x90, 67, 98),
                MidiEvent(1.50, 0, 0x80, 60, 0),
                MidiEvent(1.50, 0, 0x80, 64, 0),
                MidiEvent(1.50, 0, 0x80, 67, 0),
            ]
            assert eng.load_events(test_notes, 2.0)

            assert eng.set_track_plugin(0, surge_clap.path, surge_clap.plugin_index)
            wav_sc = os.path.join(tmpd, "surge_clap.wav")
            eng.export_audio(wav_sc, "wav24")
            msc = verify_wav(wav_sc)
            print(f"  Surge XT [CLAP] Instrument WAV: {msc}")
            assert msc["rms_db"] > -40.0 and msc["peak_db"] < -0.10

            assert eng.set_track_plugin(0, surge_vst3.path, surge_vst3.plugin_index)
            wav_sv = os.path.join(tmpd, "surge_vst3.wav")
            eng.export_audio(wav_sv, "wav24")
            msv = verify_wav(wav_sv)
            print(f"  Surge XT [VST3] Instrument WAV: {msv}")
            assert msv["rms_db"] > -40.0 and msv["peak_db"] < -0.10

        print("\nALL V2 VERIFICATION CHECKS PASSED!")
    finally:
        eng.destroy()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
