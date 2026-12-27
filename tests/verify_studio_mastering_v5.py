#!/usr/bin/env python3
"""Comprehensive Verification & Benchmark Suite for Studio Mastering v5 (Pack A + Pack B)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Tuple

import mido
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

MUS_PY = os.path.join(REPO_ROOT, "muscriptor_venv", "bin", "python")
AI_PY = os.path.join(REPO_ROOT, "ai_venv", "bin", "python")
SYS_PY = sys.executable
STUDIO_WORKER = os.path.join(REPO_ROOT, "ai_transcriber", "studio_hybrid_worker.py")


def run_app_import_check() -> None:
    """Verify GUI loads cleanly under system Python (no torch/librosa/mido at top level)."""
    print("=== 0. GUI Import Check (System Python) ===")
    proc = subprocess.run(
        [
            "python3",
            "-c",
            "import grandvirtuoso.app; from ai_transcriber.instruments import TARGET_INSTRUMENTS; "
            "print('APP_OK targets=' + str(len(TARGET_INSTRUMENTS)))",
        ],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    print(" ", proc.stdout.strip())


def run_v5_unit_checks() -> None:
    """Run unit tests inside muscriptor_venv for dereverb, mega53 map, offset refiner, CC10, pitch bend & chroma gaps."""
    print("\n=== 1. Studio Mastering v5 Unit Tests (muscriptor_venv) ===")
    code = r"""
import math
import numpy as np
from ai_transcriber.dereverb_and_mega import (
    MEGA_53_GM_MAP,
    estimate_reverb_ratio,
    map_mega53_stem_to_gm,
)
from ai_transcriber.expressive_midi import (
    compute_stem_pan_cc10,
    detect_chroma_gaps,
    extract_pitch_bend_events,
    refine_note_offsets_from_analyzer,
)
from ai_transcriber.studio_hybrid_worker import _MUSCRIPTOR_GROUP_TO_GM, _role_from_gm_prog

# 1. Mega-53 GM Map & keyword resolver
assert len(MEGA_53_GM_MAP) >= 50
for test_name, exp_role in [
    ("alto_sax", "sax"),
    ("tenor_sax", "sax"),
    ("trumpet", "brass_lead"),
    ("violin", "strings_solo"),
    ("flute", "woodwind"),
    ("kick", "drums"),
    ("vocals", "vocal"),
    ("custom_overdrive_guitar_solo", "guitar"),
    ("orchestral_harp_plucked", "harp"),
    ("back-vocal", "vocal"),
    ("lead-vocal", "vocal"),
    ("vocal", "vocal"),
    ("hh", "drums"),
    ("congas", "drums"),
    ("triangle", "drums"),
    ("wind-chimes", "drums"),
    ("bells", "mallet"),
    ("bowed_strings", "strings"),
    ("digital-piano", "epiano"),
    ("keys", "epiano"),
    ("dobro", "guitar"),
    ("double-bass", "bass"),
    ("sitar", "plucked"),
    ("wind", "woodwind"),
    ("woodwind", "woodwind"),
]:
    m = map_mega53_stem_to_gm(test_name)
    assert m["role"] == exp_role, f"{test_name} mapped to {m}"

# 2. MuScriptor 35-group map completeness & roles
assert len(_MUSCRIPTOR_GROUP_TO_GM) == 35
assert _role_from_gm_prog(65) == "sax"
assert _role_from_gm_prog(40) == "strings_solo"
assert _role_from_gm_prog(56) == "brass_lead"

# 3. Reverb score separation: dry gated burst vs smeared decay tail
sr = 44100
t = np.arange(sr * 2, dtype=np.float32) / sr
dry = np.zeros_like(t)
for k in range(4):
    s = int((k * 0.5 + 0.05) * sr)
    e = int((k * 0.5 + 0.18) * sr)
    dry[s:e] = 0.6 * np.sin(2 * np.pi * 440.0 * t[s:e])
wet = dry.copy()
# Simple exponentially decaying diffuse feedback
delay1 = int(0.037 * sr)
delay2 = int(0.061 * sr)
for i in range(delay2, wet.size):
    wet[i] += 0.55 * wet[i - delay1] + 0.35 * wet[i - delay2]
wet = np.clip(wet, -1.0, 1.0)
s_dry = estimate_reverb_ratio(np.stack([dry, dry], axis=0), sr=sr)
s_wet = estimate_reverb_ratio(np.stack([wet, wet[::-1]], axis=0), sr=sr)
assert s_wet > s_dry + 0.15, f"Expected wet > dry score: dry={s_dry:.3f}, wet={s_wet:.3f}"

# 4. Offset refiner trims long false tail cleanly
sr16 = 16000
t16 = np.arange(sr16 * 2, dtype=np.float32) / sr16
sig = np.zeros_like(t16)
sig[int(0.1 * sr16) : int(0.55 * sr16)] = 0.6 * np.sin(2 * np.pi * 440.0 * t16[int(0.1 * sr16) : int(0.55 * sr16)])
# Note labeled 0.10 -> 1.40s should trim near ~0.55..0.62s
refined = refine_note_offsets_from_analyzer([(69, 90, 0.10, 1.40)], sig, sr=sr16)
assert len(refined) == 1 and refined[0][3] < 0.72, f"Offset refiner did not trim phantom tail: {refined}"

# 5. Stereo panning CC10
l_sig = np.zeros((2, sr16), dtype=np.float32)
l_sig[0, :] = 0.8 * np.sin(2 * np.pi * 440.0 * t16[:sr16])
l_sig[1, :] = 0.1 * np.sin(2 * np.pi * 440.0 * t16[:sr16])
cc10_left = compute_stem_pan_cc10(l_sig, [(69, 90, 0.1, 0.8)], sr=sr16)
cc10_right = compute_stem_pan_cc10(l_sig[::-1].copy(), [(69, 90, 0.1, 0.8)], sr=sr16)
assert cc10_left < 40 and cc10_right > 88, f"Pan CC10 unexpected: L={cc10_left}, R={cc10_right}"

# 6. Continuous Pitch Bend (vibrato +50 cents on A4) via torchfcpe + STFT fallback
t_vib = np.arange(int(sr16 * 1.5), dtype=np.float32) / sr16
# Vibrato +-50 cents at 5 Hz between 0.2s and 1.3s
inst_f = 440.0 * (2.0 ** ((0.50 * np.sin(2 * np.pi * 5.0 * t_vib)) / 12.0))
phase = 2.0 * np.pi * np.cumsum(inst_f) / sr16
vib_audio = np.zeros_like(t_vib)
vib_audio[int(0.1 * sr16) : int(1.4 * sr16)] = 0.6 * np.sin(phase[int(0.1 * sr16) : int(1.4 * sr16)])
pb_fcpe, fcpe_h = extract_pitch_bend_events(
    vib_audio, sr16, [(69, 95, 0.10, 1.40)], role="strings_solo", device="cpu"
)
assert len(pb_fcpe) >= 6, f"Expected >=6 torchfcpe pitchwheel points, got {len(pb_fcpe)}"
assert pb_fcpe[-1][1] == 8192, f"Expected pitch bend reset to 8192, got {pb_fcpe[-1]}"
max_dev = max(abs(v - 8192) for _, v in pb_fcpe)
assert max_dev >= 800, f"Expected ~2000 units deviation for 50ct vibrato, got {max_dev}"

pb_stft, _ = extract_pitch_bend_events(
    vib_audio, sr16, [(69, 95, 0.10, 1.40)], role="strings_solo", fcpe_model="stft"
)
assert len(pb_stft) >= 6 and pb_stft[-1][1] == 8192

# 7. Chroma Gap-Repair detector: 4s song where 2.0..3.5s audio is present but MIDI is silent
gap_mix = 0.5 * np.sin(2 * np.pi * 261.63 * np.arange(sr16 * 4, dtype=np.float32) / sr16)
gaps = detect_chroma_gaps(gap_mix, [(60, 90, 0.0, 1.6), (60, 90, 3.6, 4.0)], sr=sr16)
assert any(g0 <= 2.2 and g1 >= 3.2 for g0, g1 in gaps), f"Missed harmonic gap: {gaps}"

print("  All v5 unit checks PASSED (dereverb, mega53 map, offset refiner, CC10, torchfcpe PB, chroma gaps)!")
"""
    proc = subprocess.run([MUS_PY, "-c", code], cwd=REPO_ROOT, text=True, check=True)
    return None


def _run_worker(wav_p: str, out_mid: str, extra_args: List[str], label: str) -> Tuple[float, dict]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [MUS_PY, STUDIO_WORKER, wav_p, out_mid, "--ai-python", AI_PY, "--vocals-mode", "leads-only", "--json-progress"] + extra_args,
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed (rc={proc.returncode}):\n{proc.stderr[-1000:]}\n{proc.stdout[-500:]}")
    summary = {}
    for line in proc.stdout.splitlines():
        try:
            msg = json.loads(line)
            if msg.get("type") == "done":
                summary = msg
        except Exception:
            pass
    return dt, summary


def run_synthetic_comparison(with_mega53: bool = False) -> None:
    """Compare Studio Ultra vs Studio Mastering (and optionally Mega 53-Stem) on 9-inst ground truth."""
    print("\n=== 2. Synthetic 9-Instrument Benchmark: Studio Ultra vs Studio Mastering ===")
    from grandvirtuoso.engine_bridge import EngineBridge, discover_soundfonts
    from grandvirtuoso.midi_parser import parse_midi
    from tests.verify_studio_ultra_upgrade import _build_synthetic_9inst_midi, _match_onset_f1

    piano_sfs, gm_sfs = discover_soundfonts()
    hq_gm = next((p for _n, p in gm_sfs if "MuseScore_General_HQ" in p), gm_sfs[0][1])
    sal_p = next((p for _n, p in piano_sfs if "Salamander" in p), piano_sfs[0][1])

    with tempfile.TemporaryDirectory() as tmpd:
        gt_mid = os.path.join(tmpd, "gt_9inst.mid")
        wav_p = os.path.join(tmpd, "gt_9inst.wav")
        mel_gt, drum_gt = _build_synthetic_9inst_midi(gt_mid, dur_sec=16.0)
        pm_gt = parse_midi(gt_mid)

        eng = EngineBridge()
        try:
            eng.load_soundfonts(hq_gm, sal_p)
            eng.load_events(pm_gt.events, pm_gt.duration_sec)
            eng.export_audio(wav_p, "wav24")
        finally:
            eng.destroy()

        configs = [
            ("Studio Ultra", ["--quality", "ultra", "--separator", "bs_roformer", "--dereverb", "off", "--pitch-bend", "off"]),
            ("Studio Mastering (Pack A)", ["--quality", "mastering", "--separator", "bs_roformer", "--dereverb", "auto", "--pitch-bend", "on"]),
            ("Studio Mastering (Force De-Reverb)", ["--quality", "mastering", "--separator", "bs_roformer", "--dereverb", "on", "--pitch-bend", "on"]),
        ]
        if with_mega53:
            configs.append(
                ("Studio Mastering + Mega 53-Stem (Pack B)", ["--quality", "mastering", "--separator", "mega_53", "--dereverb", "auto", "--pitch-bend", "on"])
            )

        metrics: Dict[str, Tuple[float, float]] = {}
        for name, args in configs:
            out_mid = os.path.join(tmpd, name.replace(" ", "_") + ".mid")
            dt, summary = _run_worker(wav_p, out_mid, args, name)
            pm_est = parse_midi(out_mid)
            mid_raw = mido.MidiFile(out_mid)
            markers = [m.text for m in mid_raw.tracks[0] if m.type == "marker"]
            bar_off = float(markers[0].split("=")[-1]) if markers and "=" in markers[0] else 0.0
            cc10_vals = sorted({m.value for trk in mid_raw.tracks for m in trk if m.type == "control_change" and m.control == 10})
            pb_cnt = sum(1 for trk in mid_raw.tracks for m in trk if m.type == "pitchwheel")

            est_mel = [(n.start - bar_off, n.pitch) for n in pm_est.notes if n.channel != 9]
            est_drm = [(n.start - bar_off, n.pitch) for n in pm_est.notes if n.channel == 9]
            mp, mr, mf1 = _match_onset_f1(mel_gt, est_mel, tol=0.075)
            dp, dr, df1 = _match_onset_f1(drum_gt, est_drm, tol=0.075)
            vram = float(summary.get("peak_vram_mb", 0.0))
            metrics[name] = (mf1, df1)

            print(
                f"  [{name}] {dt:.2f}s | VRAM={vram:.1f} MB | Tracks={len(pm_est.tracks)} | "
                f"TRUE Mel F1={mf1:.3f} (P={mp:.3f}, R={mr:.3f}) | TRUE Drum F1={df1:.3f} | "
                f"CC10={cc10_vals} | PitchBend={pb_cnt}"
            )
            assert vram < 6800.0, f"VRAM exceeded 6800 MB: {vram}"
            if "Mastering" in name:
                assert len(cc10_vals) >= 1, "Expected CC10 pan messages"
                assert summary.get("quality") == "mastering"

        ultra_mf1, ultra_df1 = metrics["Studio Ultra"]
        mast_mf1, mast_df1 = metrics["Studio Mastering (Pack A)"]
        drv_mf1, drv_df1 = metrics["Studio Mastering (Force De-Reverb)"]
        assert mast_mf1 >= ultra_mf1 - 0.010, f"Pack A TRUE Mel F1 regressed: {mast_mf1:.3f} < {ultra_mf1:.3f} - 0.010"
        assert mast_df1 >= ultra_df1 - 0.010, f"Pack A TRUE Drum F1 regressed: {mast_df1:.3f} < {ultra_df1:.3f} - 0.010"
        assert drv_df1 >= 0.880, f"Force De-Reverb TRUE Drum F1 too low: {drv_df1:.3f}"
        if with_mega53:
            b_mf1, b_df1 = metrics["Studio Mastering + Mega 53-Stem (Pack B)"]
            assert b_mf1 >= ultra_mf1 - 0.010, f"Pack B TRUE Mel F1 regressed: {b_mf1:.3f} < {ultra_mf1:.3f} - 0.010"


def run_real_song_check(audio_path: str, with_mega53: bool = False) -> None:
    print(f"\n=== 3. Real Song Verification: {os.path.basename(audio_path)} ===")
    if not os.path.isfile(audio_path):
        print(f"  Skipping missing audio: {audio_path}")
        return
    out_mid = "/tmp/gv_v5_aoharu.mid"
    sep = "mega_53" if with_mega53 else "bs_roformer"
    dt, summary = _run_worker(
        audio_path,
        out_mid,
        ["--quality", "mastering", "--separator", sep, "--dereverb", "auto", "--pitch-bend", "on"],
        f"Real Mastering ({sep})",
    )
    mid = mido.MidiFile(out_mid)
    pb_cnt = sum(1 for trk in mid.tracks for m in trk if m.type == "pitchwheel")
    cc10_cnt = sum(1 for trk in mid.tracks for m in trk if m.type == "control_change" and m.control == 10)
    print(
        f"  Done in {dt:.2f}s | VRAM={summary.get('peak_vram_mb')} MB | Sep={summary.get('separator')} | "
        f"DeReverb={summary.get('dereverb')} | Notes={summary.get('notes')} | Tracks={summary.get('tracks')} | "
        f"CC10={cc10_cnt} | PitchBend={pb_cnt} | BPM={summary.get('bpm')}"
    )
    assert float(summary.get("peak_vram_mb", 0.0)) < 6800.0
    assert int(summary.get("notes", 0)) >= 500
    if os.path.exists(out_mid):
        os.remove(out_mid)


def main() -> int:
    run_app_import_check()
    run_v5_unit_checks()
    with_mega53 = "--mega53" in sys.argv
    run_synthetic_comparison(with_mega53=with_mega53)
    if "--real" in sys.argv:
        run_real_song_check(
            "/home/quocanh/Music/Adam Downloads/Mitsukiyo/Blue Archive 3rd Anniversary (Original Soundtrack)/13 - Aoharu Band Arrange.m4a",
            with_mega53=with_mega53,
        )
    print("\nALL STUDIO MASTERING v5 VERIFICATIONS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
