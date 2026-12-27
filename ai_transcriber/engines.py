"""Audio-to-MIDI AI Transcription Engines (NVIDIA/AMD GPU, Integrated GPU, CPU Auto Mode)."""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .arranger import arrange_to_instrument, compute_active_windows, extract_top_melody  # noqa: E402
from .gpu_info import clear_accelerator_cache, resolve_compute_profile
from .instruments import (
    TARGET_BY_KEY,
    TARGET_INSTRUMENTS,
    arrange_melody_to_target,
    compute_stem_acoustic_profile,
    consolidate_scattered_tracks,
    is_auto_instrument_selection,
    parse_instrument_selection,
    program_to_instrument_key,
    refine_electronic_timbre,
)
from .postprocess import (
    NoteEvent,
    PedalEvent,
    StemTranscription,
    estimate_scale_pitch_classes,
    reconstruct_velocities_from_audio,
    refine_stems_with_cqt,
    stitch_stuttered_notes,
)
from .separator import rms_dbfs, separate_stems_htdemucs_6s, separate_stems_htdemucs_ft

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BYTEDANCE_REL = "bytedance_piano_F1_0.9677.pth"
_YOURMT3_REL = os.path.join(
    "mt3",
    "yourmt3",
    "mc13_256_g4_all_v7_mt3f_sqr_rms_moe_wf4_n8k2_silu_rope_rp_b80_ps2",
    "model.ckpt",
)


def _find_ai_model(rel_path: str) -> str:
    """Resolve an AI checkpoint from PROJECT_ROOT/ai_models or per-user downloads."""
    local_p = os.path.join(PROJECT_ROOT, "ai_models", rel_path)
    if os.path.isfile(local_p):
        return local_p
    override = os.environ.get("GRANDVIRTUOSO_DATA_DIR")
    if override:
        user_data = os.path.abspath(override)
    elif sys.platform == "win32":
        user_data = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "GrandVirtuoso")
    else:
        user_data = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "grandvirtuoso")
    user_p = os.path.join(user_data, "ai_models", rel_path)
    return user_p if os.path.isfile(user_p) else local_p


BYTEDANCE_CKPT = _find_ai_model(_BYTEDANCE_REL)
YOURMT3_CKPT = _find_ai_model(_YOURMT3_REL)


def _pick_device(requested: str):
    return resolve_compute_profile(requested)["torch_device"]


def _clear_cuda(dev) -> None:
    clear_accelerator_cache(str(dev))


def transcribe_transkun_v2(
    audio_stereo: np.ndarray,
    sr: int,
    device: str = "auto",
    stem_name: str = "Grand Piano",
    program: int = 0,
    channel: int = 0,
    is_piano: bool = True,
) -> StemTranscription:
    """Transcribe polyphonic audio using Transkun v2 Semi-CRF Transformer (GPU/iGPU/CPU)."""
    import moduleconf
    import soxr
    import torch
    import transkun

    profile = resolve_compute_profile(device)
    use_dev = profile["torch_device"]
    pkg_dir = os.path.dirname(transkun.__file__)
    weight_path = os.path.join(pkg_dir, "pretrained", "2.0.pt")
    conf_path = os.path.join(pkg_dir, "pretrained", "2.0.conf")

    conf_mgr = moduleconf.parseFromFile(conf_path)
    TransKunCls = conf_mgr["Model"].module.TransKun
    conf = conf_mgr["Model"].config

    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
    model = TransKunCls(conf=conf)
    state_key = "best_state_dict" if "best_state_dict" in checkpoint else "state_dict"
    model.load_state_dict(checkpoint[state_key], strict=False)
    model.eval()

    target_fs = int(model.fs)
    audio_in = audio_stereo.astype(np.float32, copy=False)
    if sr != target_fs:
        audio_in = soxr.resample(audio_in, sr, target_fs).astype(np.float32)

    # Normalize quiet isolated stems (or quiet recordings) so Transkun's onset detector operates in its trained dynamic range
    peak = float(np.max(np.abs(audio_in))) if audio_in.size > 0 else 0.0
    if 0.005 < peak < 0.50:
        gain = min(10.0, 0.60 / peak)
        audio_in = audio_in * np.float32(gain)

    audio_contig = np.ascontiguousarray(audio_in)
    try:
        model.to(use_dev)
        with torch.no_grad():
            x = torch.from_numpy(audio_contig).to(use_dev)
            notes_est = model.transcribe(x, discardSecondHalf=False)
            del x
    except Exception:
        if use_dev != "cpu":
            model.to("cpu")
            clear_accelerator_cache(profile["backend"])
            with torch.no_grad():
                x = torch.from_numpy(audio_contig)
                notes_est = model.transcribe(x, discardSecondHalf=False)
                del x
        else:
            raise

    notes: List[NoteEvent] = []
    pedals: List[PedalEvent] = []
    for ev in notes_est:
        p = int(ev.pitch)
        if p > 0:
            notes.append(
                NoteEvent(
                    start=float(ev.start),
                    end=float(ev.end),
                    pitch=p,
                    velocity=max(1, min(127, int(ev.velocity))),
                )
            )
        else:
            cc = -p
            val = max(1, min(127, int(ev.velocity)))
            pedals.append(PedalEvent(time=float(ev.start), cc=cc, value=val))
            pedals.append(PedalEvent(time=float(ev.end), cc=cc, value=0))

    model.to("cpu")
    del model, checkpoint
    clear_accelerator_cache(profile["backend"])

    return StemTranscription(
        name=stem_name,
        program=program,
        channel=channel,
        notes=notes,
        pedals=pedals,
        is_piano=is_piano,
    )


def transcribe_bytedance(
    audio_stereo: np.ndarray,
    sr: int,
    device: str = "auto",
) -> StemTranscription:
    """Transcribe piano audio using ByteDance High-Resolution Piano Transcription CRNN."""
    import soxr
    from piano_transcription_inference import PianoTranscription

    ckpt_path = _find_ai_model(_BYTEDANCE_REL)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(
            f"ByteDance checkpoint missing: {ckpt_path}. Download it via GrandVirtuoso -> Get Add-ons."
        )

    profile = resolve_compute_profile(device)
    bd_dev = "cuda" if profile["backend"] in ("cuda", "rocm") else "cpu"
    mono = 0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1])
    if sr != 16000:
        mono_16k = soxr.resample(mono.astype(np.float32), sr, 16000).astype(np.float32)
    else:
        mono_16k = np.ascontiguousarray(mono, dtype=np.float32)

    try:
        transcriptor = PianoTranscription(device=bd_dev, checkpoint_path=ckpt_path)
        res = transcriptor.transcribe(mono_16k, None)
    except Exception:
        if bd_dev != "cpu":
            clear_accelerator_cache(profile["backend"])
            transcriptor = PianoTranscription(device="cpu", checkpoint_path=ckpt_path)
            res = transcriptor.transcribe(mono_16k, None)
        else:
            raise

    notes: List[NoteEvent] = []
    for ne in res.get("est_note_events", []):
        notes.append(
            NoteEvent(
                start=float(ne["onset_time"]),
                end=float(ne["offset_time"]),
                pitch=int(ne["midi_note"]),
                velocity=max(1, min(127, int(ne["velocity"]))),
            )
        )

    pedals: List[PedalEvent] = []
    for pe in res.get("est_pedal_events", []):
        pedals.append(PedalEvent(time=float(pe["onset_time"]), cc=64, value=127))
        pedals.append(PedalEvent(time=float(pe["offset_time"]), cc=64, value=0))

    del transcriptor
    clear_accelerator_cache(profile["backend"])

    return StemTranscription(
        name="Grand Piano",
        program=0,
        channel=0,
        notes=notes,
        pedals=pedals,
        is_piano=True,
    )


def transcribe_ensemble(
    audio_stereo: np.ndarray,
    sr: int,
    device: str = "auto",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> StemTranscription:
    """Dual-AI Consensus Fusion combining Transkun v2 + ByteDance High-Res Piano."""
    profile = resolve_compute_profile(device)
    dev_lbl = profile["display_label"]
    if progress_cb:
        progress_cb(0.18, f"Running Transkun v2 Transformer on {dev_lbl}...")
    tk = transcribe_transkun_v2(audio_stereo, sr, device=device)

    if progress_cb:
        bd_lbl = dev_lbl if profile["backend"] in ("cuda", "rocm") else "CPU"
        progress_cb(0.55, f"Running ByteDance High-Res Piano CRNN on {bd_lbl}...")
    bd = transcribe_bytedance(audio_stereo, sr, device=device)

    if progress_cb:
        progress_cb(0.84, "Fusing dual-AI consensus notes & pedals...")

    bd_by_pitch: Dict[int, List[Tuple[int, NoteEvent]]] = defaultdict(list)
    for idx, bn in enumerate(bd.notes):
        bd_by_pitch[bn.pitch].append((idx, bn))

    used_bd = set()
    fused: List[NoteEvent] = []

    for tn in tk.notes:
        best_match: Optional[Tuple[int, NoteEvent]] = None
        best_dt = 0.055
        for idx, bn in bd_by_pitch.get(tn.pitch, []):
            if idx in used_bd:
                continue
            dt = abs(tn.start - bn.start)
            if dt <= best_dt:
                best_dt = dt
                best_match = (idx, bn)

        if best_match is not None:
            idx, bn = best_match
            used_bd.add(idx)
            s = 0.65 * tn.start + 0.35 * bn.start
            e = max(s + 0.025, tn.end)
            v = int(round(0.60 * tn.velocity + 0.40 * bn.velocity))
            fused.append(NoteEvent(s, e, tn.pitch, max(1, min(127, v))))
        else:
            if tn.velocity >= 26 and (tn.end - tn.start) >= 0.042:
                fused.append(tn)

    # Rescue high-confidence ByteDance notes missed by Transkun (filtering octave ghosts)
    for idx, bn in enumerate(bd.notes):
        if idx in used_bd:
            continue
        if bn.velocity >= 52 and (bn.end - bn.start) >= 0.065:
            is_oct_ghost = any(
                tn.pitch == bn.pitch - 12 and abs(tn.start - bn.start) < 0.025 and tn.velocity > bn.velocity
                for tn in tk.notes
            )
            if not is_oct_ghost:
                fused.append(bn)

    pedals = tk.pedals if len(tk.pedals) >= 2 else bd.pedals
    return StemTranscription(
        name="Grand Piano",
        program=0,
        channel=0,
        notes=fused,
        pedals=pedals,
        is_piano=True,
    )


def _extract_mono_pitch(
    audio_stereo: np.ndarray, sr: int, min_midi: int, max_midi: int, min_dur: float = 0.07
) -> List[NoteEvent]:
    """Monophonic pitch tracking via librosa.pyin (for vocals or sustained bass stems)."""
    import librosa

    mono = 0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1])
    if sr != 22050:
        mono_22k = librosa.resample(mono.astype(np.float32), orig_sr=sr, target_sr=22050)
        work_sr = 22050
    else:
        mono_22k = mono
        work_sr = sr

    peak = float(np.max(np.abs(mono_22k))) if mono_22k.size > 0 else 0.0
    if peak > 0.005:
        mono_22k = mono_22k * np.float32(min(12.0, 0.65 / peak))

    hop = 256
    f0, voiced_flag, _ = librosa.pyin(
        mono_22k,
        fmin=librosa.midi_to_hz(min_midi),
        fmax=librosa.midi_to_hz(max_midi),
        sr=work_sr,
        hop_length=hop,
    )
    rms = librosa.feature.rms(y=mono_22k, frame_length=1024, hop_length=hop)[0]
    times = librosa.frames_to_time(np.arange(len(f0)), sr=work_sr, hop_length=hop)

    notes: List[NoteEvent] = []
    cur_pitch: Optional[int] = None
    cur_start = 0.0
    cur_rms: List[float] = []

    for i, (freq, voiced) in enumerate(zip(f0, voiced_flag)):
        t = float(times[i])
        r = float(rms[min(i, len(rms) - 1)])
        if voiced and np.isfinite(freq) and freq > 0.0 and r > 0.010:
            p = int(round(librosa.hz_to_midi(freq)))
            if min_midi <= p <= max_midi:
                if cur_pitch is None:
                    cur_pitch = p
                    cur_start = t
                    cur_rms = [r]
                elif p == cur_pitch:
                    cur_rms.append(r)
                else:
                    if t - cur_start >= min_dur:
                        vel = max(35, min(115, int(round(35 + min(1.0, float(np.mean(cur_rms)) * 5.0) * 75))))
                        notes.append(NoteEvent(cur_start, t, cur_pitch, vel))
                    cur_pitch = p
                    cur_start = t
                    cur_rms = [r]
                continue
        if cur_pitch is not None:
            if t - cur_start >= min_dur:
                vel = max(35, min(115, int(round(35 + min(1.0, float(np.mean(cur_rms)) * 5.0) * 75))))
                notes.append(NoteEvent(cur_start, t, cur_pitch, vel))
            cur_pitch = None
            cur_rms = []

    if cur_pitch is not None:
        end_t = float(times[-1]) if len(times) > 0 else cur_start + 0.2
        if end_t - cur_start >= min_dur:
            vel = max(35, min(115, int(round(35 + min(1.0, float(np.mean(cur_rms)) * 5.0) * 75))))
            notes.append(NoteEvent(cur_start, end_t, cur_pitch, vel))
    return notes


def _extract_sub_bass_notes(audio_stereo: np.ndarray, sr: int) -> List[NoteEvent]:
    """High-res 8192-STFT harmonic-summed bass tracker (24..60 MIDI) eliminating low-Hz pitch wobble."""
    if audio_stereo.size == 0 or sr <= 0 or rms_dbfs(audio_stereo) <= -54.0:
        return []

    import librosa

    mono = (
        0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1])
        if audio_stereo.ndim == 2 and audio_stereo.shape[1] >= 2
        else audio_stereo.reshape(-1)
    ).astype(np.float32)

    work_sr = 22050
    if sr != work_sr:
        mono_22k = librosa.resample(mono, orig_sr=sr, target_sr=work_sr).astype(np.float32)
    else:
        mono_22k = np.ascontiguousarray(mono, dtype=np.float32)

    if mono_22k.size < 2048:
        return []

    peak = float(np.max(np.abs(mono_22k)))
    if peak <= 0.004:
        return []
    mono_22k = mono_22k * np.float32(min(10.0, 0.70 / peak))

    hop = 256
    n_fft = 8192 if mono_22k.size >= 8192 else 4096
    mag = np.abs(librosa.stft(mono_22k, n_fft=n_fft, hop_length=hop, window="hann"))
    rms = librosa.feature.rms(y=mono_22k, frame_length=2048, hop_length=hop)[0]
    n_fr = min(mag.shape[1], len(rms))
    if n_fr == 0:
        return []

    df = float(work_sr) / float(n_fft)
    n_bins = mag.shape[0]
    pitches = list(range(24, 61))
    scores = np.zeros((len(pitches), n_fr), dtype=np.float32)

    def _band_peak(bin_f: float) -> np.ndarray:
        b = int(round(bin_f))
        b0 = max(1, min(n_bins - 1, b - 1))
        b1 = max(b0 + 1, min(n_bins, b + 2))
        return np.max(mag[b0:b1, :n_fr], axis=0)

    for idx, p in enumerate(pitches):
        f0 = 440.0 * (2.0 ** ((p - 69) / 12.0))
        e1 = _band_peak(f0 / df)
        e2 = _band_peak((2.0 * f0) / df)
        e3 = _band_peak((3.0 * f0) / df)
        sc = e1 + 0.55 * e2 + 0.25 * e3
        # Guard against phantom sub-octave lock when 2*f0 overwhelms true f0
        if p < 31:
            sub_phantom = e2 > (2.2 * e1 + 1e-6)
            sc = np.where(sub_phantom, sc * 0.55, sc)
        scores[idx] = sc

    rms_thresh = max(0.015, 0.14 * float(np.percentile(rms[:n_fr], 92)))
    times = librosa.frames_to_time(np.arange(n_fr), sr=work_sr, hop_length=hop)

    try:
        onset_arr = librosa.onset.onset_detect(
            y=mono_22k,
            sr=work_sr,
            hop_length=hop,
            backtrack=True,
            delta=0.14,
            wait=6,
        )
        onset_frames = set(int(x) for x in onset_arr.tolist())
    except Exception:
        onset_frames = set()

    best_idx = np.argmax(scores, axis=0)
    raw_pitches: List[Optional[int]] = [
        pitches[int(best_idx[i])] if float(rms[i]) >= rms_thresh else None
        for i in range(n_fr)
    ]

    # 9-frame (~105ms) median filter over voiced runs
    smoothed_pitches: List[Optional[int]] = list(raw_pitches)
    run_start: Optional[int] = None
    for i in range(n_fr + 1):
        active = i < n_fr and raw_pitches[i] is not None
        if active and run_start is None:
            run_start = i
        elif not active and run_start is not None:
            for k in range(run_start, i):
                w0 = max(run_start, k - 4)
                w1 = min(i, k + 5)
                win_vals = sorted(raw_pitches[j] for j in range(w0, w1) if raw_pitches[j] is not None)
                if win_vals:
                    smoothed_pitches[k] = win_vals[len(win_vals) // 2]
            run_start = None

    # Hysteresis: avoid 1-3 frame pitch jitter unless backed by an onset
    notes: List[NoteEvent] = []
    cur_pitch: Optional[int] = None
    cur_start = 0.0
    cur_rms: List[float] = []

    i = 0
    while i < n_fr:
        p = smoothed_pitches[i]
        t = float(times[i])
        r = float(rms[i])
        if p is not None:
            if cur_pitch is None:
                cur_pitch = p
                cur_start = t
                cur_rms = [r]
            elif p == cur_pitch:
                if i in onset_frames and (t - cur_start) >= 0.11:
                    if t - cur_start >= 0.10:
                        vel = max(56, min(110, int(round(54 + min(1.0, float(np.mean(cur_rms)) * 2.2) * 56))))
                        notes.append(NoteEvent(cur_start, max(cur_start + 0.09, t - 0.008), cur_pitch, vel))
                    cur_start = t
                    cur_rms = [r]
                else:
                    cur_rms.append(r)
            else:
                # Require new pitch to hold >= 4 frames (~46ms) to suppress single-frame wobble
                hold = 1
                while i + hold < n_fr and smoothed_pitches[i + hold] == p and hold < 4:
                    hold += 1
                has_onset = any((i + off) in onset_frames for off in range(-2, 3))
                if hold >= 4 or (hold >= 2 and has_onset):
                    if t - cur_start >= 0.10:
                        vel = max(56, min(110, int(round(54 + min(1.0, float(np.mean(cur_rms)) * 2.2) * 56))))
                        notes.append(NoteEvent(cur_start, max(cur_start + 0.09, t - 0.008), cur_pitch, vel))
                    cur_pitch = p
                    cur_start = t
                    cur_rms = [r]
                else:
                    cur_rms.append(r)
        elif cur_pitch is not None:
            if t - cur_start >= 0.10:
                vel = max(56, min(110, int(round(54 + min(1.0, float(np.mean(cur_rms)) * 2.2) * 56))))
                notes.append(NoteEvent(cur_start, t, cur_pitch, vel))
            cur_pitch = None
            cur_rms = []
        i += 1

    if cur_pitch is not None:
        end_t = float(times[-1]) + float(hop) / float(work_sr)
        if end_t - cur_start >= 0.10:
            vel = max(56, min(110, int(round(54 + min(1.0, float(np.mean(cur_rms)) * 2.2) * 56))))
            notes.append(NoteEvent(cur_start, end_t, cur_pitch, vel))

    notes = stitch_stuttered_notes(notes, program=33, is_drum=False)
    mono_out: List[NoteEvent] = []
    for bn in sorted(notes, key=lambda n: n.start):
        if mono_out and bn.start < mono_out[-1].end:
            mono_out[-1].end = max(mono_out[-1].start + 0.04, bn.start - 0.008)
        mono_out.append(bn)
    return mono_out


def _fuse_bass_notes(ymt_notes: List[NoteEvent], pyin_notes: List[NoteEvent]) -> List[NoteEvent]:
    """Keep YourMT3+ plucked bass attacks while filling uncovered low sub-bass sections from pyin."""
    fused = [NoteEvent(n.start, n.end, n.pitch, n.velocity) for n in ymt_notes]
    for pn in pyin_notes:
        overlaps = [
            yn for yn in ymt_notes
            if not (yn.end < pn.start - 0.10 or yn.start > pn.end + 0.10)
        ]
        if not overlaps:
            fused.append(NoteEvent(pn.start, pn.end, pn.pitch, pn.velocity))
            continue

        overlaps.sort(key=lambda yn: yn.start)
        prefix_end = overlaps[0].start - 0.05
        if prefix_end - pn.start >= 0.16:
            fused.append(NoteEvent(pn.start, prefix_end, pn.pitch, pn.velocity))
        suffix_start = max(yn.end for yn in overlaps) + 0.05
        if pn.end - suffix_start >= 0.16:
            fused.append(NoteEvent(suffix_start, pn.end, pn.pitch, pn.velocity))

    fused = stitch_stuttered_notes(fused, program=33, is_drum=False)
    mono_bass: List[NoteEvent] = []
    for bn in sorted(fused, key=lambda x: x.start):
        if mono_bass and bn.start < mono_bass[-1].end:
            mono_bass[-1].end = max(mono_bass[-1].start + 0.03, bn.start - 0.008)
        mono_bass.append(bn)
    return mono_bass


def _extract_poly_spectral_fallback(audio_stereo: np.ndarray, sr: int) -> List[NoteEvent]:
    """Polyphonic onset+CQT fallback for sustained orchestral strings/pads lacking hammer transients."""
    import librosa

    mono = 0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1]).astype(np.float32)
    peak = float(np.max(np.abs(mono))) if mono.size > 0 else 0.0
    if peak < 0.005:
        return []
    mono = mono * np.float32(min(10.0, 0.70 / peak))

    hop = 512
    cqt = np.abs(librosa.cqt(y=mono, sr=sr, hop_length=hop, fmin=librosa.midi_to_hz(36), n_bins=60, bins_per_octave=12))
    times = librosa.frames_to_time(np.arange(cqt.shape[1]), sr=sr, hop_length=hop)
    cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)

    notes: List[NoteEvent] = []
    thresh_db = -18.0
    for b in range(cqt_db.shape[0]):
        pitch = 36 + b
        active = cqt_db[b] > thresh_db
        start_idx: Optional[int] = None
        for t_idx, on in enumerate(active):
            if on and start_idx is None:
                start_idx = t_idx
            elif not on and start_idx is not None:
                dur = float(times[t_idx] - times[start_idx])
                if dur >= 0.09:
                    pk_db = float(np.max(cqt_db[b, start_idx:t_idx]))
                    vel = max(30, min(105, int(round(45 + (pk_db - thresh_db) * 2.5))))
                    notes.append(NoteEvent(float(times[start_idx]), float(times[t_idx]), pitch, vel))
                start_idx = None
        if start_idx is not None and len(times) > start_idx:
            dur = float(times[-1] - times[start_idx])
            if dur >= 0.09:
                pk_db = float(np.max(cqt_db[b, start_idx:]))
                vel = max(30, min(105, int(round(45 + (pk_db - thresh_db) * 2.5))))
                notes.append(NoteEvent(float(times[start_idx]), float(times[-1]), pitch, vel))
    return notes


_YOURMT3_INST_NAMES: Dict[int, str] = {
    0: "Grand Piano",
    2: "Electric Piano",
    8: "Chromatic Percussion",
    16: "Organ",
    24: "Acoustic Guitar",
    30: "Electric Guitar",
    33: "Electric Bass",
    48: "Strings & Ensemble",
    52: "Backing Vocals",
    53: "Lead Vocals",
    56: "Brass Section",
    64: "Sax & Reeds",
    72: "Flute & Winds",
    80: "Synth Lead",
    88: "Synth Pad",
}


def _remap_yourmt3_program(program: int, is_drum: bool) -> Tuple[int, str]:
    if is_drum:
        return 0, "Drum Kit"
    if program == 100:
        return 53, "Lead Vocals"
    if program == 101:
        return 52, "Backing Vocals"
    if program in _YOURMT3_INST_NAMES:
        return program, _YOURMT3_INST_NAMES[program]
    try:
        from grandvirtuoso.midi_parser import GM_INSTRUMENTS

        if 0 <= program < len(GM_INSTRUMENTS):
            return program, GM_INSTRUMENTS[program]
    except Exception:
        pass
    return max(0, min(127, program)), f"Instrument {program}"


def _parse_yourmt3_mido(midi_file) -> List[StemTranscription]:
    """Convert YourMT3 mido.MidiFile into grouped StemTranscriptions with exact seconds timing."""
    ppq = max(1, int(getattr(midi_file, "ticks_per_beat", 480)))

    # Collect global tempo changes sorted by tick
    tempo_changes: List[Tuple[int, int]] = [(0, 500000)]
    for trk in midi_file.tracks:
        abs_tk = 0
        for msg in trk:
            abs_tk += msg.time
            if msg.type == "set_tempo":
                tempo_changes.append((abs_tk, int(msg.tempo)))
    tempo_changes.sort(key=lambda x: x[0])

    # Precompute cumulative seconds at each tempo segment boundary
    tempo_segs: List[Tuple[int, float, int]] = []  # (tick, sec, tempo_us)
    cur_tk = 0
    cur_sec = 0.0
    cur_tempo = 500000
    for tk, tmp in tempo_changes:
        if tk > cur_tk:
            cur_sec += ((tk - cur_tk) / ppq) * (cur_tempo / 1_000_000.0)
            cur_tk = tk
        cur_tempo = tmp
        tempo_segs.append((cur_tk, cur_sec, cur_tempo))

    def tick_to_sec(target_tk: int) -> float:
        seg_tk, seg_sec, seg_tmp = tempo_segs[0]
        for tk, sec, tmp in tempo_segs:
            if tk <= target_tk:
                seg_tk, seg_sec, seg_tmp = tk, sec, tmp
            else:
                break
        return seg_sec + ((target_tk - seg_tk) / ppq) * (seg_tmp / 1_000_000.0)

    # Group notes cleanly by (is_drum, canonical_program)
    grouped: Dict[Tuple[bool, int], List[NoteEvent]] = defaultdict(list)

    for trk in midi_file.tracks:
        trk_name_low = (getattr(trk, "name", "") or "").lower()
        trk_is_drum_hint = "drum" in trk_name_low
        ch_prog: Dict[int, int] = defaultdict(lambda: 0)
        active: Dict[Tuple[int, int], List[Tuple[float, int]]] = defaultdict(list)

        abs_tk = 0
        for msg in trk:
            abs_tk += msg.time
            if not hasattr(msg, "channel"):
                continue
            ch = int(msg.channel)
            if msg.type == "program_change":
                ch_prog[ch] = int(msg.program)
            elif msg.type == "note_on" and msg.velocity > 0:
                t_sec = tick_to_sec(abs_tk)
                active[(ch, int(msg.note))].append((t_sec, int(msg.velocity)))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (ch, int(msg.note))
                if active.get(key):
                    t_start, vel = active[key].pop(0)
                    t_end = tick_to_sec(abs_tk)
                    is_drum = (ch == 9) or trk_is_drum_hint
                    raw_prog = 0 if is_drum else ch_prog[ch]
                    remapped_prog, _ = _remap_yourmt3_program(raw_prog, is_drum)
                    if is_drum:
                        t_end = max(t_start + 0.05, t_end)
                    elif t_end <= t_start + 0.01:
                        t_end = t_start + 0.05
                    grouped[(is_drum, remapped_prog)].append(
                        NoteEvent(start=t_start, end=t_end, pitch=int(msg.note), velocity=vel)
                    )

        # Close any hanging notes gracefully
        end_sec = tick_to_sec(abs_tk)
        for (ch, pitch), opens in active.items():
            is_drum = (ch == 9) or trk_is_drum_hint
            raw_prog = 0 if is_drum else ch_prog[ch]
            remapped_prog, _ = _remap_yourmt3_program(raw_prog, is_drum)
            for t_start, vel in opens:
                t_end = max(t_start + 0.05, min(t_start + 1.5, end_sec))
                grouped[(is_drum, remapped_prog)].append(
                    NoteEvent(start=t_start, end=t_end, pitch=pitch, velocity=vel)
                )

    total_all = sum(len(v) for v in grouped.values())
    stems: List[StemTranscription] = []
    for (is_drum, prog), notes in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if not notes:
            continue
        if not is_drum and len(notes) < 4:
            continue
        _, label = _remap_yourmt3_program(prog, is_drum)
        notes.sort(key=lambda n: (n.start, n.pitch))
        stems.append(
            StemTranscription(
                name=label,
                program=0 if is_drum else prog,
                channel=9 if is_drum else 0,
                notes=notes,
                pedals=[],
                is_piano=(not is_drum and prog <= 1),
                is_drum=is_drum,
            )
        )
    return stems


def _load_yourmt3_bundle(profile: Dict[str, object]):
    """Load YourMT3+ YPTF.MoE+Multi (PS) checkpoint once onto accelerator or CPU."""
    import torch
    from mt3_infer.adapters.yourmt3 import YourMT3Adapter
    from mt3_infer.models.yourmt3.config.vocabulary import program_vocab_presets
    from mt3_infer.models.yourmt3.inference_loader import _checkpoint_unpickling_module_alias
    from mt3_infer.models.yourmt3.model.ymt3 import YourMT3
    from mt3_infer.models.yourmt3.utils.task_manager import TaskManager
    from mt3_infer.models.yourmt3.utils.utils import create_inverse_vocab

    ymt_ckpt = _find_ai_model(_YOURMT3_REL)
    if not os.path.isfile(ymt_ckpt):
        raise FileNotFoundError(
            f"YourMT3+ checkpoint missing: {ymt_ckpt}. Download it via GrandVirtuoso -> Get Add-ons."
        )

    with _checkpoint_unpickling_module_alias():
        ckpt = torch.load(ymt_ckpt, map_location="cpu", weights_only=False)

    hp = ckpt["hyper_parameters"]
    tm = TaskManager(task_name="mc13_full_plus_256")
    model = YourMT3(
        audio_cfg=hp.get("audio_cfg"),
        model_cfg=hp.get("model_cfg"),
        shared_cfg=hp.get("shared_cfg"),
        task_manager=tm,
        eval_vocab=hp.get("eval_vocab"),
        eval_drum_vocab=hp.get("eval_drum_vocab"),
        eval_subtask_key=hp.get("eval_subtask_key", "default"),
        onset_tolerance=hp.get("onset_tolerance", 0.05),
        write_output_vocab=hp.get("write_output_vocab"),
    )
    # Strip training-only PitchShift augment buffers while keeping strict inference weight verification
    sd = {k: v for k, v in ckpt["state_dict"].items() if not k.startswith("pitchshift.")}
    model.load_state_dict(sd, strict=True)
    model.midi_output_vocab = program_vocab_presets["gm_ext_plus"]
    model.midi_output_inverse_vocab = create_inverse_vocab(model.midi_output_vocab)
    del ckpt, sd

    adapter = YourMT3Adapter(model_key="yptf_moe_ps")
    adapter.model = model
    adapter._model_loaded = True

    req_dev = profile["torch_device"]
    bsz = max(1, int(profile["yourmt3_bsz"]))
    try:
        model.to(req_dev).eval()
        adapter.device_str = str(req_dev)
        active_dev = req_dev
    except Exception:
        model.to("cpu").eval()
        adapter.device_str = "cpu"
        active_dev = "cpu"
        bsz = 1

    return model, adapter, active_dev, bsz


def _infer_yourmt3_with_bundle(
    bundle,
    audio_stereo: np.ndarray,
    sr: int,
    profile: Dict[str, object],
    normalize_quiet: bool = True,
) -> List[StemTranscription]:
    """Run one YourMT3+ forward+decode pass reusing a loaded model bundle."""
    import soxr
    import torch

    model, adapter, active_dev, bsz = bundle
    mono = (
        0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1])
        if audio_stereo.ndim == 2 and audio_stereo.shape[1] >= 2
        else audio_stereo.reshape(-1)
    ).astype(np.float32)
    if mono.size == 0:
        return []

    if normalize_quiet:
        peak = float(np.max(np.abs(mono)))
        if 0.008 < peak < 0.45 and rms_dbfs(mono) > -30.0:
            mono = mono * np.float32(min(3.5, 0.48 / peak))

    mono_16k = soxr.resample(mono, sr, 16000).astype(np.float32) if sr != 16000 else np.ascontiguousarray(mono, dtype=np.float32)
    features = adapter.preprocess(mono_16k, sr=16000)

    def _run_on(dev, run_bsz: int):
        model.to(dev).eval()
        adapter.device_str = str(dev)
        with torch.inference_mode():
            res = model.inference_file(bsz=run_bsz, audio_segments=features.to(dev))
        return res[0] if isinstance(res, tuple) else res

    try:
        pred_token_arr = _run_on(active_dev, bsz)
    except Exception:
        if active_dev != "cpu":
            model.to("cpu")
            clear_accelerator_cache(str(profile["backend"]))
            pred_token_arr = _run_on("cpu", 1)
        else:
            raise

    mid_out = adapter.decode(pred_token_arr)
    del features
    return _parse_yourmt3_mido(mid_out)


def transcribe_yourmt3_multi(
    audio_stereo: np.ndarray,
    sr: int,
    device: str = "auto",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> List[StemTranscription]:
    """Single-pass YourMT3+ YPTF.MoE+Multi (PS) Transformer for multi-instrument + vocals + drums."""
    profile = resolve_compute_profile(device)
    dev_lbl = str(profile["display_label"])
    if progress_cb:
        progress_cb(0.20, f"Loading YourMT3+ YPTF.MoE Transformer on {dev_lbl}...")
    bundle = _load_yourmt3_bundle(profile)
    try:
        if progress_cb:
            progress_cb(0.45, f"Transcribing all instruments, vocals & drums via YourMT3+ MoE on {dev_lbl}...")
        stems = _infer_yourmt3_with_bundle(bundle, audio_stereo, sr, profile, normalize_quiet=False)
    finally:
        model, adapter, _, _ = bundle
        model.to("cpu")
        del adapter, model
        clear_accelerator_cache(str(profile["backend"]))

    if progress_cb:
        progress_cb(0.84, "Parsing tracks & reconstructing acoustic velocities from audio...")
    reconstruct_velocities_from_audio(stems, audio_stereo, sr)
    return consolidate_scattered_tracks(stems, max_melodic_tracks=12)


def _merge_stems_by_program(stems: List[StemTranscription]) -> List[StemTranscription]:
    merged: Dict[Tuple[bool, int], StemTranscription] = {}
    for st in stems:
        if not st.notes:
            continue
        k = (st.is_drum, 0 if st.is_drum else st.program)
        if k not in merged:
            merged[k] = StemTranscription(
                name=st.name,
                program=0 if st.is_drum else st.program,
                channel=9 if st.is_drum else 0,
                notes=list(st.notes),
                pedals=list(st.pedals),
                is_piano=(not st.is_drum and st.program <= 1),
                is_drum=st.is_drum,
            )
        else:
            merged[k].notes.extend(st.notes)
            merged[k].pedals.extend(st.pedals)

    out = list(merged.values())
    for st in out:
        st.notes.sort(key=lambda n: (n.start, n.pitch))
    # Order logically: Piano/EP -> Guitars -> Bass -> Electronic/Orchestral -> Vocals -> Drums
    out.sort(key=lambda s: (1 if s.is_drum else 0, s.program))
    return out


def _filter_non_duplicate_notes(
    existing: List[NoteEvent],
    candidates: List[NoteEvent],
    tol_sec: float = 0.050,
) -> List[NoteEvent]:
    """Return candidate notes that do not duplicate same pitch within tol_sec of existing notes."""
    if not existing:
        return list(candidates)
    by_pitch: Dict[int, List[float]] = defaultdict(list)
    for n in existing:
        by_pitch[n.pitch].append(n.start)
    out: List[NoteEvent] = []
    for c in candidates:
        starts = by_pitch.get(c.pitch)
        if starts and any(abs(c.start - ts) <= tol_sec for ts in starts):
            continue
        out.append(c)
    return out


def _drum_piece_group(pitch: int) -> str:
    if pitch in (35, 36):
        return "kick"
    if pitch in (37, 38, 39, 40):
        return "snare"
    if pitch in (42, 44, 46):
        return "hat"
    return "other"


def _fuse_full_mix_stems(
    collected: List[StemTranscription],
    mix_stems: List[StemTranscription],
    got_bass_notes: bool,
) -> None:
    """Complement Demucs stem detections with instruments/fills heard only in the Full Mix."""
    if not mix_stems:
        return

    mel_by_key: Dict[str, List[NoteEvent]] = defaultdict(list)
    all_isolated_mel: List[NoteEvent] = []
    drum_existing: List[NoteEvent] = []
    for s in collected:
        if s.is_drum:
            drum_existing.extend(s.notes)
        else:
            mel_by_key[program_to_instrument_key(s.program, False)].extend(s.notes)
            if not (32 <= s.program <= 39):
                all_isolated_mel.extend(s.notes)

    drum_groups_exist: Dict[str, List[NoteEvent]] = defaultdict(list)
    for dn in drum_existing:
        drum_groups_exist[_drum_piece_group(dn.pitch)].append(dn)

    for ms in mix_stems:
        if not ms.notes:
            continue
        if ms.is_drum:
            mix_groups: Dict[str, List[NoteEvent]] = defaultdict(list)
            for dn in ms.notes:
                mix_groups[_drum_piece_group(dn.pitch)].append(dn)
            extra_all: List[NoteEvent] = []
            for grp, m_notes in mix_groups.items():
                ex_grp = drum_groups_exist.get(grp, [])
                # Per-piece rescue so missing kicks (35/36) or snares (38/40) are always recovered!
                if len(ex_grp) < max(6, int(0.55 * len(m_notes))):
                    add_d = _filter_non_duplicate_notes(ex_grp, m_notes, tol_sec=0.045)
                    if add_d:
                        extra_all.extend(add_d)
                        drum_groups_exist[grp].extend(add_d)
            if extra_all:
                collected.append(StemTranscription("Drum Kit", 0, 9, notes=extra_all, is_drum=True))
                drum_existing.extend(extra_all)
            continue

        if 32 <= ms.program <= 39:
            if not got_bass_notes:
                extra_b = _filter_non_duplicate_notes(
                    mel_by_key.get("bass", []) + mel_by_key.get("synth_bass", []),
                    ms.notes,
                    tol_sec=0.050,
                )
                if extra_b:
                    collected.append(StemTranscription(ms.name, ms.program, 0, notes=extra_b, is_drum=False))
                    mel_by_key[program_to_instrument_key(ms.program, False)].extend(extra_b)
            continue

        fk = program_to_instrument_key(ms.program, False)
        existing = mel_by_key.get(fk, [])
        # Recover missing instruments OR sections missed in isolated 'other' stem
        if len(existing) < max(12, int(0.45 * len(ms.notes))):
            extra = _filter_non_duplicate_notes(existing, ms.notes, tol_sec=0.050)
            # Suppress cross-family exact-onset/pitch doubling when full-mix re-labeled an isolated stem
            non_cross = _filter_non_duplicate_notes(all_isolated_mel, extra, tol_sec=0.032)
            is_pad_or_string = (16 <= ms.program <= 23) or (48 <= ms.program <= 55) or (88 <= ms.program <= 95)
            if len(extra) > 0:
                overlap_ratio = 1.0 - (len(non_cross) / float(len(extra)))
                if (not is_pad_or_string) or overlap_ratio >= 0.70:
                    extra = non_cross
            min_new = 8 if fk in ("reeds", "winds", "vocals") else 16
            if len(extra) >= min_new:
                collected.append(
                    StemTranscription(
                        name=ms.name,
                        program=ms.program,
                        channel=0,
                        notes=extra,
                        is_piano=(ms.program <= 1),
                        is_drum=False,
                    )
                )
                mel_by_key[fk].extend(extra)


def _dedupe_cross_stem_bleed(stems: List[StemTranscription]) -> None:
    """Suppress quiet short bleed echoes duplicated across competing melodic non-bass tracks."""
    mel = [s for s in stems if not s.is_drum and not (32 <= s.program <= 39) and s.notes]
    if len(mel) < 2:
        return

    # Index louder notes by pitch for O(1) lookup
    all_by_pitch: Dict[int, List[Tuple[int, NoteEvent]]] = defaultdict(list)
    for ti, s in enumerate(mel):
        for n in s.notes:
            all_by_pitch[n.pitch].append((ti, n))

    for ti, s in enumerate(mel):
        if len(s.notes) <= 12:
            continue
        kept: List[NoteEvent] = []
        for n in s.notes:
            dur = n.end - n.start
            is_bleed = False
            if dur < 0.35:
                for oj, other in all_by_pitch.get(n.pitch, ()):
                    if oj == ti:
                        continue
                    if abs(n.start - other.start) <= 0.028 and n.velocity <= other.velocity - 18:
                        is_bleed = True
                        break
            if not is_bleed:
                kept.append(n)
        if len(kept) >= max(8, int(0.40 * len(s.notes))):
            s.notes = kept


def _upgrade_piano_with_transkun(
    merged: List[StemTranscription],
    audio_stereo: np.ndarray,
    sr: int,
    mix_db: float,
    device: str = "auto",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Optional[float]:
    """When Piano is prominent in Auto-Mode, check htdemucs_6s['piano'] and upgrade with Transkun v2 if present."""
    piano_stems = [s for s in merged if not s.is_drum and s.program in (0, 1) and s.notes]
    if not piano_stems:
        return None
    total_mel = sum(len(s.notes) for s in merged if not s.is_drum)
    piano_cnt = sum(len(s.notes) for s in piano_stems)
    if piano_cnt < 45 or piano_cnt < int(0.16 * max(1, total_mel)):
        return None

    if progress_cb:
        progress_cb(0.83, "Checking dedicated Piano stem & upgrading clarity (HTDemucs_6s + Transkun v2)...")
    try:
        stems_6s = separate_stems_htdemucs_6s(audio_stereo, sr, device=device)
        if "piano" not in stems_6s:
            return None
        p_aud, p_sr = stems_6s["piano"]
        del stems_6s
        p_db = rms_dbfs(p_aud)
        rel_db = float(p_db - mix_db)
        if p_db <= max(-32.0, mix_db - 18.0):
            return rel_db
        tk = transcribe_transkun_v2(p_aud, p_sr, device=device)
        if not tk or len(tk.notes) < 25:
            return rel_db
        reconstruct_velocities_from_audio([tk], p_aud, p_sr, mix_ref_db=mix_db, stem_rms_db=p_db)

        primary = piano_stems[0]
        extra_mt3 = _filter_non_duplicate_notes(tk.notes, primary.notes, tol_sec=0.060)
        combined = sorted(tk.notes + extra_mt3, key=lambda n: (n.start, n.pitch))
        primary.notes = combined
        primary.pedals = list(tk.pedals)
        primary.is_piano = True
        return rel_db
    except Exception:
        return None


def _recover_melodic_gaps_transkun(
    drumless_audio: np.ndarray,
    sr: int,
    gaps: List[Tuple[float, float]],
    device: str = "auto",
) -> Tuple[List[NoteEvent], List[PedalEvent]]:
    """Run Transkun v2 once over silent gaps >= 1.0s to eliminate dead holes in full-song mixes."""
    if not gaps or drumless_audio is None or drumless_audio.size == 0 or sr <= 0:
        return [], []

    import moduleconf
    import soxr
    import torch
    import transkun

    profile = resolve_compute_profile(device)
    use_dev = profile["torch_device"]
    pkg_dir = os.path.dirname(transkun.__file__)
    weight_path = os.path.join(pkg_dir, "pretrained", "2.0.pt")
    conf_path = os.path.join(pkg_dir, "pretrained", "2.0.conf")

    conf_mgr = moduleconf.parseFromFile(conf_path)
    TransKunCls = conf_mgr["Model"].module.TransKun
    conf = conf_mgr["Model"].config
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
    model = TransKunCls(conf=conf)
    state_key = "best_state_dict" if "best_state_dict" in checkpoint else "state_dict"
    model.load_state_dict(checkpoint[state_key], strict=False)
    model.eval()
    target_fs = int(model.fs)

    try:
        model.to(use_dev)
        active_dev = use_dev
    except Exception:
        model.to("cpu")
        active_dev = "cpu"

    rec_notes: List[NoteEvent] = []
    rec_pedals: List[PedalEvent] = []
    dur_total = drumless_audio.shape[0] / float(sr)
    recovered_budget = 0.0

    try:
        for g0, g1 in gaps:
            if recovered_budget >= 90.0:
                break
            s0 = max(0.0, g0 - 0.15)
            s1 = min(dur_total, g1 + 0.15)
            if s1 - s0 < 0.8:
                continue
            recovered_budget += (s1 - s0)
            i0 = int(round(s0 * sr))
            i1 = int(round(s1 * sr))
            seg = drumless_audio[i0:i1].astype(np.float32, copy=False)
            if seg.shape[0] < sr // 2:
                continue
            if sr != target_fs:
                seg = soxr.resample(seg, sr, target_fs).astype(np.float32)
            pk = float(np.max(np.abs(seg))) if seg.size > 0 else 0.0
            if 0.005 < pk < 0.50:
                seg = seg * np.float32(min(10.0, 0.60 / pk))
            seg_c = np.ascontiguousarray(seg)
            try:
                with torch.no_grad():
                    x = torch.from_numpy(seg_c).to(active_dev)
                    notes_est = model.transcribe(x, discardSecondHalf=False)
                    del x
            except Exception:
                if active_dev != "cpu":
                    model.to("cpu")
                    active_dev = "cpu"
                    with torch.no_grad():
                        x = torch.from_numpy(seg_c)
                        notes_est = model.transcribe(x, discardSecondHalf=False)
                        del x
                else:
                    continue
            for ev in notes_est:
                p = int(ev.pitch)
                abs_s = s0 + float(ev.start)
                abs_e = s0 + float(ev.end)
                if p > 0:
                    if abs_s < g0 - 0.03 or abs_s > g1 + 0.02:
                        continue
                    rec_notes.append(
                        NoteEvent(abs_s, max(abs_s + 0.05, abs_e), p, max(32, min(118, int(ev.velocity))))
                    )
                else:
                    cc = -p
                    val = max(1, min(127, int(ev.velocity)))
                    rec_pedals.append(PedalEvent(time=abs_s, cc=cc, value=val))
                    rec_pedals.append(PedalEvent(time=abs_e, cc=cc, value=0))
    finally:
        model.to("cpu")
        del model, checkpoint
        clear_accelerator_cache(profile["backend"])

    return rec_notes, rec_pedals


def transcribe_ultra_multi(
    audio_stereo: np.ndarray,
    sr: int,
    device: str = "auto",
    target_instruments: Optional[List[str]] = None,
    arrange_to_target: bool = False,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> List[StemTranscription]:
    """Ultra-Studio Multi-Stage Pipeline: HTDemucs_ft stems + Full-Mix YourMT3+ Fusion + Lead & Gap Recovery."""
    profile = resolve_compute_profile(device)
    dev_lbl = str(profile["display_label"])
    targets = (
        parse_instrument_selection(",".join(target_instruments))
        if target_instruments is not None
        else None
    )
    target_set = set(targets) if targets is not None else None

    # CPU-only full-mix fast path to keep CPU wait times reasonable
    if profile["tier"] == "cpu" and target_set is None:
        return transcribe_yourmt3_multi(audio_stereo, sr, device=device, progress_cb=progress_cb)

    # Determine which HTDemucs_ft stems are required
    need_drums = (target_set is None) or arrange_to_target or ("drums" in target_set)
    need_bass = (target_set is None) or arrange_to_target or bool(target_set & {"bass", "acoustic_bass", "synth_bass", "contrabass"})
    need_vocals = (target_set is None) or arrange_to_target or ("vocals" in target_set) or ("choir" in target_set)
    other_keys = {s.key for s in TARGET_INSTRUMENTS if s.primary_stem in ("piano", "guitar", "other")}
    need_other = (target_set is None) or arrange_to_target or bool(target_set & other_keys)

    if progress_cb:
        progress_cb(0.16, f"Isolating clean 4-stem ensemble (HTDemucs_ft) on {dev_lbl}...")
    stems_ft = separate_stems_htdemucs_ft(audio_stereo, sr, device=device)

    if progress_cb:
        progress_cb(0.36, f"Loading YourMT3+ MoE Transformer on {dev_lbl}...")
    bundle = _load_yourmt3_bundle(profile)

    collected: List[StemTranscription] = []
    mix_db = rms_dbfs(audio_stereo)
    drumless_full = np.zeros((0, 2), dtype=np.float32)
    full_sr = sr
    scale_pcs: Optional[set] = None
    key_conf: float = 0.0
    acoustic_ctx: Dict[str, float] = {}

    if target_set is None:
        drumless_full, full_sr = _sum_aligned_stems(
            stems_ft.get("vocals", (np.zeros((0, 2), dtype=np.float32), sr)),
            stems_ft.get("bass", (np.zeros((0, 2), dtype=np.float32), sr)),
            stems_ft.get("other", (np.zeros((0, 2), dtype=np.float32), sr)),
        )
        if drumless_full.size > 0:
            scale_pcs, key_conf = estimate_scale_pitch_classes(drumless_full, full_sr)

    try:
        stem_aud_map: Dict[str, Tuple[np.ndarray, int]] = {}
        got_bass_notes = False

        # 1. Drums stem
        if need_drums and "drums" in stems_ft:
            d_aud, d_sr = stems_ft["drums"]
            d_db = rms_dbfs(d_aud)
            if d_db > -42.0:
                if progress_cb:
                    progress_cb(0.44, f"Transcribing isolated Drums on {dev_lbl}...")
                d_stems = _infer_yourmt3_with_bundle(bundle, d_aud, d_sr, profile)
                drum_notes = [n for s in d_stems if s.is_drum for n in s.notes]
                if drum_notes:
                    ds = StemTranscription(
                        name="Drum Kit", program=0, channel=9, notes=drum_notes, is_drum=True
                    )
                    reconstruct_velocities_from_audio([ds], d_aud, d_sr, mix_ref_db=mix_db, stem_rms_db=d_db)
                    collected.append(ds)

        # 2. Bass stem (hybrid YourMT3+ plucked bass + 8192-STFT harmonic-summed sub-bass tracker)
        if need_bass and "bass" in stems_ft:
            b_aud, b_sr = stems_ft["bass"]
            b_db = rms_dbfs(b_aud)
            if b_db > -52.0:
                if progress_cb:
                    progress_cb(0.52, f"Transcribing isolated Bass / Synth Bass on {dev_lbl}...")
                stem_aud_map["bass"] = (b_aud, b_sr)
                b_prof = compute_stem_acoustic_profile(b_aud, b_sr)
                acoustic_ctx["bass_centroid"] = b_prof["centroid_hz"]
                acoustic_ctx["bass_flatness"] = b_prof["flatness"]
                b_stems = _infer_yourmt3_with_bundle(bundle, b_aud, b_sr, profile)
                raw_bass = sorted(
                    [n for s in b_stems if not s.is_drum for n in s.notes if 24 <= n.pitch <= 64],
                    key=lambda x: x.start,
                )
                sub_bass = _extract_sub_bass_notes(b_aud, b_sr)
                mono_bass = _fuse_bass_notes(raw_bass, sub_bass)
                if len(mono_bass) >= 4:
                    got_bass_notes = True
                    bs = StemTranscription(
                        name="Electric Bass", program=33, channel=0, notes=mono_bass, is_drum=False
                    )
                    reconstruct_velocities_from_audio([bs], b_aud, b_sr, mix_ref_db=mix_db, stem_rms_db=b_db)
                    collected.append(bs)

        # 3. Other melodic/harmonic stem (Piano, EP, Organ, Bells, Guitar, Strings, Harp, Brass, Reeds, Winds, Synths)
        if need_other and "other" in stems_ft:
            o_aud, o_sr = stems_ft["other"]
            o_db = rms_dbfs(o_aud)
            if o_db > -44.0:
                if progress_cb:
                    progress_cb(0.62, f"Transcribing Keys, Synths, Guitars & Ensembles on {dev_lbl}...")
                stem_aud_map["other"] = (o_aud, o_sr)
                o_prof = compute_stem_acoustic_profile(o_aud, o_sr)
                acoustic_ctx["other_centroid"] = o_prof["centroid_hz"]
                acoustic_ctx["other_flatness"] = o_prof["flatness"]
                acoustic_ctx["other_hf"] = o_prof["hf_ratio"]
                acoustic_ctx["other_onset_crest"] = o_prof["onset_crest"]
                o_stems = _infer_yourmt3_with_bundle(bundle, o_aud, o_sr, profile)
                kept_other: List[StemTranscription] = []
                for s in o_stems:
                    if s.is_drum:
                        continue
                    # Avoid duplicating bass if dedicated bass stem succeeded cleanly
                    if got_bass_notes and (32 <= s.program <= 39):
                        continue
                    kept_other.append(s)
                if kept_other:
                    refine_stems_with_cqt(kept_other, o_aud, o_sr, scale_pcs=scale_pcs, key_conf=key_conf)
                    reconstruct_velocities_from_audio(kept_other, o_aud, o_sr, mix_ref_db=mix_db, stem_rms_db=o_db)
                    collected.extend(kept_other)

        # 4. Vocals / Lead solos routed to 'vocals' stem (preserve vocals AND Sax/Flute/Violin/Synth solos!)
        if need_vocals and "vocals" in stems_ft:
            v_aud, v_sr = stems_ft["vocals"]
            voc_db = rms_dbfs(v_aud)
            explicit_vocal_target = (target_set is not None) and bool(target_set & {"vocals", "choir"})
            if voc_db > -38.0 and (voc_db > (mix_db - 22.0) or explicit_vocal_target):
                if progress_cb:
                    progress_cb(0.72, f"Transcribing Vocals & Isolated Lead Solos on {dev_lbl}...")
                v_stems = _infer_yourmt3_with_bundle(bundle, v_aud, v_sr, profile)
                kept_vocal_stems: List[StemTranscription] = []
                for s in v_stems:
                    if s.is_drum:
                        continue
                    if explicit_vocal_target and s.program not in (52, 53, 54, 55, 100, 101):
                        continue
                    if len(s.notes) >= 6:
                        kept_vocal_stems.append(s)
                if sum(len(s.notes) for s in kept_vocal_stems) < 8 and voc_db > -28.0:
                    mono_v = _extract_mono_pitch(v_aud, v_sr, 45, 88, min_dur=0.07)
                    if mono_v:
                        kept_vocal_stems = [
                            StemTranscription("Lead Vocals", 53, 0, notes=mono_v, is_drum=False)
                        ]
                if kept_vocal_stems:
                    refine_stems_with_cqt(kept_vocal_stems, v_aud, v_sr, scale_pcs=scale_pcs, key_conf=key_conf)
                    reconstruct_velocities_from_audio(kept_vocal_stems, v_aud, v_sr, mix_ref_db=mix_db, stem_rms_db=voc_db)
                    collected.extend(kept_vocal_stems)

        # 5. Full-Mix Complementary Pass (captures missed Kicks/Snares, Guitars, Keys, Reeds)
        if target_set is None:
            if progress_cb:
                progress_cb(0.79, f"Fusing Full-Mix drums & instrument detection on {dev_lbl}...")
            mix_stems = _infer_yourmt3_with_bundle(bundle, audio_stereo, sr, profile, normalize_quiet=False)
            refine_stems_with_cqt(mix_stems, drumless_full if drumless_full.size > 0 else audio_stereo, full_sr, scale_pcs=scale_pcs, key_conf=key_conf)
            reconstruct_velocities_from_audio(mix_stems, audio_stereo, sr, mix_ref_db=mix_db, stem_rms_db=mix_db - 6.0)
            _fuse_full_mix_stems(collected, mix_stems, got_bass_notes)
    finally:
        model, adapter, _, _ = bundle
        model.to("cpu")
        del adapter, model
        clear_accelerator_cache(str(profile["backend"]))

    merged = _merge_stems_by_program(collected)
    if not merged:
        merged = transcribe_yourmt3_multi(audio_stereo, sr, device=device, progress_cb=progress_cb)

    # 5b. High-res Transkun v2 Piano clarity upgrade + acoustic timbre sharpening + cross-stem bleed dedup
    if target_set is None:
        piano_rel = _upgrade_piano_with_transkun(merged, audio_stereo, sr, mix_db, device=device, progress_cb=progress_cb)
        if piano_rel is not None:
            acoustic_ctx["piano_6s_rel_db"] = piano_rel
        refine_electronic_timbre(merged, stem_aud_map, acoustic_ctx=acoustic_ctx)
        merged = _merge_stems_by_program(merged)
        _dedupe_cross_stem_bleed(merged)

    # 6. Active-Audio Melodic Silence-Gap Recovery (fill any >= 1.0s silent holes with Transkun v2)
    if target_set is None:
        if drumless_full.size > 0:
            active_wins = compute_active_windows(drumless_full, full_sr, win_sec=0.5, thresh_db=-34.0)
            mel_all = sorted([n for s in merged if not s.is_drum for n in s.notes], key=lambda x: x.start)
            silent_wins: List[Tuple[float, float]] = []
            for w0, w1 in active_wins:
                if not any(n.end > w0 + 0.01 and n.start < w1 - 0.01 for n in mel_all):
                    silent_wins.append((w0, w1))
            gap_spans: List[Tuple[float, float]] = []
            for w0, w1 in silent_wins:
                if gap_spans and w0 <= gap_spans[-1][1] + 0.05:
                    gap_spans[-1] = (gap_spans[-1][0], w1)
                else:
                    gap_spans.append((w0, w1))
            long_gaps = [(a, b) for a, b in gap_spans if (b - a) >= 1.0]
            if long_gaps:
                if progress_cb:
                    progress_cb(0.86, f"Filling {len(long_gaps)} quiet section(s) cleanly with Transkun v2...")
                try:
                    rec_notes, rec_pedals = _recover_melodic_gaps_transkun(drumless_full, full_sr, long_gaps, device=device)
                    if rec_notes:
                        rec_prog = 4 if (acoustic_ctx.get("piano_6s_rel_db", 0.0) < -20.0) else 0
                        rec_name = "Electric Piano" if rec_prog == 4 else "Grand Piano"
                        rec_stem = StemTranscription(rec_name, rec_prog, 0, notes=rec_notes, pedals=rec_pedals, is_piano=(rec_prog == 0))
                        reconstruct_velocities_from_audio([rec_stem], drumless_full, full_sr, mix_ref_db=mix_db, stem_rms_db=rms_dbfs(drumless_full))
                        keys_tgt = next((s for s in merged if not s.is_drum and s.program in (0, 1, 2, 4, 5)), None)
                        if keys_tgt is not None:
                            keys_tgt.notes.extend(rec_stem.notes)
                            keys_tgt.notes.sort(key=lambda n: (n.start, n.pitch))
                            keys_tgt.pedals.extend(rec_stem.pedals)
                        else:
                            merged.insert(0, rec_stem)
                except Exception:
                    pass

    if progress_cb:
        progress_cb(0.90, "Polishing & organizing multi-instrument tracks...")

    if target_set is None:
        return consolidate_scattered_tracks(merged, max_melodic_tracks=12)

    matched = [s for s in merged if program_to_instrument_key(s.program, s.is_drum) in target_set]
    if arrange_to_target and targets is not None:
        present_keys = {program_to_instrument_key(s.program, s.is_drum) for s in matched}
        for k in targets:
            if k not in present_keys:
                spec = TARGET_BY_KEY.get(k)
                if spec is not None and not spec.is_drum:
                    arr = arrange_melody_to_target(merged, spec)
                    if arr is not None and arr.notes:
                        matched.append(arr)
    return matched


def _sum_aligned_stems(*stems: Tuple[np.ndarray, int]) -> Tuple[np.ndarray, int]:
    """Mix multiple equal-sample-rate stems cleanly to stereo float32 with headroom."""
    valid = [(a, s) for a, s in stems if a is not None and a.size > 0]
    if not valid:
        return np.zeros((0, 2), dtype=np.float32), 44100
    target_sr = valid[0][1]
    min_len = min(a.shape[0] for a, _ in valid)
    mix = np.zeros((min_len, 2), dtype=np.float32)
    for aud, _ in valid:
        arr = aud[:min_len]
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=1)
        elif arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        mix += arr[:, :2].astype(np.float32, copy=False)
    peak = float(np.max(np.abs(mix))) if mix.size > 0 else 0.0
    if peak > 0.96:
        mix *= np.float32(0.95 / peak)
    return mix, target_sr


def transcribe_arranged_target(
    audio_stereo: np.ndarray,
    sr: int,
    target_instruments: Optional[List[str]] = None,
    device: str = "auto",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> List[StemTranscription]:
    """Full-song cover & single-instrument arranger using clean drumless stems + role distribution."""
    profile = resolve_compute_profile(device)
    dev_lbl = str(profile["display_label"])
    targets = parse_instrument_selection(",".join(target_instruments) if target_instruments else "piano")
    melodic_targets = [t for t in targets if t != "drums"]
    need_drums = "drums" in targets

    if progress_cb:
        progress_cb(0.16, f"Separating Vocals, Bass, Drums & Accompaniment (HTDemucs_ft) on {dev_lbl}...")
    stems_ft = separate_stems_htdemucs_ft(audio_stereo, sr, device=device)

    v_pair = stems_ft.get("vocals", (np.zeros((0, 2), dtype=np.float32), sr))
    b_pair = stems_ft.get("bass", (np.zeros((0, 2), dtype=np.float32), sr))
    o_pair = stems_ft.get("other", (np.zeros((0, 2), dtype=np.float32), sr))
    d_pair = stems_ft.get("drums", (np.zeros((0, 2), dtype=np.float32), sr))

    drumless_inst, drumless_sr = _sum_aligned_stems(o_pair, b_pair)
    drumless_full, full_sr = _sum_aligned_stems(v_pair, b_pair, o_pair)
    if drumless_full.size == 0:
        drumless_full, full_sr = audio_stereo, sr

    has_ymt3 = os.path.isfile(_find_ai_model(_YOURMT3_REL))
    vocal_notes: List[NoteEvent] = []
    bass_notes: List[NoteEvent] = []
    other_stems: List[StemTranscription] = []
    drum_stem: Optional[StemTranscription] = None

    if has_ymt3:
        if progress_cb:
            progress_cb(0.36, f"Loading YourMT3+ MoE Transformer on {dev_lbl}...")
        bundle = _load_yourmt3_bundle(profile)
        try:
            stem_aud_map: Dict[str, Tuple[np.ndarray, int]] = {}

            # 1. Bass stem (YourMT3+ + sub-bass tracker)
            b_aud, b_sr = b_pair
            if b_aud.size > 0 and rms_dbfs(b_aud) > -44.0:
                if progress_cb:
                    progress_cb(0.45, f"Extracting Bass / harmonic roots on {dev_lbl}...")
                stem_aud_map["bass"] = (b_aud, b_sr)
                b_stems = _infer_yourmt3_with_bundle(bundle, b_aud, b_sr, profile)
                raw_bass = sorted(
                    [n for s in b_stems if not s.is_drum for n in s.notes if 24 <= n.pitch <= 64],
                    key=lambda x: x.start,
                )
                sub_bass = _extract_sub_bass_notes(b_aud, b_sr)
                bass_notes = _fuse_bass_notes(raw_bass, sub_bass)

            # 2. Other melodic/harmonic stem
            o_aud, o_sr = o_pair
            if o_aud.size > 0 and rms_dbfs(o_aud) > -44.0:
                if progress_cb:
                    progress_cb(0.56, f"Extracting accompaniment & lead melodies on {dev_lbl}...")
                stem_aud_map["other"] = (o_aud, o_sr)
                o_stems = _infer_yourmt3_with_bundle(bundle, o_aud, o_sr, profile)
                for s in o_stems:
                    if s.is_drum:
                        continue
                    if bass_notes and (32 <= s.program <= 39):
                        continue
                    other_stems.append(s)
                if other_stems:
                    refine_electronic_timbre(other_stems, stem_aud_map)
                    reconstruct_velocities_from_audio(other_stems, o_aud, o_sr)

            # 3. Vocals stem (with monophonic pitch fallback so soft vocals aren't lost)
            v_aud, v_sr = v_pair
            if v_aud.size > 0 and rms_dbfs(v_aud) > -40.0:
                if progress_cb:
                    progress_cb(0.66, f"Extracting Vocal melody on {dev_lbl}...")
                v_stems = _infer_yourmt3_with_bundle(bundle, v_aud, v_sr, profile)
                mix_db = rms_dbfs(audio_stereo)
                voc_db = rms_dbfs(v_aud)
                if voc_db > (mix_db - 20.0):
                    for s in v_stems:
                        if not s.is_drum and s.program in (52, 53, 54, 55, 100, 101):
                            vocal_notes.extend(s.notes)
                    if len(vocal_notes) < 12:
                        vocal_notes = [
                            n for s in v_stems if not s.is_drum for n in s.notes if 43 <= n.pitch <= 91
                        ]
                    if len(vocal_notes) < 12:
                        vocal_notes = _extract_mono_pitch(v_aud, v_sr, 45, 88, min_dur=0.07)
                    if vocal_notes:
                        vs_tmp = StemTranscription("Lead Vocals", 53, 0, notes=vocal_notes)
                        reconstruct_velocities_from_audio([vs_tmp], v_aud, v_sr)
                        vocal_notes = vs_tmp.notes

            # 4. Optional Drums stem
            if need_drums:
                d_aud, d_sr = d_pair
                if d_aud.size > 0 and rms_dbfs(d_aud) > -42.0:
                    if progress_cb:
                        progress_cb(0.73, f"Extracting Drums on {dev_lbl}...")
                    d_stems = _infer_yourmt3_with_bundle(bundle, d_aud, d_sr, profile)
                    d_notes = [n for s in d_stems if s.is_drum for n in s.notes]
                    if d_notes:
                        drum_stem = StemTranscription("Drum Kit", 0, 9, notes=d_notes, is_drum=True)
                        reconstruct_velocities_from_audio([drum_stem], d_aud, d_sr)
        finally:
            model, adapter, _, _ = bundle
            model.to("cpu")
            del adapter, model
            clear_accelerator_cache(str(profile["backend"]))
    else:
        # Resilient fallback when YourMT3+ weights are not downloaded yet
        b_aud, b_sr = b_pair
        if b_aud.size > 0:
            bass_notes = _extract_sub_bass_notes(b_aud, b_sr)
        v_aud, v_sr = v_pair
        if v_aud.size > 0 and rms_dbfs(v_aud) > -38.0:
            vocal_notes = _extract_mono_pitch(v_aud, v_sr, 45, 88, min_dur=0.07)
        o_aud, o_sr = o_pair
        if o_aud.size > 0 and rms_dbfs(o_aud) > -44.0:
            o_notes = _extract_poly_spectral_fallback(o_aud, o_sr)
            if o_notes:
                other_stems.append(StemTranscription("Accompaniment", 0, 0, notes=o_notes, is_piano=True))

    other_notes = [n for s in other_stems for n in s.notes]

    # Run Transkun v2 on drumless instrumental mix whenever chordal voicing / pedal is helpful
    chordal_keys = {
        "piano", "electric_piano", "harpsichord_clav", "organ", "accordion_harmonica",
        "chromatic_perc", "mallet_perc", "acoustic_guitar", "clean_guitar", "electric_guitar",
        "world_plucked", "strings", "synth_strings", "viola_cello", "harp", "synth_pad",
        "synth_fx", "choir",
    }
    transkun_notes: List[NoteEvent] = []
    transkun_pedals: List[PedalEvent] = []
    if any(t in chordal_keys for t in melodic_targets):
        trans_src = drumless_inst if drumless_inst.size > 0 else drumless_full
        trans_sr = drumless_sr if drumless_inst.size > 0 else full_sr
        if trans_src.size > 0 and rms_dbfs(trans_src) > -46.0:
            if progress_cb:
                progress_cb(0.80, f"Capturing expressive accompaniment & pedal (Transkun v2) on {dev_lbl}...")
            tk_res = transcribe_transkun_v2(trans_src, trans_sr, device=device)
            transkun_notes = tk_res.notes
            transkun_pedals = tk_res.pedals

    if progress_cb:
        progress_cb(0.88, "Arranging melody, harmony & bass onto target instrument(s)...")

    out_stems: List[StemTranscription] = []
    if len(melodic_targets) == 1:
        spec = TARGET_BY_KEY[melodic_targets[0]]
        out_stems.append(
            arrange_to_instrument(
                spec=spec,
                vocal_notes=vocal_notes,
                bass_notes=bass_notes,
                other_notes=other_notes,
                transkun_notes=transkun_notes,
                transkun_pedals=transkun_pedals,
                drumless_audio=drumless_full,
                sr=full_sr,
            )
        )
    elif len(melodic_targets) >= 2:
        has_bass_target = any(k in melodic_targets for k in ("bass", "acoustic_bass", "synth_bass", "contrabass"))
        has_vocal_target = any(k in melodic_targets for k in ("vocals", "choir"))
        lead_targets = [
            t for t in melodic_targets
            if t in ("synth_lead", "winds", "ethnic_winds", "reeds", "woodwind_reeds", "brass", "trumpet", "low_brass", "violin")
        ]
        chord_targets = [t for t in melodic_targets if t in chordal_keys]
        dedicated_lead_covers_melody = has_vocal_target and len(vocal_notes) >= 8

        chord_lead_assigned = False
        for tkey in melodic_targets:
            spec = TARGET_BY_KEY[tkey]
            if tkey in ("bass", "acoustic_bass", "synth_bass", "contrabass"):
                out_stems.append(
                    arrange_to_instrument(
                        spec=spec,
                        vocal_notes=vocal_notes,
                        bass_notes=bass_notes,
                        other_notes=other_notes,
                        transkun_notes=transkun_notes,
                        transkun_pedals=[],
                        drumless_audio=drumless_full,
                        sr=full_sr,
                    )
                )
            elif tkey == "vocals":
                v_only = extract_top_melody(vocal_notes, pitch_min=45, pitch_max=92) if vocal_notes else []
                if v_only:
                    out_stems.append(
                        StemTranscription(name=spec.short_label, program=spec.gm_program, channel=0, notes=v_only)
                    )
                else:
                    out_stems.append(
                        arrange_to_instrument(
                            spec=spec,
                            vocal_notes=vocal_notes,
                            bass_notes=bass_notes,
                            other_notes=other_notes,
                            transkun_notes=transkun_notes,
                            transkun_pedals=[],
                            drumless_audio=drumless_full,
                            sr=full_sr,
                        )
                    )
            elif tkey in lead_targets and not chord_targets and tkey == lead_targets[0]:
                out_stems.append(
                    arrange_to_instrument(
                        spec=spec,
                        vocal_notes=vocal_notes,
                        bass_notes=bass_notes,
                        other_notes=other_notes,
                        transkun_notes=transkun_notes,
                        transkun_pedals=[],
                        drumless_audio=drumless_full,
                        sr=full_sr,
                    )
                )
            elif tkey in chord_targets and not chord_lead_assigned:
                chord_lead_assigned = True
                # Primary chordal instrument carries harmony + bass (if no bass target) + lead (unless dedicated lead carries it)
                sub_vocals = [] if dedicated_lead_covers_melody else vocal_notes
                out_stems.append(
                    arrange_to_instrument(
                        spec=spec,
                        vocal_notes=sub_vocals,
                        bass_notes=bass_notes,
                        other_notes=other_notes,
                        transkun_notes=transkun_notes,
                        transkun_pedals=transkun_pedals,
                        drumless_audio=drumless_full,
                        sr=full_sr,
                        include_lead=(not dedicated_lead_covers_melody) and not lead_targets,
                        include_bass=(not has_bass_target),
                    )
                )
            else:
                # Secondary instrument: keep matching stem from mix or arrange idiomatic part
                matched_notes = [
                    n for s in other_stems if program_to_instrument_key(s.program, False) == tkey for n in s.notes
                ]
                if matched_notes:
                    out_stems.append(
                        StemTranscription(
                            name=spec.short_label,
                            program=spec.gm_program,
                            channel=0,
                            notes=matched_notes,
                            is_piano=(tkey == "piano"),
                        )
                    )
                else:
                    out_stems.append(
                        arrange_to_instrument(
                            spec=spec,
                            vocal_notes=[] if dedicated_lead_covers_melody else vocal_notes,
                            bass_notes=bass_notes,
                            other_notes=other_notes,
                            transkun_notes=transkun_notes,
                            transkun_pedals=transkun_pedals,
                            drumless_audio=drumless_full,
                            sr=full_sr,
                            include_lead=(not dedicated_lead_covers_melody),
                            include_bass=(not has_bass_target),
                        )
                    )

    if need_drums and drum_stem is not None and drum_stem.notes:
        out_stems.append(drum_stem)

    if not out_stems:
        return [transcribe_transkun_v2(drumless_full, full_sr, device=device)]
    return [s for s in out_stems if s.notes]


def transcribe_target_instruments(
    audio_stereo: np.ndarray,
    sr: int,
    target_instruments: Optional[List[str]] = None,
    arrange_to_target: bool = False,
    device: str = "auto",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> List[StemTranscription]:
    """Arrange full song onto target instrument(s), auto-detect mix ('auto'), or extract original stems."""
    if is_auto_instrument_selection(target_instruments):
        return transcribe_multi_instrument(audio_stereo, sr, device=device, progress_cb=progress_cb)

    targets = parse_instrument_selection(",".join(target_instruments) if target_instruments else "piano")
    profile = resolve_compute_profile(device)
    dev_lbl = str(profile["display_label"])

    if arrange_to_target:
        return transcribe_arranged_target(
            audio_stereo=audio_stereo,
            sr=sr,
            target_instruments=targets,
            device=device,
            progress_cb=progress_cb,
        )

    # Stem Extraction Only mode (extracts only notes actually played by chosen instrument in the mix)
    if targets == ["piano"]:
        if progress_cb:
            progress_cb(0.18, f"Isolating Piano stem (HTDemucs 6-Stem) on {dev_lbl}...")
        sep6 = separate_stems_htdemucs_6s(audio_stereo, sr, device=device)
        p_aud, p_sr = sep6["piano"]
        if rms_dbfs(p_aud) > -44.0:
            if progress_cb:
                progress_cb(0.62, f"Transcribing Piano stem with Transkun v2 on {dev_lbl}...")
            st = transcribe_transkun_v2(p_aud, p_sr, device=device)
            if st.notes:
                return [st]
        return []

    return transcribe_ultra_multi(
        audio_stereo,
        sr,
        device=device,
        target_instruments=targets,
        arrange_to_target=False,
        progress_cb=progress_cb,
    )


def transcribe_multi_instrument(
    audio_stereo: np.ndarray,
    sr: int,
    device: str = "auto",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> List[StemTranscription]:
    """Transcribe full multi-instrument mix (Ultra-Studio Stem + YourMT3+ MoE, Demucs fallback)."""
    if os.path.isfile(_find_ai_model(_YOURMT3_REL)):
        stems = transcribe_ultra_multi(audio_stereo, sr, device=device, progress_cb=progress_cb)
        if stems:
            return stems

    dev_lbl = resolve_compute_profile(device)["display_label"]
    if progress_cb:
        progress_cb(0.14, f"Separating 6 instrument stems with Meta HTDemucs on {dev_lbl}...")
    stems = separate_stems_htdemucs_6s(audio_stereo, sr, device=device)

    results: List[StemTranscription] = []

    # 1. Piano
    p_audio, p_sr = stems["piano"]
    if rms_dbfs(p_audio) > -44.0:
        if progress_cb:
            progress_cb(0.42, "Transcribing Piano stem (Transkun v2)...")
        results.append(transcribe_transkun_v2(p_audio, p_sr, device=device, stem_name="Grand Piano", program=0, channel=0, is_piano=True))

    # 2. Guitar
    g_audio, g_sr = stems["guitar"]
    if rms_dbfs(g_audio) > -44.0:
        if progress_cb:
            progress_cb(0.56, "Transcribing Guitar stem...")
        g_res = transcribe_transkun_v2(g_audio, g_sr, device=device, stem_name="Acoustic Guitar", program=24, channel=1, is_piano=False)
        g_res.notes = [n for n in g_res.notes if 40 <= n.pitch <= 88 and n.velocity >= 24]
        g_res.pedals = []
        if g_res.notes:
            results.append(g_res)

    # 3. Bass (monophonic range E1-C4)
    b_audio, b_sr = stems["bass"]
    if rms_dbfs(b_audio) > -42.0:
        if progress_cb:
            progress_cb(0.68, "Transcribing Bass stem...")
        b_res = transcribe_transkun_v2(b_audio, b_sr, device=device, stem_name="Electric Bass", program=33, channel=2, is_piano=False)
        b_notes = sorted([n for n in b_res.notes if 28 <= n.pitch <= 60 and n.velocity >= 20], key=lambda x: x.start)
        if len(b_notes) < 4:
            b_notes = _extract_mono_pitch(b_audio, b_sr, 28, 60, min_dur=0.07)
        mono_bass: List[NoteEvent] = []
        for bn in b_notes:
            if mono_bass and bn.start < mono_bass[-1].end:
                mono_bass[-1].end = max(mono_bass[-1].start + 0.03, bn.start - 0.008)
            mono_bass.append(bn)
        b_res.notes = mono_bass
        b_res.pedals = []
        if b_res.notes:
            results.append(b_res)

    # 4. Vocals / Lead
    v_audio, v_sr = stems["vocals"]
    if rms_dbfs(v_audio) > -42.0:
        if progress_cb:
            progress_cb(0.78, "Tracking Lead / Vocal melody...")
        v_notes = _extract_mono_pitch(v_audio, v_sr, 48, 88, min_dur=0.08)
        if v_notes:
            results.append(StemTranscription(name="Lead / Vocals", program=73, channel=3, notes=v_notes, is_piano=False))

    # 5. Other (Strings / Synths / Winds)
    o_audio, o_sr = stems["other"]
    if rms_dbfs(o_audio) > -42.0:
        if progress_cb:
            progress_cb(0.86, "Transcribing Strings / Synth stem...")
        o_res = transcribe_transkun_v2(o_audio, o_sr, device=device, stem_name="Strings & Ensemble", program=48, channel=4, is_piano=False)
        o_res.notes = [n for n in o_res.notes if n.velocity >= 22 and (n.end - n.start) >= 0.07]
        if len(o_res.notes) < 5:
            o_res.notes = _extract_poly_spectral_fallback(o_audio, o_sr)
        o_res.pedals = []
        if o_res.notes:
            results.append(o_res)

    if not results:
        # Fallback if mix was subtle/quiet
        results.append(transcribe_transkun_v2(audio_stereo, sr, device=device))

    return results
