"""RTX 4060 CUDA Audio-to-MIDI Transcription Engines (Transkun v2, ByteDance, Ensemble, Multi-Stem)."""

from __future__ import annotations

import gc
import os
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .postprocess import NoteEvent, PedalEvent, StemTranscription
from .separator import rms_dbfs, separate_stems_htdemucs_6s

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BYTEDANCE_CKPT = os.path.join(PROJECT_ROOT, "ai_models", "bytedance_piano_F1_0.9677.pth")


def _pick_device(requested: str) -> str:
    import torch

    if requested == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _clear_cuda(dev: str) -> None:
    gc.collect()
    if dev == "cuda":
        import torch

        torch.cuda.empty_cache()


def transcribe_transkun_v2(
    audio_stereo: np.ndarray,
    sr: int,
    device: str = "cuda",
    stem_name: str = "Grand Piano",
    program: int = 0,
    channel: int = 0,
    is_piano: bool = True,
) -> StemTranscription:
    """Transcribe polyphonic audio using Transkun v2 Semi-CRF Transformer on CUDA."""
    import moduleconf
    import soxr
    import torch
    import transkun

    use_dev = _pick_device(device)
    pkg_dir = os.path.dirname(transkun.__file__)
    weight_path = os.path.join(pkg_dir, "pretrained", "2.0.pt")
    conf_path = os.path.join(pkg_dir, "pretrained", "2.0.conf")

    conf_mgr = moduleconf.parseFromFile(conf_path)
    TransKunCls = conf_mgr["Model"].module.TransKun
    conf = conf_mgr["Model"].config

    checkpoint = torch.load(weight_path, map_location=use_dev, weights_only=False)
    model = TransKunCls(conf=conf).to(use_dev)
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

    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(audio_in)).to(use_dev)
        notes_est = model.transcribe(x, discardSecondHalf=False)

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
    del model, checkpoint, x
    _clear_cuda(use_dev)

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
    device: str = "cuda",
) -> StemTranscription:
    """Transcribe piano audio using ByteDance High-Resolution Piano Transcription CRNN on CUDA."""
    import soxr
    from piano_transcription_inference import PianoTranscription

    if not os.path.isfile(BYTEDANCE_CKPT):
        raise FileNotFoundError(f"ByteDance checkpoint missing: {BYTEDANCE_CKPT}")

    use_dev = _pick_device(device)
    mono = 0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1])
    if sr != 16000:
        mono_16k = soxr.resample(mono.astype(np.float32), sr, 16000).astype(np.float32)
    else:
        mono_16k = np.ascontiguousarray(mono, dtype=np.float32)

    transcriptor = PianoTranscription(device=use_dev, checkpoint_path=BYTEDANCE_CKPT)
    res = transcriptor.transcribe(mono_16k, None)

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
    _clear_cuda(use_dev)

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
    device: str = "cuda",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> StemTranscription:
    """Dual-AI Consensus Fusion combining Transkun v2 + ByteDance High-Res Piano on CUDA."""
    if progress_cb:
        progress_cb(0.18, "Running Transkun v2 Transformer on RTX 4060...")
    tk = transcribe_transkun_v2(audio_stereo, sr, device=device)

    if progress_cb:
        progress_cb(0.55, "Running ByteDance High-Res Piano CRNN on RTX 4060...")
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


def transcribe_multi_instrument(
    audio_stereo: np.ndarray,
    sr: int,
    device: str = "cuda",
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> List[StemTranscription]:
    """Separate song into 6 stems via HTDemucs_6s and transcribe each non-silent instrument on CUDA."""
    if progress_cb:
        progress_cb(0.14, "Separating 6 instrument stems with Meta HTDemucs on RTX 4060...")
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
