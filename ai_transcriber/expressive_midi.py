"""Expressive MIDI Refinement, Stereo Panning, Pitch Bend & Chroma Gap Detection.

Dependency-safe for ``muscriptor_venv`` (``numpy``, ``scipy``, ``torch`` and
optional ``torchfcpe`` — never imports ``librosa``).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


EXPRESSIVE_LEAD_ROLES = frozenset(
    {
        "vocal",
        "sax",
        "strings_solo",
        "strings_low",
        "woodwind",
        "brass_lead",
        "brass",
        "synth",
        "guitar",
    }
)


def _to_mono_f32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.shape[0] <= 2 and arr.shape[0] < arr.shape[1]:
        return np.mean(arr, axis=0).astype(np.float32)
    return np.mean(arr, axis=1).astype(np.float32)


def _resample_mono_poly(mono: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    arr = np.asarray(mono, dtype=np.float32).reshape(-1)
    if int(src_sr) == int(dst_sr) or arr.size == 0:
        return arr
    from scipy.signal import resample_poly

    g = math.gcd(int(src_sr), int(dst_sr))
    return resample_poly(arr, int(dst_sr) // g, int(src_sr) // g).astype(np.float32)


def refine_note_offsets_from_analyzer(
    notes: Sequence[Tuple[int, int, float, float]],
    stem_audio: np.ndarray,
    sr: int = 44100,
    min_dur: float = 0.035,
    max_extend: float = 0.30,
) -> List[Tuple[int, int, float, float]]:
    """Refine note-off times against local harmonic band decay in ``stem_audio``.

    - Trims phantom tails that exceed natural acoustic/reverb decay (sustained
      energy drop > 16 dB below peak within note body).
    - Extends premature note-offs up to ``max_extend`` s while harmonic energy
      remains active and before the next same-pitch onset.
    """
    notes_list = [tuple(n) for n in notes]
    if not notes_list or stem_audio is None or np.asarray(stem_audio).size < int(sr * 0.05):
        return notes_list

    mono = _to_mono_f32(stem_audio)
    # Downsample to 16000 Hz for fast STFT (~160 samples = 10 ms hop, n_fft=2048 -> 7.8 Hz/bin)
    work_sr = 16000
    mono_16k = _resample_mono_poly(mono, sr, work_sr) if int(sr) != work_sr else mono
    if mono_16k.size < 512:
        return notes_list

    from scipy.signal import stft

    n_fft = 2048
    hop = 160
    freqs, times, Zxx = stft(mono_16k, fs=work_sr, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    mag = np.abs(Zxx).astype(np.float32)
    n_frames = mag.shape[1]
    if n_frames < 4 or times.size < 4:
        return notes_list
    dt = float(times[1] - times[0]) if times.size > 1 else 0.01
    df = float(freqs[1] - freqs[0]) if freqs.size > 1 else float(work_sr) / n_fft

    # Sort by onset so same-pitch collision checks are O(N)
    indexed = sorted(enumerate(notes_list), key=lambda kv: (kv[1][2], kv[1][0]))
    next_same_pitch: Dict[int, float] = {}
    same_pitch_next_on = [float("inf")] * len(indexed)
    for pos in range(len(indexed) - 1, -1, -1):
        orig_idx, (p, _v, on, _off) = indexed[pos]
        if p in next_same_pitch:
            same_pitch_next_on[pos] = next_same_pitch[p]
        next_same_pitch[p] = float(on)

    refined_map: Dict[int, Tuple[int, int, float, float]] = {}
    max_audio_t = float(mono_16k.size) / work_sr

    for pos, (orig_idx, (pitch, vel, on, off)) in enumerate(indexed):
        p = int(pitch)
        v = int(vel)
        on_t = max(0.0, float(on))
        off_t = min(max_audio_t, max(on_t + min_dur, float(off)))
        next_on = same_pitch_next_on[pos]

        f0 = 440.0 * (2.0 ** ((p - 69) / 12.0))
        bin1 = int(round(f0 / df))
        bin2 = int(round((2.0 * f0) / df))

        lo1, hi1 = max(1, bin1 - 1), min(mag.shape[0], bin1 + 2)
        env = np.max(mag[lo1:hi1, :], axis=0)
        if p < 52 and bin2 + 1 < mag.shape[0]:
            lo2, hi2 = max(1, bin2 - 1), min(mag.shape[0], bin2 + 2)
            env2 = np.max(mag[lo2:hi2, :], axis=0)
            env = np.maximum(env, 0.7 * env2)

        f_on = max(0, min(n_frames - 1, int(round(on_t / dt))))
        f_off = max(f_on + 1, min(n_frames, int(round(off_t / dt))))
        body_end = max(f_on + 1, min(f_off, f_on + int(round(0.35 / dt))))
        peak_mag = float(np.max(env[f_on:body_end]))
        if peak_mag < 1e-5:
            refined_map[orig_idx] = (p, v, on_t, off_t)
            continue

        # 1) Check early decay within [on + 0.04, off]
        trim_thresh = 0.16 * peak_mag  # ~ -16 dB
        hold_thresh = 0.24 * peak_mag  # ~ -12.4 dB
        sustain_frames = 4  # 40 ms continuously quiet -> decayed
        new_off = off_t

        early_scan_start = min(f_off, f_on + max(4, int(round(0.05 / dt))))
        quiet_run = 0
        decayed_frame: Optional[int] = None
        for f_idx in range(early_scan_start, f_off):
            if float(env[f_idx]) < trim_thresh:
                quiet_run += 1
                if quiet_run >= sustain_frames:
                    decayed_frame = f_idx - sustain_frames + 2
                    break
            else:
                quiet_run = 0

        if decayed_frame is not None:
            cand_off = float(decayed_frame) * dt
            if cand_off >= on_t + max(min_dur, 0.05) and cand_off < off_t - 0.04:
                new_off = cand_off

        # 2) If still ringing cleanly at off_t, allow modest extension
        if decayed_frame is None and f_off < n_frames - 1:
            ext_limit_t = min(max_audio_t, off_t + max_extend, next_on - 0.012)
            ext_limit_f = min(n_frames, int(round(ext_limit_t / dt)))
            if ext_limit_f > f_off + 2 and float(env[min(n_frames - 1, f_off)]) >= hold_thresh:
                last_active = f_off
                for f_idx in range(f_off, ext_limit_f):
                    if float(env[f_idx]) >= hold_thresh:
                        last_active = f_idx
                    else:
                        break
                if last_active > f_off + 1:
                    new_off = float(last_active) * dt

        new_off = min(new_off, next_on - 0.010)
        new_off = max(on_t + min_dur, new_off)
        refined_map[orig_idx] = (p, v, on_t, round(new_off, 4))

    return [refined_map[i] for i in range(len(notes_list))]


def compute_stem_pan_cc10(
    stem_stereo: Optional[np.ndarray],
    notes: Sequence[Tuple[int, int, float, float]],
    sr: int = 44100,
) -> int:
    """Estimate natural MIDI CC10 pan position (16..112, center 64) from L/R note energy."""
    if stem_stereo is None:
        return 64
    arr = np.asarray(stem_stereo, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 256:
        return 64

    left = arr[0]
    right = arr[1]
    n_samp = int(arr.shape[1])

    l_sq = 0.0
    r_sq = 0.0
    count = 0
    for _p, _v, on, off in notes:
        s0 = max(0, int(round(float(on) * sr)))
        s1 = min(n_samp, int(round(min(float(off), float(on) + 0.5) * sr)))
        if s1 > s0 + 32:
            seg_l = left[s0:s1]
            seg_r = right[s0:s1]
            l_sq += float(np.dot(seg_l, seg_l))
            r_sq += float(np.dot(seg_r, seg_r))
            count += s1 - s0

    if count < 256:
        l_sq = float(np.dot(left, left))
        r_sq = float(np.dot(right, right))

    l_rms = math.sqrt(max(0.0, l_sq) / max(1, count or n_samp))
    r_rms = math.sqrt(max(0.0, r_sq) / max(1, count or n_samp))
    denom = l_rms + r_rms
    if denom < 1e-6:
        return 64

    bal = (r_rms - l_rms) / denom  # -1 (left) .. +1 (right)
    if abs(bal) < 0.06:
        return 64
    # Keep stereo image grounded within [16, 112]
    cc10 = int(round(64.0 + 48.0 * bal))
    return max(16, min(112, cc10))


def _estimate_f0_stft_parabolic(mono_16k: np.ndarray, hop: int = 160) -> np.ndarray:
    """Fast deterministic F0 fallback via weighted additive harmonic sum + parabolic peak."""
    from scipy.signal import stft

    n_fft = 2048
    freqs, _times, Zxx = stft(mono_16k, fs=16000, nperseg=n_fft, noverlap=n_fft - hop, boundary="zeros")
    mag = np.abs(Zxx).astype(np.float32)
    df = 16000.0 / n_fft
    min_bin = max(2, int(round(55.0 / df)))
    max_bin = min(mag.shape[0] // 3, int(round(1100.0 / df)))
    if max_bin <= min_bin + 2:
        return np.zeros(mag.shape[1], dtype=np.float32)

    hps = mag.copy()
    for h, weight in ((2, 0.45), (3, 0.20)):
        dec = mag[::h, :]
        hps[: dec.shape[0], :] += weight * dec

    sub = hps[min_bin:max_bin, :]
    frame_energy = np.max(mag[min_bin : max_bin * 2, :], axis=0)
    thresh = 0.04 * (float(np.max(frame_energy)) + 1e-8)

    f0 = np.zeros(mag.shape[1], dtype=np.float32)
    best_rel = np.argmax(sub, axis=0)
    for t_idx in range(mag.shape[1]):
        if float(frame_energy[t_idx]) < thresh:
            continue
        k = min_bin + int(best_rel[t_idx])
        if 1 <= k < hps.shape[0] - 1:
            a = float(hps[k - 1, t_idx])
            b = float(hps[k, t_idx])
            c = float(hps[k + 1, t_idx])
            denom = a - 2.0 * b + c
            delta = 0.5 * (a - c) / denom if abs(denom) > 1e-12 else 0.0
            delta = max(-0.5, min(0.5, delta))
        else:
            delta = 0.0
        f0[t_idx] = float((k + delta) * df)
    return f0


def extract_pitch_bend_events(
    stem_audio: np.ndarray,
    sr: int,
    notes: Sequence[Tuple[int, int, float, float]],
    role: str = "",
    min_bend_cents: float = 18.0,
    bend_range_semitones: float = 2.0,
    device: str = "auto",
    fcpe_model: Optional[object] = None,
) -> Tuple[List[Tuple[float, int]], Optional[object]]:
    """Extract 14-bit MIDI pitch-bend curves ``(time_sec, value_0_16383)`` for lead tracks.

    Returns ``(events, fcpe_model_handle)`` so callers can reuse one loaded
    ``torchfcpe`` instance across stems and free it afterward.
    """
    notes_list = [tuple(n) for n in notes]
    if len(notes_list) == 0:
        return [], fcpe_model
    if role and role not in EXPRESSIVE_LEAD_ROLES:
        return [], fcpe_model

    # Skip densely polyphonic chordal tracks so vibrato/slides aren't smeared
    sorted_notes = sorted(notes_list, key=lambda n: (n[2], n[0]))
    overlaps = 0
    for i, (_p, _v, on, off) in enumerate(sorted_notes):
        mid_t = 0.5 * (on + off)
        sim = 0
        for j in range(max(0, i - 6), min(len(sorted_notes), i + 7)):
            _, _, o2, f2 = sorted_notes[j]
            if o2 <= mid_t <= f2:
                sim += 1
        if sim > 1:
            overlaps += 1
    if overlaps / max(1, len(sorted_notes)) > 0.35:
        return [], fcpe_model

    mono = _to_mono_f32(stem_audio)
    if mono.size < int(sr * 0.15) or float(np.max(np.abs(mono))) < 1e-4:
        return [], fcpe_model

    mono_16k = _resample_mono_poly(mono, sr, 16000) if int(sr) != 16000 else mono
    f0_hz: Optional[np.ndarray] = None
    hop_sec = 0.01  # 10 ms (160 samples at 16 kHz)

    if fcpe_model != "stft":
        try:
            import torch
            import torchfcpe

            if fcpe_model is None:
                dev = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
                fcpe_model = torchfcpe.spawn_bundled_infer_model(device=dev)
            dev_obj = next(fcpe_model.parameters()).device
            wav_t = torch.from_numpy(np.ascontiguousarray(mono_16k)).unsqueeze(0).unsqueeze(-1).to(dev_obj)
            with torch.no_grad():
                f0_t = fcpe_model.infer(
                    wav_t,
                    sr=16000,
                    decoder_mode="local_argmax",
                    threshold=0.006,
                    f0_min=55.0,
                    f0_max=1100.0,
                )
            f0_hz = f0_t.squeeze().detach().float().cpu().numpy().reshape(-1)
            del wav_t, f0_t
        except Exception:
            f0_hz = None

    if f0_hz is None or f0_hz.size < 4 or float(np.max(f0_hz)) <= 0.0:
        f0_hz = _estimate_f0_stft_parabolic(mono_16k, hop=160)

    if f0_hz.size < 4:
        return [], fcpe_model

    max_cents = bend_range_semitones * 100.0 * 0.95
    events: List[Tuple[float, int]] = []
    # 14-bit pitch wheel: 8192 = center, +-8191 = +-bend_range_semitones
    cents_per_unit = (bend_range_semitones * 100.0) / 8191.0

    for idx, (pitch, _vel, on, off) in enumerate(sorted_notes):
        dur = float(off) - float(on)
        if dur < 0.12:
            continue

        # Ensure solo note (no overlapping sibling)
        has_overlap = False
        for j in (idx - 1, idx + 1):
            if 0 <= j < len(sorted_notes):
                _, _, o2, f2 = sorted_notes[j]
                if min(float(off), float(f2)) - max(float(on), float(o2)) > 0.04:
                    has_overlap = True
                    break
        if has_overlap:
            continue

        f0_exp = 440.0 * (2.0 ** ((int(pitch) - 69) / 12.0))
        i0 = max(0, int(round((float(on) + 0.025) / hop_sec)))
        i1 = min(int(f0_hz.size), int(round((float(off) - 0.02) / hop_sec)))
        if i1 - i0 < 4:
            continue

        seg = f0_hz[i0:i1]
        voiced = seg > 40.0
        if int(np.sum(voiced)) < 3:
            continue

        # Reject octave / multi-semitone tracking glitches outside +/- 1.9 semitones
        cents = np.zeros_like(seg, dtype=np.float32)
        cents[voiced] = 1200.0 * np.log2(seg[voiced] / f0_exp)
        in_range = voiced & (np.abs(cents) <= max_cents)
        if int(np.sum(in_range)) < 3:
            continue

        valid_cents = cents[in_range]
        peak_abs = float(np.max(np.abs(valid_cents)))
        vib_std = float(np.std(valid_cents))
        if peak_abs < min_bend_cents and vib_std < 12.0:
            continue

        last_val = 8192
        last_t = -1.0
        emitted_for_note = False
        events.append((max(0.0, float(on)), 8192))

        for rel_k in range(seg.size):
            if not bool(in_range[rel_k]):
                continue
            t_cur = (i0 + rel_k) * hop_sec
            val14 = int(round(8192.0 + float(cents[rel_k]) / cents_per_unit))
            val14 = max(0, min(16383, val14))
            min_step = max(1, int(round(6.0 / cents_per_unit)))
            if abs(val14 - last_val) >= min_step and (last_t < 0.0 or t_cur - last_t >= 0.02):
                events.append((round(t_cur, 4), val14))
                last_val = val14
                last_t = t_cur
                emitted_for_note = True

        if emitted_for_note and last_val != 8192:
            events.append((round(float(off), 4), 8192))
        elif not emitted_for_note:
            # Remove unused reset at onset
            events.pop()

    events.sort(key=lambda x: x[0])
    return events, fcpe_model


def detect_chroma_gaps(
    mix_audio: np.ndarray,
    transcribed_notes: Sequence[Tuple[int, int, float, float]],
    sr: int = 44100,
    hop_sec: float = 0.25,
    win_sec: float = 0.50,
    min_rel_db: float = -30.0,
) -> List[Tuple[float, float]]:
    """Find musical regions where audio has clear harmonic energy but MIDI is sparse/absent.

    Returns merged ``[(start_sec, end_sec), ...]`` gap intervals suitable for
    re-decoding with a complementary rescue model.
    """
    mono = _to_mono_f32(mix_audio)
    if mono.size < int(sr * 1.0):
        return []

    work_sr = 16000
    mono_16k = _resample_mono_poly(mono, sr, work_sr) if int(sr) != work_sr else mono
    total_sec = float(mono_16k.size) / work_sr

    from scipy.signal import stft

    n_fft = 4096
    hop_samp = max(160, int(round(hop_sec * work_sr)))
    freqs, times, Zxx = stft(mono_16k, fs=work_sr, nperseg=n_fft, noverlap=n_fft - hop_samp, boundary="zeros")
    pow_spec = (np.abs(Zxx) ** 2).astype(np.float32)

    # Build 12-bin chroma projection matrix over musical band 80..3500 Hz
    valid_bins = np.where((freqs >= 80.0) & (freqs <= 3500.0))[0]
    if valid_bins.size < 12:
        return []
    f_sub = freqs[valid_bins]
    midi_bins = np.round(69.0 + 12.0 * np.log2(f_sub / 440.0)).astype(np.int32)
    chroma_bins = np.mod(midi_bins, 12)
    proj = np.zeros((12, valid_bins.size), dtype=np.float32)
    for b_idx, pc in enumerate(chroma_bins):
        proj[pc, b_idx] = 1.0
    row_sums = np.maximum(1.0, proj.sum(axis=1, keepdims=True))
    proj /= row_sums

    audio_chroma = proj @ pow_spec[valid_bins, :]  # (12, n_frames)
    frame_energy = np.sum(audio_chroma, axis=0)
    peak_e = float(np.percentile(frame_energy, 95)) + 1e-10
    min_e = peak_e * (10.0 ** (min_rel_db / 10.0))

    # Build MIDI chroma & note density over the same frame grid
    n_frames = int(times.size)
    midi_chroma = np.zeros((12, n_frames), dtype=np.float32)
    note_density = np.zeros(n_frames, dtype=np.float32)
    dt = float(times[1] - times[0]) if n_frames > 1 else hop_sec
    half_win = 0.5 * win_sec

    for p, vel, on, off in transcribed_notes:
        pc = int(p) % 12
        w = max(0.2, float(vel) / 100.0)
        f0 = max(0, int(math.floor((float(on) - half_win) / dt)))
        f1 = min(n_frames, int(math.ceil((float(off) + half_win) / dt)) + 1)
        if f1 > f0:
            midi_chroma[pc, f0:f1] += w
            note_density[f0:f1] += 1.0

    # Compare audio chroma vs MIDI chroma
    gap_mask = np.zeros(n_frames, dtype=bool)
    for idx in range(n_frames):
        if float(frame_energy[idx]) < min_e:
            continue
        if float(note_density[idx]) <= 0.0:
            gap_mask[idx] = True
            continue
        a_vec = audio_chroma[:, idx]
        m_vec = midi_chroma[:, idx]
        a_norm = float(np.linalg.norm(a_vec)) + 1e-8
        m_norm = float(np.linalg.norm(m_vec)) + 1e-8
        cos_sim = float(np.dot(a_vec, m_vec) / (a_norm * m_norm))
        # Strong harmonic content in audio whose pitch classes aren't covered in MIDI
        if cos_sim < 0.25 and float(frame_energy[idx]) > 4.0 * min_e:
            gap_mask[idx] = True

    raw_gaps: List[Tuple[float, float]] = []
    start_idx: Optional[int] = None
    for idx, flag in enumerate(gap_mask):
        if flag and start_idx is None:
            start_idx = idx
        elif not flag and start_idx is not None:
            t0 = max(0.0, float(times[start_idx]) - 0.25)
            t1 = min(total_sec, float(times[idx - 1]) + 0.25)
            if t1 - t0 >= 0.50:
                raw_gaps.append((round(t0, 3), round(t1, 3)))
            start_idx = None
    if start_idx is not None:
        t0 = max(0.0, float(times[start_idx]) - 0.25)
        t1 = min(total_sec, float(times[-1]) + 0.25)
        if t1 - t0 >= 0.50:
            raw_gaps.append((round(t0, 3), round(t1, 3)))

    # Merge intervals closer than 0.6s
    merged: List[Tuple[float, float]] = []
    for s, e in raw_gaps:
        if merged and s <= merged[-1][1] + 0.6:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged
