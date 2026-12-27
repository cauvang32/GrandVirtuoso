"""Musical post-processing: ghost-note cleanup, hand splitting, BPM detection, and SMF writer."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

import numpy as np

if TYPE_CHECKING:
    import mido


@dataclass
class NoteEvent:
    start: float
    end: float
    pitch: int
    velocity: int


@dataclass
class PedalEvent:
    time: float
    cc: int     # 64 = sustain, 67 = soft
    value: int  # 0..127


@dataclass
class StemTranscription:
    name: str
    program: int
    channel: int
    notes: List[NoteEvent] = field(default_factory=list)
    pedals: List[PedalEvent] = field(default_factory=list)
    is_piano: bool = False
    is_drum: bool = False


def stitch_stuttered_notes(
    notes: List[NoteEvent],
    program: int = 0,
    is_drum: bool = False,
) -> List[NoteEvent]:
    """Merge fragmented stutter re-triggers of the same pitch into clean sustained notes."""
    if not notes or is_drum:
        return [NoteEvent(n.start, n.end, n.pitch, n.velocity) for n in notes]

    prog = int(program)
    is_sustained = (16 <= prog <= 23) or (40 <= prog <= 79) or (88 <= prog <= 95)
    is_lead_egtr = (28 <= prog <= 31) or (80 <= prog <= 87)
    is_bass = 32 <= prog <= 39
    is_pad_string_family = (16 <= prog <= 23) or (48 <= prog <= 55) or (88 <= prog <= 95)

    ordered = sorted(
        (NoteEvent(n.start, n.end, n.pitch, n.velocity) for n in notes),
        key=lambda n: (n.start, n.pitch),
    )

    last_by_pitch: Dict[int, NoteEvent] = {}
    stitched: List[NoteEvent] = []

    for cur in ordered:
        prev = last_by_pitch.get(cur.pitch)
        if prev is None:
            stitched.append(cur)
            last_by_pitch[cur.pitch] = cur
            continue

        gap = cur.start - prev.end
        prev_dur = prev.end - prev.start
        cur_dur = cur.end - cur.start
        should_merge = False

        if is_sustained:
            eff_gap = 0.095 if (prev_dur <= 0.11 or cur_dur <= 0.11) else 0.085
            if gap <= eff_gap:
                is_marcato = (prev_dur >= 0.18) and ((cur.velocity - prev.velocity) >= 28) and (gap >= 0.030)
                if not is_marcato:
                    should_merge = True
        elif is_lead_egtr:
            eff_gap = 0.075 if (prev_dur <= 0.10 or cur_dur <= 0.10) else 0.055
            if gap <= eff_gap:
                is_reaccent = (prev_dur >= 0.16) and ((cur.velocity - prev.velocity) >= 24) and (gap >= 0.025)
                if not is_reaccent:
                    should_merge = True
        elif is_bass:
            eff_gap = 0.070 if (prev_dur <= 0.10 or cur_dur <= 0.10) else 0.050
            if gap <= eff_gap:
                is_reaccent = (prev_dur >= 0.16) and ((cur.velocity - prev.velocity) >= 20) and (gap >= 0.025)
                if not is_reaccent:
                    should_merge = True
        else:
            # Piano / Electric Piano / Acoustic Guitar / Chromatic Percussion: preserve rapid repetitions
            if gap <= 0.022 and (prev_dur <= 0.045 or (cur_dur <= 0.09 and cur.velocity <= prev.velocity - 8)):
                should_merge = True

        if should_merge:
            prev.end = min(prev.start + 8.0, max(prev.end, cur.end))
            prev.velocity = max(prev.velocity, cur.velocity)
        else:
            stitched.append(cur)
            last_by_pitch[cur.pitch] = cur

    if is_pad_string_family:
        stitched = [n for n in stitched if (n.end - n.start) >= 0.055 or n.velocity >= 85]

    if is_bass and stitched:
        stitched.sort(key=lambda n: (n.start, n.pitch))
        for i, n in enumerate(stitched):
            if (n.end - n.start) < 0.14:
                if i + 1 < len(stitched):
                    next_start = stitched[i + 1].start
                    if next_start - n.end >= 0.04:
                        n.end = max(n.end, min(n.start + 0.24, next_start - 0.015))
                else:
                    n.end = max(n.end, n.start + 0.22)

    stitched.sort(key=lambda n: (n.start, n.pitch))
    return stitched


def clean_notes(
    notes: List[NoteEvent],
    clean_level: str = "balanced",
    is_drum: bool = False,
    program: int = 0,
) -> List[NoteEvent]:
    """Filter ghost artifacts, harmonic overtone bleed, micro-glitches, and overlaps."""
    if not notes:
        return []

    if is_drum:
        valid = [
            NoteEvent(
                start=max(0.0, float(n.start)),
                end=max(float(n.start) + 0.05, float(n.end)),
                pitch=max(0, min(127, int(n.pitch))),
                velocity=max(1, min(127, int(n.velocity))),
            )
            for n in notes
            if 27 <= int(n.pitch) <= 87 and float(n.end) > float(n.start) + 0.008
        ]
        valid.sort(key=lambda n: (n.start, n.pitch))
        if clean_level == "off":
            return valid

        min_vel = 16 if clean_level == "balanced" else 22
        filtered = [n for n in valid if n.velocity >= min_vel]
        deduped: List[NoteEvent] = []
        last_by_pitch: Dict[int, int] = {}
        for n in filtered:
            pi = last_by_pitch.get(n.pitch)
            if pi is not None and (n.start - deduped[pi].start) < 0.025:
                if n.velocity > deduped[pi].velocity:
                    deduped[pi] = n
                continue
            last_by_pitch[n.pitch] = len(deduped)
            deduped.append(n)

        # Clamp overlaps cleanly while ensuring every drum hit is >= 0.05s
        last_idx_p: Dict[int, int] = {}
        for i, n in enumerate(deduped):
            n.end = max(n.start + 0.05, n.end)
            pi = last_idx_p.get(n.pitch)
            if pi is not None:
                prev = deduped[pi]
                if prev.end > n.start - 0.005:
                    prev.end = max(prev.start + 0.020, n.start - 0.005)
            last_idx_p[n.pitch] = i
        return deduped

    valid = [
        NoteEvent(
            start=max(0.0, float(n.start)),
            end=min(float(n.start) + 8.0, max(float(n.start) + 0.015, float(n.end))),
            pitch=max(0, min(127, int(n.pitch))),
            velocity=max(1, min(127, int(n.velocity))),
        )
        for n in notes
        if 21 <= int(n.pitch) <= 108 and float(n.end) > float(n.start) + 0.010
    ]
    valid.sort(key=lambda n: (n.start, n.pitch))

    if clean_level == "off":
        return valid

    valid = stitch_stuttered_notes(valid, program=program, is_drum=False)

    min_dur = 0.032 if clean_level == "balanced" else 0.045
    min_vel = 16 if clean_level == "balanced" else 24
    oct_margin = 26 if clean_level == "balanced" else 22
    oct_max_vel = 34 if clean_level == "balanced" else 42
    oct_max_dur = 0.13 if clean_level == "balanced" else 0.17

    filtered = [n for n in valid if (n.end - n.start) >= min_dur and n.velocity >= min_vel]

    # Deduplicate rapid accidental re-triggers of the same pitch within 30ms
    deduped: List[NoteEvent] = []
    last_by_pitch: Dict[int, int] = {}
    for n in filtered:
        prev_idx = last_by_pitch.get(n.pitch)
        if prev_idx is not None:
            prev = deduped[prev_idx]
            if (n.start - prev.start) < 0.030:
                if n.velocity > prev.velocity:
                    deduped[prev_idx] = n
                continue
        last_by_pitch[n.pitch] = len(deduped)
        deduped.append(n)

    # Suppress quiet octave (+12 st) harmonic ghost bleed
    final_notes: List[NoteEvent] = []
    for i, n in enumerate(deduped):
        is_ghost = False
        if n.velocity <= oct_max_vel and (n.end - n.start) <= oct_max_dur:
            # Look backward & forward slightly around n.start
            for j in range(max(0, i - 12), min(len(deduped), i + 12)):
                if i == j:
                    continue
                other = deduped[j]
                if abs(other.start - n.start) > 0.022:
                    continue
                if other.pitch == n.pitch - 12 and other.velocity >= n.velocity + oct_margin:
                    is_ghost = True
                    break
        if not is_ghost:
            final_notes.append(n)

    # Clamp same-pitch overlaps cleanly
    last_idx_p: Dict[int, int] = {}
    for i, n in enumerate(final_notes):
        pi = last_idx_p.get(n.pitch)
        if pi is not None:
            prev = final_notes[pi]
            if prev.end > n.start - 0.008:
                prev.end = max(prev.start + 0.015, n.start - 0.008)
        last_idx_p[n.pitch] = i

    return final_notes


def split_piano_hands(notes: List[NoteEvent]) -> Tuple[List[NoteEvent], List[NoteEvent]]:
    """Split solo piano notes dynamically into (Right Hand, Left Hand)."""
    if not notes:
        return [], []

    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    rh: List[NoteEvent] = []
    lh: List[NoteEvent] = []

    rh_centroid = 68.0  # G#4
    lh_centroid = 49.0  # C#3

    # Cluster notes in 35ms windows
    clusters: List[List[NoteEvent]] = []
    cur: List[NoteEvent] = []
    t0 = -1.0
    for n in ordered:
        if not cur or (n.start - t0) <= 0.035:
            if not cur:
                t0 = n.start
            cur.append(n)
        else:
            clusters.append(cur)
            cur = [n]
            t0 = n.start
    if cur:
        clusters.append(cur)

    for cl in clusters:
        cl.sort(key=lambda n: n.pitch)
        if len(cl) >= 2 and (cl[-1].pitch - cl[0].pitch) > 12:
            # Find largest pitch gap near middle register to split hands cleanly
            best_split = 1
            best_score = -1e9
            for k in range(1, len(cl)):
                gap = cl[k].pitch - cl[k - 1].pitch
                mid = 0.5 * (cl[k].pitch + cl[k - 1].pitch)
                score = gap - 0.25 * abs(mid - 60.0)
                if score > best_score:
                    best_score = score
                    best_split = k
            l_part = cl[:best_split]
            r_part = cl[best_split:]
            lh.extend(l_part)
            rh.extend(r_part)
            lh_centroid = 0.7 * lh_centroid + 0.3 * (sum(x.pitch for x in l_part) / len(l_part))
            rh_centroid = 0.7 * rh_centroid + 0.3 * (sum(x.pitch for x in r_part) / len(r_part))
        else:
            mean_p = sum(x.pitch for x in cl) / len(cl)
            # Bias slightly toward Middle C=60 boundary + hand centroids
            d_r = abs(mean_p - rh_centroid) + (6.0 if mean_p < 56 else 0.0)
            d_l = abs(mean_p - lh_centroid) + (6.0 if mean_p > 64 else 0.0)
            if d_r <= d_l:
                rh.extend(cl)
                rh_centroid = 0.8 * rh_centroid + 0.2 * mean_p
            else:
                lh.extend(cl)
                lh_centroid = 0.8 * lh_centroid + 0.2 * mean_p

    return rh, lh


def estimate_bpm(audio_mono: np.ndarray, sr: int) -> float:
    """Estimate musical BPM folded into 65..175 range."""
    try:
        import librosa

        tempo, _ = librosa.beat.beat_track(y=audio_mono, sr=sr)
        if isinstance(tempo, np.ndarray):
            bpm = float(tempo.flat[0]) if tempo.size > 0 else 120.0
        else:
            bpm = float(tempo)
        if not math.isfinite(bpm) or bpm <= 10.0:
            return 120.0
        while bpm < 65.0:
            bpm *= 2.0
        while bpm > 175.0:
            bpm *= 0.5
        return round(bpm, 1)
    except Exception:
        return 120.0


def _build_track(
    name: str,
    channel: int,
    program: int,
    notes: List[NoteEvent],
    pedals: List[PedalEvent],
    tempo_us: int,
    ticks_per_beat: int,
    sec_to_tick_fn=None,
) -> mido.MidiTrack:
    import mido

    trk = mido.MidiTrack()
    trk.append(mido.MetaMessage("track_name", name=name, time=0))
    if channel != 9 or program > 0:
        trk.append(mido.Message("program_change", channel=channel, program=program & 0x7F, time=0))

    raw_msgs: List[Tuple[int, int, mido.Message]] = []  # (tick, order, msg)

    def sec_to_tick(sec: float) -> int:
        if sec_to_tick_fn is not None:
            return max(0, int(sec_to_tick_fn(max(0.0, sec))))
        return max(0, int(round(mido.second2tick(max(0.0, sec), ticks_per_beat, tempo_us))))

    for p in pedals:
        t = sec_to_tick(p.time)
        raw_msgs.append((t, 1, mido.Message("control_change", channel=channel, control=p.cc, value=p.value, time=0)))

    for n in notes:
        ts = sec_to_tick(n.start)
        te = max(ts + 1, sec_to_tick(n.end))
        raw_msgs.append((ts, 2, mido.Message("note_on", channel=channel, note=n.pitch, velocity=n.velocity, time=0)))
        raw_msgs.append((te, 0, mido.Message("note_off", channel=channel, note=n.pitch, velocity=0, time=0)))

    raw_msgs.sort(key=lambda x: (x[0], x[1]))
    prev_tick = 0
    for tick, _ord, msg in raw_msgs:
        delta = max(0, tick - prev_tick)
        prev_tick = tick
        trk.append(msg.copy(time=delta))

    trk.append(mido.MetaMessage("end_of_track", time=0))
    return trk


def _norm_db_to_vel(
    raw_db: np.ndarray,
    lo_vel: int,
    hi_vel: int,
    default_frac: float = 0.65,
) -> List[int]:
    if raw_db.size == 0:
        return []
    if raw_db.size < 3:
        frac = np.full(raw_db.shape, default_frac, dtype=np.float32)
    else:
        p10 = float(np.percentile(raw_db, 10.0))
        p95 = float(np.percentile(raw_db, 95.0))
        span = p95 - p10
        if span < 1.5:
            frac = np.clip(0.55 + (raw_db - float(np.median(raw_db))) * 0.08, 0.25, 0.90)
        else:
            frac = np.clip((raw_db - p10) / span, 0.0, 1.0)
    span_v = float(hi_vel - lo_vel)
    return [max(1, min(127, int(round(lo_vel + float(f) * span_v)))) for f in frac]


def reconstruct_velocities_from_audio(
    stems: List[StemTranscription],
    audio_stereo: np.ndarray,
    sr: int,
    mix_ref_db: Optional[float] = None,
    stem_rms_db: Optional[float] = None,
) -> None:
    """Reconstruct expressive MIDI note velocities from STFT onset energy and optional mix-level scaling."""
    if not stems or audio_stereo.size == 0 or sr <= 0:
        return
    if not any(st.notes for st in stems):
        return

    import librosa

    mix_scale = 1.0
    if mix_ref_db is not None and stem_rms_db is not None:
        rel_db = float(stem_rms_db) - float(mix_ref_db)
        mix_scale = max(0.72, min(1.12, 1.0 + (rel_db + 7.5) * 0.022))

    mono = (
        0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1])
        if audio_stereo.ndim == 2 and audio_stereo.shape[1] >= 2
        else audio_stereo.reshape(-1)
    )
    mono = np.ascontiguousarray(mono, dtype=np.float32)
    n_fft = 2048
    hop = 256
    mag = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=hop, window="hann"))
    if mag.shape[1] == 0:
        return

    hz_per_bin = float(sr) / float(n_fft)
    n_bins = mag.shape[0]
    n_frames = mag.shape[1]
    frames_per_sec = float(sr) / float(hop)

    def _band_bins(lo_hz: float, hi_hz: float) -> Tuple[int, int]:
        b0 = max(1, min(n_bins - 1, int(math.floor(lo_hz / hz_per_bin))))
        b1 = max(b0 + 1, min(n_bins, int(math.ceil(hi_hz / hz_per_bin)) + 1))
        return b0, b1

    kick_b0, kick_b1 = _band_bins(40.0, 140.0)
    snare_b0, snare_b1 = _band_bins(180.0, 2500.0)
    hat_b0, hat_b1 = _band_bins(4500.0, min(14000.0, 0.48 * sr))

    for st in stems:
        if not st.notes:
            continue
        raw_dbs = np.empty(len(st.notes), dtype=np.float32)
        if st.is_drum:
            for idx, n in enumerate(st.notes):
                f0 = max(0, min(n_frames - 1, int(round(n.start * frames_per_sec))))
                f1 = max(f0 + 1, min(n_frames, int(math.ceil((n.start + 0.045) * frames_per_sec))))
                if n.pitch in (35, 36):
                    b0, b1 = kick_b0, kick_b1
                elif n.pitch in (42, 44, 46, 49, 51, 52, 53, 55, 57, 59):
                    b0, b1 = hat_b0, hat_b1
                else:
                    b0, b1 = snare_b0, snare_b1
                energy = float(np.max(mag[b0:b1, f0:f1]))
                raw_dbs[idx] = 20.0 * math.log10(max(1e-6, energy))
            lo_d = max(48, min(72, int(round(52 * mix_scale))))
            hi_d = max(lo_d + 20, min(122, int(round(118 * mix_scale))))
            vels = _norm_db_to_vel(raw_dbs, lo_d, hi_d, default_frac=0.68)
        else:
            for idx, n in enumerate(st.notes):
                f0_frame = max(0, min(n_frames - 1, int(round(n.start * frames_per_sec))))
                f1_frame = max(f0_frame + 1, min(n_frames, int(math.ceil((n.start + 0.080) * frames_per_sec))))
                f0_hz = 440.0 * (2.0 ** ((n.pitch - 69) / 12.0))
                total_e = 0.0
                for mult, weight in ((1.0, 1.0), (2.0, 0.65), (3.0, 0.35)):
                    hz = f0_hz * mult
                    if hz >= 0.48 * sr:
                        continue
                    kb = int(round(hz / hz_per_bin))
                    b0 = max(1, min(n_bins - 1, kb - 1))
                    b1 = max(b0 + 1, min(n_bins, kb + 2))
                    total_e += weight * float(np.mean(np.max(mag[b0:b1, f0_frame:f1_frame], axis=0)))
                raw_dbs[idx] = 20.0 * math.log10(max(1e-6, total_e))

            if 32 <= st.program <= 39:
                base_lo, base_hi, cap_hi = 64, 108, 114
            elif (16 <= st.program <= 23) or (40 <= st.program <= 55) or (88 <= st.program <= 95):
                base_lo, base_hi, cap_hi = 42, 86, 94
            else:
                base_lo, base_hi, cap_hi = 48, 112, 118
            lo_v = max(32, min(80, int(round(base_lo * mix_scale))))
            hi_v = max(lo_v + 18, min(cap_hi, int(round(base_hi * mix_scale))))
            vels = _norm_db_to_vel(raw_dbs, lo_v, hi_v, default_frac=0.65)

        for n, v in zip(st.notes, vels):
            n.velocity = v


_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float32)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float32)


def estimate_scale_pitch_classes(audio_stereo: np.ndarray, sr: int) -> Tuple[Set[int], float]:
    """Estimate dominant tonal key scale pitch classes and Krumhansl-Schmuckler confidence gap."""
    if audio_stereo is None or audio_stereo.size == 0 or sr <= 0:
        return set(range(12)), 0.0

    import librosa

    mono = (
        0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1])
        if audio_stereo.ndim == 2 and audio_stereo.shape[1] >= 2
        else audio_stereo.reshape(-1)
    ).astype(np.float32)
    if mono.size < sr:
        return set(range(12)), 0.0

    # Sample up to 90s evenly for fast, representative key estimation
    max_samples = sr * 90
    if mono.size > max_samples:
        step = max(1, mono.size // max_samples)
        mono = np.ascontiguousarray(mono[::step], dtype=np.float32)

    chroma = librosa.feature.chroma_cqt(y=mono, sr=sr, hop_length=1024)
    if chroma.shape[1] == 0:
        return set(range(12)), 0.0

    prof = np.mean(chroma, axis=1).astype(np.float32)
    prof_z = prof - float(np.mean(prof))
    prof_std = float(np.std(prof_z)) + 1e-8

    scores: List[Tuple[float, int, bool]] = []
    for is_min, tmpl in ((False, _KS_MAJOR), (True, _KS_MINOR)):
        for tonic in range(12):
            rot = np.roll(tmpl, tonic)
            rz = rot - float(np.mean(rot))
            rstd = float(np.std(rz)) + 1e-8
            corr = float(np.mean(prof_z * rz)) / (prof_std * rstd)
            scores.append((corr, tonic, is_min))

    scores.sort(key=lambda x: x[0], reverse=True)
    best_corr, best_tonic, best_min = scores[0]
    # Compare against closest distinct non-relative/non-parallel key candidate
    second_corr = scores[1][0] if len(scores) > 1 else 0.0
    conf = max(0.0, best_corr - second_corr)

    if best_min:
        intervals = (0, 2, 3, 5, 7, 8, 10, 11)
    else:
        intervals = (0, 2, 4, 5, 7, 9, 11)
    pcs = {(best_tonic + iv) % 12 for iv in intervals}
    return pcs, float(conf)


def refine_stems_with_cqt(
    stems: List[StemTranscription],
    audio_stereo: np.ndarray,
    sr: int,
    scale_pcs: Optional[Set[int]] = None,
    key_conf: float = 0.0,
) -> None:
    """Reject spectral phantom notes via CQT energy & extend true audio-backed sustains."""
    if not stems or audio_stereo is None or audio_stereo.size == 0 or sr <= 0:
        return
    if not any(not st.is_drum and not (32 <= st.program <= 39) and st.notes for st in stems):
        return

    import librosa

    mono = (
        0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1])
        if audio_stereo.ndim == 2 and audio_stereo.shape[1] >= 2
        else audio_stereo.reshape(-1)
    ).astype(np.float32)
    if mono.size < 2048:
        return

    rms_val = float(np.sqrt(np.mean(mono * mono)))
    stem_db = 20.0 * math.log10(max(1e-8, rms_val))
    if rms_val < 1e-4:
        return

    hop = 512
    fps = float(sr) / float(hop)
    cqt = np.abs(
        librosa.cqt(
            y=mono,
            sr=sr,
            hop_length=hop,
            fmin=float(librosa.midi_to_hz(24)),
            n_bins=84,
            bins_per_octave=12,
        )
    )
    if cqt.shape[1] == 0:
        return
    cqt_db = librosa.amplitude_to_db(cqt, ref=np.max)
    frame_max = np.max(cqt_db, axis=0)
    n_bins, n_fr = cqt_db.shape
    use_key_gate = bool(scale_pcs) and (key_conf >= 0.06)

    for st in stems:
        if st.is_drum or (32 <= st.program <= 39) or not st.notes:
            continue

        orig = sorted(st.notes, key=lambda n: (n.start, n.pitch))
        refined: List[NoteEvent] = []

        for n in orig:
            b = n.pitch - 24
            if b < 0 or b >= n_bins:
                continue
            f0 = max(0, min(n_fr - 1, int(round(n.start * fps))))
            f_win1 = min(n_fr, f0 + 4)
            f1 = max(f0 + 1, min(n_fr, int(round(max(n.end, n.start + 0.07) * fps))))

            e_f0 = float(np.max(cqt_db[b, f0:f_win1]))
            e_h2 = float(np.max(cqt_db[b + 12, f0:f_win1])) if (b + 12) < n_bins else -80.0
            score_db = max(e_f0, e_h2 - 4.0)
            local_pk = float(np.median(frame_max[f0:f_win1]))

            # Reject ghost overtone/bleed hallucinations with weak spectral fundamental
            if score_db < -42.0 or score_db < (local_pk - 15.5):
                continue

            dur = n.end - n.start
            if use_key_gate and ((n.pitch % 12) not in scale_pcs) and dur < 0.16:
                if score_db < (local_pk - 10.5):
                    continue

            # Audio-guided sustain tracking: extend chopped 60ms notes while pitch rings in audio
            f_cur = f1
            sus_thresh = max(-42.0, e_f0 - 10.5)
            max_f = min(n_fr, f0 + int(4.0 * fps))
            while f_cur < max_f:
                if cqt_db[b, f_cur] >= sus_thresh and cqt_db[b, f_cur] >= (frame_max[f_cur] - 17.0):
                    f_cur += 1
                else:
                    break
            new_end = max(n.end, float(f_cur) / fps)
            refined.append(NoteEvent(n.start, min(n.start + 6.0, new_end), n.pitch, n.velocity))

        # Safety floor if stem is energetic but un-harmonic (keep top notes if overly pruned)
        if stem_db > -24.0 and len(orig) >= 12 and len(refined) < max(6, int(0.30 * len(orig))):
            continue

        # Clamp same-pitch overlaps introduced by sustain extension cleanly
        refined.sort(key=lambda x: (x.start, x.pitch))
        last_by_p: Dict[int, NoteEvent] = {}
        final_list: List[NoteEvent] = []
        for rn in refined:
            prev = last_by_p.get(rn.pitch)
            if prev is not None:
                if (rn.start - prev.start) < 0.045:
                    prev.end = max(prev.end, rn.end)
                    prev.velocity = max(prev.velocity, rn.velocity)
                    continue
                if prev.end > rn.start - 0.015:
                    prev.end = max(prev.start + 0.030, rn.start - 0.015)
            final_list.append(rn)
            last_by_p[rn.pitch] = rn
        st.notes = final_list


def _build_beatgrid_tempo_map(beat_grid, ticks_per_beat: int):
    """Build variable set_tempo events and exact sec_to_tick converter from BeatGrid."""
    bt = [float(x) for x in getattr(beat_grid, "beat_times", ())]
    if len(bt) < 4:
        return None
    segs: List[Tuple[int, float, int]] = []  # (start_tick, start_sec, tempo_us)
    dt0 = max(0.20, min(1.50, bt[1] - bt[0]))
    us0 = int(round(dt0 * 1_000_000.0))
    cur_tick = 0
    cur_sec = 0.0
    if bt[0] > 0.005:
        segs.append((0, 0.0, us0))
        cur_tick = max(1, int(round((bt[0] / dt0) * ticks_per_beat)))
        cur_sec = bt[0]
    for i in range(len(bt) - 1):
        dt = max(0.20, min(1.50, bt[i + 1] - bt[i]))
        us = int(round(dt * 1_000_000.0))
        segs.append((cur_tick, cur_sec, us))
        cur_tick += ticks_per_beat
        cur_sec += dt

    tempo_changes: List[Tuple[int, int]] = []
    prev_us = -1
    for tk, _sc, us in segs:
        if prev_us < 0 or abs(us - prev_us) >= 1500:
            tempo_changes.append((tk, us))
            prev_us = us

    import bisect

    seg_secs = [s[1] for s in segs]

    def sec_to_tick(sec: float) -> int:
        s = max(0.0, float(sec))
        idx = max(0, bisect.bisect_right(seg_secs, s) - 1)
        st_tk, st_sec, us = segs[idx]
        beats = (s - st_sec) / (us / 1_000_000.0)
        return max(0, int(round(st_tk + beats * ticks_per_beat)))

    ts_num = int(getattr(beat_grid, "time_sig_num", 4) or 4)
    ts_den = int(getattr(beat_grid, "time_sig_den", 4) or 4)
    return tempo_changes, sec_to_tick, ts_num, ts_den


def write_midi_file(
    out_path: str,
    stems: List[StemTranscription],
    bpm: float = 120.0,
    split_hands: bool = True,
    beat_grid=None,
) -> int:
    """Write cleaned StemTranscriptions to a Standard MIDI File (Format 1, 480 PPQ). Returns note count."""
    import mido

    ticks_per_beat = 480
    tempo_us = mido.bpm2tempo(max(30.0, min(260.0, bpm)))
    tmap = _build_beatgrid_tempo_map(beat_grid, ticks_per_beat) if beat_grid is not None else None

    mid = mido.MidiFile(type=1, ticks_per_beat=ticks_per_beat)

    # Meta tempo track
    meta_trk = mido.MidiTrack()
    if tmap is not None:
        tempo_changes, sec_to_tick_fn, ts_num, ts_den = tmap
        meta_trk.append(mido.MetaMessage("time_signature", numerator=ts_num, denominator=ts_den, time=0))
        prev_tk = 0
        for tk, us in tempo_changes:
            meta_trk.append(mido.MetaMessage("set_tempo", tempo=int(us), time=max(0, tk - prev_tk)))
            prev_tk = tk
    else:
        sec_to_tick_fn = None
        meta_trk.append(mido.MetaMessage("set_tempo", tempo=tempo_us, time=0))
        meta_trk.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    meta_trk.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(meta_trk)

    melodic_channels = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15]
    active_stems = [st for st in stems if st.notes]
    # Keep melodic channel count within 15 so distinct programs never collide
    mel_stems = [st for st in active_stems if not st.is_drum]
    drm_stems = [st for st in active_stems if st.is_drum]
    while len(mel_stems) > len(melodic_channels):
        smallest = min(mel_stems, key=lambda s: len(s.notes))
        mel_stems.remove(smallest)
        parent = max(mel_stems, key=lambda s: len(s.notes))
        parent.notes.extend(smallest.notes)
        parent.notes.sort(key=lambda n: (n.start, n.pitch))

    mel_idx = 0
    total_notes = 0
    for st in (mel_stems + drm_stems):
        total_notes += len(st.notes)
        if st.is_drum:
            mid.tracks.append(
                _build_track(st.name or "Drum Kit", 9, st.program, st.notes, [], tempo_us, ticks_per_beat, sec_to_tick_fn=sec_to_tick_fn)
            )
            continue

        ch = melodic_channels[mel_idx % len(melodic_channels)]
        mel_idx += 1
        if st.is_piano and split_hands:
            rh, lh = split_piano_hands(st.notes)
            rh_name = "Piano Right Hand" if st.program <= 1 else f"{st.name} (RH)"
            lh_name = "Piano Left Hand" if st.program <= 1 else f"{st.name} (LH)"
            if rh:
                mid.tracks.append(
                    _build_track(rh_name, ch, st.program, rh, st.pedals, tempo_us, ticks_per_beat, sec_to_tick_fn=sec_to_tick_fn)
                )
            if lh:
                # Avoid duplicate pedals if RH already holds them; keep CC64 on LH only if RH was empty
                lh_pedals = [] if rh else st.pedals
                mid.tracks.append(
                    _build_track(lh_name, ch, st.program, lh, lh_pedals, tempo_us, ticks_per_beat, sec_to_tick_fn=sec_to_tick_fn)
                )
        else:
            mid.tracks.append(
                _build_track(st.name, ch, st.program, st.notes, st.pedals, tempo_us, ticks_per_beat, sec_to_tick_fn=sec_to_tick_fn)
            )

    mid.save(out_path)
    return total_notes
