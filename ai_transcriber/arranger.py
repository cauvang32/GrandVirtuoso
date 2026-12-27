"""Full-Song Musical Cover Arranger: Piano Covers, Single-Instrument Reductions & Active-Audio Coverage."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .instruments import TargetInstrumentSpec, _merge_notes_dedup
from .postprocess import NoteEvent, PedalEvent, StemTranscription, stitch_stuttered_notes


def _fold_pitch_to_range(pitch: int, p_min: int, p_max: int) -> int:
    p = int(pitch)
    while p < p_min:
        p += 12
    while p > p_max:
        p -= 12
    return max(p_min, min(p_max, p))


def _clamp_monophonic(notes: List[NoteEvent], min_gap: float = 0.008) -> List[NoteEvent]:
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.start, -n.pitch))
    out: List[NoteEvent] = []
    for cur in ordered:
        c = NoteEvent(
            start=max(0.0, float(cur.start)),
            end=max(float(cur.start) + 0.035, float(cur.end)),
            pitch=int(cur.pitch),
            velocity=max(1, min(127, int(cur.velocity))),
        )
        if out:
            prev = out[-1]
            if c.start - prev.start < 0.030:
                if c.pitch > prev.pitch or (c.pitch == prev.pitch and c.velocity > prev.velocity):
                    out[-1] = c
                continue
            if prev.end > c.start - min_gap:
                prev.end = max(prev.start + 0.025, c.start - min_gap)
        out.append(c)
    return out


def _clamp_polyphonic_same_pitch(notes: List[NoteEvent], min_gap: float = 0.008) -> List[NoteEvent]:
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch))
    last_by_pitch: Dict[int, int] = {}
    out: List[NoteEvent] = []
    for raw in ordered:
        n = NoteEvent(
            start=max(0.0, float(raw.start)),
            end=min(float(raw.start) + 8.0, max(float(raw.start) + 0.025, float(raw.end))),
            pitch=max(21, min(108, int(raw.pitch))),
            velocity=max(1, min(127, int(raw.velocity))),
        )
        pi = last_by_pitch.get(n.pitch)
        if pi is not None:
            prev = out[pi]
            if n.start - prev.start < 0.030:
                if n.velocity > prev.velocity:
                    out[pi] = NoteEvent(prev.start, max(prev.end, n.end), n.pitch, n.velocity)
                else:
                    prev.end = max(prev.end, n.end)
                continue
            if prev.end > n.start - min_gap:
                prev.end = max(prev.start + 0.020, n.start - min_gap)
        last_by_pitch[n.pitch] = len(out)
        out.append(n)
    return out


def _merge_intervals(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda x: x[0])
    merged: List[List[float]] = [[ordered[0][0], ordered[0][1]]]
    for s, e in ordered[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(a, b) for a, b in merged]


def _in_intervals(t: float, intervals: List[Tuple[float, float]]) -> bool:
    for s, e in intervals:
        if s <= t <= e:
            return True
        if s > t:
            break
    return False


def compute_active_windows(
    audio_stereo: np.ndarray,
    sr: int,
    win_sec: float = 0.5,
    thresh_db: float = -38.0,
) -> List[Tuple[float, float]]:
    """Return [(start_sec, end_sec), ...] of audio windows whose RMS energy exceeds thresh_db."""
    if audio_stereo is None or audio_stereo.size == 0 or sr <= 0:
        return []
    mono = (
        0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1])
        if audio_stereo.ndim == 2 and audio_stereo.shape[1] >= 2
        else audio_stereo.reshape(-1)
    ).astype(np.float32)
    step = max(1, int(round(win_sec * sr)))
    out: List[Tuple[float, float]] = []
    for i0 in range(0, len(mono), step):
        seg = mono[i0 : i0 + step]
        if seg.size < step // 4:
            continue
        rms = float(np.sqrt(np.mean(seg * seg)))
        db = 20.0 * math.log10(max(1e-8, rms))
        if db >= thresh_db:
            out.append((i0 / float(sr), min(len(mono), i0 + step) / float(sr)))
    return out


def compute_active_coverage(
    notes: List[NoteEvent],
    audio_stereo: np.ndarray,
    sr: int,
    win_sec: float = 0.5,
    thresh_db: float = -38.0,
) -> float:
    """Measure fraction [0.0..1.0] of active audio windows covered by >= 1 transcribed note."""
    windows = compute_active_windows(audio_stereo, sr, win_sec=win_sec, thresh_db=thresh_db)
    if not windows:
        return 1.0
    if not notes:
        return 0.0
    ordered = sorted(notes, key=lambda n: n.start)
    covered = 0
    for w0, w1 in windows:
        hit = False
        for n in ordered:
            if n.start >= w1 - 0.01:
                break
            if n.end > w0 + 0.01:
                hit = True
                break
        if hit:
            covered += 1
    return covered / float(len(windows))


def extract_top_melody(
    notes: List[NoteEvent],
    pitch_min: int = 52,
    pitch_max: int = 96,
) -> List[NoteEvent]:
    """Select a smooth, expressive monophonic top melody line from polyphonic candidates."""
    if not notes:
        return []

    filtered = [
        NoteEvent(
            start=max(0.0, float(n.start)),
            end=max(float(n.start) + 0.035, float(n.end)),
            pitch=_fold_pitch_to_range(int(n.pitch), pitch_min, pitch_max),
            velocity=max(1, min(127, int(n.velocity))),
        )
        for n in notes
        if (n.end - n.start) >= 0.030
    ]
    if not filtered:
        return []
    filtered.sort(key=lambda n: (n.start, -n.pitch))

    # Group into 45ms onset buckets and pick highest musical score with leap continuity
    buckets: List[List[NoteEvent]] = []
    cur_bucket: List[NoteEvent] = []
    b_start = -1.0
    for n in filtered:
        if not cur_bucket or (n.start - b_start) <= 0.045:
            if not cur_bucket:
                b_start = n.start
            cur_bucket.append(n)
        else:
            buckets.append(cur_bucket)
            cur_bucket = [n]
            b_start = n.start
    if cur_bucket:
        buckets.append(cur_bucket)

    selected: List[NoteEvent] = []
    running_pitch: Optional[float] = None
    last_onset = -10.0

    for b in buckets:
        best_n = b[0]
        best_score = -1e9
        for cand in b:
            leap_pen = 0.0
            if running_pitch is not None and (cand.start - last_onset) < 0.70:
                leap = abs(cand.pitch - running_pitch)
                if leap > 10.0:
                    leap_pen = (leap - 10.0) * 1.9
            score = cand.pitch * 1.15 + cand.velocity * 0.28 - leap_pen
            if score > best_score:
                best_score = score
                best_n = cand
        selected.append(NoteEvent(best_n.start, best_n.end, best_n.pitch, best_n.velocity))
        running_pitch = best_n.pitch if running_pitch is None else (0.65 * running_pitch + 0.35 * best_n.pitch)
        last_onset = best_n.start

    stitched = stitch_stuttered_notes(selected, program=73, is_drum=False)
    return _clamp_monophonic(stitched)


def build_seamless_lead(
    vocal_notes: List[NoteEvent],
    other_notes: List[NoteEvent],
    pitch_min: int = 48,
    pitch_max: int = 96,
) -> List[NoteEvent]:
    """Track singing vocal melody where active, seamlessly filling intros/solos from instrumental lead."""
    voc_top = extract_top_melody(vocal_notes, pitch_min=max(43, pitch_min), pitch_max=min(92, pitch_max))
    inst_top = extract_top_melody(other_notes, pitch_min=max(50, pitch_min), pitch_max=pitch_max)

    voc_windows = _merge_intervals([(max(0.0, v.start - 0.35), v.end + 0.35) for v in voc_top])

    lead: List[NoteEvent] = []
    for vn in voc_top:
        vel = max(86, min(114, int(round(78 + vn.velocity * 0.28))))
        lead.append(NoteEvent(vn.start, vn.end, vn.pitch, vel))

    for inn in inst_top:
        mid = 0.5 * (inn.start + inn.end)
        if _in_intervals(inn.start, voc_windows) or _in_intervals(mid, voc_windows):
            continue
        vel = max(82, min(108, int(round(72 + inn.velocity * 0.28))))
        lead.append(NoteEvent(inn.start, inn.end, inn.pitch, vel))

    return _clamp_monophonic(lead)


def build_clean_bass(
    bass_notes: List[NoteEvent],
    other_notes: List[NoteEvent],
    pitch_min: int = 28,
    pitch_max: int = 60,
) -> List[NoteEvent]:
    """Build steady monophonic bassline, falling back to lowest harmonic roots during bassless bars."""
    low_limit = max(24, pitch_min)
    hi_limit = min(64, pitch_max)

    primary: List[NoteEvent] = []
    for n in bass_notes:
        if (n.end - n.start) < 0.035:
            continue
        p = _fold_pitch_to_range(int(n.pitch), low_limit, hi_limit)
        vel = max(70, min(98, int(round(62 + n.velocity * 0.28))))
        primary.append(NoteEvent(n.start, max(n.start + 0.06, n.end), p, vel))
    primary = _clamp_monophonic(primary)

    bass_windows = _merge_intervals([(max(0.0, b.start - 0.45), b.end + 0.45) for b in primary])

    # Extract lowest chord roots from `other_notes` in sections without isolated bass
    gap_candidates: Dict[int, List[NoteEvent]] = {}
    for n in other_notes:
        if (n.end - n.start) < 0.045:
            continue
        if _in_intervals(n.start, bass_windows):
            continue
        bin_idx = int(round(n.start / 0.25))
        gap_candidates.setdefault(bin_idx, []).append(n)

    fallback_bass: List[NoteEvent] = []
    root_lo = max(low_limit, 36)
    root_hi = min(hi_limit, 58)
    for _b, group in sorted(gap_candidates.items()):
        lowest = min(group, key=lambda x: (x.pitch, -x.velocity))
        p = _fold_pitch_to_range(int(lowest.pitch), root_lo, root_hi)
        vel = max(66, min(88, int(round(58 + lowest.velocity * 0.24))))
        fallback_bass.append(NoteEvent(lowest.start, max(lowest.start + 0.14, lowest.end), p, vel))

    combined = _clamp_monophonic(primary + fallback_bass)
    return stitch_stuttered_notes(combined, program=33, is_drum=False)


def _arrange_polyphonic(
    spec_name: str,
    program: int,
    is_piano: bool,
    pitch_min: int,
    pitch_max: int,
    max_total_voices: int,
    max_accomp_per_onset: int,
    rh_span: int,
    vocal_notes: List[NoteEvent],
    bass_notes: List[NoteEvent],
    other_notes: List[NoteEvent],
    transkun_notes: List[NoteEvent],
    transkun_pedals: List[PedalEvent],
    drumless_audio: Optional[np.ndarray] = None,
    sr: int = 44100,
    include_lead: bool = True,
    include_bass: bool = True,
) -> StemTranscription:
    """Create a voiced, clash-free full-song cover (Melody + Harmony + Bass) on a chordal instrument."""
    lead = build_seamless_lead(vocal_notes, other_notes, max(pitch_min, 48), min(pitch_max, 96)) if include_lead else []
    bass = build_clean_bass(bass_notes, other_notes, max(pitch_min, 28), min(pitch_max, 60)) if include_bass else []

    # Accompaniment pool fuses Transkun's rhythmic articulation/pedal with YourMT3+ harmonic content
    raw_accomp = _merge_notes_dedup(transkun_notes, other_notes, tol_sec=0.035)

    # Sort lead chronologically for fast overlap lookup
    lead_sorted = sorted(lead, key=lambda n: n.start)
    bass_sorted = sorted(bass, key=lambda n: n.start)

    def _active_lead_pitch(t: float) -> Optional[int]:
        active: List[int] = []
        for ln in lead_sorted:
            if ln.start > t + 0.04:
                break
            if ln.end >= t - 0.02:
                active.append(ln.pitch)
        return max(active) if active else None

    # 1. Protect Lead Melody on top & fold/thin clashing accompaniment notes
    protected_accomp: List[NoteEvent] = []
    for n in raw_accomp:
        if (n.end - n.start) < 0.030:
            continue
        p = _fold_pitch_to_range(int(n.pitch), pitch_min, pitch_max)
        lp = _active_lead_pitch(n.start)
        if lp is not None:
            if p >= lp - 2:
                if abs(p - lp) <= 2 or p >= lp:
                    p -= 12
                if p < max(pitch_min, 43) or abs(p - lp) <= 2:
                    continue
            vel = max(44, min(82, int(round(n.velocity * 0.76))))
        else:
            vel = max(48, min(90, int(round(n.velocity * 0.88))))
        protected_accomp.append(NoteEvent(n.start, min(n.start + 6.0, n.end), p, vel))

    # 2. Enforce playable voice count & remove minor-2nd mud in 40ms onset buckets
    anchors = _merge_notes_dedup(lead_sorted, bass_sorted, tol_sec=0.025)
    buckets: List[List[NoteEvent]] = []
    cur_b: List[NoteEvent] = []
    b_t0 = -1.0
    for n in sorted(protected_accomp, key=lambda x: (x.start, -x.velocity)):
        if not cur_b or (n.start - b_t0) <= 0.040:
            if not cur_b:
                b_t0 = n.start
            cur_b.append(n)
        else:
            buckets.append(cur_b)
            cur_b = [n]
            b_t0 = n.start
    if cur_b:
        buckets.append(cur_b)

    chosen_accomp: List[NoteEvent] = []
    sounding_accomp: List[Tuple[float, int]] = []  # (end_time, pitch)

    for grp in buckets:
        t_ref = grp[0].start
        sounding_accomp = [(et, ep) for et, ep in sounding_accomp if et > t_ref + 0.01]

        # Pitches currently sounding from anchors (lead + bass)
        anchor_pitches: List[int] = [
            an.pitch
            for an in anchors
            if (an.start <= t_ref + 0.04 and an.end >= t_ref - 0.01)
        ]
        lp_here = _active_lead_pitch(t_ref)
        used_pitches = set(anchor_pitches) | {ep for _, ep in sounding_accomp}

        added = 0
        for cand in sorted(grp, key=lambda x: (-x.velocity, abs(x.pitch - 64))):
            if added >= max_accomp_per_onset:
                break
            if len(used_pitches) >= max_total_voices:
                break
            if cand.pitch in used_pitches:
                continue
            # Reject minor-2nd mud against any simultaneous note
            if any(abs(cand.pitch - up) == 1 for up in used_pitches):
                continue
            # Keep right-hand chord tones within a natural hand span of active melody
            if lp_here is not None and cand.pitch >= 60 and abs(lp_here - cand.pitch) > rh_span:
                continue
            chosen_accomp.append(cand)
            used_pitches.add(cand.pitch)
            sounding_accomp.append((cand.end, cand.pitch))
            added += 1

    final_notes = _clamp_polyphonic_same_pitch(anchors + chosen_accomp)

    # 3. Active-audio coverage audit: guarantee zero silent gaps where original harmonic audio plays
    if drumless_audio is not None and drumless_audio.size > 0:
        active_wins = compute_active_windows(drumless_audio, sr, win_sec=0.5, thresh_db=-38.0)
        fallback_pool = _clamp_polyphonic_same_pitch(
            transkun_notes + other_notes + vocal_notes + bass_notes
        )
        added_repairs: List[NoteEvent] = []
        for w0, w1 in active_wins:
            has_note = any(
                (n.end > w0 + 0.01 and n.start < w1 - 0.01)
                for n in (final_notes + added_repairs)
            )
            if has_note:
                continue
            cands = [
                NoteEvent(
                    max(w0, n.start),
                    max(max(w0, n.start) + 0.16, min(w1, n.end)),
                    _fold_pitch_to_range(n.pitch, pitch_min, pitch_max),
                    max(58, min(96, n.velocity)),
                )
                for n in fallback_pool
                if n.end > w0 - 0.05 and n.start < w1 + 0.05
            ]
            cands.sort(key=lambda x: (-x.velocity, -x.pitch))
            picked: List[NoteEvent] = []
            for c in cands:
                if any(abs(c.pitch - p.pitch) <= 1 for p in picked):
                    continue
                picked.append(c)
                if len(picked) >= 2:
                    break
            added_repairs.extend(picked)

        if added_repairs:
            final_notes = _clamp_polyphonic_same_pitch(final_notes + added_repairs)

    return StemTranscription(
        name=spec_name,
        program=program,
        channel=0,
        notes=final_notes,
        pedals=list(transkun_pedals) if is_piano else [],
        is_piano=is_piano,
        is_drum=False,
    )


def arrange_piano_cover(
    vocal_notes: List[NoteEvent],
    bass_notes: List[NoteEvent],
    other_notes: List[NoteEvent],
    transkun_notes: List[NoteEvent],
    transkun_pedals: List[PedalEvent],
    drumless_audio: Optional[np.ndarray] = None,
    sr: int = 44100,
    include_lead: bool = True,
    include_bass: bool = True,
) -> StemTranscription:
    """Create a complete, zero-silence 2-hand Solo Piano Cover from separated musical roles."""
    return _arrange_polyphonic(
        spec_name="Grand Piano",
        program=0,
        is_piano=True,
        pitch_min=24,
        pitch_max=104,
        max_total_voices=6,
        max_accomp_per_onset=3,
        rh_span=14,
        vocal_notes=vocal_notes,
        bass_notes=bass_notes,
        other_notes=other_notes,
        transkun_notes=transkun_notes,
        transkun_pedals=transkun_pedals,
        drumless_audio=drumless_audio,
        sr=sr,
        include_lead=include_lead,
        include_bass=include_bass,
    )


def arrange_to_instrument(
    spec: TargetInstrumentSpec,
    vocal_notes: List[NoteEvent],
    bass_notes: List[NoteEvent],
    other_notes: List[NoteEvent],
    transkun_notes: List[NoteEvent],
    transkun_pedals: List[PedalEvent],
    drumless_audio: Optional[np.ndarray] = None,
    sr: int = 44100,
    include_lead: bool = True,
    include_bass: bool = True,
) -> StemTranscription:
    """Arrange full-song melody, harmony, and/or bass onto any TargetInstrumentSpec idiomatically."""
    if spec.key == "piano":
        return arrange_piano_cover(
            vocal_notes=vocal_notes,
            bass_notes=bass_notes,
            other_notes=other_notes,
            transkun_notes=transkun_notes,
            transkun_pedals=transkun_pedals,
            drumless_audio=drumless_audio,
            sr=sr,
            include_lead=include_lead,
            include_bass=include_bass,
        )

    if spec.key in ("bass", "acoustic_bass", "synth_bass", "contrabass"):
        b_notes = build_clean_bass(bass_notes, other_notes, pitch_min=spec.pitch_min, pitch_max=spec.pitch_max)
        return StemTranscription(
            name=spec.short_label,
            program=spec.gm_program,
            channel=0,
            notes=b_notes,
            pedals=[],
            is_piano=False,
            is_drum=False,
        )

    if spec.key in ("synth_lead", "winds", "ethnic_winds", "reeds", "woodwind_reeds", "vocals", "brass", "trumpet", "low_brass", "violin"):
        lo = max(spec.pitch_min, 52 if spec.key != "vocals" else 45)
        hi = min(spec.pitch_max, 92)
        lead = build_seamless_lead(vocal_notes, other_notes, pitch_min=lo, pitch_max=hi)
        if drumless_audio is not None and drumless_audio.size > 0 and spec.key != "vocals":
            active_wins = compute_active_windows(drumless_audio, sr, win_sec=0.5, thresh_db=-38.0)
            pool = extract_top_melody(transkun_notes + other_notes + vocal_notes, pitch_min=lo, pitch_max=hi)
            repairs: List[NoteEvent] = []
            for w0, w1 in active_wins:
                if any(n.end > w0 + 0.01 and n.start < w1 - 0.01 for n in (lead + repairs)):
                    continue
                for n in pool:
                    if n.end > w0 and n.start < w1:
                        repairs.append(
                            NoteEvent(
                                max(w0, n.start),
                                max(max(w0, n.start) + 0.14, min(w1, n.end)),
                                _fold_pitch_to_range(n.pitch, lo, hi),
                                max(76, min(106, n.velocity)),
                            )
                        )
                        break
            if repairs:
                lead = _clamp_monophonic(lead + repairs)
        return StemTranscription(
            name=spec.short_label,
            program=spec.gm_program,
            channel=0,
            notes=lead,
            pedals=[],
            is_piano=False,
            is_drum=False,
        )

    # Chordal / polyphonic non-piano targets (EP, Organ, Bells, Guitars, Strings, Harp, Pads, Choir)
    voice_cfg = {
        "electric_piano": (6, 3, 14),
        "harpsichord_clav": (5, 3, 14),
        "organ": (5, 3, 14),
        "accordion_harmonica": (4, 2, 14),
        "chromatic_perc": (4, 2, 16),
        "mallet_perc": (4, 2, 16),
        "acoustic_guitar": (5, 3, 16),
        "clean_guitar": (5, 3, 16),
        "electric_guitar": (5, 3, 16),
        "world_plucked": (4, 2, 16),
        "harp": (5, 3, 16),
        "viola_cello": (3, 2, 14),
        "strings": (4, 2, 16),
        "synth_strings": (4, 2, 16),
        "synth_pad": (4, 2, 16),
        "synth_fx": (4, 2, 16),
        "choir": (3, 2, 14),
        "timpani_perc": (2, 1, 12),
    }
    max_v, max_acc, rh_sp = voice_cfg.get(spec.key, (5, 3, 14))
    return _arrange_polyphonic(
        spec_name=spec.short_label,
        program=spec.gm_program,
        is_piano=(spec.key == "electric_piano"),
        pitch_min=spec.pitch_min,
        pitch_max=spec.pitch_max,
        max_total_voices=max_v,
        max_accomp_per_onset=max_acc,
        rh_span=rh_sp,
        vocal_notes=vocal_notes,
        bass_notes=bass_notes,
        other_notes=other_notes,
        transkun_notes=transkun_notes,
        transkun_pedals=[] if spec.key != "electric_piano" else transkun_pedals,
        drumless_audio=drumless_audio,
        sr=sr,
        include_lead=include_lead,
        include_bass=include_bass,
    )
