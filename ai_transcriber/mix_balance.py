"""Perceptual Multi-Instrument Mix Calibration & Auto-Balance Engine.

Solves cross-instrument volume imbalances in transcribed MIDI files by combining:
1. Equal-loudness 6-harmonic STFT note evaluation (eliminating HF/solo roll-off).
2. Empirical GM SoundFont patch loudness & sustained chord-density compensation.
3. Per-track MIDI CC7 (Channel Volume) and section-level CC11 (Expression) automation.
4. One-click offline auto-balancing for any existing multi-track MIDI file.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MIX_PROFILES: Tuple[str, ...] = (
    "auto",
    "lead-forward",
    "guitar-focus",
    "piano-focus",
    "rhythm-punch",
)

MIX_PROFILE_LABELS: Tuple[Tuple[str, str], ...] = (
    ("Auto — Match Original Audio Mix (Recommended)", "auto"),
    ("Lead & Guitar Forward (+Lead/Guitar, Tucked Pads)", "lead-forward"),
    ("Guitar Hero (+Electric/Acoustic Guitar Boost)", "guitar-focus"),
    ("Piano & Melody Forward (+Piano/Leads)", "piano-focus"),
    ("Punchy Rhythm (+Drums & Bass Groove)", "rhythm-punch"),
)

PROFILE_ROLE_DB: Dict[str, Dict[str, float]] = {
    "auto": {"guitar": 0.0, "lead": 0.0, "piano": 0.0, "bass": 0.0, "drums": 0.0, "strings_pad": 0.0},
    "lead-forward": {"guitar": 2.8, "lead": 3.0, "piano": 1.5, "bass": -0.8, "drums": -0.5, "strings_pad": -3.0},
    "guitar-focus": {"guitar": 4.2, "lead": 1.0, "piano": -1.0, "bass": 0.0, "drums": 0.0, "strings_pad": -2.8},
    "piano-focus": {"piano": 3.8, "lead": 1.2, "guitar": -1.0, "bass": -0.8, "drums": -1.0, "strings_pad": -2.5},
    "rhythm-punch": {"drums": 2.5, "bass": 2.5, "guitar": 1.0, "piano": 0.0, "lead": 0.0, "strings_pad": -2.5},
}


def classify_instrument_role(program: int, is_drum: bool, name: str = "") -> str:
    """Group any GM program / track name into one of 6 intuitive studio mix roles."""
    if is_drum:
        return "drums"
    low = (name or "").lower()
    p = int(program) & 0x7F
    if (32 <= p <= 39) or ("bass" in low and "pad" not in low):
        return "bass"
    if (24 <= p <= 31) or ("guitar" in low):
        return "guitar"
    if (0 <= p <= 15) or ("piano" in low) or ("harpsichord" in low) or ("vibraphone" in low):
        return "piano"
    if any(k in low for k in ("lead", "vocal", "voice", "solo", "violin", "cello", "flute", "sax", "trumpet", "sao", "dan ")):
        if (80 <= p <= 87) or (40 <= p <= 47) or (52 <= p <= 79) or (104 <= p <= 111):
            return "lead"
    if (16 <= p <= 23) or (48 <= p <= 55) or (88 <= p <= 95):
        return "strings_pad"
    return "lead"


def parse_role_gains_arg(spec: Optional[str]) -> Dict[str, float]:
    """Parse CLI `--role-gains` specs like 'guitar=+3,strings_pad=-4' or 'guitar=140%' into dB offsets."""
    if not spec:
        return {}
    out: Dict[str, float] = {}
    for raw_tok in str(spec).split(","):
        tok = raw_tok.strip()
        if "=" not in tok:
            continue
        k, v = tok.split("=", 1)
        role = k.strip().lower()
        val_s = v.strip().lower()
        try:
            if val_s.endswith("%"):
                pct = max(5.0, min(400.0, float(val_s[:-1])))
                db = 20.0 * math.log10(pct / 100.0)
            else:
                if val_s.endswith("db"):
                    val_s = val_s[:-2]
                db = max(-18.0, min(18.0, float(val_s)))
            out[role] = db
        except ValueError:
            continue
    return out


def gm_patch_makeup_db(program: int, is_drum: bool, name: str = "") -> Tuple[float, bool]:
    """Return (makeup_db, is_sustained_patch) compensating SoundFont patch loudness differences."""
    if is_drum:
        return (0.0, False)
    p = int(program) & 0x7F
    low = (name or "").lower()
    if p <= 1:
        return (3.5, False)
    if p <= 5:
        return (-1.2, False)
    if p <= 15:
        return (2.8, False)
    if p <= 23:
        return (-2.5, True)
    if p <= 25:
        return (2.0, False)
    if p <= 28:
        return (4.5, False)
    if p == 29:
        return (3.5, True)
    if p <= 31:
        return (1.8, True)
    if p <= 37:
        return (-2.5, False)
    if p <= 39:
        return (-1.2, True)
    if p <= 44:
        return (1.2, True)
    if p <= 47:
        return (2.2, False)
    if p <= 51:
        return (-2.2, True)
    if p <= 55:
        return (1.5, True) if ("lead" in low or "vocal" in low) else (-1.5, True)
    if p <= 63:
        return (-1.8, True)
    if p <= 79:
        return (-0.5, True)
    if p <= 87:
        return (0.8, True)
    if p <= 95:
        return (0.0, True)
    if p <= 111:
        return (1.8, False)
    return (0.0, False)


def perceptual_note_db(
    mag,
    sr: int,
    n_fft: int,
    hop: int,
    pitch: int,
    start_sec: float,
    dur_sec: float = 0.09,
) -> float:
    """Evaluate equal-loudness 6-harmonic STFT note energy normalized below Nyquist."""
    import numpy as np

    n_bins, n_frames = mag.shape
    hz_per_bin = float(sr) / float(n_fft)
    fps = float(sr) / float(hop)

    f0 = max(0, min(n_frames - 1, int(round(start_sec * fps))))
    f1 = max(f0 + 1, min(n_frames, int(math.ceil((start_sec + min(0.15, max(0.05, dur_sec))) * fps))))
    f0_hz = 440.0 * (2.0 ** ((int(pitch) - 69) / 12.0))

    tot = 0.0
    w_sum = 0.0
    for mult, w in ((1.0, 1.00), (2.0, 0.70), (3.0, 0.50), (4.0, 0.35), (5.0, 0.25), (6.0, 0.18)):
        hz = f0_hz * mult
        if hz >= 0.48 * sr:
            continue
        kb = int(round(hz / hz_per_bin))
        rad = max(1, int(round((hz * 0.022) / hz_per_bin)))  # +-38 cents pitch/vibrato tolerance
        b0 = max(1, min(n_bins - 1, kb - rad))
        b1 = max(b0 + 1, min(n_bins, kb + rad + 1))
        tot += w * float(np.mean(np.max(mag[b0:b1, f0:f1], axis=0)))
        w_sum += w

    norm_amp = tot / max(1e-6, w_sum)
    tilt_db = max(-4.5, min(7.5, (float(pitch) - 57.0) * 0.22))
    return 20.0 * math.log10(max(1e-7, norm_amp)) + tilt_db


def perceptual_stem_chunk_dbs(mono, sr: int = 16000, chunk_sec: float = 5.0) -> List[float]:
    """Compute pre-emphasized (presence-weighted) chunk RMS levels in dBFS for isolated stems."""
    import numpy as np

    x = np.asarray(mono, dtype=np.float32)
    if x.size < 2:
        return [-120.0]
    # 1st-order high-pass pre-emphasis approximates A-weighting (taming sub-100Hz rumble)
    y = np.empty_like(x)
    y[0] = x[0]
    y[1:] = x[1:] - 0.85 * x[:-1]

    ck_samples = max(1, int(round(float(sr) * float(chunk_sec))))
    num_chunks = max(1, int(math.ceil(float(x.size) / float(ck_samples))))
    out: List[float] = []
    for k in range(num_chunks):
        seg = y[k * ck_samples : (k + 1) * ck_samples]
        if seg.size == 0:
            out.append(-120.0)
        else:
            rms = float(np.sqrt(np.mean(seg * seg)))
            out.append(round(20.0 * math.log10(max(1e-7, rms)), 2))
    return out


def _percentile(vals: Sequence[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = max(0.0, min(float(len(s) - 1), (pct / 100.0) * float(len(s) - 1)))
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _voice_drum_hit(pitch: int, base_vel: float) -> int:
    p = int(pitch)
    if p in (35, 36):  # Kick
        return max(64, min(122, int(round(base_vel * 1.06))))
    if p in (37, 38, 39, 40):  # Snare / Rim / Clap
        return max(58, min(120, int(round(base_vel * 1.04))))
    if p in (41, 43, 45, 47, 48, 50):  # Toms
        return max(50, min(114, int(round(base_vel * 0.96))))
    if p in (42, 44, 46, 69, 70, 82):  # Hi-hats & shakers
        return max(34, min(94, int(round(base_vel * 0.78))))
    if p in (49, 51, 52, 53, 55, 57, 59):  # Crashes & rides
        return max(44, min(104, int(round(base_vel * 0.86))))
    return max(42, min(112, int(round(base_vel * 0.92))))


def _build_chunk_cc11(
    chunk_dbs: Sequence[float],
    active_ref_db: float,
    chunk_sec: float,
) -> List[Tuple[float, int]]:
    """Build smooth moving-average CC11 expression automation from chunk loudness."""
    if not chunk_dbs:
        return []
    raw_vals: List[float] = []
    for db in chunk_dbs:
        rel = float(db) - active_ref_db
        # Map [-16 dB .. +4 dB] around active reference into CC11 [82 .. 127]
        norm = max(0.0, min(1.0, (rel + 16.0) / 20.0))
        raw_vals.append(82.0 + norm * 45.0)

    n = len(raw_vals)
    smoothed: List[int] = []
    for i in range(n):
        w = [raw_vals[j] for j in range(max(0, i - 1), min(n, i + 2))]
        smoothed.append(max(78, min(127, int(round(sum(w) / float(len(w)))))))

    pts: List[Tuple[float, int]] = [(0.0, smoothed[0])]
    last_val = smoothed[0]
    for i in range(1, n):
        if abs(smoothed[i] - last_val) >= 4:
            pts.append((round(i * float(chunk_sec), 3), smoothed[i]))
            last_val = smoothed[i]
    return pts


def _avg_polyphony(pairs_sec_db: Sequence[Tuple[float, float, int, float, int]]) -> float:
    """Estimate average concurrent active voices over non-empty 4-second bins."""
    if not pairs_sec_db:
        return 1.0
    bins: Dict[int, float] = defaultdict(float)
    for on, off, _p, _db, _rv in pairs_sec_db:
        b = max(0, int(on // 4.0))
        bins[b] += max(0.04, float(off) - float(on))
    if not bins:
        return 1.0
    tot_dur = sum(bins.values())
    avg_p = tot_dur / float(max(0.5, len(bins) * 4.0))
    return max(1.0, min(8.0, avg_p))


def calibrate_multitrack_mix(
    tracks: Sequence[dict],
    stem_perc_chunks: Optional[Dict[str, List[float]]] = None,
    chunk_sec: float = 5.0,
    mix_profile: str = "auto",
    role_gains_db: Optional[Dict[str, float]] = None,
) -> None:
    """Calibrate per-track CC7, section CC11 automation, and per-note expressive velocities in place."""
    prof_map = PROFILE_ROLE_DB.get(mix_profile, PROFILE_ROLE_DB["auto"])
    user_map = role_gains_db or {}
    stem_chunks = stem_perc_chunks or {}

    # Compute stem active 75th-percentile references across present stems
    stem_active_db: Dict[str, float] = {}
    for sk, cks in stem_chunks.items():
        act = [float(v) for v in cks if float(v) > -52.0]
        if act:
            stem_active_db[sk] = _percentile(act, 75.0)
    median_stem_db = statistics.median(stem_active_db.values()) if stem_active_db else 0.0

    for trk in tracks:
        pairs = trk.get("pairs_sec_db") or []
        if not pairs:
            trk["cc7"] = 100
            trk["cc11_sec"] = []
            trk["calibrated_vels"] = []
            continue

        is_drum = bool(trk.get("is_drum", False))
        prog = int(trk.get("program", 0))
        name = str(trk.get("name", ""))
        origin = trk.get("origin")
        role = classify_instrument_role(prog, is_drum, name)
        prof_db = float(prof_map.get(role, 0.0))
        user_db = float(user_map.get(role, 0.0))

        # Relative stem loudness anchor
        stem_rel_db = 0.0
        cc11_pts: List[Tuple[float, int]] = []
        if origin and origin in stem_active_db and origin in stem_chunks:
            s_ref = stem_active_db[origin]
            stem_rel_db = max(-7.5, min(6.5, 0.65 * (s_ref - median_stem_db)))
            cc11_pts = _build_chunk_cc11(stem_chunks[origin], s_ref, chunk_sec)

        if is_drum:
            # Voice drums dynamically + studio kit balance
            dbs = [float(x[3]) for x in pairs]
            use_raw_vel = any(int(x[4]) > 0 for x in pairs)
            if use_raw_vel:
                out_vels = [_voice_drum_hit(int(p), float(rv if rv > 0 else 86)) for _o, _e, p, _db, rv in pairs]
            else:
                lo_d = _percentile(dbs, 10.0)
                hi_d = _percentile(dbs, 95.0)
                if (hi_d - lo_d) < 15.0:
                    mid = 0.5 * (lo_d + hi_d)
                    lo_d, hi_d = mid - 7.5, mid + 7.5
                span_d = max(1e-3, hi_d - lo_d)
                out_vels = []
                for _o, _e, p, dbv, _rv in pairs:
                    norm = max(0.0, min(1.0, (float(dbv) - lo_d) / span_d))
                    base_v = 56.0 + norm * 58.0
                    out_vels.append(_voice_drum_hit(int(p), base_v))

            target_db = stem_rel_db + prof_db + user_db
            cc7 = max(58, min(124, int(round(100.0 * (10.0 ** (target_db / 40.0))))))
            trk["cc7"] = cc7
            trk["cc11_sec"] = cc11_pts
            trk["calibrated_vels"] = out_vels
            continue

        patch_db, is_sustained = gm_patch_makeup_db(prog, False, name)
        avg_poly = _avg_polyphony(pairs)
        med_pitch = statistics.median(int(x[2]) for x in pairs)
        poly_pen_db = min(7.0, 3.0 * math.log2(max(1.0, avg_poly)) * (1.0 if is_sustained else 0.45))

        solo_boost_db = 0.0
        if role in ("guitar", "lead") and avg_poly <= 1.8:
            solo_boost_db = 1.8
        elif role == "piano" and med_pitch >= 62.0:
            solo_boost_db = 1.0

        target_gain_db = stem_rel_db + patch_db - poly_pen_db + solo_boost_db + prof_db + user_db
        cc7 = max(50, min(127, int(round(100.0 * (10.0 ** (target_gain_db / 40.0))))))
        achieved_db = 40.0 * math.log10(float(cc7) / 100.0)
        residual_db = target_gain_db - achieved_db

        if role in ("guitar", "lead"):
            base_lo, base_hi = 64.0, 116.0
        elif role == "piano":
            base_lo, base_hi = 56.0, 112.0
        elif role == "bass":
            base_lo, base_hi = 64.0, 104.0
        else:
            base_lo, base_hi = 44.0, 86.0

        shift_v = residual_db * 2.2
        lo_v = max(24.0, min(92.0, base_lo + shift_v))
        hi_v = max(lo_v + 16.0, min(126.0, base_hi + shift_v))

        track_dbs = [float(x[3]) for x in pairs]
        lo_db = _percentile(track_dbs, 12.0)
        hi_db = _percentile(track_dbs, 96.0)
        if (hi_db - lo_db) < 15.0:
            mid = 0.5 * (lo_db + hi_db)
            lo_db, hi_db = mid - 7.5, mid + 7.5
        span_db = max(1e-3, hi_db - lo_db)

        out_vels = []
        for _on, _off, _p, dbv, rv in pairs:
            norm = max(0.0, min(1.0, (float(dbv) - lo_db) / span_db))
            v_stft = lo_v + norm * (hi_v - lo_v)
            if int(rv) > 0:
                v_blend = 0.78 * v_stft + 0.22 * float(rv)
            else:
                v_blend = v_stft
            out_vels.append(max(1, min(127, int(round(v_blend)))))

        trk["cc7"] = cc7
        trk["cc11_sec"] = cc11_pts
        trk["calibrated_vels"] = out_vels


def compute_auto_balance_gains(parsed) -> Dict[int, float]:
    """Compute per-track fader multipliers (0.45..1.85) to balance any existing ParsedMidi."""
    if parsed is None or not getattr(parsed, "tracks", None):
        return {}

    by_trk_cc7: Dict[int, List[int]] = defaultdict(list)
    for ev in getattr(parsed, "events", ()):
        if (ev.status & 0xF0) == 0xB0 and ev.d1 == 7 and ev.track >= 0:
            by_trk_cc7[ev.track].append(int(ev.d2) & 0x7F)

    by_trk_notes: Dict[int, List] = defaultdict(list)
    for n in getattr(parsed, "notes", ()):
        by_trk_notes[n.track].append(n)

    raw_gains: Dict[int, float] = {}
    for trk in parsed.tracks:
        t_notes = by_trk_notes.get(trk.index, [])
        if not t_notes:
            raw_gains[trk.index] = 1.0
            continue

        is_drum = (trk.channel == 9)
        cc7s = by_trk_cc7.get(trk.index, [])
        cur_cc7 = float(statistics.median(cc7s)) if cc7s else 100.0
        vels = [float(n.velocity) for n in t_notes]
        p85_vel = max(12.0, _percentile(vels, 85.0))

        # Active 4-second polyphony density
        bins: Dict[int, float] = defaultdict(float)
        for n in t_notes:
            b = max(0, int(n.start // 4.0))
            bins[b] += max(0.04, float(n.end) - float(n.start))
        avg_poly = max(1.0, min(8.0, sum(bins.values()) / float(max(0.5, len(bins) * 4.0))))

        patch_db, is_sustained = gm_patch_makeup_db(trk.program, is_drum, trk.name)
        role = classify_instrument_role(trk.program, is_drum, trk.name)
        poly_pen_db = 0.0 if is_drum else min(7.0, 3.0 * math.log2(avg_poly) * (1.0 if is_sustained else 0.45))

        if role in ("guitar", "lead"):
            target_role_db = 2.5 if avg_poly <= 1.8 else 1.5
        elif role == "piano":
            target_role_db = 0.8
        elif role == "drums":
            target_role_db = 0.0
        elif role == "bass":
            target_role_db = -0.5
        else:
            target_role_db = -2.8

        cur_loud_db = (
            40.0 * math.log10(max(10.0, cur_cc7) / 100.0)
            + 20.0 * math.log10(p85_vel / 92.0)
            - patch_db
            + poly_pen_db
        )
        raw_gains[trk.index] = max(0.15, min(6.0, 10.0 ** ((target_role_db - cur_loud_db) / 20.0)))

    active_vals = [v for ti, v in raw_gains.items() if by_trk_notes.get(ti)]
    if not active_vals:
        return {ti: 1.0 for ti in raw_gains}

    log_mean = sum(math.log(max(1e-4, v)) for v in active_vals) / float(len(active_vals))
    geom_mean = math.exp(log_mean)
    return {
        ti: round(max(0.45, min(1.85, g / geom_mean)), 2) if by_trk_notes.get(ti) else 1.0
        for ti, g in raw_gains.items()
    }
