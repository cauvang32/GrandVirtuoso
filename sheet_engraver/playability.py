"""Biomechanical Human Playability Optimizer: Viterbi Hand Assignment, Span Limits, Dynamics & Fingerings."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ai_transcriber.postprocess import NoteEvent, PedalEvent

from .beat_tracker import BeatGrid


@dataclass
class DifficultyConfig:
    name: str
    grid_div: int        # ticks per quarter note (4 = 1/16th, 2 = 1/8th)
    max_span: int        # max comfortable hand reach in semitones
    max_notes_rh: int
    max_notes_lh: int
    simplify_arpeggios: bool = False


DIFFICULTIES: Dict[str, DifficultyConfig] = {
    "standard": DifficultyConfig("Playable Human Standard", grid_div=4, max_span=14, max_notes_rh=4, max_notes_lh=4),
    "easy": DifficultyConfig("Easy / Sight-Reading", grid_div=2, max_span=12, max_notes_rh=2, max_notes_lh=2, simplify_arpeggios=True),
    "virtuoso": DifficultyConfig("Concert / Virtuoso Full", grid_div=4, max_span=16, max_notes_rh=5, max_notes_lh=5),
}


def _span_cost(pitches: List[int], max_span: int, max_notes: int) -> float:
    if not pitches:
        return 0.0
    sp = max(pitches) - min(pitches)
    cost = 0.20 * sp
    if sp > max_span:
        cost += 35.0 + 12.0 * (sp - max_span)
    if len(pitches) > max_notes:
        cost += 12.0 * (len(pitches) - max_notes)
    return cost


def _hand_register_cost(pitches: List[int], is_right: bool) -> float:
    cost = 0.0
    for p in pitches:
        if is_right and p < 55:  # Below G3 in RH is awkward
            cost += 1.8 * (55 - p)
        elif (not is_right) and p > 67:  # Above G4 in LH is awkward
            cost += 1.8 * (p - 67)
    return cost


def _prune_chord_ergonomic(
    notes: List[NoteEvent],
    max_span: int,
    max_notes: int,
    anchor_top: bool,
) -> List[NoteEvent]:
    """Enforce real human 10-finger span & polyphony limits while preserving melody/bass."""
    if not notes:
        return []
    ordered = sorted(notes, key=lambda n: n.pitch)
    # Deduplicate exact pitch at same onset
    dedup: List[NoteEvent] = []
    for n in ordered:
        if dedup and dedup[-1].pitch == n.pitch:
            if n.velocity > dedup[-1].velocity:
                dedup[-1] = n
        else:
            dedup.append(n)
    ordered = dedup

    if len(ordered) <= max_notes and (ordered[-1].pitch - ordered[0].pitch) <= max_span:
        return ordered

    if anchor_top:
        # Right hand: always preserve top melody voice
        anchor = ordered[-1]
        cands = [n for n in ordered[:-1] if (anchor.pitch - n.pitch) <= max_span]
        # Prefer consonant harmonic intervals (3rd, 4th, 5th, 6th, octave) + louder notes
        def rh_score(n: NoteEvent) -> float:
            iv = (anchor.pitch - n.pitch) % 12
            cons = 15.0 if iv in (3, 4, 8, 9, 0) else (8.0 if iv in (5, 7) else 0.0)
            return cons + 0.1 * n.velocity + 0.05 * (n.pitch - anchor.pitch)

        cands.sort(key=rh_score, reverse=True)
        chosen = [anchor] + cands[: max(0, max_notes - 1)]
        chosen.sort(key=lambda n: n.pitch)
        return chosen
    else:
        # Left hand: always preserve lowest bass root
        anchor = ordered[0]
        cands = [n for n in ordered[1:] if (n.pitch - anchor.pitch) <= max_span]

        def lh_score(n: NoteEvent) -> float:
            iv = (n.pitch - anchor.pitch) % 12
            cons = 16.0 if iv in (0, 7) else (10.0 if iv in (3, 4, 10, 11) else 2.0)
            return cons + 0.1 * n.velocity

        cands.sort(key=lh_score, reverse=True)
        chosen = [anchor] + cands[: max(0, max_notes - 1)]
        chosen.sort(key=lambda n: n.pitch)
        return chosen


def assign_hands_playable(
    notes: List[NoteEvent],
    beat_grid: BeatGrid,
    cfg: DifficultyConfig,
    track_hints: Optional[Dict[int, int]] = None,
) -> Tuple[List[NoteEvent], List[NoteEvent]]:
    """Viterbi two-hand optimizer assigning notes to (Right Hand, Left Hand) within human reach."""
    if not notes:
        return [], []

    # Group by quantized onset tick so chords are evaluated together
    by_tick: Dict[int, List[NoteEvent]] = defaultdict(list)
    for n in notes:
        t_tick = max(0, int(round(beat_grid.sec_to_beat(n.start) * cfg.grid_div)))
        by_tick[t_tick].append(n)

    ticks = sorted(by_tick.keys())
    rh_out: List[NoteEvent] = []
    lh_out: List[NoteEvent] = []

    # Viterbi state: (prev_lh_center, prev_rh_center) -> beam of top 4 paths
    # Path item: (cost, lh_center, rh_center, list_of_split_indices)
    beam: List[Tuple[float, float, float, List[int]]] = [(0.0, 48.0, 69.0, [])]

    sorted_clusters: List[List[NoteEvent]] = []
    for t in ticks:
        cl = sorted(by_tick[t], key=lambda n: n.pitch)
        sorted_clusters.append(cl)

        # Build candidate split points k in 0..len(cl)
        next_cands: List[Tuple[float, float, float, List[int]]] = []
        m = len(cl)
        for cost_so_far, prev_lh, prev_rh, splits in beam:
            for k in range(m + 1):
                lh_p = [n.pitch for n in cl[:k]]
                rh_p = [n.pitch for n in cl[k:]]
                c = cost_so_far
                c += _span_cost(lh_p, cfg.max_span, cfg.max_notes_lh)
                c += _span_cost(rh_p, cfg.max_span, cfg.max_notes_rh)
                c += _hand_register_cost(lh_p, is_right=False)
                c += _hand_register_cost(rh_p, is_right=True)

                if lh_p:
                    new_lh = sum(lh_p) / len(lh_p)
                    c += 0.30 * abs(new_lh - prev_lh)
                else:
                    new_lh = prev_lh
                if rh_p:
                    new_rh = sum(rh_p) / len(rh_p)
                    c += 0.30 * abs(new_rh - prev_rh)
                else:
                    new_rh = prev_rh

                # Prefer preserving explicit track hand hints from multi-track piano MIDIs
                if track_hints:
                    for idx, n in enumerate(cl):
                        hint = track_hints.get(id(n))
                        if hint is not None:
                            assigned_rh = idx >= k
                            if (hint == 0 and not assigned_rh) or (hint == 1 and assigned_rh):
                                c += 12.0

                next_cands.append((c, new_lh, new_rh, splits + [k]))

        # Keep top 4 diverse states
        next_cands.sort(key=lambda x: x[0])
        beam = next_cands[:4]

    best_splits = beam[0][3]
    for cl, k in zip(sorted_clusters, best_splits):
        lh_raw = cl[:k]
        rh_raw = cl[k:]
        lh_clean = _prune_chord_ergonomic(lh_raw, cfg.max_span, cfg.max_notes_lh, anchor_top=False)
        rh_clean = _prune_chord_ergonomic(rh_raw, cfg.max_span, cfg.max_notes_rh, anchor_top=True)
        lh_out.extend(lh_clean)
        rh_out.extend(rh_clean)

    return rh_out, lh_out


def reduce_to_playable_piano(
    notes: List[NoteEvent],
    beat_grid: BeatGrid,
    cfg: DifficultyConfig,
) -> Tuple[List[NoteEvent], List[NoteEvent]]:
    """Reduce multi-instrument/orchestral notes cleanly into playable 2-hand piano score."""
    if not notes:
        return [], []
    # Keep distinct pitches per onset tick, prioritizing highest melody & lowest bass
    by_tick: Dict[int, List[NoteEvent]] = defaultdict(list)
    for n in notes:
        t_tick = max(0, int(round(beat_grid.sec_to_beat(n.start) * cfg.grid_div)))
        by_tick[t_tick].append(n)

    condensed: List[NoteEvent] = []
    for t in sorted(by_tick.keys()):
        cl = sorted(by_tick[t], key=lambda x: (x.pitch, -x.velocity))
        # Deduplicate pitches at same tick
        seen_p: Dict[int, NoteEvent] = {}
        for n in cl:
            if n.pitch not in seen_p or n.velocity > seen_p[n.pitch].velocity:
                seen_p[n.pitch] = n
        uniq = sorted(seen_p.values(), key=lambda x: x.pitch)
        if len(uniq) > 8:
            # Keep lowest bass, top melody, and strongest inner harmonic voices
            kept = [uniq[0], uniq[-1]]
            mid = sorted(uniq[1:-1], key=lambda x: x.velocity, reverse=True)[:5]
            uniq = sorted(kept + mid, key=lambda x: x.pitch)
        condensed.extend(uniq)

    return assign_hands_playable(condensed, beat_grid, cfg)


def extract_dynamics_by_tick(
    notes: List[NoteEvent],
    beat_grid: BeatGrid,
    grid_div: int,
) -> Dict[int, str]:
    """Return {onset_tick: lily_dynamic_cmd} with smooth musical hysteresis."""
    if not notes:
        return {}
    by_tick: Dict[int, List[int]] = defaultdict(list)
    for n in notes:
        t = max(0, int(round(beat_grid.sec_to_beat(n.start) * grid_div)))
        by_tick[t].append(n.velocity)

    def vel_to_dyn(v: float) -> Tuple[int, str]:
        if v < 36:
            return (0, "\\pp")
        if v < 54:
            return (1, "\\p")
        if v < 72:
            return (2, "\\mp")
        if v < 90:
            return (3, "\\mf")
        if v < 108:
            return (4, "\\f")
        return (5, "\\ff")

    ticks = sorted(by_tick.keys())
    out: Dict[int, str] = {}
    last_lvl = -1
    last_tick = -999
    last_vel = 64.0

    for t in ticks:
        avg_v = sum(by_tick[t]) / len(by_tick[t])
        lvl, cmd = vel_to_dyn(avg_v)
        if last_lvl < 0:
            out[t] = cmd
            last_lvl = lvl
            last_tick = t
            last_vel = avg_v
        elif lvl != last_lvl and (t - last_tick) >= (grid_div * 4) and abs(avg_v - last_vel) >= 12.0:
            out[t] = cmd
            last_lvl = lvl
            last_tick = t
            last_vel = avg_v
    return out


def extract_pedals_by_tick(
    pedals: List[PedalEvent],
    beat_grid: BeatGrid,
    grid_div: int,
    max_tick: int,
) -> Dict[int, str]:
    """Convert CC64 sustain events to clean {tick: '\\sustainOn' | '\\sustainOff'} without blips."""
    sustain = sorted([p for p in pedals if p.cc == 64], key=lambda x: x.time)
    if not sustain:
        return {}

    intervals: List[Tuple[int, int]] = []
    cur_on: Optional[int] = None
    for p in sustain:
        tk = max(0, min(max_tick, int(round(beat_grid.sec_to_beat(p.time) * grid_div))))
        if p.value >= 64 and cur_on is None:
            cur_on = tk
        elif p.value < 64 and cur_on is not None:
            if tk - cur_on >= max(2, grid_div // 2):
                intervals.append((cur_on, tk))
            cur_on = None
    if cur_on is not None and max_tick - cur_on >= 2:
        intervals.append((cur_on, max_tick))

    # Merge tiny gaps (<= 1 tick) between re-pedals cleanly into distinct off/on
    events: Dict[int, str] = {}
    for s_tk, e_tk in intervals:
        if e_tk <= s_tk:
            continue
        events[s_tk] = "\\sustainOn"
        events[e_tk] = "\\sustainOff"
    return events


def compute_chord_fingerings(pitches: List[int], is_right: bool) -> List[int]:
    """Assign ergonomic 1-5 piano fingerings to a single-hand chord (sorted low->high)."""
    k = len(pitches)
    if k <= 0:
        return []
    if k == 1:
        return [3] if is_right else [3]
    if k == 2:
        span = pitches[1] - pitches[0]
        if is_right:
            return [1, 5] if span >= 8 else ([1, 4] if span >= 5 else [1, 3])
        return [5, 1] if span >= 8 else ([4, 1] if span >= 5 else [3, 1])
    if k == 3:
        return [1, 3, 5] if is_right else [5, 3, 1]
    if k == 4:
        return [1, 2, 3, 5] if is_right else [5, 3, 2, 1]
    return [1, 2, 3, 4, 5] if is_right else [5, 4, 3, 2, 1]
