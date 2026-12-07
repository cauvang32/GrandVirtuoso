"""Clean Human-Readable Rhythm Quantizer, Selective 2-Voice Splitter & Exact Barline Tie Solver."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ai_transcriber.postprocess import NoteEvent

from .beat_tracker import BeatGrid
from .playability import DifficultyConfig


@dataclass
class QuantNote:
    s_tick: int
    e_tick: int
    pitches: List[int]
    velocity: int


@dataclass
class LilyItem:
    start_tick: int      # local tick inside measure [0, bar_ticks)
    dur_ticks: int
    pitches: List[int]   # empty => rest
    is_rest: bool
    is_tied: bool
    dur_token: str       # e.g. "4", "8.", "16"
    is_full_bar_rest: bool = False
    dynamic: Optional[str] = None
    pedal: Optional[str] = None
    fingerings: Optional[List[int]] = None
    tab_strings: Optional[List[int]] = None
    tab_frets: Optional[List[int]] = None


@dataclass
class MeasureVoices:
    measure_idx: int
    voice1: List[LilyItem] = field(default_factory=list)
    voice2: Optional[List[LilyItem]] = None


def _dur_tokens_map(grid_div: int) -> List[Tuple[int, str]]:
    if grid_div == 2:
        # 1 tick = 8th note (2 ticks = quarter, 4 = half, 8 = whole)
        return [
            (8, "1"),
            (6, "2."),
            (4, "2"),
            (3, "4."),
            (2, "4"),
            (1, "8"),
        ]
    # grid_div == 4: 1 tick = 16th note
    return [
        (16, "1"),
        (12, "2."),
        (8, "2"),
        (6, "4."),
        (4, "4"),
        (3, "8."),
        (2, "8"),
        (1, "16"),
    ]


def _snap_readable_duration(raw_ticks: int, grid_div: int) -> int:
    """Snap awkward raw durations (e.g. 5, 7, 11 ticks) to clean musical values."""
    if raw_ticks <= 1:
        return 1
    if grid_div == 2:
        allowed = [1, 2, 3, 4, 6, 8]
    else:
        allowed = [1, 2, 3, 4, 6, 8, 12, 16]
    if raw_ticks >= allowed[-1]:
        return raw_ticks
    return min(allowed, key=lambda a: (abs(a - raw_ticks), -a))


def decompose_interval(
    local_start: int,
    local_end: int,
    grid_div: int,
    beats_per_bar: int,
    is_rest: bool,
) -> List[Tuple[int, int, str, bool]]:
    """Split [local_start, local_end) into valid LilyPond tokens respecting mid-bar beat groups.
    Returns [(seg_start, seg_dur, dur_token, tied_to_next), ...]."""
    bar_ticks = beats_per_bar * grid_div
    tok_map = _dur_tokens_map(grid_div)
    segs: List[Tuple[int, int, str]] = []

    # Mid-bar boundary at beat 3 in 4/4 (helps sight-reading!)
    mid_bar = (2 * grid_div) if beats_per_bar == 4 else None
    cur = local_start
    while cur < local_end:
        rem = local_end - cur
        if mid_bar is not None and cur < mid_bar < local_end:
            rem = min(rem, mid_bar - cur)

        # In 4/4 or 3/4, only emit dotted/long tokens at beat-aligned starts so rhythms stay crystal clear
        on_beat = (cur % grid_div == 0)
        on_half = (cur % (grid_div // 2) == 0) if grid_div >= 2 else True

        chosen_d = 1
        chosen_tok = tok_map[-1][1]
        for d, tok in tok_map:
            if d > rem or d > bar_ticks:
                continue
            if "." in tok and not on_beat and d >= grid_div:
                continue
            if d >= grid_div * 2 and not on_beat:
                continue
            if d == grid_div and not on_half:
                continue
            chosen_d = d
            chosen_tok = tok
            break

        segs.append((cur, chosen_d, chosen_tok))
        cur += chosen_d

    out: List[Tuple[int, int, str, bool]] = []
    for i, (s, d, tok) in enumerate(segs):
        tied = (not is_rest) and (i < len(segs) - 1)
        out.append((s, d, tok, tied))
    return out


def _quantize_raw_chords(
    notes: List[NoteEvent],
    beat_grid: BeatGrid,
    cfg: DifficultyConfig,
) -> List[QuantNote]:
    if not notes:
        return []

    by_onset: Dict[int, List[NoteEvent]] = defaultdict(list)
    for n in notes:
        s_t = max(0, int(round(beat_grid.sec_to_beat(n.start) * cfg.grid_div)))
        by_onset[s_t].append(n)

    ticks = sorted(by_onset.keys())
    chords: List[QuantNote] = []

    for i, st in enumerate(ticks):
        grp = by_onset[st]
        pitches = sorted({n.pitch for n in grp})
        avg_vel = int(round(sum(n.velocity for n in grp) / len(grp)))
        # Smooth offsets directly on the 1/16 (or 1/8) grid instead of sub-1/16 fragments
        end_beats = [beat_grid.sec_to_beat(n.end) for n in grp]
        avg_end_beat = sum(end_beats) / len(end_beats)
        raw_et = max(st + 1, int(round(avg_end_beat * cfg.grid_div)))
        dur = _snap_readable_duration(raw_et - st, cfg.grid_div)
        et = st + dur

        # Overhang tie-trimmer: remove single-16th overhang across a beat boundary (~ 16 tie clutter)
        if cfg.grid_div >= 4 and (et - st) >= 3 and (et % cfg.grid_div == 1):
            et -= 1

        nxt_st = ticks[i + 1] if (i + 1 < len(ticks)) else None

        # Micro-rest smoother: fill a single-16th gap right before a beat boundary instead of emitting r16
        if cfg.grid_div >= 4 and (et % cfg.grid_div == cfg.grid_div - 1):
            if nxt_st is None or nxt_st >= et + 1:
                et += 1

        # Legato rest-eliminator: snap 1-tick gap/overlap to next chord onset cleanly
        if nxt_st is not None and nxt_st > st:
            if nxt_st - et == 1:
                et = nxt_st
            elif et > nxt_st and (et - nxt_st) == 1:
                et = nxt_st

        chords.append(QuantNote(st, max(st + 1, et), pitches, avg_vel))

    return chords


def _pack_voice_measure(
    events: List[Tuple[int, int, List[int], bool]],  # (local_s, local_e, pitches, tie_out_of_measure)
    bar_ticks: int,
    grid_div: int,
    beats_per_bar: int,
) -> List[LilyItem]:
    """Pack non-overlapping events into a complete exact-length measure of LilyItems."""
    if not events:
        # Whole-measure rest
        full_tok = _dur_tokens_map(grid_div)[0][1]
        if beats_per_bar == 3:
            full_tok = "2." if grid_div == 4 else "4."
        return [LilyItem(0, bar_ticks, [], True, False, full_tok, is_full_bar_rest=True)]

    events.sort(key=lambda x: x[0])
    # Guarantee strictly non-overlapping within this single voice
    cleaned: List[Tuple[int, int, List[int], bool]] = []
    for ls, le, ps, tie_ext in events:
        ls = max(0, min(bar_ticks - 1, ls))
        le = max(ls + 1, min(bar_ticks, le))
        if cleaned and ls < cleaned[-1][1]:
            prev_s, _prev_e, prev_ps, _ = cleaned[-1]
            if ls > prev_s:
                cleaned[-1] = (prev_s, ls, prev_ps, False)
            else:
                continue
        cleaned.append((ls, le, ps, tie_ext))

    items: List[LilyItem] = []
    cursor = 0
    for ls, le, ps, tie_ext in cleaned:
        if ls > cursor:
            for rs, rd, rtok, _ in decompose_interval(cursor, ls, grid_div, beats_per_bar, is_rest=True):
                items.append(LilyItem(rs, rd, [], True, False, rtok))
        segs = decompose_interval(ls, le, grid_div, beats_per_bar, is_rest=False)
        for idx, (ns, nd, ntok, ntied) in enumerate(segs):
            is_last_seg = (idx == len(segs) - 1)
            items.append(LilyItem(ns, nd, ps, False, ntied or (is_last_seg and tie_ext), ntok))
        cursor = le

    if cursor < bar_ticks:
        for rs, rd, rtok, _ in decompose_interval(cursor, bar_ticks, grid_div, beats_per_bar, is_rest=True):
            items.append(LilyItem(rs, rd, [], True, False, rtok))

    return items


def quantize_staff_to_measures(
    notes: List[NoteEvent],
    beat_grid: BeatGrid,
    cfg: DifficultyConfig,
    num_bars: int,
    is_right_hand: bool = True,
) -> List[MeasureVoices]:
    """Quantize staff notes into clean exact-bar Measures with selective 2-voice polyphony."""
    beats_per_bar = beat_grid.time_sig_num
    bar_ticks = beats_per_bar * cfg.grid_div
    chords = _quantize_raw_chords(notes, beat_grid, cfg)

    # Slice chords across barlines into per-measure fragments
    per_bar: List[List[Tuple[int, int, List[int], bool]]] = [[] for _ in range(num_bars)]
    for ch in chords:
        cur = ch.s_tick
        while cur < ch.e_tick:
            m_idx = cur // bar_ticks
            if m_idx >= num_bars:
                break
            m_start = m_idx * bar_ticks
            m_end = m_start + bar_ticks
            seg_end = min(ch.e_tick, m_end)
            tie_next = (ch.e_tick > m_end) and (m_idx + 1 < num_bars)
            per_bar[m_idx].append((cur - m_start, seg_end - m_start, ch.pitches, tie_next))
            cur = seg_end

    measures: List[MeasureVoices] = []
    for m_idx in range(num_bars):
        frags = sorted(per_bar[m_idx], key=lambda x: x[0])
        if not frags:
            measures.append(
                MeasureVoices(m_idx, voice1=_pack_voice_measure([], bar_ticks, cfg.grid_div, beats_per_bar))
            )
            continue

        # Only enter 2-voice mode when a genuinely sustained note (>= 1 beat) overlaps >= 3 ticks
        has_overlap = False
        for i in range(len(frags) - 1):
            dur_i = frags[i][1] - frags[i][0]
            if dur_i >= cfg.grid_div and (frags[i][1] - frags[i + 1][0]) >= 3:
                has_overlap = True
                break

        if not has_overlap:
            v1 = _pack_voice_measure(frags, bar_ticks, cfg.grid_div, beats_per_bar)
            measures.append(MeasureVoices(m_idx, voice1=v1, voice2=None))
            continue

        # Selective 2-voice split: greedy assign non-overlapping into v1 (top/melody) vs v2 (inner/bass)
        v1_ev: List[Tuple[int, int, List[int], bool]] = []
        v2_ev: List[Tuple[int, int, List[int], bool]] = []

        # Group simultaneous starts inside measure first
        by_s: Dict[int, List[Tuple[int, int, List[int], bool]]] = defaultdict(list)
        for f in frags:
            by_s[f[0]].append(f)

        v1_end = 0
        v2_end = 0
        for ls in sorted(by_s.keys()):
            grp = by_s[ls]
            # Flatten pitches if multiple fragments share start
            if len(grp) == 1:
                f = grp[0]
                if ls >= v1_end:
                    v1_ev.append(f)
                    v1_end = f[1]
                elif ls >= v2_end:
                    v2_ev.append(f)
                    v2_end = f[1]
                else:
                    # Clamp previous in v1
                    v1_ev.append(f)
                    v1_end = f[1]
            else:
                # Higher pitches in v1, lower in v2
                grp.sort(key=lambda x: max(x[2]), reverse=True)
                v1_ev.append(grp[0])
                v1_end = grp[0][1]
                for extra in grp[1:]:
                    v2_ev.append(extra)
                    v2_end = extra[1]

        if not v2_ev:
            measures.append(
                MeasureVoices(m_idx, voice1=_pack_voice_measure(v1_ev, bar_ticks, cfg.grid_div, beats_per_bar))
            )
        else:
            v1_packed = _pack_voice_measure(v1_ev, bar_ticks, cfg.grid_div, beats_per_bar)
            v2_packed = _pack_voice_measure(v2_ev, bar_ticks, cfg.grid_div, beats_per_bar)
            measures.append(MeasureVoices(m_idx, voice1=v1_packed, voice2=v2_packed))

    return measures


def strip_trailing_silence(
    staves,
    chords_by_bar: Optional[List[str]] = None,
) -> Tuple[int, Optional[List[str]]]:
    """Scan backwards from the end and remove trailing measures containing only rests across all staves."""
    if not staves:
        return 0, chords_by_bar

    num_bars = min(len(s.measures) for s in staves)
    while num_bars > 1:
        idx = num_bars - 1
        all_silent = True
        for st in staves:
            m = st.measures[idx]
            v1_rest = all(it.is_rest for it in m.voice1)
            v2_rest = (m.voice2 is None) or all(it.is_rest for it in m.voice2)
            if not (v1_rest and v2_rest):
                all_silent = False
                break
        if all_silent:
            num_bars -= 1
        else:
            break

    for st in staves:
        st.measures = st.measures[:num_bars]
        if st.measures:
            last_m = st.measures[-1]
            if last_m.voice1:
                last_m.voice1[-1].is_tied = False
            if last_m.voice2:
                last_m.voice2[-1].is_tied = False

    if chords_by_bar is not None:
        chords_by_bar = chords_by_bar[:num_bars]

    return num_bars, chords_by_bar
