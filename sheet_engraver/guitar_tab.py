"""Guitar & Bass Tablature Fretboard Optimizer (Viterbi DP) and ASCII TAB Exporter."""

from __future__ import annotations

import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ai_transcriber.postprocess import NoteEvent

from .beat_tracker import BeatGrid
from .playability import DifficultyConfig
from .quantizer import LilyItem, MeasureVoices


@dataclass(frozen=True)
class TabTuning:
    key: str
    display_name: str
    open_pitches: Tuple[int, ...]   # High string 1 -> Low string N (index + 1 = 1-based string number)
    string_labels: Tuple[str, ...]  # High string 1 -> Low string N (for ASCII TAB display)
    lily_string_tuning: str         # Low -> High inside LilyPond \stringTuning <...>
    max_fret: int
    is_bass: bool


TAB_TUNINGS: Dict[str, TabTuning] = {
    "standard": TabTuning(
        key="standard",
        display_name="Standard Guitar (E A D G B e)",
        open_pitches=(64, 59, 55, 50, 45, 40),
        string_labels=("e", "B", "G", "D", "A", "E"),
        lily_string_tuning="e, a, d g b e'",
        max_fret=22,
        is_bass=False,
    ),
    "drop_d": TabTuning(
        key="drop_d",
        display_name="Drop D Guitar (D A D G B e)",
        open_pitches=(64, 59, 55, 50, 45, 38),
        string_labels=("e", "B", "G", "D", "A", "D"),
        lily_string_tuning="d, a, d g b e'",
        max_fret=22,
        is_bass=False,
    ),
    "eb_standard": TabTuning(
        key="eb_standard",
        display_name="Eb / Half-Step Down (Eb Ab Db Gb Bb eb)",
        open_pitches=(63, 58, 54, 49, 44, 39),
        string_labels=("eb", "Bb", "Gb", "Db", "Ab", "Eb"),
        lily_string_tuning="ees, aes, des ges bes ees'",
        max_fret=22,
        is_bass=False,
    ),
    "d_standard": TabTuning(
        key="d_standard",
        display_name="D Standard (D G C F A d)",
        open_pitches=(62, 57, 53, 48, 43, 38),
        string_labels=("d", "A", "F", "C", "G", "D"),
        lily_string_tuning="d, g, c f a d'",
        max_fret=22,
        is_bass=False,
    ),
    "dadgad": TabTuning(
        key="dadgad",
        display_name="DADGAD Acoustic (D A D G A d)",
        open_pitches=(62, 57, 55, 50, 45, 38),
        string_labels=("d", "A", "G", "D", "A", "D"),
        lily_string_tuning="d, a, d g a d'",
        max_fret=20,
        is_bass=False,
    ),
    "open_g": TabTuning(
        key="open_g",
        display_name="Open G Guitar (D G D G B d)",
        open_pitches=(62, 59, 55, 50, 43, 38),
        string_labels=("d", "B", "G", "D", "G", "D"),
        lily_string_tuning="d, g, d g b d'",
        max_fret=20,
        is_bass=False,
    ),
    "bass_standard": TabTuning(
        key="bass_standard",
        display_name="Standard 4-String Bass (E A D G)",
        open_pitches=(43, 38, 33, 28),
        string_labels=("G", "D", "A", "E"),
        lily_string_tuning="e,, a,, d, g,",
        max_fret=20,
        is_bass=True,
    ),
    "bass_drop_d": TabTuning(
        key="bass_drop_d",
        display_name="Drop D 4-String Bass (D A D G)",
        open_pitches=(43, 38, 33, 26),
        string_labels=("G", "D", "A", "D"),
        lily_string_tuning="d,, a,, d, g,",
        max_fret=20,
        is_bass=True,
    ),
    "bass_5": TabTuning(
        key="bass_5",
        display_name="5-String Bass (B E A D G)",
        open_pitches=(43, 38, 33, 28, 23),
        string_labels=("G", "D", "A", "E", "B"),
        lily_string_tuning="b,,, e,, a,, d, g,",
        max_fret=20,
        is_bass=True,
    ),
}


def resolve_tuning(tuning_key: str, is_bass: bool = False) -> TabTuning:
    """Resolve user tuning selection into a TabTuning specification."""
    if not tuning_key or tuning_key == "auto":
        return TAB_TUNINGS["bass_standard"] if is_bass else TAB_TUNINGS["standard"]
    if tuning_key in TAB_TUNINGS:
        return TAB_TUNINGS[tuning_key]
    return TAB_TUNINGS["bass_standard"] if is_bass else TAB_TUNINGS["standard"]


def prepare_fretted_notes(
    notes: List[NoteEvent],
    beat_grid: BeatGrid,
    cfg: DifficultyConfig,
    tuning: TabTuning,
) -> List[NoteEvent]:
    """Fold pitches into playable fretboard bounds and enforce string-count chord caps."""
    if not notes:
        return []

    lo = min(tuning.open_pitches)
    hi = max(tuning.open_pitches) + tuning.max_fret
    max_poly = 2 if tuning.is_bass else (4 if cfg.simplify_arpeggios else min(6, len(tuning.open_pitches)))

    by_tick: Dict[int, List[NoteEvent]] = defaultdict(list)
    for n in notes:
        p = int(n.pitch)
        while p < lo and (p + 12) <= hi:
            p += 12
        while p > hi and (p - 12) >= lo:
            p -= 12
        p = max(lo, min(hi, p))
        t_tick = max(0, int(round(beat_grid.sec_to_beat(n.start) * cfg.grid_div)))
        by_tick[t_tick].append(NoteEvent(n.start, n.end, p, n.velocity))

    out: List[NoteEvent] = []
    for t_tick in sorted(by_tick.keys()):
        seen_p: Dict[int, NoteEvent] = {}
        for n in by_tick[t_tick]:
            if n.pitch not in seen_p or n.velocity > seen_p[n.pitch].velocity:
                seen_p[n.pitch] = n
        uniq = sorted(seen_p.values(), key=lambda x: x.pitch)
        if len(uniq) > max_poly:
            # Always keep lowest root and highest melody note, plus loudest inner voices
            anchors = [uniq[0], uniq[-1]] if max_poly >= 2 else [uniq[-1]]
            inner = sorted(uniq[1:-1], key=lambda x: x.velocity, reverse=True)[: max(0, max_poly - len(anchors))]
            uniq = sorted(anchors + inner, key=lambda x: x.pitch)
        out.extend(uniq)

    out.sort(key=lambda x: (x.start, x.pitch))
    return out


def _static_voicing_cost(voicing: Tuple[Tuple[int, int], ...]) -> float:
    """Compute physical left-hand comfort cost for a tuple of (string_1based, fret)."""
    frets = [f for _, f in voicing]
    fretted = [f for f in frets if f > 0]
    open_cnt = len(frets) - len(fretted)

    mean_f = (sum(frets) / float(len(frets))) if frets else 0.0
    max_f = max(frets) if frets else 0
    span = (max(fretted) - min(fretted)) if len(fretted) >= 2 else 0

    cost = 0.15 * mean_f + 0.65 * max(0.0, float(max_f - 12))
    cost -= 0.60 * float(open_cnt)
    cost += 0.75 * float(span)
    if span == 4:
        cost += 4.0
    elif span >= 5:
        cost += 12.0 + 4.0 * float(span - 5)

    # Penalize string-order inversions (pitches are ascending; thick strings are larger string numbers)
    for i in range(len(voicing) - 1):
        if voicing[i][0] < voicing[i + 1][0]:
            cost += 5.0
    return cost


def _enumerate_voicings(
    pitches: List[int],
    tuning: TabTuning,
    span_limit: int,
    max_keep: int = 16,
) -> List[Tuple[Tuple[int, int], ...]]:
    """Generate distinct-string fretboard realizations within span_limit sorted by comfort."""
    cands_per_pitch: List[List[Tuple[int, int]]] = []
    for p in pitches:
        opts = []
        for idx, open_p in enumerate(tuning.open_pitches):
            fret = p - open_p
            if 0 <= fret <= tuning.max_fret:
                opts.append((idx + 1, fret))
        if not opts:
            return []
        cands_per_pitch.append(opts)

    results: List[Tuple[float, Tuple[Tuple[int, int], ...]]] = []
    used_strings = set()
    chosen: List[Tuple[int, int]] = []

    def dfs(pos: int, f_min: int, f_max: int) -> None:
        if pos == len(pitches):
            v = tuple(chosen)
            results.append((_static_voicing_cost(v), v))
            return
        for s, f in cands_per_pitch[pos]:
            if s in used_strings:
                continue
            nf_min, nf_max = f_min, f_max
            if f > 0:
                nf_min = f if nf_min < 0 else min(nf_min, f)
                nf_max = f if nf_max < 0 else max(nf_max, f)
                if (nf_max - nf_min) > span_limit:
                    continue
            used_strings.add(s)
            chosen.append((s, f))
            dfs(pos + 1, nf_min, nf_max)
            chosen.pop()
            used_strings.remove(s)

    dfs(0, -1, -1)
    results.sort(key=lambda x: x[0])
    return [v for _, v in results[:max_keep]]


def _resolve_playable_voicings(
    it: LilyItem,
    tuning: TabTuning,
    preferred_span: int,
) -> List[Tuple[Tuple[int, int], ...]]:
    """Find valid voicings for LilyItem, gracefully relaxing span or pruning unplayable duplicates."""
    # Ensure pitches are sorted & unique while preserving pitch order
    pitches = sorted(set(int(p) for p in it.pitches))
    lo = min(tuning.open_pitches)
    hi = max(tuning.open_pitches) + tuning.max_fret
    pitches = [max(lo, min(hi, p)) for p in pitches]

    for span_lim in (preferred_span, 6, 8, tuning.max_fret):
        voicings = _enumerate_voicings(pitches, tuning, span_limit=span_lim)
        if voicings:
            it.pitches = pitches
            return voicings

    # Prune redundant inner pitches until playable on distinct strings
    cur = list(pitches)
    while len(cur) > 1:
        drop_idx = len(cur) // 2
        cur.pop(drop_idx)
        for span_lim in (preferred_span, 6, tuning.max_fret):
            voicings = _enumerate_voicings(cur, tuning, span_limit=span_lim)
            if voicings:
                it.pitches = cur
                return voicings

    # Last-resort single note clamped onto nearest playable string
    p = cur[0]
    best_s, best_f, best_err = 1, 0, 999
    for idx, open_p in enumerate(tuning.open_pitches):
        fret = max(0, min(tuning.max_fret, p - open_p))
        err = abs((open_p + fret) - p)
        if err < best_err:
            best_s, best_f, best_err = idx + 1, fret, err
    it.pitches = [tuning.open_pitches[best_s - 1] + best_f]
    return [((best_s, best_f),)]


def assign_tab_positions(
    measures: List[MeasureVoices],
    tuning: TabTuning,
    cfg: DifficultyConfig,
    beats_per_bar: int = 4,
) -> None:
    """Assign ergonomic string & fret numbers to all non-rest LilyItems via Viterbi DP."""
    preferred_span = 5 if cfg.max_span >= 16 else 4
    bar_ticks = max(1, beats_per_bar * cfg.grid_div)

    events: List[Tuple[int, int, int, LilyItem]] = []
    for m in measures:
        base = m.measure_idx * bar_ticks
        for it in m.voice1:
            if not it.is_rest and it.pitches:
                events.append((base + it.start_tick, m.measure_idx, 0, it))
        if m.voice2:
            for it in m.voice2:
                if not it.is_rest and it.pitches:
                    events.append((base + it.start_tick, m.measure_idx, 1, it))

    if not events:
        return

    events.sort(key=lambda x: (x[0], x[2]))

    # Track active tie continuity within each voice independently
    tie_source: Dict[int, Dict[int, int]] = {}  # event_idx -> prev_tied_event_idx for same voice
    last_voice_ev: Dict[int, Tuple[int, bool]] = {}
    for idx, (_abs_t, _mi, v_idx, it) in enumerate(events):
        prev = last_voice_ev.get(v_idx)
        if prev is not None and prev[1]:
            tie_source[idx] = {v_idx: prev[0]}
        last_voice_ev[v_idx] = (idx, bool(it.is_tied))

    all_cands: List[List[Tuple[Tuple[int, int], ...]]] = [
        _resolve_playable_voicings(it, tuning, preferred_span) for _t, _mi, _vi, it in events
    ]

    # Beam search state: (total_cost, hand_pos, voice_last_map, path_choice_tuple)
    # voice_last_map maps voice_idx -> Tuple[Tuple[int, int, int], ...] of (pitch, string, fret)
    beam: List[Tuple[float, float, Dict[int, Tuple[Tuple[int, int, int], ...]], List[int]]] = [
        (0.0, 2.0, {}, [])
    ]

    prev_abs_t = events[0][0]
    for ev_idx, ((abs_t, _mi, v_idx, it), cands) in enumerate(zip(events, all_cands)):
        dt_beats = float(max(0, abs_t - prev_abs_t)) / float(max(1, cfg.grid_div))
        prev_abs_t = abs_t
        tied_src_voice = tie_source.get(ev_idx, {}).get(v_idx) is not None

        next_beam: List[Tuple[float, float, Dict[int, Tuple[Tuple[int, int, int], ...]], List[int]]] = []
        for cost_so_far, prev_hp, vmap, path in beam:
            prev_triples = vmap.get(v_idx, ()) if tied_src_voice else ()
            prev_by_pitch = {p: (s, f) for p, s, f in prev_triples}

            for c_idx, voicing in enumerate(cands):
                c = cost_so_far + _static_voicing_cost(voicing)
                fretted = [f for _, f in voicing if f > 0]
                new_hp = (sum(fretted) / float(len(fretted))) if fretted else prev_hp

                jump = abs(new_hp - prev_hp)
                c += 0.90 * jump
                if jump > 5.0 and dt_beats <= 1.0:
                    c += 4.0

                if tied_src_voice and prev_by_pitch:
                    for p, (s, f) in zip(it.pitches, voicing):
                        old_sf = prev_by_pitch.get(p)
                        if old_sf is not None:
                            if old_sf == (s, f):
                                c -= 45.0
                            else:
                                c += 45.0

                new_vmap = dict(vmap)
                new_vmap[v_idx] = tuple((p, s, f) for p, (s, f) in zip(it.pitches, voicing))
                next_beam.append((c, new_hp, new_vmap, path + [c_idx]))

        next_beam.sort(key=lambda x: x[0])
        beam = next_beam[:16]

    best_choices = beam[0][3]
    for (_t, _mi, _vi, it), cands, c_idx in zip(events, all_cands, best_choices):
        voicing = cands[c_idx]
        it.tab_strings = [int(s) for s, _ in voicing]
        it.tab_frets = [int(f) for _, f in voicing]


def _format_lily_chord_label(tok: str) -> str:
    """Convert LilyPond chordmode token (e.g. 'a1:m', 'c1:7') into readable symbol ('Am', 'C7')."""
    if not tok or tok == "s1":
        return ""
    head, *rest = tok.split(":", 1)
    # Strip duration digits from head ('ees1' -> 'ees')
    note_part = "".join(ch for ch in head if ch.isalpha())
    note_part = (
        note_part.replace("ees", "Eb")
        .replace("aes", "Ab")
        .replace("des", "Db")
        .replace("ges", "Gb")
        .replace("bes", "Bb")
        .replace("fis", "F#")
        .replace("cis", "C#")
        .replace("gis", "G#")
        .replace("dis", "D#")
        .replace("ais", "A#")
    )
    if note_part:
        note_part = note_part[0].upper() + note_part[1:]
    suffix = rest[0] if rest else ""
    return f"{note_part}{suffix}"


def export_ascii_tab(
    title: str,
    key_name: str,
    beat_grid: BeatGrid,
    tuning: TabTuning,
    measures: List[MeasureVoices],
    cfg: DifficultyConfig,
    out_txt_path: str,
    chords_by_bar: Optional[List[str]] = None,
    append: bool = False,
) -> str:
    """Write human-readable fixed-width ASCII guitar/bass tablature to a UTF-8 .txt file."""
    bar_ticks = max(1, beat_grid.time_sig_num * cfg.grid_div)
    cell_w = 3
    n_strings = len(tuning.open_pitches)
    lbl_w = max(len(lb) for lb in tuning.string_labels)

    lines: List[str] = [
        f"{title} — {tuning.display_name}",
        f"Key: {key_name}  |  Time: {beat_grid.time_sig_num}/{beat_grid.time_sig_den}  |  Tempo: {round(beat_grid.avg_bpm)} BPM",
        "",
    ]

    bars_per_sys = 4
    for sys_start in range(0, len(measures), bars_per_sys):
        sys_meas = measures[sys_start : sys_start + bars_per_sys]
        chord_hdr = " " * (lbl_w + 1)
        row_strs = [f"{tuning.string_labels[s].rjust(lbl_w)}|" for s in range(n_strings)]

        for m in sys_meas:
            bar_grid = [["-" * cell_w for _ in range(bar_ticks)] for _ in range(n_strings)]
            items = list(m.voice1)
            if m.voice2:
                items.extend(m.voice2)
            for it in items:
                if it.is_rest or not it.tab_strings or not it.tab_frets:
                    continue
                tk = max(0, min(bar_ticks - 1, int(it.start_tick)))
                for s_num, fret in zip(it.tab_strings, it.tab_frets):
                    s_idx = s_num - 1
                    if 0 <= s_idx < n_strings:
                        f_txt = str(fret)
                        cell = f"-{f_txt}-" if len(f_txt) == 1 else f"{f_txt}-"
                        bar_grid[s_idx][tk] = cell[:cell_w]

            bar_w = bar_ticks * cell_w
            c_txt = ""
            if chords_by_bar and m.measure_idx < len(chords_by_bar):
                c_txt = _format_lily_chord_label(chords_by_bar[m.measure_idx])
            chord_hdr += c_txt.ljust(bar_w + 1)[: bar_w + 1]

            for s_idx in range(n_strings):
                row_strs[s_idx] += "".join(bar_grid[s_idx]) + "|"

        if chord_hdr.strip():
            lines.append(chord_hdr.rstrip())
        lines.extend(row_strs)
        lines.append("")

    abs_out = os.path.abspath(out_txt_path)
    os.makedirs(os.path.dirname(abs_out), exist_ok=True)
    mode = "a" if append else "w"
    prefix = "\n" + ("=" * 72) + "\n\n" if (append and os.path.isfile(abs_out)) else ""
    with open(abs_out, mode, encoding="utf-8") as f:
        f.write(prefix + "\n".join(lines))
    return abs_out
