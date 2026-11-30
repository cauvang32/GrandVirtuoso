"""Music Theory Engine: Krumhansl-Schmuckler Key Detection, Enharmonic Spelling, & Chord Symbols."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from ai_transcriber.postprocess import NoteEvent

# Krumhansl-Schmuckler tonal profiles (C = index 0)
_KS_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_KS_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

# Sharp vs flat LilyPond pitch-class names
_SHARP_NAMES = ["c", "cis", "d", "dis", "e", "f", "fis", "g", "gis", "a", "ais", "b"]
_FLAT_NAMES = ["c", "des", "d", "ees", "e", "f", "ges", "g", "aes", "a", "bes", "b"]

_KEY_DISPLAY_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_KEY_DISPLAY_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# Keys that conventionally use flats
_FLAT_MAJOR_PCS = {1, 3, 5, 6, 8, 10}  # Db, Eb, F, Gb, Ab, Bb
_FLAT_MINOR_PCS = {0, 2, 3, 5, 7, 8, 10}  # Cm, Dm, Ebm, Fm, Gm, Abm, Bbm


@dataclass
class KeyInfo:
    tonic_pc: int
    mode: str            # "major" or "minor"
    lily_tonic: str      # e.g. "c", "bes", "fis"
    lily_mode: str       # "major" or "minor"
    display_name: str    # e.g. "Eb Major", "A Minor"
    use_flats: bool


def _pearson_corr(xs: List[float], ys: List[float]) -> float:
    mx = sum(xs) / 12.0
    my = sum(ys) / 12.0
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    return (num / (dx * dy)) if (dx > 1e-9 and dy > 1e-9) else 0.0


def detect_key(
    notes: List[NoteEvent],
    midi_key_sig: Optional[Tuple[int, int]] = None,
) -> KeyInfo:
    """Detect musical key (Major/Minor) via Krumhansl-Schmuckler, honoring explicit MIDI key headers."""
    if not notes:
        if midi_key_sig is not None:
            sf, min_flag = midi_key_sig
            pc = ((sf * 7) + (9 if min_flag else 0)) % 12
            mode = "minor" if min_flag else "major"
            use_flats = sf < 0
            lily_tonic = (_FLAT_NAMES if use_flats else _SHARP_NAMES)[pc]
            disp_tonic = (_KEY_DISPLAY_FLAT if use_flats else _KEY_DISPLAY_SHARP)[pc]
            return KeyInfo(pc, mode, lily_tonic, mode, f"{disp_tonic} {'Minor' if min_flag else 'Major'}", use_flats)
        return KeyInfo(0, "major", "c", "major", "C Major", False)

    hist = [0.0] * 12
    for n in notes:
        dur = max(0.05, min(2.0, n.end - n.start))
        bass_w = 1.45 if n.pitch < 60 else 1.0
        vel_w = 0.5 + 0.5 * (n.velocity / 127.0)
        hist[n.pitch % 12] += dur * bass_w * vel_w

    best_score = -1e9
    best_pc = 0
    best_mode = "major"
    scores: Dict[Tuple[int, str], float] = {}

    for pc in range(12):
        rotated = [hist[(pc + i) % 12] for i in range(12)]
        maj_r = _pearson_corr(rotated, _KS_MAJOR)
        min_r = _pearson_corr(rotated, _KS_MINOR)
        scores[(pc, "major")] = maj_r
        scores[(pc, "minor")] = min_r
        if maj_r > best_score:
            best_score = maj_r
            best_pc = pc
            best_mode = "major"
        if min_r > best_score:
            best_score = min_r
            best_pc = pc
            best_mode = "minor"

    use_flats_override: Optional[bool] = None
    if midi_key_sig is not None:
        sf, min_flag = midi_key_sig
        hdr_mode = "minor" if min_flag else "major"
        hdr_pc = ((sf * 7) + (9 if min_flag else 0)) % 12
        hdr_score = scores.get((hdr_pc, hdr_mode), -1.0)
        if (sf != 0 or min_flag != 0) or (hdr_score >= best_score - 0.10):
            best_pc = hdr_pc
            best_mode = hdr_mode
            use_flats_override = sf < 0

    if use_flats_override is not None:
        use_flats = use_flats_override
    elif best_mode == "major":
        use_flats = best_pc in _FLAT_MAJOR_PCS
    else:
        use_flats = best_pc in _FLAT_MINOR_PCS

    lily_tonic = (_FLAT_NAMES if use_flats else _SHARP_NAMES)[best_pc]
    disp_tonic = (_KEY_DISPLAY_FLAT if use_flats else _KEY_DISPLAY_SHARP)[best_pc]
    disp = f"{disp_tonic} {'Major' if best_mode == 'major' else 'Minor'}"
    return KeyInfo(best_pc, best_mode, lily_tonic, best_mode, disp, use_flats)


def midi_to_lily_pitch(midi_pitch: int, use_flats: bool) -> str:
    """Convert MIDI pitch (0..127) to LilyPond absolute pitch string (MIDI 60 -> c')."""
    p = max(0, min(127, int(midi_pitch)))
    pc = p % 12
    octave = (p // 12) - 4  # MIDI 60 -> 5 - 4 = 1 -> c'
    name = (_FLAT_NAMES if use_flats else _SHARP_NAMES)[pc]
    if octave > 0:
        return name + ("'" * octave)
    if octave < 0:
        return name + ("," * (-octave))
    return name


# Chord templates: (suffix_in_lily_chordmode, intervals_set, priority_bonus)
_CHORD_TEMPLATES: List[Tuple[str, Tuple[int, ...], float]] = [
    ("", (0, 4, 7), 0.35),             # Major triad
    (":m", (0, 3, 7), 0.35),           # Minor triad
    (":7", (0, 4, 7, 10), 0.25),       # Dominant 7th
    (":m7", (0, 3, 7, 10), 0.25),      # Minor 7th
    (":maj7", (0, 4, 7, 11), 0.20),    # Major 7th
    (":sus4", (0, 5, 7), 0.10),        # Sus4
    (":dim", (0, 3, 6), 0.05),         # Diminished
]


def detect_chords_by_bar(
    notes: List[NoteEvent],
    sec_to_beat_fn,
    beats_per_bar: int,
    num_bars: int,
    key_info: KeyInfo,
) -> List[str]:
    """Return one LilyPond \\chordmode token per bar (e.g. 'c1', 'a1:m', 'f1', 'g1:7')."""
    if num_bars <= 0:
        return []

    bar_notes: Dict[int, List[NoteEvent]] = {b: [] for b in range(num_bars)}
    for n in notes:
        b = int(sec_to_beat_fn(n.start + 0.01) // beats_per_bar)
        if 0 <= b < num_bars:
            bar_notes[b].append(n)

    dur_tok = {4: "1", 3: "2.", 2: "2", 6: "2."}.get(beats_per_bar, "1")
    names = _FLAT_NAMES if key_info.use_flats else _SHARP_NAMES
    out: List[str] = []
    prev_chord: str = ""

    for b in range(num_bars):
        bnotes = bar_notes[b]
        if not bnotes:
            out.append(f"r{dur_tok}")
            continue

        pc_weights = [0.0] * 12
        lowest_pitch = 999
        lowest_pc = 0
        for n in bnotes:
            w = max(0.1, n.end - n.start) * (0.6 + 0.4 * n.velocity / 127.0)
            pc_weights[n.pitch % 12] += w
            if n.pitch < lowest_pitch:
                lowest_pitch = n.pitch
                lowest_pc = n.pitch % 12

        total_w = sum(pc_weights) + 1e-6
        best_score = -1e9
        best_root = lowest_pc
        best_suffix = ""

        for root in range(12):
            for suffix, ivs, bonus in _CHORD_TEMPLATES:
                chord_pcs = {(root + iv) % 12 for iv in ivs}
                in_w = sum(pc_weights[pc] for pc in chord_pcs)
                out_w = total_w - in_w
                score = (in_w - 0.65 * out_w) / total_w + bonus
                if root == lowest_pc:
                    score += 0.35
                # Slight preference for diatonic roots
                rel = (root - key_info.tonic_pc) % 12
                if rel in ({0, 2, 4, 5, 7, 9, 11} if key_info.mode == "major" else {0, 2, 3, 5, 7, 8, 10}):
                    score += 0.12
                if score > best_score:
                    best_score = score
                    best_root = root
                    best_suffix = suffix

        tok = f"{names[best_root]}{dur_tok}{best_suffix}"
        out.append(tok)
        prev_chord = tok

    return out
