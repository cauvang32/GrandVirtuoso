"""Target Instrument Set List Catalog, Presets & Electronic Timbre Refinement."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import numpy as np

    from .postprocess import NoteEvent, StemTranscription


@dataclass(frozen=True)
class TargetInstrumentSpec:
    key: str
    label: str
    short_label: str
    gm_program: int
    program_range: Tuple[int, ...]
    primary_stem: str
    is_drum: bool = False
    pitch_min: int = 21
    pitch_max: int = 108


TARGET_INSTRUMENTS: List[TargetInstrumentSpec] = [
    TargetInstrumentSpec(
        key="piano",
        label="Acoustic Grand Piano",
        short_label="Grand Piano",
        gm_program=0,
        program_range=(0, 1, 3),
        primary_stem="piano",
        pitch_min=21,
        pitch_max=108,
    ),
    TargetInstrumentSpec(
        key="electric_piano",
        label="Electric Piano (Rhodes / FM)",
        short_label="Electric Piano",
        gm_program=4,
        program_range=(2, 4, 5),
        primary_stem="other",
        pitch_min=28,
        pitch_max=103,
    ),
    TargetInstrumentSpec(
        key="harpsichord_clav",
        label="Harpsichord & Clavinet",
        short_label="Harpsichord / Clav",
        gm_program=6,
        program_range=(6, 7),
        primary_stem="other",
        pitch_min=29,
        pitch_max=96,
    ),
    TargetInstrumentSpec(
        key="chromatic_perc",
        label="Bells / Celesta / Vibraphone",
        short_label="Bells / Vibraphone",
        gm_program=11,
        program_range=(8, 9, 10, 11),
        primary_stem="other",
        pitch_min=48,
        pitch_max=108,
    ),
    TargetInstrumentSpec(
        key="mallet_perc",
        label="Marimba / Xylophone / Dulcimer",
        short_label="Marimba / Dulcimer",
        gm_program=12,
        program_range=(12, 13, 14, 15),
        primary_stem="other",
        pitch_min=36,
        pitch_max=103,
    ),
    TargetInstrumentSpec(
        key="organ",
        label="Organ (Drawbar / Rock / Church)",
        short_label="Organ",
        gm_program=16,
        program_range=(16, 17, 18, 19, 20),
        primary_stem="other",
        pitch_min=36,
        pitch_max=96,
    ),
    TargetInstrumentSpec(
        key="accordion_harmonica",
        label="Accordion & Harmonica",
        short_label="Accordion / Harm.",
        gm_program=21,
        program_range=(21, 22, 23),
        primary_stem="other",
        pitch_min=41,
        pitch_max=96,
    ),
    TargetInstrumentSpec(
        key="acoustic_guitar",
        label="Acoustic Guitar (Nylon / Steel)",
        short_label="Acoustic Guitar",
        gm_program=24,
        program_range=(24, 25),
        primary_stem="guitar",
        pitch_min=40,
        pitch_max=88,
    ),
    TargetInstrumentSpec(
        key="clean_guitar",
        label="Clean / Jazz Electric Guitar",
        short_label="Clean Guitar",
        gm_program=27,
        program_range=(26, 27, 28),
        primary_stem="guitar",
        pitch_min=40,
        pitch_max=90,
    ),
    TargetInstrumentSpec(
        key="electric_guitar",
        label="Overdrive / Distortion Guitar",
        short_label="Distortion Guitar",
        gm_program=30,
        program_range=(29, 30, 31),
        primary_stem="guitar",
        pitch_min=40,
        pitch_max=92,
    ),
    TargetInstrumentSpec(
        key="acoustic_bass",
        label="Acoustic / Upright / Fretless Bass",
        short_label="Upright Bass",
        gm_program=32,
        program_range=(32, 35),
        primary_stem="bass",
        pitch_min=24,
        pitch_max=64,
    ),
    TargetInstrumentSpec(
        key="bass",
        label="Electric Bass (Finger / Pick / Slap)",
        short_label="Electric Bass",
        gm_program=33,
        program_range=(33, 34, 36, 37),
        primary_stem="bass",
        pitch_min=24,
        pitch_max=64,
    ),
    TargetInstrumentSpec(
        key="synth_bass",
        label="Synth Bass / 808 Sub",
        short_label="Synth Bass",
        gm_program=38,
        program_range=(38, 39),
        primary_stem="bass",
        pitch_min=24,
        pitch_max=64,
    ),
    TargetInstrumentSpec(
        key="violin",
        label="Violin & Fiddle (Đàn Nhị)",
        short_label="Violin / Fiddle",
        gm_program=40,
        program_range=(40, 110),
        primary_stem="other",
        pitch_min=55,
        pitch_max=103,
    ),
    TargetInstrumentSpec(
        key="viola_cello",
        label="Viola & Cello",
        short_label="Viola / Cello",
        gm_program=42,
        program_range=(41, 42),
        primary_stem="other",
        pitch_min=36,
        pitch_max=88,
    ),
    TargetInstrumentSpec(
        key="contrabass",
        label="Contrabass (Orchestral Bass)",
        short_label="Contrabass",
        gm_program=43,
        program_range=(43,),
        primary_stem="bass",
        pitch_min=24,
        pitch_max=60,
    ),
    TargetInstrumentSpec(
        key="strings",
        label="String Ensemble & Orchestra",
        short_label="String Ensemble",
        gm_program=48,
        program_range=(44, 45, 48, 49),
        primary_stem="other",
        pitch_min=36,
        pitch_max=100,
    ),
    TargetInstrumentSpec(
        key="synth_strings",
        label="Synth Strings",
        short_label="Synth Strings",
        gm_program=50,
        program_range=(50, 51),
        primary_stem="other",
        pitch_min=36,
        pitch_max=100,
    ),
    TargetInstrumentSpec(
        key="harp",
        label="Orchestral Harp",
        short_label="Harp",
        gm_program=46,
        program_range=(46,),
        primary_stem="other",
        pitch_min=24,
        pitch_max=103,
    ),
    TargetInstrumentSpec(
        key="timpani_perc",
        label="Timpani & World Percussion",
        short_label="Timpani / Perc",
        gm_program=47,
        program_range=(47, 112, 113, 114, 115, 116, 117, 118, 119),
        primary_stem="other",
        pitch_min=28,
        pitch_max=84,
    ),
    TargetInstrumentSpec(
        key="trumpet",
        label="Trumpet & Muted Trumpet",
        short_label="Trumpet",
        gm_program=56,
        program_range=(56, 59),
        primary_stem="other",
        pitch_min=52,
        pitch_max=92,
    ),
    TargetInstrumentSpec(
        key="low_brass",
        label="Trombone, Tuba & French Horn",
        short_label="Horn / Trombone",
        gm_program=60,
        program_range=(57, 58, 60),
        primary_stem="other",
        pitch_min=28,
        pitch_max=84,
    ),
    TargetInstrumentSpec(
        key="brass",
        label="Brass Section & Synth Brass",
        short_label="Brass Section",
        gm_program=61,
        program_range=(55, 61, 62, 63),
        primary_stem="other",
        pitch_min=36,
        pitch_max=92,
    ),
    TargetInstrumentSpec(
        key="reeds",
        label="Saxophone (Soprano / Alto / Tenor / Bari)",
        short_label="Saxophone",
        gm_program=65,
        program_range=(64, 65, 66, 67),
        primary_stem="other",
        pitch_min=44,
        pitch_max=92,
    ),
    TargetInstrumentSpec(
        key="woodwind_reeds",
        label="Clarinet, Oboe, Bassoon & Bagpipe",
        short_label="Clarinet / Oboe",
        gm_program=71,
        program_range=(68, 69, 70, 71, 109, 111),
        primary_stem="other",
        pitch_min=34,
        pitch_max=96,
    ),
    TargetInstrumentSpec(
        key="winds",
        label="Flute, Piccolo & Recorder",
        short_label="Flute",
        gm_program=73,
        program_range=(72, 73, 74),
        primary_stem="other",
        pitch_min=55,
        pitch_max=104,
    ),
    TargetInstrumentSpec(
        key="ethnic_winds",
        label="Bamboo Flute (Sáo Trúc), Pan Flute & Ocarina",
        short_label="Bamboo / Pan Flute",
        gm_program=77,
        program_range=(75, 76, 77, 78, 79),
        primary_stem="other",
        pitch_min=52,
        pitch_max=102,
    ),
    TargetInstrumentSpec(
        key="world_plucked",
        label="World Plucked (Koto/Đàn Tranh, Sitar/Đàn Bầu, Lute)",
        short_label="World Plucked",
        gm_program=107,
        program_range=(104, 105, 106, 107, 108),
        primary_stem="other",
        pitch_min=36,
        pitch_max=96,
    ),
    TargetInstrumentSpec(
        key="synth_lead",
        label="Synth Lead (Saw / Square / Electronic)",
        short_label="Synth Lead",
        gm_program=81,
        program_range=tuple(range(80, 88)),
        primary_stem="other",
        pitch_min=48,
        pitch_max=108,
    ),
    TargetInstrumentSpec(
        key="synth_pad",
        label="Synth Pad / Atmosphere",
        short_label="Synth Pad",
        gm_program=89,
        program_range=tuple(range(88, 96)),
        primary_stem="other",
        pitch_min=36,
        pitch_max=96,
    ),
    TargetInstrumentSpec(
        key="synth_fx",
        label="Synth FX / Crystal Pluck / Textures",
        short_label="Synth FX / Pluck",
        gm_program=98,
        program_range=(96, 97, 98, 99, 102, 103, 120, 121, 122, 123, 124, 125, 126, 127),
        primary_stem="other",
        pitch_min=36,
        pitch_max=108,
    ),
    TargetInstrumentSpec(
        key="vocals",
        label="Lead Vocals / Melody",
        short_label="Lead Vocals",
        gm_program=53,
        program_range=(53, 100),
        primary_stem="vocals",
        pitch_min=43,
        pitch_max=91,
    ),
    TargetInstrumentSpec(
        key="choir",
        label="Choir & Backing Vocals",
        short_label="Choir / Backing",
        gm_program=52,
        program_range=(52, 54, 101),
        primary_stem="vocals",
        pitch_min=43,
        pitch_max=88,
    ),
    TargetInstrumentSpec(
        key="drums",
        label="Drum Kit (Acoustic / Electronic)",
        short_label="Drum Kit",
        gm_program=0,
        program_range=(),
        primary_stem="drums",
        is_drum=True,
        pitch_min=27,
        pitch_max=87,
    ),
]

TARGET_BY_KEY: Dict[str, TargetInstrumentSpec] = {s.key: s for s in TARGET_INSTRUMENTS}

INSTRUMENT_PRESETS: Dict[str, List[str]] = {
    "piano": ["piano"],
    "electronic": ["synth_lead", "synth_pad", "synth_fx", "synth_strings", "electric_piano", "synth_bass", "chromatic_perc", "drums"],
    "band": ["piano", "electric_piano", "organ", "acoustic_guitar", "clean_guitar", "electric_guitar", "bass", "vocals", "drums"],
    "orchestra": ["piano", "violin", "viola_cello", "contrabass", "strings", "harp", "timpani_perc", "trumpet", "low_brass", "brass", "woodwind_reeds", "winds", "chromatic_perc", "choir"],
    "folk_world": ["acoustic_guitar", "world_plucked", "violin", "ethnic_winds", "mallet_perc", "accordion_harmonica", "acoustic_bass", "drums"],
    "all": [s.key for s in TARGET_INSTRUMENTS],
}


def is_auto_instrument_selection(spec: Optional[object]) -> bool:
    """Return True when the user selected automatic full-song instrument detection ('auto')."""
    if spec is None:
        return False
    if isinstance(spec, (list, tuple)):
        if len(spec) != 1:
            return False
        raw = str(spec[0])
    else:
        raw = str(spec)
    tok = raw.strip().lower().replace("-", "_").replace(" ", "_")
    return tok in ("auto", "auto_detect")


def parse_instrument_selection(spec: Optional[str]) -> List[str]:
    """Parse comma-separated target instrument keys or preset names (defaults to ['piano'])."""
    if not spec or not spec.strip():
        return ["piano"]
    out: List[str] = []
    seen = set()
    for raw in spec.split(","):
        tok = raw.strip().lower().replace("-", "_").replace(" ", "_")
        if not tok:
            continue
        if tok in INSTRUMENT_PRESETS:
            for k in INSTRUMENT_PRESETS[tok]:
                if k not in seen:
                    seen.add(k)
                    out.append(k)
        elif tok in TARGET_BY_KEY and tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out or ["piano"]


def program_to_instrument_key(program: int, is_drum: bool) -> str:
    """Map any General MIDI program (0..127) + drum flag cleanly into a TargetInstrumentSpec key."""
    if is_drum:
        return "drums"
    p = int(program) & 0x7F
    for spec in TARGET_INSTRUMENTS:
        if not spec.is_drum and p in spec.program_range:
            return spec.key
    return "synth_fx"


def compute_stem_acoustic_profile(
    audio_stereo: np.ndarray,
    sr: int,
) -> Dict[str, float]:
    """Measure global spectral centroid, flatness, high-freq ratio, and onset crest on a stem."""
    if audio_stereo is None or audio_stereo.size == 0 or sr <= 0:
        return {"rms_db": -80.0, "centroid_hz": 1500.0, "flatness": 0.0, "hf_ratio": 0.0, "onset_crest": 3.0}

    import librosa
    import numpy as np

    mono = (
        0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1])
        if audio_stereo.ndim == 2 and audio_stereo.shape[1] >= 2
        else audio_stereo.reshape(-1)
    ).astype(np.float32)
    if mono.size < 2048:
        return {"rms_db": -80.0, "centroid_hz": 1500.0, "flatness": 0.0, "hf_ratio": 0.0, "onset_crest": 3.0}

    # Subsample long songs (> 90s) uniformly across 3 evenly spaced windows for speed
    max_s = sr * 90
    if mono.size > max_s:
        chunk = sr * 30
        a = mono[:chunk]
        b = mono[mono.size // 2 - chunk // 2 : mono.size // 2 + chunk // 2]
        c = mono[-chunk:]
        mono = np.concatenate([a, b, c])

    rms_val = float(np.sqrt(np.mean(mono * mono)))
    rms_db = 20.0 * math.log10(max(1e-8, rms_val))
    cent = float(np.median(librosa.feature.spectral_centroid(y=mono, sr=sr)))
    flat = float(np.median(librosa.feature.spectral_flatness(y=mono)))
    onset_env = librosa.onset.onset_strength(y=mono, sr=sr)
    crest = float(np.percentile(onset_env, 95) / (float(np.median(onset_env)) + 1e-6)) if onset_env.size else 3.0

    # High-freq energy > 3.5 kHz
    n_fft = 2048
    hop = 1024
    stft_p = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    tot_e = float(np.sum(stft_p[(freqs >= 80.0) & (freqs <= min(12000.0, 0.45 * sr))])) + 1e-9
    hf_e = float(np.sum(stft_p[(freqs >= 3500.0) & (freqs <= min(14000.0, 0.45 * sr))]))
    return {
        "rms_db": rms_db,
        "centroid_hz": cent,
        "flatness": flat,
        "hf_ratio": hf_e / tot_e,
        "onset_crest": crest,
    }


def _analyze_stem_spectral_brightness(
    audio_stereo: np.ndarray,
    sr: int,
    notes: List[NoteEvent],
) -> Tuple[float, float]:
    """Return (spectral_flatness, high_freq_energy_ratio_above_3500hz) around note windows."""
    if audio_stereo.size == 0 or not notes or sr <= 0:
        return 0.0, 0.0
    import numpy as np
    mono = (
        0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1])
        if audio_stereo.ndim == 2 and audio_stereo.shape[1] >= 2
        else audio_stereo.reshape(-1)
    ).astype(np.float32)

    n_fft = 2048
    win = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    lo_mask = (freqs >= 80.0) & (freqs <= min(12000.0, 0.45 * sr))
    hi_mask = (freqs >= 3500.0) & (freqs <= min(14000.0, 0.45 * sr))

    flatnesses: List[float] = []
    hf_ratios: List[float] = []
    step = max(1, len(notes) // 24)
    for n in notes[::step][:24]:
        s_idx = int(max(0, min(len(mono) - n_fft, round(n.start * sr))))
        if s_idx + n_fft > len(mono):
            continue
        seg = mono[s_idx : s_idx + n_fft] * win
        pwr = np.abs(np.fft.rfft(seg)) ** 2 + 1e-12
        band = pwr[lo_mask]
        if band.size == 0:
            continue
        total_e = float(np.sum(band))
        if total_e <= 1e-9:
            continue
        geom_mean = math.exp(float(np.mean(np.log(band))))
        arith_mean = float(np.mean(band))
        flatnesses.append(geom_mean / max(1e-12, arith_mean))
        hf_ratios.append(float(np.sum(pwr[hi_mask])) / total_e)

    if not flatnesses:
        return 0.0, 0.0
    return float(np.median(flatnesses)), float(np.median(hf_ratios))


def refine_electronic_timbre(
    stems: List[StemTranscription],
    stem_audio_map: Dict[str, Tuple[np.ndarray, int]],
    acoustic_ctx: Optional[Dict[str, float]] = None,
) -> None:
    """Sharpen GM program IDs using stem acoustic texture so synth/pop tracks never sound like buggy orchestra."""
    ctx = acoustic_ctx or {}
    other_cent = float(ctx.get("other_centroid", 1600.0))
    other_flat = float(ctx.get("other_flatness", 0.0))
    other_hf = float(ctx.get("other_hf", 0.0))
    other_crest = float(ctx.get("other_onset_crest", 5.0))
    bass_cent = float(ctx.get("bass_centroid", 320.0))
    bass_flat = float(ctx.get("bass_flatness", 0.01))
    piano_rel_db = ctx.get("piano_6s_rel_db")  # None if 6s was not evaluated

    is_warm_modern_mix = (other_cent < 1450.0) and (bass_cent < 260.0)

    for st in stems:
        if st.is_drum or not st.notes:
            continue

        durs = sorted(n.end - n.start for n in st.notes)
        med_dur = durs[len(durs) // 2]
        avg_pitch = sum(n.pitch for n in st.notes) / float(len(st.notes))

        # 1. Bass: Synth Bass 1 (GM 38) for bright synth/EDM bass OR warm sub-heavy R&B/Pop sub-bass
        if 32 <= st.program <= 39:
            if "bass" in stem_audio_map:
                b_aud, b_sr = stem_audio_map["bass"]
                flat, hf = _analyze_stem_spectral_brightness(b_aud, b_sr, st.notes)
                if flat > 0.085 or hf > 0.12 or (bass_cent < 245.0 and bass_flat < 0.015):
                    st.program = 38
                    st.name = "Synth Bass"

        # 2. Coarse 'String Ensemble 1' (48) on modern warm beats -> Rhodes EP or Warm Synth Pad
        elif st.program == 48:
            if "other" in stem_audio_map and med_dur < 0.34 and avg_pitch >= 62.0:
                o_aud, o_sr = stem_audio_map["other"]
                flat, hf = _analyze_stem_spectral_brightness(o_aud, o_sr, st.notes)
                if flat > 0.11 and hf > 0.18:
                    st.program = 81
                    st.name = "Synth Lead"
                    continue
            if med_dur < 0.28 and other_cent < 1650.0:
                st.program = 4
                st.name = "Electric Piano"
                st.is_piano = False
            elif other_cent < 1450.0 and other_crest < 4.5:
                st.program = 89
                st.name = "Warm Synth Pad"

        # 3. Phantom Acoustic Grand Piano when htdemucs_6s['piano'] is silent on warm synth/Rhodes mixes
        elif st.program <= 1 and piano_rel_db is not None and float(piano_rel_db) < -20.0 and is_warm_modern_mix:
            st.program = 4
            st.name = "Electric Piano"
            st.is_piano = False

        # 4. Harsh 'Distortion Guitar' (30) -> Clean Electric Guitar (27) unless genuinely distorted
        elif st.program in (29, 30):
            if not (other_flat > 0.055 and other_hf > 0.22):
                st.program = 27
                st.name = "Clean Electric Guitar"

        # 5. Bright Steel Acoustic Guitar (25) when strummed bright
        elif st.program == 24 and other_cent > 1900.0:
            st.program = 25
            st.name = "Acoustic Guitar (Steel)"

        # 6. Screeching Piccolo (72) -> Concert Flute (73) unless register is genuinely Piccolo-high
        elif st.program == 72 and avg_pitch <= 84.0:
            st.program = 73
            st.name = "Flute"

        # 7. Bright Brass staccato arpeggio -> Synth Lead
        elif st.program == 56 and "other" in stem_audio_map and med_dur < 0.34 and avg_pitch >= 62.0:
            o_aud, o_sr = stem_audio_map["other"]
            flat, hf = _analyze_stem_spectral_brightness(o_aud, o_sr, st.notes)
            if flat > 0.11 and hf > 0.18:
                st.program = 81
                st.name = "Synth Lead"


def arrange_melody_to_target(
    source_stems: List[StemTranscription],
    spec: TargetInstrumentSpec,
) -> Optional[StemTranscription]:
    """Map melodic/harmonic essence cleanly onto a requested TargetInstrumentSpec."""
    from .arranger import arrange_to_instrument

    vocals = [n for st in source_stems if not st.is_drum and st.program in (52, 53, 54, 55, 100, 101) for n in st.notes]
    bass = [n for st in source_stems if not st.is_drum and 32 <= st.program <= 39 for n in st.notes]
    other = [
        n
        for st in source_stems
        if not st.is_drum and st.program not in (52, 53, 54, 55, 100, 101) and not (32 <= st.program <= 39)
        for n in st.notes
    ]
    pedals = [p for st in source_stems for p in st.pedals]
    if not (vocals or bass or other):
        return None
    res = arrange_to_instrument(
        spec=spec,
        vocal_notes=vocals,
        bass_notes=bass,
        other_notes=other,
        transkun_notes=[],
        transkun_pedals=pedals,
    )
    return res if res.notes else None


def _merge_notes_dedup(base: List[NoteEvent], extra: List[NoteEvent], tol_sec: float = 0.030) -> List[NoteEvent]:
    """Combine note lists and deduplicate same-pitch re-triggers within tol_sec."""
    from .postprocess import NoteEvent

    combined = sorted(
        (NoteEvent(n.start, n.end, n.pitch, n.velocity) for n in (base + extra)),
        key=lambda n: (n.start, n.pitch),
    )
    out: List[NoteEvent] = []
    last_by_pitch: Dict[int, int] = {}
    for n in combined:
        pi = last_by_pitch.get(n.pitch)
        if pi is not None:
            prev = out[pi]
            if (n.start - prev.start) < tol_sec:
                prev.end = max(prev.end, n.end)
                prev.velocity = max(prev.velocity, n.velocity)
                continue
        last_by_pitch[n.pitch] = len(out)
        out.append(n)
    return out


_SCATTER_AFFINITY: Dict[str, Tuple[str, ...]] = {
    "piano": ("piano", "electric_piano", "harpsichord_clav", "organ", "harp", "synth_pad", "strings"),
    "electric_piano": ("piano", "electric_piano", "harpsichord_clav", "organ", "synth_pad", "strings"),
    "harpsichord_clav": ("harpsichord_clav", "electric_piano", "piano", "organ", "harp"),
    "organ": ("organ", "accordion_harmonica", "synth_pad", "strings", "electric_piano", "piano"),
    "accordion_harmonica": ("accordion_harmonica", "organ", "reeds", "woodwind_reeds", "synth_pad"),
    "chromatic_perc": ("chromatic_perc", "mallet_perc", "piano", "electric_piano", "harp", "synth_lead"),
    "mallet_perc": ("mallet_perc", "chromatic_perc", "world_plucked", "harp", "piano"),
    "acoustic_guitar": ("clean_guitar", "electric_guitar", "acoustic_guitar", "world_plucked", "harp", "piano"),
    "clean_guitar": ("clean_guitar", "acoustic_guitar", "electric_guitar", "electric_piano", "piano"),
    "electric_guitar": ("electric_guitar", "clean_guitar", "acoustic_guitar", "piano", "synth_lead"),
    "acoustic_bass": ("bass", "acoustic_bass", "contrabass", "synth_bass", "piano"),
    "bass": ("bass", "acoustic_bass", "synth_bass", "contrabass", "piano"),
    "synth_bass": ("bass", "synth_bass", "acoustic_bass", "piano"),
    "contrabass": ("contrabass", "acoustic_bass", "bass", "viola_cello", "strings"),
    "violin": ("violin", "viola_cello", "strings", "synth_lead", "winds"),
    "viola_cello": ("viola_cello", "strings", "violin", "contrabass", "synth_pad"),
    "harp": ("harp", "world_plucked", "acoustic_guitar", "piano", "strings"),
    "world_plucked": ("world_plucked", "harp", "acoustic_guitar", "mallet_perc", "piano"),
    "timpani_perc": ("timpani_perc", "contrabass", "low_brass", "mallet_perc", "strings"),
    "synth_pad": ("synth_pad", "synth_strings", "strings", "organ", "piano", "electric_piano"),
    "synth_strings": ("synth_strings", "strings", "synth_pad", "organ", "piano"),
    "strings": ("strings", "synth_strings", "viola_cello", "synth_pad", "choir", "piano"),
    "trumpet": ("trumpet", "brass", "low_brass", "synth_lead", "reeds"),
    "low_brass": ("low_brass", "brass", "trumpet", "strings", "contrabass"),
    "brass": ("brass", "trumpet", "low_brass", "synth_lead", "strings", "electric_guitar", "piano"),
    "reeds": ("reeds", "woodwind_reeds", "winds", "synth_lead", "strings", "brass", "piano"),
    "woodwind_reeds": ("woodwind_reeds", "reeds", "winds", "ethnic_winds", "strings"),
    "winds": ("winds", "ethnic_winds", "reeds", "woodwind_reeds", "synth_lead", "strings", "piano"),
    "ethnic_winds": ("ethnic_winds", "winds", "woodwind_reeds", "reeds", "violin", "synth_lead"),
    "synth_lead": ("synth_lead", "synth_fx", "reeds", "winds", "strings", "brass", "electric_guitar", "piano"),
    "synth_fx": ("synth_fx", "synth_pad", "synth_lead", "chromatic_perc", "electric_piano"),
    "vocals": ("vocals", "choir", "reeds", "synth_lead", "strings", "piano"),
    "choir": ("choir", "vocals", "strings", "synth_pad", "piano"),
}


def _find_best_parent_stem(
    src: StemTranscription,
    candidates: List[StemTranscription],
) -> Optional[StemTranscription]:
    """Find best parent stem in candidates using musical-role affinity (avoiding bass unless bass)."""
    if not candidates:
        return None
    src_key = program_to_instrument_key(src.program, False)
    if src_key in ("bass", "acoustic_bass", "synth_bass", "contrabass"):
        for c in candidates:
            if program_to_instrument_key(c.program, False) in ("bass", "acoustic_bass", "synth_bass", "contrabass"):
                return c
        return max(candidates, key=lambda s: len(s.notes))

    by_key: Dict[str, List[StemTranscription]] = {}
    for c in candidates:
        ck = program_to_instrument_key(c.program, False)
        by_key.setdefault(ck, []).append(c)

    for target_key in _SCATTER_AFFINITY.get(src_key, ()):
        group = by_key.get(target_key)
        if group:
            return max(group, key=lambda s: len(s.notes))

    non_bass = [
        c for c in candidates
        if program_to_instrument_key(c.program, False) not in ("bass", "acoustic_bass", "synth_bass", "contrabass")
    ]
    pool = non_bass if non_bass else candidates
    return max(pool, key=lambda s: len(s.notes))


def consolidate_scattered_tracks(
    stems: List[StemTranscription],
    max_melodic_tracks: int = 14,
) -> List[StemTranscription]:
    """Polish harsh GM timbres and consolidate tiny scattered fragments without dropping genuine instruments."""
    if not stems:
        return []
    from .postprocess import NoteEvent, StemTranscription

    drum_stems: List[StemTranscription] = []
    raw_mel: List[StemTranscription] = []
    for st in stems:
        if not st.notes:
            continue
        if st.is_drum:
            drum_stems.append(
                StemTranscription(
                    name=st.name or "Drum Kit",
                    program=0,
                    channel=9,
                    notes=[NoteEvent(n.start, n.end, n.pitch, n.velocity) for n in st.notes],
                    pedals=[],
                    is_piano=False,
                    is_drum=True,
                )
            )
            continue

        prog = int(st.program)
        name = st.name
        # Pass 0: replace harsh 8-bit Square Lead (80), Tremolo Strings (44), noisy New Age Pad (88), Piccolo (72)
        if prog == 80:
            prog = 81
            name = "Synth Lead"
        elif prog == 88:
            prog = 89
            name = "Synth Pad"
        elif prog == 44:
            prog = 48
            name = "String Ensemble 1"
        elif prog == 72 and st.notes and (sum(n.pitch for n in st.notes) / float(len(st.notes))) <= 84.0:
            prog = 73
            name = "Flute"

        raw_mel.append(
            StemTranscription(
                name=name,
                program=prog,
                channel=st.channel,
                notes=[NoteEvent(n.start, n.end, n.pitch, n.velocity) for n in st.notes],
                pedals=list(st.pedals),
                is_piano=(prog <= 1),
                is_drum=False,
            )
        )

    if not raw_mel:
        return drum_stems

    # Pass 1: merge exact same-program stems after Pass 0 remapping
    by_prog: Dict[int, StemTranscription] = {}
    for st in raw_mel:
        if st.program not in by_prog:
            by_prog[st.program] = st
        else:
            tgt = by_prog[st.program]
            tgt.notes = _merge_notes_dedup(tgt.notes, st.notes)
            tgt.pedals.extend(st.pedals)
    mel_stems = list(by_prog.values())

    # Pass 2: intra-family merge for tiny duplicate sub-programs in the same family
    total_mel = sum(len(s.notes) for s in mel_stems)
    if total_mel > 0:
        fam_groups: Dict[str, List[StemTranscription]] = {}
        for st in mel_stems:
            fk = program_to_instrument_key(st.program, False)
            fam_groups.setdefault(fk, []).append(st)

        kept_pass2: List[StemTranscription] = []
        for group in fam_groups.values():
            if len(group) == 1:
                kept_pass2.append(group[0])
                continue
            group.sort(key=lambda s: len(s.notes), reverse=True)
            primary = group[0]
            for sec in group[1:]:
                if len(sec.notes) < 25 or (len(sec.notes) / float(total_mel)) < 0.04:
                    primary.notes = _merge_notes_dedup(primary.notes, sec.notes)
                    primary.pedals.extend(sec.pedals)
                else:
                    kept_pass2.append(sec)
            kept_pass2.append(primary)
        mel_stems = kept_pass2

    # Pass 3: fold tiny/scattered fragments cleanly into parent stem (protect genuine solo voices)
    total_mel = sum(len(s.notes) for s in mel_stems)
    if total_mel > 0 and len(mel_stems) > 1:
        largest_bass = max(
            (s for s in mel_stems if program_to_instrument_key(s.program, False) in ("bass", "acoustic_bass", "synth_bass", "contrabass")),
            key=lambda s: len(s.notes),
            default=None,
        )
        largest_keys = max(
            (s for s in mel_stems if program_to_instrument_key(s.program, False) in ("piano", "electric_piano", "harpsichord_clav")),
            key=lambda s: len(s.notes),
            default=None,
        )

        majors: List[StemTranscription] = []
        scatters: List[StemTranscription] = []
        for st in mel_stems:
            is_protected = (st is largest_bass) or (st is largest_keys)
            fk = program_to_instrument_key(st.program, False)
            span_sec = (max(n.end for n in st.notes) - min(n.start for n in st.notes)) if st.notes else 0.0
            is_real_solo = (
                fk in ("reeds", "woodwind_reeds", "winds", "ethnic_winds", "violin", "viola_cello", "trumpet", "vocals", "synth_lead", "electric_guitar", "clean_guitar", "world_plucked")
                and len(st.notes) >= 14
                and span_sec >= 5.0
            )
            frac = len(st.notes) / float(total_mel)
            if not is_protected and not is_real_solo and (len(st.notes) < 16 or frac < 0.015):
                scatters.append(st)
            else:
                majors.append(st)

        if majors:
            for sc in scatters:
                parent = _find_best_parent_stem(sc, majors)
                if parent is not None:
                    parent.notes = _merge_notes_dedup(parent.notes, sc.notes)
                    parent.pedals.extend(sc.pedals)
            mel_stems = majors

    # Pass 4: cap total melodic tracks cleanly at max_melodic_tracks
    cap = max(1, int(max_melodic_tracks))
    while len(mel_stems) > cap:
        protected = set()
        b_top = max(
            (s for s in mel_stems if program_to_instrument_key(s.program, False) in ("bass", "synth_bass")),
            key=lambda s: len(s.notes),
            default=None,
        )
        p_top = max(
            (s for s in mel_stems if program_to_instrument_key(s.program, False) in ("piano", "electric_piano")),
            key=lambda s: len(s.notes),
            default=None,
        )
        if b_top is not None:
            protected.add(id(b_top))
        if p_top is not None:
            protected.add(id(p_top))

        shrink_pool = [s for s in mel_stems if id(s) not in protected] or mel_stems
        smallest = min(shrink_pool, key=lambda s: len(s.notes))
        others = [s for s in mel_stems if s is not smallest]
        parent = _find_best_parent_stem(smallest, others)
        if parent is None:
            break
        parent.notes = _merge_notes_dedup(parent.notes, smallest.notes)
        parent.pedals.extend(smallest.pedals)
        mel_stems = others

    for st in mel_stems:
        st.notes.sort(key=lambda n: (n.start, n.pitch))

    result = mel_stems + drum_stems
    result.sort(key=lambda s: (1 if s.is_drum else 0, s.program))
    return result
