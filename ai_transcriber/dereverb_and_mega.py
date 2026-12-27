"""Neural De-Reverb & Low-VRAM 53-Stem Separation Helpers (Studio Mastering v5).

Must remain dependency-safe inside ``muscriptor_venv`` (uses only ``torch``,
``numpy``, ``scipy``, and ``bs_roformer``—never imports ``librosa`` or
``ai_transcriber.engines``).
"""
from __future__ import annotations

import gc
import math
import time
from contextlib import nullcontext
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


MEGA_53_GM_MAP: Dict[str, dict] = {
    # Vocals (filtered/gating per vocals_mode)
    "vocals": {"gm_program": 52, "role": "vocal", "is_vocal": True, "is_drum": False},
    "vocal": {"gm_program": 52, "role": "vocal", "is_vocal": True, "is_drum": False},
    "lead_vocals": {"gm_program": 52, "role": "vocal", "is_vocal": True, "is_drum": False},
    "lead_vocal": {"gm_program": 52, "role": "vocal", "is_vocal": True, "is_drum": False},
    "backing_vocals": {"gm_program": 53, "role": "vocal", "is_vocal": True, "is_drum": False},
    "back_vocal": {"gm_program": 53, "role": "vocal", "is_vocal": True, "is_drum": False},
    "choir": {"gm_program": 52, "role": "vocal", "is_vocal": True, "is_drum": False},
    # Drums & Percussion
    "drums": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "kick": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "snare": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "toms": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "hh": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "hihat": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "hi_hat": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "cymbals": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "ride": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "crash": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "percussion": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "congas": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "triangle": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "wind_chimes": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "shaker": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "tambourine": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "clap": {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True},
    "timpani": {"gm_program": 47, "role": "chromatic_percussion", "is_vocal": False, "is_drum": False},
    # Bass
    "bass": {"gm_program": 33, "role": "bass", "is_vocal": False, "is_drum": False},
    "electric_bass": {"gm_program": 33, "role": "bass", "is_vocal": False, "is_drum": False},
    "acoustic_bass": {"gm_program": 32, "role": "bass", "is_vocal": False, "is_drum": False},
    "synth_bass": {"gm_program": 38, "role": "bass", "is_vocal": False, "is_drum": False},
    "sub_bass": {"gm_program": 39, "role": "bass", "is_vocal": False, "is_drum": False},
    "contrabass": {"gm_program": 43, "role": "bass", "is_vocal": False, "is_drum": False},
    "double_bass": {"gm_program": 43, "role": "bass", "is_vocal": False, "is_drum": False},
    # Keyboards & Mallet
    "piano": {"gm_program": 0, "role": "piano", "is_vocal": False, "is_drum": False},
    "acoustic_piano": {"gm_program": 0, "role": "piano", "is_vocal": False, "is_drum": False},
    "grand_piano": {"gm_program": 0, "role": "piano", "is_vocal": False, "is_drum": False},
    "digital_piano": {"gm_program": 4, "role": "epiano", "is_vocal": False, "is_drum": False},
    "keys": {"gm_program": 4, "role": "epiano", "is_vocal": False, "is_drum": False},
    "electric_piano": {"gm_program": 4, "role": "epiano", "is_vocal": False, "is_drum": False},
    "rhodes": {"gm_program": 4, "role": "epiano", "is_vocal": False, "is_drum": False},
    "organ": {"gm_program": 16, "role": "organ", "is_vocal": False, "is_drum": False},
    "pipe_organ": {"gm_program": 19, "role": "organ", "is_vocal": False, "is_drum": False},
    "accordion": {"gm_program": 21, "role": "organ", "is_vocal": False, "is_drum": False},
    "harmonica": {"gm_program": 22, "role": "organ", "is_vocal": False, "is_drum": False},
    "harpsichord": {"gm_program": 6, "role": "piano", "is_vocal": False, "is_drum": False},
    "clavinet": {"gm_program": 7, "role": "epiano", "is_vocal": False, "is_drum": False},
    "celesta": {"gm_program": 8, "role": "mallet", "is_vocal": False, "is_drum": False},
    "glockenspiel": {"gm_program": 9, "role": "mallet", "is_vocal": False, "is_drum": False},
    "vibraphone": {"gm_program": 11, "role": "mallet", "is_vocal": False, "is_drum": False},
    "marimba": {"gm_program": 12, "role": "mallet", "is_vocal": False, "is_drum": False},
    "xylophone": {"gm_program": 13, "role": "mallet", "is_vocal": False, "is_drum": False},
    "bells": {"gm_program": 14, "role": "mallet", "is_vocal": False, "is_drum": False},
    # Guitars & Plucked Strings
    "guitar": {"gm_program": 25, "role": "guitar", "is_vocal": False, "is_drum": False},
    "acoustic_guitar": {"gm_program": 25, "role": "guitar", "is_vocal": False, "is_drum": False},
    "nylon_guitar": {"gm_program": 24, "role": "guitar", "is_vocal": False, "is_drum": False},
    "steel_guitar": {"gm_program": 25, "role": "guitar", "is_vocal": False, "is_drum": False},
    "dobro": {"gm_program": 25, "role": "guitar", "is_vocal": False, "is_drum": False},
    "electric_guitar": {"gm_program": 27, "role": "guitar", "is_vocal": False, "is_drum": False},
    "clean_guitar": {"gm_program": 27, "role": "guitar", "is_vocal": False, "is_drum": False},
    "distorted_guitar": {"gm_program": 30, "role": "guitar", "is_vocal": False, "is_drum": False},
    "overdriven_guitar": {"gm_program": 29, "role": "guitar", "is_vocal": False, "is_drum": False},
    "harp": {"gm_program": 46, "role": "harp", "is_vocal": False, "is_drum": False},
    "sitar": {"gm_program": 104, "role": "plucked", "is_vocal": False, "is_drum": False},
    "banjo": {"gm_program": 105, "role": "plucked", "is_vocal": False, "is_drum": False},
    "mandolin": {"gm_program": 24, "role": "guitar", "is_vocal": False, "is_drum": False},
    "ukulele": {"gm_program": 24, "role": "guitar", "is_vocal": False, "is_drum": False},
    # Orchestral Strings
    "strings": {"gm_program": 48, "role": "strings", "is_vocal": False, "is_drum": False},
    "bowed_strings": {"gm_program": 48, "role": "strings", "is_vocal": False, "is_drum": False},
    "string_ensemble": {"gm_program": 48, "role": "strings", "is_vocal": False, "is_drum": False},
    "violin": {"gm_program": 40, "role": "strings_solo", "is_vocal": False, "is_drum": False},
    "viola": {"gm_program": 41, "role": "strings_solo", "is_vocal": False, "is_drum": False},
    "cello": {"gm_program": 42, "role": "strings_low", "is_vocal": False, "is_drum": False},
    "synth_strings": {"gm_program": 50, "role": "strings", "is_vocal": False, "is_drum": False},
    # Brass
    "brass": {"gm_program": 61, "role": "brass", "is_vocal": False, "is_drum": False},
    "trumpet": {"gm_program": 56, "role": "brass_lead", "is_vocal": False, "is_drum": False},
    "trombone": {"gm_program": 57, "role": "brass", "is_vocal": False, "is_drum": False},
    "tuba": {"gm_program": 58, "role": "brass_low", "is_vocal": False, "is_drum": False},
    "french_horn": {"gm_program": 60, "role": "brass", "is_vocal": False, "is_drum": False},
    "horn": {"gm_program": 60, "role": "brass", "is_vocal": False, "is_drum": False},
    # Reed & Woodwinds
    "sax": {"gm_program": 65, "role": "sax", "is_vocal": False, "is_drum": False},
    "saxophone": {"gm_program": 65, "role": "sax", "is_vocal": False, "is_drum": False},
    "soprano_sax": {"gm_program": 64, "role": "sax", "is_vocal": False, "is_drum": False},
    "alto_sax": {"gm_program": 65, "role": "sax", "is_vocal": False, "is_drum": False},
    "tenor_sax": {"gm_program": 66, "role": "sax", "is_vocal": False, "is_drum": False},
    "baritone_sax": {"gm_program": 67, "role": "sax", "is_vocal": False, "is_drum": False},
    "oboe": {"gm_program": 68, "role": "woodwind", "is_vocal": False, "is_drum": False},
    "english_horn": {"gm_program": 69, "role": "woodwind", "is_vocal": False, "is_drum": False},
    "bassoon": {"gm_program": 70, "role": "woodwind", "is_vocal": False, "is_drum": False},
    "clarinet": {"gm_program": 71, "role": "woodwind", "is_vocal": False, "is_drum": False},
    "flute": {"gm_program": 73, "role": "woodwind", "is_vocal": False, "is_drum": False},
    "wind": {"gm_program": 73, "role": "woodwind", "is_vocal": False, "is_drum": False},
    "woodwind": {"gm_program": 73, "role": "woodwind", "is_vocal": False, "is_drum": False},
    "piccolo": {"gm_program": 72, "role": "woodwind", "is_vocal": False, "is_drum": False},
    "recorder": {"gm_program": 74, "role": "woodwind", "is_vocal": False, "is_drum": False},
    "pan_flute": {"gm_program": 75, "role": "woodwind", "is_vocal": False, "is_drum": False},
    # Synths & Misc
    "synth": {"gm_program": 81, "role": "synth", "is_vocal": False, "is_drum": False},
    "synth_lead": {"gm_program": 81, "role": "synth", "is_vocal": False, "is_drum": False},
    "synth_pad": {"gm_program": 89, "role": "pad", "is_vocal": False, "is_drum": False},
    "pad": {"gm_program": 89, "role": "pad", "is_vocal": False, "is_drum": False},
    "lead": {"gm_program": 80, "role": "synth", "is_vocal": False, "is_drum": False},
    "sfx": {"gm_program": 122, "role": "sfx", "is_vocal": False, "is_drum": False, "skip": True},
    "noise": {"gm_program": 122, "role": "sfx", "is_vocal": False, "is_drum": False, "skip": True},
    "other": {"gm_program": 89, "role": "other", "is_vocal": False, "is_drum": False},
}


def map_mega53_stem_to_gm(stem_name: str) -> dict:
    """Map an arbitrary MVSep 53-stem name cleanly to GM program & role."""
    norm = str(stem_name or "").strip().lower().replace("-", "_").replace(" ", "_")
    if norm in MEGA_53_GM_MAP:
        return dict(MEGA_53_GM_MAP[norm])

    # Tokenized + substring fallback for arbitrary ZFTurbo label spellings
    tokens = {tok for tok in norm.split("_") if tok}
    kw_rules: List[Tuple[Tuple[str, ...], Tuple[str, ...], dict]] = [
        # (exact_tokens, safe_substrings, meta)
        (("kick", "snare", "tom", "toms", "hihat", "cymbal", "cymbals", "ride", "crash", "drum", "drums", "clap", "shaker", "tambourine", "perc", "percussion"),
         ("hi_hat", "cymbal", "percussion", "tambourine", "shaker"),
         {"gm_program": 0, "role": "drums", "is_vocal": False, "is_drum": True}),
        (("vocal", "vocals", "voice", "singing", "choir", "rap", "acapella"),
         ("vocal", "choir", "acapella"),
         {"gm_program": 52, "role": "vocal", "is_vocal": True, "is_drum": False}),
        (("synth_bass", "sub_bass", "808"),
         ("synth_bass", "sub_bass"),
         {"gm_program": 38, "role": "bass", "is_vocal": False, "is_drum": False}),
        (("contrabass", "double_bass", "upright_bass"),
         ("contrabass", "double_bass", "upright_bass"),
         {"gm_program": 43, "role": "bass", "is_vocal": False, "is_drum": False}),
        (("bass",),
         ("electric_bass", "acoustic_bass", "fretless_bass"),
         {"gm_program": 33, "role": "bass", "is_vocal": False, "is_drum": False}),
        (("distort", "overdrive", "overdriven"),
         ("distort", "overdriv", "metal_guitar", "rock_guitar"),
         {"gm_program": 30, "role": "guitar", "is_vocal": False, "is_drum": False}),
        (("clean",),
         ("electric_guitar", "clean_guitar", "jazz_guitar"),
         {"gm_program": 27, "role": "guitar", "is_vocal": False, "is_drum": False}),
        (("guitar", "nylon", "steel"),
         ("guitar",),
         {"gm_program": 25, "role": "guitar", "is_vocal": False, "is_drum": False}),
        (("epiano", "rhodes", "wurlitzer"),
         ("electric_piano", "rhodes", "wurlitzer", "epiano"),
         {"gm_program": 4, "role": "epiano", "is_vocal": False, "is_drum": False}),
        (("piano", "grand"),
         ("piano",),
         {"gm_program": 0, "role": "piano", "is_vocal": False, "is_drum": False}),
        (("organ", "hammond"),
         ("organ", "hammond"),
         {"gm_program": 16, "role": "organ", "is_vocal": False, "is_drum": False}),
        (("accordion", "concertina", "bandoneon"),
         ("accordion",),
         {"gm_program": 21, "role": "organ", "is_vocal": False, "is_drum": False}),
        (("harmonica",),
         ("harmonica",),
         {"gm_program": 22, "role": "organ", "is_vocal": False, "is_drum": False}),
        (("harpsichord",),
         ("harpsichord",),
         {"gm_program": 6, "role": "piano", "is_vocal": False, "is_drum": False}),
        (("violin", "fiddle"),
         ("violin", "fiddle"),
         {"gm_program": 40, "role": "strings_solo", "is_vocal": False, "is_drum": False}),
        (("viola",),
         ("viola",),
         {"gm_program": 41, "role": "strings_solo", "is_vocal": False, "is_drum": False}),
        (("cello",),
         ("cello",),
         {"gm_program": 42, "role": "strings_low", "is_vocal": False, "is_drum": False}),
        (("strings", "string", "orchestra"),
         ("string_ensemble", "synth_strings"),
         {"gm_program": 48, "role": "strings", "is_vocal": False, "is_drum": False}),
        (("harp",),
         ("harp",),
         {"gm_program": 46, "role": "harp", "is_vocal": False, "is_drum": False}),
        (("trumpet", "cornet", "flugel", "flugelhorn"),
         ("trumpet",),
         {"gm_program": 56, "role": "brass_lead", "is_vocal": False, "is_drum": False}),
        (("trombone",),
         ("trombone",),
         {"gm_program": 57, "role": "brass", "is_vocal": False, "is_drum": False}),
        (("tuba", "sousaphone"),
         ("tuba",),
         {"gm_program": 58, "role": "brass_low", "is_vocal": False, "is_drum": False}),
        (("horn", "horns"),
         ("french_horn",),
         {"gm_program": 60, "role": "brass", "is_vocal": False, "is_drum": False}),
        (("brass",),
         ("brass",),
         {"gm_program": 61, "role": "brass", "is_vocal": False, "is_drum": False}),
        (("tenor_sax",),
         ("tenor_sax",),
         {"gm_program": 66, "role": "sax", "is_vocal": False, "is_drum": False}),
        (("baritone_sax", "bari_sax"),
         ("baritone_sax", "bari_sax"),
         {"gm_program": 67, "role": "sax", "is_vocal": False, "is_drum": False}),
        (("sax", "saxophone"),
         ("saxophone", "sax"),
         {"gm_program": 65, "role": "sax", "is_vocal": False, "is_drum": False}),
        (("flute", "piccolo"),
         ("flute", "piccolo"),
         {"gm_program": 73, "role": "woodwind", "is_vocal": False, "is_drum": False}),
        (("clarinet",),
         ("clarinet",),
         {"gm_program": 71, "role": "woodwind", "is_vocal": False, "is_drum": False}),
        (("oboe",),
         ("oboe",),
         {"gm_program": 68, "role": "woodwind", "is_vocal": False, "is_drum": False}),
        (("bassoon",),
         ("bassoon",),
         {"gm_program": 70, "role": "woodwind", "is_vocal": False, "is_drum": False}),
        (("vibraphone", "marimba", "xylophone", "glockenspiel", "celesta"),
         ("vibraphone", "marimba", "xylophone", "glock", "celesta"),
         {"gm_program": 11, "role": "mallet", "is_vocal": False, "is_drum": False}),
        (("pad", "ambient", "atmos"),
         ("synth_pad",),
         {"gm_program": 89, "role": "pad", "is_vocal": False, "is_drum": False}),
        (("synth", "arp", "lead", "pluck"),
         ("synth",),
         {"gm_program": 81, "role": "synth", "is_vocal": False, "is_drum": False}),
        (("sfx", "fx", "noise", "applause", "crowd"),
         ("applause", "crowd"),
         {"gm_program": 122, "role": "sfx", "is_vocal": False, "is_drum": False, "skip": True}),
    ]
    for exact_toks, sub_kws, meta in kw_rules:
        if any(t in tokens for t in exact_toks) or any(kw in norm for kw in sub_kws):
            return dict(meta)
    return {"gm_program": 89, "role": "other", "is_vocal": False, "is_drum": False}


def _resample_stereo_poly(audio_2xN: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample ``(2, N)`` or ``(N,)`` audio cleanly using ``scipy.signal.resample_poly``."""
    arr = np.asarray(audio_2xN, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    if int(src_sr) == int(dst_sr) or arr.shape[1] == 0:
        return arr
    from scipy.signal import resample_poly

    g = math.gcd(int(src_sr), int(dst_sr))
    up = int(dst_sr) // g
    down = int(src_sr) // g
    ch0 = resample_poly(arr[0], up, down).astype(np.float32)
    ch1 = resample_poly(arr[1], up, down).astype(np.float32)
    return np.stack([ch0, ch1], axis=0)


def _demix_track_cpu_accum(
    config,
    model,
    mix_2xN: np.ndarray,
    device: str,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict[str, np.ndarray]:
    """Chunked BS-RoFormer inference keeping accumulation buffers on CPU float32.

    Upstream ``bs_roformer.utils.demix_track`` allocates ``(num_stems, 2, L)``
    for both ``result`` and ``counter`` directly on CUDA, which causes VRAM
    OOM for high stem counts (e.g. 53 stems) on 8 GB GPUs. This keeps only a
    single chunk ``(1, 2, C)`` on GPU per iteration.
    """
    import torch
    import torch.nn as nn
    from bs_roformer.utils import get_windowing_array

    arr = np.asarray(mix_2xN, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.shape[0] != 2 and arr.shape[1] == 2:
        arr = arr.T
    if arr.shape[0] == 1:
        arr = np.concatenate([arr, arr], axis=0)
    orig_len = arr.shape[1]
    if orig_len == 0:
        names = (
            [config.training.target_instrument]
            if getattr(config.training, "target_instrument", None) is not None
            else list(config.training.instruments)
        )
        return {k: np.zeros((2, 0), dtype=np.float32) for k in names}

    if hasattr(config, "inference") and hasattr(config.inference, "chunk_size"):
        C = int(config.inference.chunk_size)
    elif hasattr(config, "audio") and hasattr(config.audio, "chunk_size"):
        C = int(config.audio.chunk_size)
    else:
        C = 588800
    N = int(getattr(getattr(config, "inference", None), "num_overlap", 2) or 2)
    step = max(1, C // max(1, N))
    fade_size = max(1, C // 10)
    border = max(0, C - step)

    mix_cpu = torch.from_numpy(np.ascontiguousarray(arr))
    padded_borders = mix_cpu.shape[1] > 2 * border and border > 0
    if padded_borders:
        mix_cpu = nn.functional.pad(mix_cpu, (border, border), mode="reflect")

    window_cpu = get_windowing_array(C, fade_size, torch.device("cpu")).float()
    target_inst = getattr(config.training, "target_instrument", None)
    if target_inst is not None:
        names = [str(target_inst)]
    else:
        names = [str(s) for s in config.training.instruments]
    num_stems = len(names)

    total_length = int(mix_cpu.shape[1])
    result = torch.zeros((num_stems, 2, total_length), dtype=torch.float32)
    counter = torch.zeros((1, 2, total_length), dtype=torch.float32)

    dev_obj = torch.device(device)
    use_cuda = dev_obj.type == "cuda"
    autocast_ctx = torch.autocast(device_type="cuda") if use_cuda else nullcontext()

    total_chunks = max(1, (total_length + step - 1) // step)
    chunk_idx = 0
    i = 0

    with torch.no_grad():
        while i < total_length:
            part = mix_cpu[:, i : i + C]
            length = int(part.shape[-1])
            if length < C:
                if length > C // 2 + 1:
                    part = nn.functional.pad(part, (0, C - length), mode="reflect")
                else:
                    part = nn.functional.pad(part, (0, C - length, 0, 0), mode="constant", value=0.0)

            part_dev = part.unsqueeze(0).to(dev_obj, non_blocking=False)
            with autocast_ctx:
                pred = model(part_dev)[0]
            if pred.ndim == 2:
                # Single-stem models sometimes omit the stem dimension
                pred = pred.unsqueeze(0)
            pred_cpu = pred[..., :length].detach().float().cpu()
            del part_dev, pred

            win = window_cpu.clone()
            if i == 0:
                win[:fade_size] = 1.0
            elif i + C >= total_length:
                win[-fade_size:] = 1.0
            win_slice = win[..., :length].unsqueeze(0)

            result[..., i : i + length] += pred_cpu * win_slice
            counter[..., i : i + length] += win_slice

            chunk_idx += 1
            if progress_cb is not None:
                try:
                    progress_cb(chunk_idx, total_chunks)
                except Exception:
                    pass
            i += step

    counter_safe = torch.clamp(counter, min=1e-8)
    est = (result / counter_safe).numpy()
    np.nan_to_num(est, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if padded_borders:
        est = est[..., border:-border]
    if est.shape[-1] > orig_len:
        est = est[..., :orig_len]

    if use_cuda:
        torch.cuda.empty_cache()

    return {k: np.ascontiguousarray(est[idx], dtype=np.float32) for idx, k in enumerate(names)}


def estimate_reverb_ratio(audio_2xN: np.ndarray, sr: int = 44100) -> float:
    """Fast heuristic score in ``[0, 1]`` estimating diffuse reverb/sustain tail ratio.

    Scores above ``~0.35`` typically indicate wet hall/chamber reverb where
    neural de-reverb materially sharpens note onsets/offsets. Dry direct-line
    studio stems or synthetic signals usually score ``0.05..0.28``.
    """
    arr = np.asarray(audio_2xN, dtype=np.float32)
    if arr.ndim == 2:
        mono = 0.5 * (arr[0] + arr[1]) if arr.shape[0] <= 2 else np.mean(arr, axis=1)
    else:
        mono = arr
    if mono.size < int(sr * 0.5):
        return 0.0

    # Sample up to 30 s around the energetic center to stay fast (<15 ms)
    max_samples = int(sr * 30)
    if mono.size > max_samples:
        mid = mono.size // 2
        half = max_samples // 2
        mono = mono[mid - half : mid + half]

    peak = float(np.max(np.abs(mono)))
    if peak < 1e-6:
        return 0.0

    hop = max(1, int(sr * 0.01))
    win = max(2, int(sr * 0.025))
    n_frames = (mono.size - win) // hop
    if n_frames < 12:
        return 0.0

    # Strided RMS envelope
    idx = np.arange(win)[None, :] + np.arange(n_frames)[:, None] * hop
    frames = mono[idx]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    rms_norm = rms / (float(np.max(rms)) + 1e-12)

    # Metric 1: sustained low-to-mid floor ratio (wet tail fills silent gaps)
    p15 = float(np.percentile(rms_norm, 15))
    p85 = float(np.percentile(rms_norm, 85)) + 1e-6
    floor_ratio = min(1.0, p15 / p85)

    # Metric 2: post-transient decay smoothness (slow release vs sharp drop)
    diff = np.diff(rms_norm)
    neg_drops = diff[diff < -0.005]
    if neg_drops.size >= 4:
        median_drop = float(np.median(-neg_drops))
        # Sharp dry staccato drops ~0.08..0.25/10ms; reverbed tails drop ~0.01..0.04/10ms
        tail_slowness = float(np.clip(1.0 - (median_drop / 0.12), 0.0, 1.0))
    else:
        tail_slowness = 0.0

    # Metric 3: stereo decorrelation (wide diffuse reverb lowers L/R correlation)
    decorr = 0.0
    if arr.ndim == 2 and arr.shape[0] >= 2 and arr.shape[1] >= int(sr * 0.5):
        l_seg = arr[0, : min(arr.shape[1], max_samples)]
        r_seg = arr[1, : min(arr.shape[1], max_samples)]
        denom = float(np.linalg.norm(l_seg) * np.linalg.norm(r_seg)) + 1e-8
        corr = float(np.dot(l_seg, r_seg) / denom)
        decorr = float(np.clip((0.92 - corr) / 0.45, 0.0, 1.0))

    score = 0.45 * floor_ratio + 0.35 * tail_slowness + 0.20 * decorr
    return float(np.clip(score, 0.0, 1.0))


def dereverb_audio_bs_roformer(
    mix_2xN: np.ndarray,
    sr: int = 44100,
    device: str = "auto",
    mode: str = "auto",
    ratio_threshold: float = 0.42,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[np.ndarray, dict]:
    """Run neural De-Reverb (``anvuew`` BS-RoFormer SDR 22.5050) before separation.

    Args:
        mix_2xN: Stereo array ``(2, N)`` or mono array ``(N,)``.
        sr: Sample rate of ``mix_2xN``.
        device: ``'auto'``, ``'cuda'``, or ``'cpu'``.
        mode: ``'auto'`` (score-gated), ``'on'`` (always), or ``'off'`` (skip).
        ratio_threshold: Auto trigger threshold for :func:`estimate_reverb_ratio`.

    Returns:
        ``(dry_audio_2xN, metadata_dict)``.
    """
    arr = np.asarray(mix_2xN, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.shape[0] != 2 and arr.shape[1] == 2:
        arr = arr.T

    mode_norm = str(mode or "auto").strip().lower()
    reverb_score = estimate_reverb_ratio(arr, sr=sr)
    if mode_norm == "off":
        return arr, {"applied": False, "reason": "off", "reverb_score": round(reverb_score, 3)}
    if mode_norm == "auto" and reverb_score < ratio_threshold:
        return arr, {
            "applied": False,
            "reason": "below_threshold",
            "reverb_score": round(reverb_score, 3),
        }

    import torch
    from bs_roformer import BSRoformerSession

    if device == "auto":
        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev_str = device

    mix_44k = _resample_stereo_poly(arr, sr, 44100) if int(sr) != 44100 else arr
    t0 = time.time()
    session = BSRoformerSession(
        model_name="roformer-model-bs-roformer-dereverb-by-anvuew-sdr-22-5050",
        device=dev_str,
        progress=False,
    )
    dry_44k = mix_44k
    used_key = "original"
    try:
        session.load()
        stems = _demix_track_cpu_accum(
            session._config,
            session._model,
            mix_44k,
            str(session.device),
            progress_cb=progress_cb,
        )
        lower_map = {k.lower(): k for k in stems}
        if "noreverb" in lower_map:
            used_key = lower_map["noreverb"]
            dry_44k = stems[used_key]
        elif "dry" in lower_map:
            used_key = lower_map["dry"]
            dry_44k = stems[used_key]
        elif "reverb" in lower_map and len(stems) == 1:
            used_key = f"complement({lower_map['reverb']})"
            dry_44k = (mix_44k - stems[lower_map["reverb"]]).astype(np.float32)
        else:
            for k, v in stems.items():
                if "reverb" not in k.lower() or "no" in k.lower():
                    used_key = k
                    dry_44k = v
                    break
            else:
                first_k = next(iter(stems))
                used_key = f"complement({first_k})"
                dry_44k = (mix_44k - stems[first_k]).astype(np.float32)
    finally:
        try:
            session.close()
        except Exception:
            pass
        del session
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = _resample_stereo_poly(dry_44k, 44100, int(sr)) if int(sr) != 44100 else dry_44k
    if out.shape[1] != arr.shape[1]:
        if out.shape[1] > arr.shape[1]:
            out = out[:, : arr.shape[1]]
        else:
            out = np.pad(out, ((0, 0), (0, arr.shape[1] - out.shape[1])))
    np.nan_to_num(out, copy=False, nan=0.0)
    # Retain a 15% dry-mix floor so sustained pads/strings aren't amputated while wet tails drop sharply
    out = np.clip(0.85 * out + 0.15 * arr, -1.0, 1.0).astype(np.float32)
    elapsed = round(time.time() - t0, 2)
    return out, {
        "applied": True,
        "reason": mode_norm,
        "reverb_score": round(reverb_score, 3),
        "target_key": used_key,
        "elapsed_s": elapsed,
    }


def separate_53stems_low_vram(
    audio_2xN: np.ndarray,
    sr: int = 44100,
    device: str = "auto",
    min_active_db: float = -48.0,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[List[dict], dict]:
    """Sub-separate complex audio with ZFTurbo MVSep Mega 53-Stem BS-RoFormer.

    Uses CPU float32 accumulation so 53 stereo stems do not OOM an 8 GB GPU.
    """
    import torch
    from bs_roformer import BSRoformerSession

    arr = np.asarray(audio_2xN, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.shape[0] != 2 and arr.shape[1] == 2:
        arr = arr.T

    if device == "auto":
        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev_str = device

    mix_44k = _resample_stereo_poly(arr, sr, 44100) if int(sr) != 44100 else arr
    t0 = time.time()
    session = BSRoformerSession(
        model_name="roformer-model-bs-roformer-mvsep-mega-53-stems",
        device=dev_str,
        progress=False,
    )
    active_stems: List[dict] = []
    total_stems = 0
    try:
        session.load()
        raw_stems = _demix_track_cpu_accum(
            session._config,
            session._model,
            mix_44k,
            str(session.device),
            progress_cb=progress_cb,
        )
        total_stems = len(raw_stems)
        for name, stem_44k in raw_stems.items():
            rms = float(np.sqrt(np.mean(stem_44k * stem_44k) + 1e-12))
            rms_db = 20.0 * math.log10(max(rms, 1e-8))
            if rms_db < min_active_db:
                continue
            meta = map_mega53_stem_to_gm(name)
            if meta.get("skip"):
                continue
            stem_out = _resample_stereo_poly(stem_44k, 44100, int(sr)) if int(sr) != 44100 else stem_44k
            if stem_out.shape[1] > arr.shape[1]:
                stem_out = stem_out[:, : arr.shape[1]]
            elif stem_out.shape[1] < arr.shape[1]:
                stem_out = np.pad(stem_out, ((0, 0), (0, arr.shape[1] - stem_out.shape[1])))
            active_stems.append(
                {
                    "stem_name": str(name),
                    "audio_stereo": np.ascontiguousarray(stem_out, dtype=np.float32),
                    "rms_db": round(rms_db, 2),
                    "gm_program": int(meta["gm_program"]),
                    "role": str(meta["role"]),
                    "is_drum": bool(meta.get("is_drum", False)),
                    "is_vocal": bool(meta.get("is_vocal", False)),
                }
            )
        del raw_stems
    finally:
        try:
            session.close()
        except Exception:
            pass
        del session
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed = round(time.time() - t0, 2)
    return active_stems, {
        "total_stems": total_stems,
        "active_stems": len(active_stems),
        "min_active_db": float(min_active_db),
        "elapsed_s": elapsed,
    }
