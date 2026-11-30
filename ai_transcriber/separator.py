"""Audio decoding via ffmpeg and 6-stem Transformer separation via Meta Demucs HTDemucs_6s on CUDA."""

from __future__ import annotations

import gc
import math
import os
import subprocess
import tempfile
from typing import Dict, Tuple

import numpy as np
import soundfile as sf


def decode_audio_ffmpeg(audio_path: str, target_sr: int = 44100) -> Tuple[np.ndarray, int]:
    """Decode any audio/video file via ffmpeg into float32 stereo (samples, 2) at target_sr."""
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Input audio file not found: {audio_path}")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        tmp_wav = tf.name
    try:
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            audio_path,
            "-vn",
            "-ar",
            str(target_sr),
            "-ac",
            "2",
            "-c:a",
            "pcm_f32le",
            tmp_wav,
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg decode failed: {proc.stderr.strip()}")
        data, sr = sf.read(tmp_wav, dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        elif data.shape[1] > 2:
            data = data[:, :2]
        return np.ascontiguousarray(data, dtype=np.float32), int(sr)
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)


def rms_dbfs(audio: np.ndarray) -> float:
    if audio.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    return 20.0 * math.log10(max(1e-6, rms))


def separate_stems_htdemucs_6s(
    audio_stereo: np.ndarray,
    sr: int,
    device: str = "cuda",
) -> Dict[str, Tuple[np.ndarray, int]]:
    """Separate stereo audio into 6 stems ('drums','bass','other','vocals','guitar','piano') on CUDA."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs_6s")
    model_sr = int(model.samplerate)
    if sr != model_sr:
        import scipy.signal as sps

        g = math.gcd(sr, model_sr)
        audio_rs = sps.resample_poly(audio_stereo, model_sr // g, sr // g, axis=0).astype(np.float32)
    else:
        audio_rs = audio_stereo

    use_dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    model.to(use_dev)
    model.eval()

    # Shape: (1, 2, samples)
    wav_t = torch.from_numpy(audio_rs.T).unsqueeze(0).to(use_dev)
    mean = wav_t.mean(dim=(1, 2), keepdim=True)
    std = wav_t.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
    wav_norm = (wav_t - mean) / std

    with torch.no_grad():
        sources = apply_model(
            model,
            wav_norm,
            device=use_dev,
            shifts=1,
            split=True,
            overlap=0.25,
            progress=False,
        )
    sources = sources * std.unsqueeze(1) + mean.unsqueeze(1)
    out_np = sources[0].cpu().numpy()  # (num_sources, 2, samples)

    result: Dict[str, Tuple[np.ndarray, int]] = {}
    for idx, name in enumerate(model.sources):
        stem_audio = np.ascontiguousarray(out_np[idx].T, dtype=np.float32)
        result[name] = (stem_audio, model_sr)

    # Free VRAM immediately before loading transcription models
    model.to("cpu")
    del model, sources, wav_t, wav_norm
    gc.collect()
    if use_dev == "cuda":
        torch.cuda.empty_cache()

    return result
