"""Audio decoding via ffmpeg and 6-stem Transformer separation via Meta Demucs HTDemucs_6s on CUDA."""

from __future__ import annotations

import gc
import math
import os
import subprocess
import tempfile
from typing import Dict, Optional, Tuple

import numpy as np
import soundfile as sf

from .gpu_info import clear_accelerator_cache, resolve_compute_profile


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


def _separate_demucs_model(
    model_name: str,
    audio_stereo: np.ndarray,
    sr: int,
    device: str = "auto",
    shifts: Optional[int] = None,
) -> Dict[str, Tuple[np.ndarray, int]]:
    """Shared Demucs separation runner across GPU / Integrated GPU / CPU profiles."""
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    profile = resolve_compute_profile(device)
    n_shifts = int(profile["demucs_shifts"]) if shifts is None else int(shifts)
    use_dev = profile["torch_device"]

    try:
        model = get_model(model_name)
    except Exception:
        if model_name == "htdemucs_ft":
            model = get_model("htdemucs")
        else:
            raise

    model_sr = int(model.samplerate)
    if sr != model_sr:
        import scipy.signal as sps

        g = math.gcd(sr, model_sr)
        audio_rs = sps.resample_poly(audio_stereo, model_sr // g, sr // g, axis=0).astype(np.float32)
    else:
        audio_rs = audio_stereo

    model.eval()
    wav_cpu = torch.from_numpy(audio_rs.T).unsqueeze(0)

    def _run_on(dev) -> torch.Tensor:
        model.to(dev)
        wav_t = wav_cpu.to(dev)
        mean = wav_t.mean(dim=(1, 2), keepdim=True)
        std = wav_t.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        wav_norm = (wav_t - mean) / std
        with torch.no_grad():
            sources = apply_model(
                model,
                wav_norm,
                device=dev,
                shifts=n_shifts,
                split=True,
                overlap=0.25,
                progress=False,
            )
        return (sources * std.unsqueeze(1) + mean.unsqueeze(1))[0].cpu()

    try:
        out_t = _run_on(use_dev)
    except Exception:
        if use_dev != "cpu":
            model.to("cpu")
            clear_accelerator_cache(profile["backend"])
            out_t = _run_on("cpu")
        else:
            raise

    out_np = out_t.numpy()  # (num_sources, 2, samples)

    result: Dict[str, Tuple[np.ndarray, int]] = {}
    for idx, name in enumerate(model.sources):
        stem_audio = np.ascontiguousarray(out_np[idx].T, dtype=np.float32)
        result[name] = (stem_audio, model_sr)

    # Free accelerator VRAM immediately before loading transcription models
    model.to("cpu")
    del model, out_t, wav_cpu
    clear_accelerator_cache(profile["backend"])

    return result


def separate_stems_htdemucs_ft(
    audio_stereo: np.ndarray,
    sr: int,
    device: str = "auto",
    shifts: Optional[int] = None,
) -> Dict[str, Tuple[np.ndarray, int]]:
    """Separate stereo audio into 4 clean stems ('drums','bass','other','vocals') via fine-tuned HTDemucs_ft."""
    return _separate_demucs_model("htdemucs_ft", audio_stereo, sr, device=device, shifts=shifts)


def separate_stems_htdemucs_6s(
    audio_stereo: np.ndarray,
    sr: int,
    device: str = "auto",
    shifts: Optional[int] = None,
) -> Dict[str, Tuple[np.ndarray, int]]:
    """Separate stereo audio into 6 stems ('drums','bass','other','vocals','guitar','piano') on GPU/iGPU/CPU."""
    return _separate_demucs_model("htdemucs_6s", audio_stereo, sr, device=device, shifts=shifts)
