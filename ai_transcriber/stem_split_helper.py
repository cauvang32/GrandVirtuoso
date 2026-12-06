"""Lightweight 6-stem HTDemucs_6s helper executed under ai_venv for MuScriptor 1.3B."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import scipy.signal as sps
import soundfile as sf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ai_transcriber.separator import decode_audio_ffmpeg, rms_dbfs, separate_stems_htdemucs_6s  # noqa: E402


TARGET_SR = 16000
CHUNK_SAMPLES = TARGET_SR * 5


def _to_mono_16k(audio_stereo: np.ndarray, src_sr: int) -> np.ndarray:
    mono = audio_stereo.mean(axis=1).astype(np.float32) if audio_stereo.ndim > 1 else audio_stereo.astype(np.float32)
    if src_sr != TARGET_SR:
        g = math.gcd(int(src_sr), TARGET_SR)
        mono = sps.resample_poly(mono, TARGET_SR // g, int(src_sr) // g).astype(np.float32)
    return np.clip(mono, -1.0, 1.0)


def _chunk_rms_list(mono: np.ndarray, num_chunks: int) -> List[float]:
    out: List[float] = []
    for k in range(num_chunks):
        seg = mono[k * CHUNK_SAMPLES : (k + 1) * CHUNK_SAMPLES]
        out.append(round(rms_dbfs(seg), 2))
    return out


def split_to_directory(input_audio: str, out_dir: str, device: str = "auto") -> dict:
    """Separate input_audio into 6 16 kHz mono stems and write manifest.json."""
    os.makedirs(out_dir, exist_ok=True)
    wav, sr = decode_audio_ffmpeg(input_audio, target_sr=44100)
    mix_16k = _to_mono_16k(wav, sr)
    duration_sec = float(mix_16k.shape[0]) / float(TARGET_SR)
    num_chunks = max(1, int(math.ceil(mix_16k.shape[0] / float(CHUNK_SAMPLES))))

    mix_path = os.path.join(out_dir, "mix_16k.wav")
    sf.write(mix_path, mix_16k, TARGET_SR, subtype="PCM_16")
    mix_chunk_rms = _chunk_rms_list(mix_16k, num_chunks)

    stems = separate_stems_htdemucs_6s(wav, sr, device=device, shifts=1)
    stems_meta: Dict[str, dict] = {}
    for name, (stem_audio, stem_sr) in stems.items():
        mono_16k = _to_mono_16k(stem_audio, stem_sr)
        if mono_16k.shape[0] < mix_16k.shape[0]:
            mono_16k = np.pad(mono_16k, (0, mix_16k.shape[0] - mono_16k.shape[0]))
        else:
            mono_16k = mono_16k[: mix_16k.shape[0]]
        stem_path = os.path.join(out_dir, f"{name}.wav")
        sf.write(stem_path, mono_16k, TARGET_SR, subtype="PCM_16")
        stems_meta[name] = {
            "path": stem_path,
            "rms_dbfs": round(rms_dbfs(mono_16k), 2),
            "chunk_rms": _chunk_rms_list(mono_16k, num_chunks),
        }

    manifest = {
        "duration_sec": round(duration_sec, 3),
        "sr": TARGET_SR,
        "num_chunks": num_chunks,
        "mix_path": mix_path,
        "mix_chunk_rms": mix_chunk_rms,
        "stems": stems_meta,
    }
    Path(os.path.join(out_dir, "manifest.json")).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Separate audio into 6 16kHz WAV stems via HTDemucs_6s")
    parser.add_argument("input_audio")
    parser.add_argument("out_dir")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    split_to_directory(args.input_audio, args.out_dir, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
