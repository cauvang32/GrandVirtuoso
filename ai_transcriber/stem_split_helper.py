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

from ai_transcriber.separator import (  # noqa: E402
    decode_audio_ffmpeg,
    rms_dbfs,
    separate_stems_htdemucs_6s,
    separate_stems_htdemucs_ft,
)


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


def split_to_directory(
    input_audio: str,
    out_dir: str,
    device: str = "auto",
    mode: str = "vocal-clean",
) -> dict:
    """Separate audio either into a clean vocal-removed instrumental (ft) or 6 isolated stems."""
    os.makedirs(out_dir, exist_ok=True)
    wav, sr = decode_audio_ffmpeg(input_audio, target_sr=44100)
    mix_16k = _to_mono_16k(wav, sr)
    duration_sec = float(mix_16k.shape[0]) / float(TARGET_SR)
    num_chunks = max(1, int(math.ceil(mix_16k.shape[0] / float(CHUNK_SAMPLES))))

    mix_path = os.path.join(out_dir, "mix_16k.wav")
    sf.write(mix_path, mix_16k, TARGET_SR, subtype="PCM_16")
    mix_chunk_rms = _chunk_rms_list(mix_16k, num_chunks)
    mix_rms = round(rms_dbfs(mix_16k), 2)

    if mode == "vocal-clean":
        stems = separate_stems_htdemucs_ft(wav, sr, device=device, shifts=1)
        inst_parts = [stems[k][0] for k in ("drums", "bass", "other") if k in stems]
        if inst_parts:
            min_len = min(p.shape[0] for p in inst_parts)
            inst_stereo = sum(p[:min_len] for p in inst_parts)
            inst_sr = stems["drums"][1] if "drums" in stems else sr
            inst_16k = _to_mono_16k(inst_stereo, inst_sr)
        else:
            inst_16k = mix_16k
        if inst_16k.shape[0] < mix_16k.shape[0]:
            inst_16k = np.pad(inst_16k, (0, mix_16k.shape[0] - inst_16k.shape[0]))
        else:
            inst_16k = inst_16k[: mix_16k.shape[0]]

        inst_path = os.path.join(out_dir, "instrumental_16k.wav")
        sf.write(inst_path, inst_16k, TARGET_SR, subtype="PCM_16")

        voc_rms = -120.0
        if "vocals" in stems:
            voc_16k = _to_mono_16k(stems["vocals"][0], stems["vocals"][1])
            voc_rms = round(rms_dbfs(voc_16k), 2)

        manifest = {
            "mode": "vocal-clean",
            "duration_sec": round(duration_sec, 3),
            "sr": TARGET_SR,
            "num_chunks": num_chunks,
            "mix_path": mix_path,
            "inst_path": inst_path,
            "mix_rms_dbfs": mix_rms,
            "vocals_rms_dbfs": voc_rms,
            "inst_rms_dbfs": round(rms_dbfs(inst_16k), 2),
            "mix_chunk_rms": mix_chunk_rms,
            "stems": {},
        }
        Path(os.path.join(out_dir, "manifest.json")).write_text(json.dumps(manifest), encoding="utf-8")
        return manifest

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
        "mode": "6stem",
        "duration_sec": round(duration_sec, 3),
        "sr": TARGET_SR,
        "num_chunks": num_chunks,
        "mix_path": mix_path,
        "mix_rms_dbfs": mix_rms,
        "mix_chunk_rms": mix_chunk_rms,
        "stems": stems_meta,
    }
    Path(os.path.join(out_dir, "manifest.json")).write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Separate audio via HTDemucs for MuScriptor 1.3B")
    parser.add_argument("input_audio")
    parser.add_argument("out_dir")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mode", choices=["vocal-clean", "6stem"], default="vocal-clean")
    args = parser.parse_args(argv)
    split_to_directory(args.input_audio, args.out_dir, device=args.device, mode=args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
