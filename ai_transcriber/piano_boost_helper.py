"""Lightweight Transkun v2 Piano Booster CLI helper executed in ai_venv for Studio Ultra."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ai_transcriber.engines import transcribe_transkun_v2  # noqa: E402
from ai_transcriber.gpu_info import clear_accelerator_cache, resolve_compute_profile  # noqa: E402


def boost_piano_stem(input_wav: str, output_json: str, device: str = "auto") -> dict:
    """Transcribe an isolated piano stem with Transkun v2 and serialize notes + CC64 pedals."""
    audio, sr = sf.read(input_wav, dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]

    stem = transcribe_transkun_v2(np.ascontiguousarray(audio, dtype=np.float32), int(sr), device=device)
    payload = {
        "notes": [
            [round(float(n.start), 5), round(float(n.end), 5), int(n.pitch), int(n.velocity)]
            for n in stem.notes
        ],
        "pedals": [
            [round(float(p.time), 5), int(p.cc), int(p.value)]
            for p in stem.pedals
        ],
    }
    os.makedirs(os.path.dirname(os.path.abspath(output_json)) or ".", exist_ok=True)
    Path(output_json).write_text(json.dumps(payload), encoding="utf-8")

    try:
        profile = resolve_compute_profile(device)
        gc.collect()
        clear_accelerator_cache(str(profile["backend"]))
    except Exception:
        pass
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Transkun v2 isolated piano stem booster for Studio Ultra")
    parser.add_argument("input_wav")
    parser.add_argument("output_json")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    try:
        boost_piano_stem(args.input_wav, args.output_json, device=args.device)
        return 0
    except Exception as exc:
        print(f"Piano booster error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
