"""CLI & streaming JSON worker for GPU / Integrated GPU / CPU AI Audio-to-MIDI transcription."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List, Optional

# Ensure project root is importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ai_transcriber.engines import (  # noqa: E402
    transcribe_ensemble,
    transcribe_multi_instrument,
    transcribe_target_instruments,
    transcribe_transkun_v2,
)
from ai_transcriber.gpu_info import get_gpu_info, resolve_compute_profile  # noqa: E402
from ai_transcriber.instruments import is_auto_instrument_selection, parse_instrument_selection  # noqa: E402
from ai_transcriber.postprocess import (  # noqa: E402
    StemTranscription,
    clean_notes,
    estimate_bpm,
    write_midi_file,
)
from ai_transcriber.separator import decode_audio_ffmpeg, separate_stems_htdemucs_6s  # noqa: E402


def _emit(json_mode: bool, progress: float, stage: str, **extra) -> None:
    if json_mode:
        payload = {"type": "progress", "progress": round(progress, 3), "stage": stage}
        payload.update(extra)
        print(json.dumps(payload), flush=True)
    else:
        print(f"[{int(progress * 100):3d}%] {stage}", flush=True)


def run_transcription(
    input_audio: str,
    output_midi: Optional[str] = None,
    mode: str = "solo",
    split_hands: bool = True,
    clean_level: str = "balanced",
    device: str = "auto",
    instruments: str = "piano",
    arrange: Optional[bool] = None,
    json_progress: bool = False,
) -> dict:
    t0 = time.perf_counter()
    if not output_midi:
        stem = os.path.splitext(input_audio)[0]
        output_midi = f"{stem}_AI.mid"

    profile = resolve_compute_profile(device)
    dev_lbl = profile["display_label"]

    _emit(json_progress, 0.05, f"Decoding audio ({os.path.basename(input_audio)})...")
    audio_stereo, sr = decode_audio_ffmpeg(input_audio, target_sr=44100)
    dur_sec = float(audio_stereo.shape[0]) / float(sr)

    _emit(json_progress, 0.12, f"Analyzing beat & tempo on {dev_lbl}...")
    bpm = 0.0
    beat_grid = None
    if not profile["is_cpu"]:
        try:
            from sheet_engraver.beat_tracker import track_beats_cuda

            grid = track_beats_cuda(input_audio, device=device)
            if grid.avg_bpm > 20.0:
                bpm = float(grid.avg_bpm)
                beat_grid = grid
        except Exception:
            bpm = 0.0
            beat_grid = None
    if bpm <= 20.0:
        mono = 0.5 * (audio_stereo[:, 0] + audio_stereo[:, 1])
        bpm = estimate_bpm(mono, sr)

    stems: List[StemTranscription] = []
    if mode == "solo":
        _emit(json_progress, 0.25, f"Running Transkun v2 Transformer on {dev_lbl}...")
        st = transcribe_transkun_v2(audio_stereo, sr, device=device)
        stems = [st]
    elif mode == "target":
        if is_auto_instrument_selection(instruments):
            stems = transcribe_multi_instrument(
                audio_stereo,
                sr,
                device=device,
                progress_cb=lambda p, msg: _emit(json_progress, p, msg),
            )
        else:
            targets = parse_instrument_selection(instruments)
            stems = transcribe_target_instruments(
                audio_stereo,
                sr,
                target_instruments=targets,
                arrange_to_target=True if arrange is None else arrange,
                device=device,
                progress_cb=lambda p, msg: _emit(json_progress, p, msg),
            )
    elif mode == "song-piano":
        stems = transcribe_target_instruments(
            audio_stereo,
            sr,
            target_instruments=["piano"],
            arrange_to_target=True if arrange is None else arrange,
            device=device,
            progress_cb=lambda p, msg: _emit(json_progress, p, msg),
        )
    elif mode == "ensemble":
        st = transcribe_ensemble(
            audio_stereo,
            sr,
            device=device,
            progress_cb=lambda p, msg: _emit(json_progress, p, msg),
        )
        stems = [st]
    elif mode == "multi":
        stems = transcribe_multi_instrument(
            audio_stereo,
            sr,
            device=device,
            progress_cb=lambda p, msg: _emit(json_progress, p, msg),
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    _emit(json_progress, 0.92, "Cleaning overtones, splitting hands & writing MIDI...")
    for st in stems:
        st.notes = clean_notes(st.notes, clean_level=clean_level, is_drum=st.is_drum, program=st.program)

    total_notes = write_midi_file(output_midi, stems, bpm=bpm, split_hands=split_hands, beat_grid=beat_grid)
    elapsed = time.perf_counter() - t0

    summary = {
        "type": "done",
        "progress": 1.0,
        "output_midi": os.path.abspath(output_midi),
        "notes": total_notes,
        "tracks": len([s for s in stems if s.notes]),
        "bpm": bpm,
        "duration_sec": round(dur_sec, 2),
        "elapsed_sec": round(elapsed, 2),
        "device": profile["badge_text"],
    }
    if json_progress:
        print(json.dumps(summary), flush=True)
    else:
        print(
            f"Done in {elapsed:.2f}s on {summary['device']}: "
            f"{total_notes} notes, {bpm} BPM -> {summary['output_midi']}",
            flush=True,
        )
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="grandvirtuoso-ai",
        description="GrandVirtuoso AI Audio-to-MIDI Transcriber (Auto GPU / Integrated GPU / CPU)",
    )
    parser.add_argument("input_audio", nargs="?", help="Input audio file (.mp3, .wav, .flac, .ogg, .m4a, ...)")
    parser.add_argument("output_midi", nargs="?", help="Output MIDI path (.mid)")
    parser.add_argument(
        "--mode",
        choices=["solo", "target", "song-piano", "ensemble", "multi"],
        default="solo",
        help="Transcription pipeline mode (default: solo)",
    )
    parser.add_argument(
        "--instruments",
        default="piano",
        help="Comma-separated target instruments or preset ('auto', 'piano', 'electronic', 'band', 'orchestra', 'all')",
    )
    parser.add_argument(
        "--arrange",
        dest="arrange",
        action="store_true",
        default=None,
        help="Arrange full song (melody + harmony + bass) onto chosen target instrument(s) [default for target/song-piano]",
    )
    parser.add_argument(
        "--no-arrange",
        dest="arrange",
        action="store_false",
        help="Extract only the original instrument stem(s) from the mix (do not arrange other parts)",
    )
    parser.add_argument("--split-hands", dest="split_hands", action="store_true", default=True)
    parser.add_argument("--no-split-hands", dest="split_hands", action="store_false")
    parser.add_argument("--clean", choices=["off", "balanced", "strict"], default="balanced")
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "igpu", "xpu", "directml", "mps", "cpu"],
        default="auto",
        help="Compute hardware profile (default: auto based on system specs)",
    )
    parser.add_argument("--json-progress", action="store_true")
    parser.add_argument("--gpu-info", action="store_true")

    args = parser.parse_args(argv)
    if args.gpu_info:
        print(json.dumps(get_gpu_info()), flush=True)
        return 0

    if not args.input_audio:
        parser.error("input_audio is required unless --gpu-info is specified")

    try:
        run_transcription(
            input_audio=args.input_audio,
            output_midi=args.output_midi,
            mode=args.mode,
            split_hands=args.split_hands,
            clean_level=args.clean,
            device=args.device,
            instruments=args.instruments,
            arrange=args.arrange,
            json_progress=args.json_progress,
        )
        return 0
    except Exception as exc:
        if args.json_progress:
            print(json.dumps({"type": "error", "error": str(exc)}), flush=True)
        else:
            print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
