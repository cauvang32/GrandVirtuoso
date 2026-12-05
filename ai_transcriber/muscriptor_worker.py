"""CLI & JSON-progress worker wrapping Kyutai/Mirelo MuScriptor (up to 1.3B Large) + Solo Non-Piano mode."""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Mapping from GrandVirtuoso instrument keys -> (canonical MuScriptor group(s), fallback GM program, display name)
SOLO_INSTRUMENT_MAP: Dict[str, Tuple[List[str], int, str]] = {
    "auto": ([], 0, "Solo Instrument"),
    "piano": (["acoustic_piano"], 0, "Grand Piano"),
    "electric_piano": (["electric_piano"], 4, "Electric Piano"),
    "acoustic_guitar": (["acoustic_guitar"], 24, "Acoustic Guitar"),
    "electric_guitar": (["clean_electric_guitar", "distorted_electric_guitar"], 27, "Electric Guitar"),
    "clean_guitar": (["clean_electric_guitar"], 27, "Clean Electric Guitar"),
    "distorted_guitar": (["distorted_electric_guitar"], 30, "Distortion Guitar"),
    "violin": (["violin"], 40, "Violin"),
    "viola": (["viola"], 41, "Viola"),
    "cello": (["cello"], 42, "Cello"),
    "strings": (["string_ensemble", "violin", "viola", "cello"], 48, "Strings & Ensemble"),
    "bass": (["electric_bass", "acoustic_bass"], 33, "Electric Bass"),
    "acoustic_bass": (["acoustic_bass"], 32, "Acoustic Bass"),
    "synth_bass": (["electric_bass"], 38, "Synth Bass"),
    "reeds": (["soprano_and_alto_sax", "tenor_sax", "baritone_sax", "clarinet", "oboe"], 65, "Alto Sax"),
    "winds": (["flutes", "clarinet", "oboe"], 73, "Flute"),
    "brass": (["trumpet", "trombone", "french_horn", "brass_section"], 56, "Trumpet / Brass"),
    "organ": (["organ"], 16, "Organ"),
    "chromatic_perc": (["chromatic_percussion"], 11, "Vibraphone"),
    "harp": (["orchestral_harp"], 46, "Orchestral Harp"),
    "synth_lead": (["synth_lead"], 81, "Synth Lead"),
    "synth_pad": (["synth_pad"], 89, "Warm Synth Pad"),
    "vocals": (["voice"], 53, "Lead Vocals"),
    "drums": (["drums"], 0, "Drum Kit"),
}


def _emit(json_mode: bool, progress: float, stage: str, **extra) -> None:
    if json_mode:
        payload = {"type": "progress", "progress": round(float(progress), 3), "stage": str(stage)}
        payload.update(extra)
        print(json.dumps(payload), flush=True)
    else:
        print(f"[{int(progress * 100):3d}%] {stage}", flush=True)


def _has_hf_token() -> bool:
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        if os.environ.get(k, "").strip():
            return True
    for p in (
        os.path.expanduser("~/.cache/huggingface/token"),
        os.path.expanduser("~/.huggingface/token"),
    ):
        try:
            if os.path.isfile(p) and Path(p).read_text(encoding="utf-8").strip():
                return True
        except OSError:
            pass
    return False


def _configure_hf_token(cli_token: Optional[str]) -> None:
    tok = (cli_token or "").strip()
    if not tok:
        for p in (
            os.path.expanduser("~/.cache/huggingface/token"),
            os.path.expanduser("~/.huggingface/token"),
        ):
            try:
                if os.path.isfile(p):
                    tok = Path(p).read_text(encoding="utf-8").strip()
                    if tok:
                        break
            except OSError:
                pass
    if tok:
        os.environ["HF_TOKEN"] = tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = tok


def _resolve_device_and_dtype(req_device: str, model_size: str) -> Tuple[str, str, str]:
    import torch

    req = (req_device or "auto").strip().lower()
    has_cuda = bool(torch.cuda.is_available())
    has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

    if req in ("auto", "igpu", "xpu", "directml"):
        if has_cuda:
            dev_name = torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "")
            vram_mb = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
            return "cuda", "float16", f"NVIDIA GPU ({dev_name}) • {vram_mb} MB"
        if has_mps:
            return "mps", "float16", "Apple Metal GPU (MPS)"
        return "cpu", "float32", "CPU Mode"

    if req in ("cuda", "rocm"):
        if has_cuda:
            dev_name = torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "")
            vram_mb = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
            return "cuda", "float16", f"NVIDIA GPU ({dev_name}) • {vram_mb} MB"
        return "cpu", "float32", "CPU Fallback"

    if req == "mps" and has_mps:
        return "mps", "float16", "Apple Metal GPU (MPS)"

    return "cpu", "float32", "CPU Mode"


def _decode_to_temp_wav(input_audio: str, tmp_dir: str) -> Tuple[str, float]:
    """Decode any audio container (.mp3/.m4a/.flac/.ogg/.wav) cleanly to 16 kHz mono WAV via ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        out_wav = os.path.join(tmp_dir, "decoded_16k.wav")
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-v",
                "error",
                "-y",
                "-i",
                input_audio,
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                out_wav,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode == 0 and os.path.isfile(out_wav):
            import wave

            with wave.open(out_wav, "rb") as wf:
                dur = wf.getnframes() / float(max(1, wf.getframerate()))
            return out_wav, dur

    # Fallback: read directly via muscriptor's load_audio
    from muscriptor.utils.audio import load_audio

    wav = load_audio(input_audio, target_sr=16000)
    dur = float(wav.shape[-1]) / 16000.0
    return input_audio, dur


def _reconstruct_midi_velocities_and_polish(
    raw_midi_bytes: bytes,
    wav_tensor,
    sr: int,
    clean_level: str,
    split_hands: bool,
    solo_spec: Optional[Tuple[int, str]] = None,
) -> Tuple[bytes, int, int, float]:
    """Add dynamic audio-driven note velocities, clean micro-glitches, and split piano hands."""
    import mido
    import numpy as np
    import torch

    mid = mido.MidiFile(file=io.BytesIO(raw_midi_bytes))
    ppq = max(1, int(mid.ticks_per_beat))

    # Build tempo segments for tick <-> sec
    tempo_changes: List[Tuple[int, int]] = [(0, 500000)]
    for trk in mid.tracks:
        t_acc = 0
        for msg in trk:
            t_acc += msg.time
            if msg.type == "set_tempo":
                tempo_changes.append((t_acc, int(msg.tempo)))
    tempo_changes.sort(key=lambda x: x[0])
    initial_bpm = round(60_000_000.0 / max(1, tempo_changes[0][1]), 1)

    # Precompute STFT magnitude on 16k mono audio using PyTorch (zero librosa needed)
    mono_t = wav_tensor.detach().cpu().float().reshape(-1)
    n_fft = 2048
    hop = 256
    win = torch.hann_window(n_fft)
    if mono_t.numel() >= n_fft:
        stft = torch.stft(mono_t, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        mag = torch.abs(stft).numpy()
    else:
        mag = np.ones((n_fft // 2 + 1, 1), dtype=np.float32)

    hz_per_bin = float(sr) / float(n_fft)
    n_bins, n_frames = mag.shape
    fps = float(sr) / float(hop)

    # Parse every track into seconds to measure dynamics & refine clean notes
    segs: List[Tuple[int, float, int]] = []
    cur_t = 0
    cur_s = 0.0
    cur_us = 500000
    for tk, us in tempo_changes:
        if tk > cur_t:
            cur_s += ((tk - cur_t) / ppq) * (cur_us / 1_000_000.0)
            cur_t = tk
        segs.append((tk, cur_s, us))
        cur_us = us

    import bisect

    seg_tks = [s[0] for s in segs]

    def tick_to_sec(tk: int) -> float:
        i = max(0, bisect.bisect_right(seg_tks, tk) - 1)
        st, ss, us = segs[i]
        return ss + ((tk - st) / ppq) * (us / 1_000_000.0)

    def estimate_vel(pitch: int, start_sec: float, is_drum: bool, prog: int) -> int:
        f0 = max(0, min(n_frames - 1, int(round(start_sec * fps))))
        f1 = max(f0 + 1, min(n_frames, int(math.ceil((start_sec + (0.045 if is_drum else 0.080)) * fps))))
        if is_drum:
            lo_hz, hi_hz = (40.0, 140.0) if pitch in (35, 36) else ((4500.0, 7500.0) if pitch >= 42 else (180.0, 2500.0))
            b0 = max(1, min(n_bins - 1, int(lo_hz / hz_per_bin)))
            b1 = max(b0 + 1, min(n_bins, int(hi_hz / hz_per_bin) + 1))
            energy = float(np.max(mag[b0:b1, f0:f1]))
            db = 20.0 * math.log10(max(1e-6, energy))
            lo_v, hi_v = 56, 120
        else:
            f0_hz = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
            tot_e = 0.0
            for mult, w in ((1.0, 1.0), (2.0, 0.65), (3.0, 0.35)):
                hz = f0_hz * mult
                if hz >= 0.48 * sr:
                    continue
                kb = int(round(hz / hz_per_bin))
                b0 = max(1, min(n_bins - 1, kb - 1))
                b1 = max(b0 + 1, min(n_bins, kb + 2))
                tot_e += w * float(np.mean(np.max(mag[b0:b1, f0:f1], axis=0)))
            db = 20.0 * math.log10(max(1e-6, tot_e))
            if 32 <= prog <= 39:
                lo_v, hi_v = 64, 108
            elif (16 <= prog <= 23) or (40 <= prog <= 55) or (88 <= prog <= 95):
                lo_v, hi_v = 48, 92
            else:
                lo_v, hi_v = 52, 114
        norm = max(0.0, min(1.0, (db + 34.0) / 36.0))
        return max(1, min(127, int(round(lo_v + norm * (hi_v - lo_v)))))

    min_dur_sec = 0.020 if clean_level == "off" else (0.030 if clean_level == "balanced" else 0.045)

    # Extract meta track (index 0 if only meta, or preserve tempo/time_sig messages)
    meta_msgs: List[Tuple[int, mido.MetaMessage]] = []
    note_tracks = []
    for trk in mid.tracks:
        abs_t = 0
        t_name = ""
        prog = 0
        ch = 0
        open_map: Dict[Tuple[int, int], Tuple[int, int]] = {}
        pairs: List[Tuple[int, int, int, int]] = []  # (ts, te, pitch, vel)
        other_msgs: List[Tuple[int, mido.Message]] = []
        has_notes = False
        for msg in trk:
            abs_t += msg.time
            if msg.is_meta:
                if msg.type in ("set_tempo", "time_signature", "key_signature"):
                    meta_msgs.append((abs_t, msg.copy(time=0)))
                elif msg.type == "track_name" and not t_name:
                    t_name = msg.name
            elif msg.type == "program_change":
                prog = int(msg.program)
                ch = int(msg.channel)
            elif msg.type == "note_on" and msg.velocity > 0:
                has_notes = True
                ch = int(msg.channel)
                open_map[(ch, int(msg.note))] = (abs_t, int(msg.velocity))
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                ch_m = int(msg.channel)
                p = int(msg.note)
                st = open_map.pop((ch_m, p), None)
                if st is not None:
                    ts, vel = st
                    pairs.append((ts, max(ts + 1, abs_t), p, vel))
            else:
                other_msgs.append((abs_t, msg.copy(time=0)))

        if not has_notes and not pairs:
            continue
        is_drum = ch == 9
        filtered_pairs = []
        for ts, te, p, _vel in pairs:
            s0 = tick_to_sec(ts)
            s1 = tick_to_sec(te)
            if not is_drum and (s1 - s0) < min_dur_sec:
                continue
            v = estimate_vel(p, s0, is_drum, prog)
            filtered_pairs.append((ts, te, p, v))
        if filtered_pairs:
            note_tracks.append(
                {
                    "name": t_name or ("Drum Kit" if is_drum else f"Instrument {prog}"),
                    "program": 0 if is_drum else prog,
                    "channel": 9 if is_drum else ch,
                    "is_drum": is_drum,
                    "pairs": filtered_pairs,
                    "other": other_msgs,
                }
            )

    # In Solo Instrument mode: consolidate melodic parts onto canonical solo track if requested
    if solo_spec is not None:
        tgt_prog, tgt_name = solo_spec
        if tgt_prog < 0:
            # auto solo: keep single largest non-drum track (or largest track if drum-only)
            mel = [t for t in note_tracks if not t["is_drum"]]
            if mel:
                note_tracks = [max(mel, key=lambda t: len(t["pairs"]))]
            elif note_tracks:
                note_tracks = [max(note_tracks, key=lambda t: len(t["pairs"]))]
        elif tgt_name == "Drum Kit":
            drums = [t for t in note_tracks if t["is_drum"]]
            if drums:
                note_tracks = drums
        else:
            all_pairs = []
            for t in note_tracks:
                if not t["is_drum"]:
                    all_pairs.extend(t["pairs"])
            if all_pairs:
                all_pairs.sort(key=lambda x: (x[0], x[2]))
                note_tracks = [
                    {
                        "name": tgt_name,
                        "program": tgt_prog,
                        "channel": 0,
                        "is_drum": False,
                        "pairs": all_pairs,
                        "other": [],
                    }
                ]

    out_mid = mido.MidiFile(type=1, ticks_per_beat=ppq)
    m_trk = mido.MidiTrack()
    meta_msgs.sort(key=lambda x: x[0])
    if not any(m.type == "set_tempo" for _, m in meta_msgs):
        meta_msgs.insert(0, (0, mido.MetaMessage("set_tempo", tempo=500000, time=0)))
    prev_t = 0
    for t_abs, m in meta_msgs:
        d = max(0, t_abs - prev_t)
        prev_t = t_abs
        m_trk.append(m.copy(time=d))
    m_trk.append(mido.MetaMessage("end_of_track", time=0))
    out_mid.tracks.append(m_trk)

    mel_channels = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15]
    mel_i = 0
    total_notes = 0
    written_tracks = 0

    def _emit_track(name: str, ch: int, prog: int, is_drum: bool, pairs: List[Tuple[int, int, int, int]]) -> None:
        nonlocal total_notes, written_tracks
        if not pairs:
            return
        trk = mido.MidiTrack()
        trk.append(mido.MetaMessage("track_name", name=name, time=0))
        if not is_drum:
            trk.append(mido.Message("program_change", channel=ch, program=prog & 0x7F, time=0))
        raw: List[Tuple[int, int, mido.Message]] = []
        for ts, te, p, vel in pairs:
            total_notes += 1
            raw.append((ts, 1, mido.Message("note_on", channel=ch, note=p, velocity=vel, time=0)))
            raw.append((te, 0, mido.Message("note_off", channel=ch, note=p, velocity=0, time=0)))
        raw.sort(key=lambda x: (x[0], x[1]))
        pt = 0
        for t_abs, _o, msg in raw:
            d = max(0, t_abs - pt)
            pt = t_abs
            trk.append(msg.copy(time=d))
        trk.append(mido.MetaMessage("end_of_track", time=0))
        out_mid.tracks.append(trk)
        written_tracks += 1

    for t in note_tracks:
        if t["is_drum"]:
            _emit_track("Drum Kit", 9, 0, True, t["pairs"])
            continue
        ch = mel_channels[mel_i % len(mel_channels)]
        mel_i += 1
        prog = t["program"]
        if split_hands and prog <= 1:
            rh = [p for p in t["pairs"] if p[2] >= 60]
            lh = [p for p in t["pairs"] if p[2] < 60]
            if rh:
                _emit_track("Piano Right Hand" if len(t["name"]) < 20 else f"{t['name']} (RH)", ch, prog, False, rh)
            if lh:
                _emit_track("Piano Left Hand" if len(t["name"]) < 20 else f"{t['name']} (LH)", ch, prog, False, lh)
        else:
            _emit_track(t["name"].title(), ch, prog, False, t["pairs"])

    buf = io.BytesIO()
    out_mid.save(file=buf)
    return buf.getvalue(), total_notes, written_tracks, initial_bpm


def run_muscriptor(
    input_audio: str,
    output_midi: Optional[str] = None,
    model_size: str = "large",
    mode: str = "full",
    instrument: str = "auto",
    device: str = "auto",
    clean_level: str = "balanced",
    split_hands: bool = True,
    hf_token: Optional[str] = None,
    json_progress: bool = False,
) -> dict:
    t0 = time.perf_counter()
    if not output_midi:
        stem = os.path.splitext(input_audio)[0]
        output_midi = f"{stem}_MuScriptor.mid"

    _configure_hf_token(hf_token)

    from muscriptor.events import NoteStartEvent, ProgressEvent
    from muscriptor.transcription_model import TranscriptionModel
    from muscriptor.utils.download import ModelDownloadError
    from muscriptor.utils.midi import ExportOptions, resolve_grid

    dev, dtype_str, dev_lbl = _resolve_device_and_dtype(device, model_size)

    # Map instrument selection for solo-instrument mode
    inst_filter: Optional[List[str]] = None
    solo_spec: Optional[Tuple[int, str]] = None
    if mode == "solo-instrument":
        key = (instrument or "auto").strip().lower()
        groups, gm_prog, disp_name = SOLO_INSTRUMENT_MAP.get(key, ([], 0, key.title()))
        if key == "auto":
            solo_spec = (-1, "Solo Instrument")
        else:
            inst_filter = groups or None
            solo_spec = (gm_prog, disp_name)

    _emit(json_progress, 0.05, f"Decoding audio ({os.path.basename(input_audio)})...")
    with tempfile.TemporaryDirectory() as tmpd:
        wav_path, dur_sec = _decode_to_temp_wav(input_audio, tmpd)

        size_lbl = {"large": "1.3B", "medium": "300M", "small": "100M"}.get(model_size, model_size)
        _emit(json_progress, 0.12, f"Loading MuScriptor {size_lbl} Transformer on {dev_lbl}...")
        try:
            model = TranscriptionModel.load_model(weights_path=model_size, device=dev, dtype=dtype_str)
        except ModelDownloadError as exc:
            raise RuntimeError(
                f"Hugging Face authentication required for MuScriptor ({model_size}). "
                f"1) Accept the free CC BY-NC 4.0 license at https://huggingface.co/MuScriptor/muscriptor-{model_size}  "
                f"2) Paste & save your Hugging Face Read Token in AI Studio (https://huggingface.co/settings/tokens)."
            ) from exc

        try:
            _emit(json_progress, 0.20, f"Analyzing beat & tempo grid on {dev_lbl}...")
            wav_tensor = model._load_wav(wav_path, None)
            beat_grid = model.detect_beat_grid_for(wav_path, "best-effort")

            collected_events = []
            for ev in model.transcribe(
                wav_path,
                instruments=inst_filter,
                prelude_forcing=True,
            ):
                if isinstance(ev, ProgressEvent):
                    frac = ev.completed / float(max(1, ev.total))
                    pct = 0.24 + 0.64 * frac
                    _emit(
                        json_progress,
                        pct,
                        f"MuScriptor {size_lbl} transcribing ({ev.completed}/{ev.total} chunks) on {dev_lbl}...",
                    )
                else:
                    collected_events.append(ev)

            _emit(json_progress, 0.90, "Aligning beat grid & reconstructing audio-matched velocities...")
            onsets = [ev.start_time for ev in collected_events if isinstance(ev, NoteStartEvent)]
            if beat_grid is not None:
                beat_grid = beat_grid.with_onset_delay(onsets)
            export_opts = ExportOptions()
            raw_midi = model.events_to_midi_bytes(iter(collected_events), beat_grid=beat_grid, export=export_opts)
            grid_used = resolve_grid(beat_grid, export_opts, onsets) if beat_grid is not None else None
            bpm = round(float(grid_used.bpm), 1) if grid_used is not None else 120.0

            final_bytes, total_notes, n_tracks, parsed_bpm = _reconstruct_midi_velocities_and_polish(
                raw_midi,
                wav_tensor,
                sr=16000,
                clean_level=clean_level,
                split_hands=split_hands,
                solo_spec=solo_spec,
            )
            if bpm <= 20.0:
                bpm = parsed_bpm

            out_abs = os.path.abspath(output_midi)
            os.makedirs(os.path.dirname(out_abs) or ".", exist_ok=True)
            Path(out_abs).write_bytes(final_bytes)
        finally:
            try:
                import gc
                import torch

                if "model" in locals():
                    del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    elapsed = time.perf_counter() - t0
    summary = {
        "type": "done",
        "progress": 1.0,
        "output_midi": os.path.abspath(output_midi),
        "notes": total_notes,
        "tracks": n_tracks,
        "bpm": bpm,
        "duration_sec": round(dur_sec, 2),
        "elapsed_sec": round(elapsed, 2),
        "device": dev_lbl,
        "model": f"MuScriptor-{model_size}",
    }
    if json_progress:
        print(json.dumps(summary), flush=True)
    else:
        print(
            f"Done in {elapsed:.2f}s via MuScriptor ({size_lbl}) on {dev_lbl}: "
            f"{total_notes} notes, {n_tracks} tracks, {bpm} BPM -> {summary['output_midi']}",
            flush=True,
        )
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="grandvirtuoso-muscriptor",
        description="GrandVirtuoso MuScriptor (1.3B / 300M / 100M) Multi-Instrument & Solo Audio-to-MIDI Worker",
    )
    parser.add_argument("input_audio", nargs="?", help="Input audio file")
    parser.add_argument("output_midi", nargs="?", help="Output MIDI file")
    parser.add_argument("--model", choices=["large", "medium", "small"], default="large")
    parser.add_argument("--mode", choices=["full", "solo-instrument"], default="full")
    parser.add_argument("--instrument", default="auto", help="Solo instrument key when --mode solo-instrument")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--clean", choices=["off", "balanced", "strict"], default="balanced")
    parser.add_argument("--split-hands", dest="split_hands", action="store_true", default=True)
    parser.add_argument("--no-split-hands", dest="split_hands", action="store_false")
    parser.add_argument("--hf-token", default=None, help="Optional Hugging Face read token")
    parser.add_argument("--json-progress", action="store_true")
    parser.add_argument("--check-auth", action="store_true")

    args = parser.parse_args(argv)
    if args.check_auth:
        dev, _dt, dev_lbl = _resolve_device_and_dtype("auto", args.model)
        print(
            json.dumps(
                {
                    "installed": True,
                    "cuda": dev == "cuda",
                    "has_token": _has_hf_token(),
                    "device_label": dev_lbl,
                }
            ),
            flush=True,
        )
        return 0

    if not args.input_audio:
        parser.error("input_audio is required unless --check-auth is passed")

    try:
        run_muscriptor(
            input_audio=args.input_audio,
            output_midi=args.output_midi,
            model_size=args.model,
            mode=args.mode,
            instrument=args.instrument,
            device=args.device,
            clean_level=args.clean,
            split_hands=args.split_hands,
            hf_token=args.hf_token,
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
