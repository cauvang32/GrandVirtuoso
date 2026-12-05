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

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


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


def _resolve_device_and_dtype(req_device: str, model_size: str) -> Tuple[str, str, str, int]:
    import torch

    req = (req_device or "auto").strip().lower()
    has_cuda = bool(torch.cuda.is_available())
    has_mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())

    if req in ("auto", "igpu", "xpu", "directml"):
        if has_cuda:
            dev_name = torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "")
            vram_mb = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
            return "cuda", "float16", f"NVIDIA GPU ({dev_name}) • {vram_mb} MB", vram_mb
        if has_mps:
            return "mps", "float16", "Apple Metal GPU (MPS)", 0
        return "cpu", "float32", "CPU Mode", 0

    if req in ("cuda", "rocm"):
        if has_cuda:
            dev_name = torch.cuda.get_device_name(0).replace("NVIDIA GeForce ", "")
            vram_mb = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))
            return "cuda", "float16", f"NVIDIA GPU ({dev_name}) • {vram_mb} MB", vram_mb
        return "cpu", "float32", "CPU Fallback", 0

    if req == "mps" and has_mps:
        return "mps", "float16", "Apple Metal GPU (MPS)", 0

    return "cpu", "float32", "CPU Mode", 0


def _resolve_quant_mode(
    req_quant: str, dev: str, vram_mb: int, model_size: str, free_mb: Optional[int] = None
) -> str:
    """Resolve effective weight quantization mode from user selection and *free* device VRAM.

    FP16 is ~2x faster than INT8 at decode time, so it is preferred whenever it fits.
    """
    q = (req_quant or "auto").strip().lower()
    if q in ("int8", "int4", "fp16", "fp32"):
        if q == "fp16" and dev == "cpu":
            return "fp32"
        return q
    # Smart auto selection
    if dev == "cuda":
        avail = int(free_mb) if free_mb else int(vram_mb)
        if model_size == "large":
            if avail >= 4300:
                return "fp16"
            if avail >= 2600:
                return "int8"
            return "int4"
        if model_size == "medium":
            return "int8" if 0 < avail <= 2000 else "fp16"
        return "fp16"
    if dev == "mps":
        return "int8" if model_size == "large" else "fp16"
    return "int8" if model_size == "large" else "fp32"


def _quant_display_label(quant_mode: str) -> str:
    return {
        "int8": "INT8 Quantized",
        "int4": "INT4 Quantized",
        "fp16": "FP16 Half",
        "fp32": "FP32 Full",
    }.get(quant_mode, quant_mode.upper())


def _build_quantized_classes():
    """Define pure-PyTorch INT8 / INT4 weight-only Linear and Attention classes lazily."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from einops import rearrange
    from muscriptor.modules.streaming import ModelState, State, StatefulModule

    class Int8WeightLinear(nn.Module):
        """Per-output-channel symmetric INT8 weight-only Linear (~4x smaller weights)."""

        def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor], compute_dtype: torch.dtype):
            super().__init__()
            w_f32 = weight.detach().to(device="cpu", dtype=torch.float32)
            max_abs = w_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
            qweight = torch.round(w_f32 / (max_abs / 127.0)).clamp(-127, 127).to(torch.int8).contiguous()
            self.register_buffer("qweight", qweight)
            self.register_buffer("max_abs", max_abs.squeeze(1).to(compute_dtype).contiguous())
            if bias is not None:
                self.register_buffer("bias", bias.detach().to(device="cpu", dtype=compute_dtype).contiguous())
            else:
                self.bias = None

        @classmethod
        def from_linear(cls, linear: nn.Linear, compute_dtype: torch.dtype) -> "Int8WeightLinear":
            return cls(linear.weight, linear.bias, compute_dtype)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x_scaled = x * (1.0 / 127.0)
            y = F.linear(x_scaled, self.qweight.to(x.dtype))
            y = y * self.max_abs.to(y.dtype)
            if self.bias is not None:
                y = y + self.bias.to(y.dtype)
            return y

    class Int4WeightLinear(nn.Module):
        """Group-wise symmetric packed INT4 weight-only Linear (~8x smaller weights)."""

        def __init__(
            self,
            weight: torch.Tensor,
            bias: Optional[torch.Tensor],
            compute_dtype: torch.dtype,
            group_size: int = 64,
        ):
            super().__init__()
            out_features, in_features = weight.shape
            if in_features % group_size != 0:
                raise ValueError(f"in_features={in_features} must divide group_size={group_size}")
            self.out_features = out_features
            self.in_features = in_features
            self.group_size = group_size
            self.n_groups = in_features // group_size

            w_f32 = weight.detach().to(device="cpu", dtype=torch.float32).reshape(out_features, self.n_groups, group_size)
            max_abs = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            scale = max_abs / 7.0
            q_vals = (torch.round(w_f32 / scale).clamp(-7, 7).to(torch.int16) + 8).to(torch.uint8)
            q_flat = q_vals.reshape(out_features, in_features)
            packed = ((q_flat[:, 0::2] & 0x0F) | ((q_flat[:, 1::2] & 0x0F) << 4)).contiguous()
            self.register_buffer("qweight", packed)
            self.register_buffer("scales", scale.squeeze(-1).to(compute_dtype).contiguous())
            if bias is not None:
                self.register_buffer("bias", bias.detach().to(device="cpu", dtype=compute_dtype).contiguous())
            else:
                self.bias = None

        @classmethod
        def from_linear(
            cls,
            linear: nn.Linear,
            compute_dtype: torch.dtype,
            group_size: int = 64,
        ) -> nn.Module:
            if linear.in_features % group_size != 0:
                return Int8WeightLinear(linear.weight, linear.bias, compute_dtype)
            return cls(linear.weight, linear.bias, compute_dtype, group_size=group_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            dt = x.dtype
            lo = (self.qweight & 0x0F).to(dt) - 8.0
            hi = (self.qweight >> 4).to(dt) - 8.0
            w = torch.stack((lo, hi), dim=-1).reshape(self.out_features, self.n_groups, self.group_size)
            w = (w * self.scales.to(dt).unsqueeze(-1)).reshape(self.out_features, self.in_features)
            bias = self.bias.to(dt) if self.bias is not None else None
            return F.linear(x, w, bias)

    class QuantizedStreamingMultiheadAttention(StatefulModule):
        """Drop-in quantized replacement for MuScriptor StreamingMultiheadAttention."""

        def __init__(self, orig_attn: nn.Module, quant_mode: str, compute_dtype: torch.dtype):
            super().__init__()
            self.embed_dim = orig_attn.embed_dim
            self.num_heads = orig_attn.num_heads
            self.dim_per_head = orig_attn.dim_per_head
            self.compute_dtype = compute_dtype

            def make_q(weight: torch.Tensor, bias: Optional[torch.Tensor]) -> nn.Module:
                if quant_mode == "int4" and (weight.shape[1] % 64 == 0):
                    return Int4WeightLinear(weight, bias, compute_dtype, group_size=64)
                return Int8WeightLinear(weight, bias, compute_dtype)

            self.in_proj = make_q(orig_attn.in_proj_weight, getattr(orig_attn, "in_proj_bias", None))
            self.out_proj = make_q(orig_attn.out_proj.weight, orig_attn.out_proj.bias)

        def init_state(self, batch_size: int, sequence_length: int) -> State:
            dev = self.in_proj.qweight.device
            return {
                "cache": torch.full(
                    (2, batch_size, sequence_length, self.num_heads, self.dim_per_head),
                    float("nan"),
                    device=dev,
                    dtype=self.compute_dtype,
                ),
                "offset": 0,
            }

        def increment_step(self, state: State, increment: int = 1) -> None:
            state["offset"] = state["offset"] + increment

        def _complete_kv(self, k: torch.Tensor, v: torch.Tensor, state: State | None):
            if state is None:
                return k, v
            cache = state["cache"]
            end = state["offset"]
            t_len = k.shape[1]
            cache[0, :, end : end + t_len] = k
            cache[1, :, end : end + t_len] = v
            return cache[0, :, : end + t_len], cache[1, :, : end + t_len]

        def forward(
            self,
            query: torch.Tensor,
            model_state: ModelState | None = None,
        ) -> torch.Tensor:
            state = self.get_state(model_state)
            projected = self.in_proj(query)
            packed = rearrange(projected, "b t (p h d) -> b t p h d", p=3, h=self.num_heads)
            q, k, v = packed.unbind(dim=2)

            k, v = self._complete_kv(k, v, state)
            dtype = q.dtype

            q_t = q.transpose(1, 2)
            k_t = k.transpose(1, 2)
            v_t = v.transpose(1, 2)

            t_q, t_k = q_t.shape[2], k_t.shape[2]
            if t_q == 1:
                x = F.scaled_dot_product_attention(q_t, k_t, v_t, dropout_p=0.0)
            elif t_q == t_k:
                x = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True, dropout_p=0.0)
            else:
                raise NotImplementedError(
                    f"Streaming attention with T_q={t_q} and T_k={t_k} is not supported; use T_q=1 or T_q=T_k."
                )
            x = x.transpose(1, 2).to(dtype)
            x = rearrange(x, "b t h d -> b t (h d)")
            return self.out_proj(x)

    return Int8WeightLinear, Int4WeightLinear, QuantizedStreamingMultiheadAttention


def _quantize_transformer_layers(lm_model, quant_mode: str, compute_dtype) -> None:
    """Replace all Transformer self-attention & MLP Linear layers with INT8 or INT4 modules on CPU."""
    Int8WeightLinear, Int4WeightLinear, QuantizedStreamingMultiheadAttention = _build_quantized_classes()

    def make_lin(linear):
        if quant_mode == "int4":
            return Int4WeightLinear.from_linear(linear, compute_dtype, group_size=64)
        return Int8WeightLinear.from_linear(linear, compute_dtype)

    for layer in lm_model.transformer.layers:
        layer.self_attn = QuantizedStreamingMultiheadAttention(layer.self_attn, quant_mode, compute_dtype)
        layer.linear1 = make_lin(layer.linear1)
        layer.linear2 = make_lin(layer.linear2)


def _load_quantized_muscriptor_model(model_size: str, dev: str, quant_mode: str):
    """Load MuScriptor on CPU first, quantize weights if requested, then move to target GPU/CPU."""
    import gc
    import torch
    from safetensors.torch import load_file
    from muscriptor.models.lm import TorchAutocast
    from muscriptor.tokenizer.mt3 import MT3Tokenizer
    from muscriptor.transcription_model import (
        TranscriptionModel,
        _build_model,
        _remap_single_codebook_keys,
        _resolve_config,
        _resolve_source,
        download_if_necessary,
    )

    source = _resolve_source(model_size)
    weights_path = download_if_necessary(source)
    cfg = _resolve_config(source, weights_path)

    cpu_device = torch.device("cpu")
    model = _build_model(cpu_device, cfg)
    model.eval()

    state_dict = load_file(weights_path, device="cpu")
    state_dict = _remap_single_codebook_keys(state_dict)
    model.load_state_dict(state_dict, assign=True)
    del state_dict
    gc.collect()

    compute_dtype = torch.float16 if (dev in ("cuda", "mps") and quant_mode != "fp32") else torch.float32
    if quant_mode in ("int8", "int4"):
        _quantize_transformer_layers(model, quant_mode, compute_dtype)
        gc.collect()

    if compute_dtype != torch.float32:
        # Quantized qweight tensors are int8/uint8 buffers, so .to(float16) leaves them quantized
        # while casting scales, biases, embeddings, LayerNorms, and output head cleanly.
        model.to(compute_dtype)
        model.condition_provider.float()

    target_device = torch.device(dev)
    model.to(target_device)
    model.condition_provider.device = target_device
    for cond in model.condition_provider.conditioners.values():
        if hasattr(cond, "device"):
            cond.device = target_device

    if target_device.type == "cuda" and compute_dtype == torch.float16:
        model.autocast = TorchAutocast(enabled=True, device_type="cuda", dtype=torch.float16)
    else:
        model.autocast = TorchAutocast(enabled=False)

    tokenizer = MT3Tokenizer(
        instrument_vocabulary="MT3_FULL_PLUS",
        max_shift_steps=1001,
    )
    return TranscriptionModel(model=model, tokenizer=tokenizer, device=target_device)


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
    stitch_boundaries: bool = True,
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
        if stitch_boundaries and not is_drum and len(filtered_pairs) > 1:
            by_p: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)
            for pair in filtered_pairs:
                by_p[pair[2]].append(pair)
            stitched: List[Tuple[int, int, int, int]] = []
            for p_notes in by_p.values():
                p_notes.sort(key=lambda x: x[0])
                merged = [p_notes[0]]
                for ts2, te2, p, v2 in p_notes[1:]:
                    ts1, te1, _p, v1 = merged[-1]
                    end1_sec = tick_to_sec(te1)
                    st2_sec = tick_to_sec(ts2)
                    near_bnd = end1_sec >= 4.9 and abs(end1_sec - round(end1_sec / 5.0) * 5.0) <= 0.08
                    if near_bnd and (-0.02 <= (st2_sec - end1_sec) <= 0.08):
                        merged[-1] = (ts1, max(te1, te2), p, max(v1, v2))
                    else:
                        merged.append((ts2, te2, p, v2))
                stitched.extend(merged)
            stitched.sort(key=lambda x: (x[0], x[2]))
            filtered_pairs = stitched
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


CANDIDATE_RECOVERY = [
    "acoustic_piano",
    "string_ensemble",
    "flutes",
    "brass_section",
]


def _free_vram_mb() -> int:
    import torch

    if not torch.cuda.is_available():
        return 0
    try:
        torch.cuda.empty_cache()
        return int(torch.cuda.mem_get_info()[0] // (1024 * 1024))
    except Exception:
        return 0


def _auto_batch(max_b: int = 4) -> int:
    """Pick a decode batch size from free VRAM while reserving 1.2 GB safety headroom."""
    free = _free_vram_mb()
    if free <= 0:
        return 1
    return max(1, min(max_b, int((free - 1200) // 800)))


def _collect(model, wav, instruments, batch_size: int, prelude: bool, progress_cb=None) -> list:
    """Run model.transcribe and return Start/End events, halving batch size on CUDA OOM."""
    import gc
    import torch
    from muscriptor.events import ProgressEvent

    bs = max(1, int(batch_size))
    while True:
        try:
            events = []
            for ev in model.transcribe(
                (wav, 16000),
                instruments=instruments,
                batch_size=bs,
                prelude_forcing=bool(prelude and bs == 1),
            ):
                if isinstance(ev, ProgressEvent):
                    if progress_cb:
                        progress_cb(ev.completed, ev.total)
                else:
                    events.append(ev)
            return events
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            print(f"[recover] CUDA OOM -> retrying with batch_size={bs}", file=sys.stderr, flush=True)


class _Salience:
    """Audio check: does a candidate (pitch, onset) really have energy in the original mix?"""

    def __init__(self, wav_tensor, sr: int = 16000):
        import numpy as np
        import torch

        mono = wav_tensor.detach().cpu().float().reshape(wav_tensor.shape[0], -1).mean(0)
        self.n_fft = 4096
        hop = 256
        stft = torch.stft(
            mono, n_fft=self.n_fft, hop_length=hop, window=torch.hann_window(self.n_fft), return_complex=True
        )
        self.mag = torch.abs(stft).numpy()
        self.np = np
        self.fps = sr / float(hop)
        self.hz = sr / float(self.n_fft)
        self.nb, self.nf = self.mag.shape
        self.b0 = max(1, int(50.0 / self.hz))
        self.b1 = min(self.nb, int(4000.0 / self.hz))

    def _e(self, f: float, f0: int, f1: int) -> float:
        if f >= 7600.0:
            return 0.0
        k = int(round(f / self.hz))
        lo, hi = max(0, k - 1), min(self.nb, k + 2)
        if hi <= lo:
            return 0.0
        return float(self.mag[lo:hi, f0:f1].max(axis=0).mean())

    def verify(self, pitch: int, t: float) -> bool:
        np = self.np
        f0i = max(0, min(self.nf - 1, int(t * self.fps)))
        f1i = max(f0i + 1, min(self.nf, int((t + 0.12) * self.fps) + 1))
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        e0 = self._e(f0, f0i, f1i)
        sal = e0 + 0.6 * self._e(2 * f0, f0i, f1i) + 0.35 * self._e(3 * f0, f0i, f1i)
        ref = float(np.percentile(self.mag[self.b0 : self.b1, f0i:f1i], 95)) if self.b1 > self.b0 else 0.0
        if ref <= 0.0:
            return False
        if 20.0 * np.log10(sal / ref + 1e-9) < -22.0:
            return False
        if pitch >= 48:
            up = self._e(f0 * 2 ** (1 / 12), f0i, f1i)
            dn = self._e(f0 * 2 ** (-1 / 12), f0i, f1i)
            if e0 < 0.65 * max(up, dn):
                return False
        return True


class _NoteIndex:
    """Reference non-drum notes for novelty tests (allows distinct octaves)."""

    def __init__(self):
        self.by_pitch: Dict[int, List[Tuple[float, float]]] = defaultdict(list)

    def add(self, start: float, end: float, pitch: int) -> None:
        import bisect

        bisect.insort(self.by_pitch[pitch], (start, end))

    def is_novel(self, pitch: int, t: float, tol: float = 0.06) -> bool:
        import bisect

        lst = self.by_pitch.get(pitch)
        if lst:
            i = bisect.bisect_right(lst, (t + tol, float("inf"))) - 1
            for j in range(i, max(-1, i - 4), -1):
                s, e = lst[j]
                if abs(s - t) <= tol or (s <= t <= e):
                    return False
        return True


def _events_to_pairs(events) -> List[Tuple[float, float, int, str]]:
    from muscriptor.events import NoteEndEvent, NoteStartEvent

    ends = {id(e.start_event): e.end_time for e in events if isinstance(e, NoteEndEvent)}
    out = []
    for e in events:
        if isinstance(e, NoteStartEvent) and e.instrument != "drums":
            out.append((e.start_time, ends.get(id(e), e.start_time + 0.5), e.pitch, e.instrument))
    return out


def _recover_missed_instruments(model, wav_tensor, base_events, json_progress: bool, size_lbl: str):
    """Sequential (tie-forced) decoding is the most accurate for notes, but its forced ties can lock
    the whole song onto one instrument. Use an unconstrained batched pass purely as an *instrument
    detector*: instruments it reliably finds that the sequential pass (almost) never emitted are
    added from that pass, after an audio salience check.
    Returns (extra_events, {instrument: count}).
    """
    import numpy as np
    import torch
    from muscriptor.events import NoteEndEvent, NoteStartEvent

    seg = 80000
    base_pairs = _events_to_pairs(base_events)
    base_count: Dict[str, int] = defaultdict(int)
    for _s, _e, _p, inst in base_pairs:
        base_count[inst] += 1

    wav = wav_tensor.detach().float()
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    n_chunks = int(np.ceil(wav.shape[-1] / seg))
    eligible = []
    for k in range(n_chunks):
        chunk = wav[:, k * seg : (k + 1) * seg]
        rms = float(torch.sqrt(torch.mean(chunk**2)).item())
        if 20.0 * np.log10(rms + 1e-9) >= -45.0:
            eligible.append(k)
    if not eligible:
        return [], {}
    pick = sorted({eligible[int(i)] for i in np.linspace(0, len(eligible) - 1, min(10, len(eligible)))})
    pieces = []
    for k in pick:
        chunk = wav[:, k * seg : (k + 1) * seg]
        if chunk.shape[-1] < seg:
            chunk = torch.nn.functional.pad(chunk, (0, seg - chunk.shape[-1]))
        pieces.append(chunk)
    sample = torch.cat(pieces, dim=-1)

    _emit(json_progress, 0.72, "Scanning for instruments the sequential pass may have missed...")
    sample_events = _collect(model, sample, None, _auto_batch(4), False)
    found: Dict[str, int] = defaultdict(int)
    for e in sample_events:
        if isinstance(e, NoteStartEvent) and e.instrument != "drums":
            found[e.instrument] += 1
    detected = [
        inst
        for inst, n in sorted(found.items(), key=lambda kv: -kv[1])
        if n >= 12 and base_count.get(inst, 0) < 20
    ][:3]
    print(
        f"[recover] sample instruments={dict(found)} base={dict(base_count)} -> missing={detected}",
        file=sys.stderr,
        flush=True,
    )
    if not detected:
        return [], {}

    _emit(json_progress, 0.76, f"MuScriptor {size_lbl} recovering {', '.join(d.replace('_', ' ') for d in detected)}...")

    def pcb(done, tot):
        _emit(json_progress, 0.76 + 0.12 * done / float(max(1, tot)), f"Recovering missed instruments ({done}/{tot} chunks)...")

    evs = _collect(model, wav_tensor, None, _auto_batch(4), False, pcb)
    sal = _Salience(wav_tensor)
    ends = {id(e.start_event): e for e in evs if isinstance(e, NoteEndEvent)}
    kept_events: list = []
    counts: Dict[str, int] = defaultdict(int)
    for e in sorted((x for x in evs if isinstance(x, NoteStartEvent)), key=lambda x: x.start_time):
        if e.instrument not in detected or not sal.verify(e.pitch, e.start_time):
            continue
        e.index += 10_000_000
        kept_events.append(e)
        end_ev = ends.get(id(e))
        if end_ev is not None:
            kept_events.append(end_ev)
        counts[e.instrument] += 1
    return kept_events, dict(counts)


def run_muscriptor(
    input_audio: str,
    output_midi: Optional[str] = None,
    model_size: str = "large",
    mode: str = "full",
    instrument: str = "auto",
    device: str = "auto",
    quant: str = "auto",
    clean_level: str = "balanced",
    split_hands: bool = True,
    hf_token: Optional[str] = None,
    json_progress: bool = False,
    recover: str = "auto",
    speed: str = "accurate",
) -> dict:
    t0 = time.perf_counter()
    if not output_midi:
        stem = os.path.splitext(input_audio)[0]
        output_midi = f"{stem}_MuScriptor.mid"

    _configure_hf_token(hf_token)

    import gc
    import torch
    from muscriptor.events import NoteStartEvent, ProgressEvent
    from muscriptor.utils.audio import load_audio
    from muscriptor.utils.beats import BeatDetectionError, detect_grid
    from muscriptor.utils.download import ModelDownloadError
    from muscriptor.utils.midi import ExportOptions, resolve_grid

    dev, _dtype_str, dev_lbl, vram_mb = _resolve_device_and_dtype(device, model_size)
    quant_mode = ""
    quant_lbl = ""
    recovered: Dict[str, int] = {}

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
    peak_vram_mb = 0.0
    with tempfile.TemporaryDirectory() as tmpd:
        wav_path, dur_sec = _decode_to_temp_wav(input_audio, tmpd)

        size_lbl = {"large": "1.3B", "medium": "300M", "small": "100M"}.get(model_size, model_size)
        _emit(json_progress, 0.08, f"Analyzing beat & tempo grid before loading {size_lbl}...")
        wav_tensor = load_audio(wav_path, target_sr=16000)
        beat_grid = None
        try:
            beat_grid = detect_grid(wav_tensor, 16000)
        except (BeatDetectionError, OSError, ImportError, RuntimeError) as exc:
            print(f"Warning: {exc}; falling back to placeholder tempo", file=sys.stderr)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        quant_mode = _resolve_quant_mode(quant, dev, vram_mb, model_size, free_mb=_free_vram_mb())
        quant_lbl = _quant_display_label(quant_mode)
        _emit(json_progress, 0.14, f"Loading MuScriptor {size_lbl} ({quant_lbl}) on {dev_lbl}...")
        try:
            model = _load_quantized_muscriptor_model(model_size=model_size, dev=dev, quant_mode=quant_mode)
        except ModelDownloadError as exc:
            raise RuntimeError(
                f"Hugging Face authentication required for MuScriptor ({model_size}). "
                f"1) Accept the free CC BY-NC 4.0 license at https://huggingface.co/MuScriptor/muscriptor-{model_size}  "
                f"2) Paste & save your Hugging Face Read Token in AI Studio (https://huggingface.co/settings/tokens)."
            ) from exc

        try:
            do_recover = recover == "auto" and mode == "full" and speed != "fast"
            hi = 0.72 if do_recover else 0.88

            def main_cb(done, tot):
                _emit(
                    json_progress,
                    0.24 + (hi - 0.24) * done / float(max(1, tot)),
                    f"MuScriptor {size_lbl} ({quant_lbl}) transcribing ({done}/{tot} chunks)...",
                )

            if speed == "fast":
                collected_events = _collect(model, wav_tensor, inst_filter, _auto_batch(4), False, main_cb)
            else:
                collected_events = _collect(model, wav_tensor, inst_filter, 1, True, main_cb)

            if do_recover:
                try:
                    extra, recovered = _recover_missed_instruments(
                        model, wav_tensor, collected_events, json_progress, size_lbl
                    )
                    collected_events.extend(extra)
                except Exception as exc:  # recovery must never fail the job
                    print(f"Warning: instrument recovery skipped: {exc}", file=sys.stderr, flush=True)
                    recovered = {}

            if torch.cuda.is_available():
                peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)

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
                stitch_boundaries=(speed == "fast"),
            )
            if bpm <= 20.0:
                bpm = parsed_bpm

            out_abs = os.path.abspath(output_midi)
            os.makedirs(os.path.dirname(out_abs) or ".", exist_ok=True)
            Path(out_abs).write_bytes(final_bytes)
        finally:
            try:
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
        "device": f"{dev_lbl} • {quant_lbl}",
        "quant": quant_mode,
        "peak_vram_mb": peak_vram_mb,
        "recovered": recovered,
        "speed": speed,
        "model": f"MuScriptor-{model_size}",
    }
    if json_progress:
        print(json.dumps(summary), flush=True)
    else:
        vram_note = f", peak VRAM {peak_vram_mb} MB" if peak_vram_mb > 0 else ""
        print(
            f"Done in {elapsed:.2f}s via MuScriptor ({size_lbl}, {quant_lbl}) on {dev_lbl}{vram_note}: "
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
    parser.add_argument("--quant", choices=["auto", "int8", "int4", "fp16", "fp32"], default="auto")
    parser.add_argument("--recover", choices=["auto", "off"], default="auto")
    parser.add_argument("--speed", choices=["accurate", "fast"], default="accurate")
    parser.add_argument("--clean", choices=["off", "balanced", "strict"], default="balanced")
    parser.add_argument("--split-hands", dest="split_hands", action="store_true", default=True)
    parser.add_argument("--no-split-hands", dest="split_hands", action="store_false")
    parser.add_argument("--hf-token", default=None, help="Optional Hugging Face read token")
    parser.add_argument("--json-progress", action="store_true")
    parser.add_argument("--check-auth", action="store_true")

    args = parser.parse_args(argv)
    if args.check_auth:
        dev, _dt, dev_lbl, vram_mb = _resolve_device_and_dtype("auto", args.model)
        eff_q = _resolve_quant_mode(args.quant, dev, vram_mb, args.model, free_mb=_free_vram_mb())
        print(
            json.dumps(
                {
                    "installed": True,
                    "cuda": dev == "cuda",
                    "vram_mb": vram_mb,
                    "auto_quant": eff_q,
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
            quant=args.quant,
            recover=args.recover,
            speed=args.speed,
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
