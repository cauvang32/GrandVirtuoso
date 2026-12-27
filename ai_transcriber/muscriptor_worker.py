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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from ai_transcriber.mix_balance import (
    MIX_PROFILES,
    calibrate_multitrack_mix,
    parse_role_gains_arg,
    perceptual_note_db,
)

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
    "dan_tranh": (["orchestral_harp", "acoustic_guitar"], 107, "Dan Tranh (Zither)"),
    "sao_truc": (["flutes"], 77, "Sao Truc (Bamboo Flute)"),
    "dan_nhi": (["violin", "viola"], 110, "Dan Nhi (Fiddle)"),
    "dan_nguyet": (["acoustic_guitar"], 106, "Dan Nguyet / Ty Ba (Lute)"),
    "dan_bau": (["orchestral_harp", "violin", "synth_lead"], 104, "Dan Bau (Monochord)"),
    "dan_tam_thap_luc": (["chromatic_percussion", "orchestral_harp"], 15, "Dan Tam Thap Luc (Dulcimer)"),
    "trung": (["chromatic_percussion"], 12, "Dan T'rung (Bamboo Marimba)"),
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


def _apply_playability_constraints(
    pairs: List[Tuple[int, int, int, int]],
    prog: int,
    is_drum: bool,
    tick_to_sec,
) -> List[Tuple[int, int, int, int]]:
    """Enforce physical instrument range, guitar polyphony, bass monophony, and string legato."""
    if is_drum or not pairs:
        return pairs

    def _clamp_pitch(p: int, lo: int, hi: int) -> int:
        while p < lo:
            p += 12
        while p > hi:
            p -= 12
        return max(lo, min(hi, p))

    # 1. Bass (GM 32..39): clamp sub-bass up to E1..G4 (MIDI 28..67) + enforce monophonic line
    if 32 <= prog <= 39:
        clamped = sorted(((ts, te, _clamp_pitch(p, 28, 67), v) for ts, te, p, v in pairs), key=lambda x: (x[0], x[2]))
        mono: List[Tuple[int, int, int, int]] = []
        i = 0
        while i < len(clamped):
            t0_s = tick_to_sec(clamped[i][0])
            cluster = [clamped[i]]
            i += 1
            while i < len(clamped) and (tick_to_sec(clamped[i][0]) - t0_s) <= 0.035:
                cluster.append(clamped[i])
                i += 1
            best = min(cluster, key=lambda x: (x[2], -x[3]))
            mono.append(best)
        for k in range(len(mono) - 1):
            ts, te, p, v = mono[k]
            next_ts = mono[k + 1][0]
            if te > next_ts:
                mono[k] = (ts, max(ts + 1, next_ts), p, v)
        return mono

    # 2. Guitar (GM 24..31): clamp E2..E6 (40..88) + physical chord span & polyphony cap
    if 24 <= prog <= 31:
        clamped = sorted(((ts, te, _clamp_pitch(p, 40, 88), v) for ts, te, p, v in pairs), key=lambda x: (x[0], x[2]))
        is_dist = prog in (29, 30)
        if is_dist:
            by_p: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)
            for item in clamped:
                by_p[item[2]].append(item)
            dedup: List[Tuple[int, int, int, int]] = []
            for p_list in by_p.values():
                p_list.sort(key=lambda x: x[0])
                merged = [p_list[0]]
                for ts2, te2, p, v2 in p_list[1:]:
                    ts1, te1, _p, v1 = merged[-1]
                    d1 = tick_to_sec(te1) - tick_to_sec(ts1)
                    gap = tick_to_sec(ts2) - tick_to_sec(te1)
                    if gap <= 0.030 and d1 < 0.055:
                        merged[-1] = (ts1, max(te1, te2), p, max(v1, v2))
                    else:
                        merged.append((ts2, te2, p, v2))
                dedup.extend(merged)
            clamped = sorted(dedup, key=lambda x: (x[0], x[2]))

        max_poly = 4 if is_dist else 6
        max_span = 21 if is_dist else 26
        out_g: List[Tuple[int, int, int, int]] = []
        i = 0
        while i < len(clamped):
            t0_s = tick_to_sec(clamped[i][0])
            cluster = [clamped[i]]
            i += 1
            while i < len(clamped) and (tick_to_sec(clamped[i][0]) - t0_s) <= 0.035:
                cluster.append(clamped[i])
                i += 1
            p_min = min(x[2] for x in cluster)
            in_span = [x for x in cluster if x[2] <= p_min + max_span]
            if len(in_span) <= max_poly:
                out_g.extend(in_span)
                continue
            if is_dist:
                def _dist_prio(item):
                    semi = item[2] - p_min
                    if semi == 0:
                        tier = 0
                    elif semi in (7, 12, 19):
                        tier = 1
                    elif semi in (3, 4, 5):
                        tier = 2
                    else:
                        tier = 3
                    return (tier, -item[3], semi)

                chosen = sorted(in_span, key=_dist_prio)[:max_poly]
            else:
                root_item = min(in_span, key=lambda x: (x[2], -x[3]))
                top_item = max(in_span, key=lambda x: (x[2], x[3]))
                chosen_ids = {id(root_item), id(top_item)}
                chosen = [root_item] if id(root_item) == id(top_item) else [root_item, top_item]
                rest = sorted((x for x in in_span if id(x) not in chosen_ids), key=lambda x: (-x[3], x[2]))
                chosen.extend(rest[: max_poly - len(chosen)])
            out_g.extend(chosen)
        out_g.sort(key=lambda x: (x[0], x[2]))
        return out_g

    # 3. Strings & Synth Pads (48..51, 88..95): filter micro-ticks and merge choppy repeats into legato
    if (48 <= prog <= 51) or (88 <= prog <= 95):
        cleaned = [x for x in pairs if (tick_to_sec(x[1]) - tick_to_sec(x[0])) >= 0.070]
        by_p: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)
        for item in cleaned:
            by_p[item[2]].append(item)
        out_s: List[Tuple[int, int, int, int]] = []
        for p_list in by_p.values():
            p_list.sort(key=lambda x: x[0])
            merged = [p_list[0]]
            for ts2, te2, p, v2 in p_list[1:]:
                ts1, te1, _p, v1 = merged[-1]
                d1 = tick_to_sec(te1) - tick_to_sec(ts1)
                d2 = tick_to_sec(te2) - tick_to_sec(ts2)
                gap = tick_to_sec(ts2) - tick_to_sec(te1)
                if 0.0 <= gap <= 0.11 and (d1 <= 0.35 or d2 <= 0.35):
                    merged[-1] = (ts1, max(te1, te2), p, max(v1, v2))
                else:
                    merged.append((ts2, te2, p, v2))
            out_s.extend(merged)
        out_s.sort(key=lambda x: (x[0], x[2]))
        return out_s

    # 4. Piano (0..1): drop <35ms soft ghosts and cap dense >8-note onset clusters cleanly per hand
    if prog <= 1:
        cleaned = [x for x in pairs if not ((tick_to_sec(x[1]) - tick_to_sec(x[0])) < 0.035 and x[3] < 62)]
        out_p: List[Tuple[int, int, int, int]] = []
        i = 0
        while i < len(cleaned):
            t0_s = tick_to_sec(cleaned[i][0])
            cluster = [cleaned[i]]
            i += 1
            while i < len(cleaned) and (tick_to_sec(cleaned[i][0]) - t0_s) <= 0.030:
                cluster.append(cleaned[i])
                i += 1
            if len(cluster) <= 10:
                out_p.extend(cluster)
                continue
            lh = [x for x in cluster if x[2] < 60]
            rh = [x for x in cluster if x[2] >= 60]
            if len(lh) > 5:
                lowest = min(lh, key=lambda x: (x[2], -x[3]))
                rest_l = sorted((x for x in lh if id(x) != id(lowest)), key=lambda x: -x[3])[:4]
                lh = [lowest] + rest_l
            if len(rh) > 5:
                highest = max(rh, key=lambda x: (x[2], x[3]))
                rest_r = sorted((x for x in rh if id(x) != id(highest)), key=lambda x: -x[3])[:4]
                rh = [highest] + rest_r
            out_p.extend(lh + rh)
        out_p.sort(key=lambda x: (x[0], x[2]))
        return out_p

    return pairs


STYLE_CHOICES = (
    "auto",
    "vpop",
    "edm",
    "anime",
    "rock",
    "orchestra",
    "jazz",
    "acoustic",
    "vietnamese",
    "east_asian",
    "chiptune",
    "standard",
)


def _apply_style_palette(
    note_tracks: List[dict],
    style: str,
    tick_to_sec,
) -> List[dict]:
    """Remap decoded tracks across 11 universal genres + auto 808 sub-bass detection."""
    import statistics

    # Drop tiny stray hallucinated tracks cleanly while preserving sustained legato parts
    def _tot_dur(t_dict: dict) -> float:
        return sum(max(0.0, tick_to_sec(te) - tick_to_sec(ts)) for ts, te, _p, _v in t_dict["pairs"])

    mel_tracks = [t for t in note_tracks if not t["is_drum"]]
    substantial = [t for t in mel_tracks if len(t["pairs"]) >= 24 or _tot_dur(t) >= 6.0]
    min_keep = 6 if (len(mel_tracks) >= 4 and len(substantial) >= 2) else 0
    if min_keep > 0:
        note_tracks = [
            t
            for t in note_tracks
            if t["is_drum"]
            or len(t["pairs"]) >= min_keep
            or _tot_dur(t) >= 2.0
        ]

    st = (style or "auto").strip().lower()
    if st not in STYLE_CHOICES:
        st = "auto"

    def _avg_poly(pairs_list) -> float:
        onsets = sorted(pairs_list, key=lambda x: x[0])
        clusters, cur = 0, []
        for n in onsets:
            if not cur or (tick_to_sec(n[0]) - tick_to_sec(cur[0][0])) <= 0.035:
                cur.append(n)
            else:
                clusters += 1
                cur = [n]
        if cur:
            clusters += 1
        return len(onsets) / float(max(1, clusters))

    remapped: List[dict] = []
    for t in note_tracks:
        if t["is_drum"]:
            remapped.append(t)
            continue
        prog = int(t["program"])
        name = str(t["name"])
        pairs = t["pairs"]
        med_p = statistics.median(x[2] for x in pairs)
        sub_ratio = float(t.get("bass_sub_ratio", 0.0))

        # Canonicalize harsh/wrong default GM programs across all styles
        if prog == 44:
            prog, name = 48, "String Ensemble 1"
        elif prog == 80 and st != "chiptune":
            prog, name = 81, "Synth Lead"
        elif prog == 72 and med_p <= 84.0:
            prog, name = 73, "Flute"
        elif prog == 88:
            prog, name = 89, "Warm Synth Pad"

        if st in ("auto", "standard"):
            if 32 <= prog <= 39 and sub_ratio >= 0.30:
                prog, name = 38, "Synth Bass (808)"
        elif st == "vpop":
            if 32 <= prog <= 39 and sub_ratio >= 0.25:
                prog, name = 38, "Synth Bass (808)"
            elif (16 <= prog <= 23) or (52 <= prog <= 54):
                prog, name = 89, "Warm Synth Pad"
            elif prog in (61, 62, 63, 64, 65, 66, 67, 68, 69, 71):
                if _avg_poly(pairs) <= 1.5:
                    prog, name = 81, "Synth Lead"
                else:
                    prog, name = 50, "Synth Strings / Pad"
        elif st == "edm":
            if 32 <= prog <= 39:
                prog, name = 38, "Synth Bass 1"
            elif (16 <= prog <= 23) or (52 <= prog <= 54) or prog in (48, 49, 50, 51, 88, 89, 90, 91, 92, 93, 94, 95):
                if prog in (48, 49, 50, 51) and med_p >= 64:
                    prog, name = 50, "Synth Strings 1"
                else:
                    prog, name = 90, "Polysynth Pad"
            elif prog in (24, 25, 46):
                prog, name = 98, "Crystal Synth Pluck"
            elif prog in (56, 57, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 71, 72, 73, 80, 81):
                prog, name = 81, "Sawtooth Lead"
            elif 2 <= prog <= 5:
                prog, name = 5, "FM Electric Piano"
        elif st == "anime":
            if (16 <= prog <= 23) or (52 <= prog <= 54):
                prog, name = 48, "String Ensemble"
            elif 88 <= prog <= 95:
                prog, name = 50, "Synth Strings"
        elif st == "rock":
            if 32 <= prog <= 39:
                prog, name = 34, "Electric Bass (Pick)"
            elif 16 <= prog <= 23:
                prog, name = 18, "Rock Organ"
            elif prog in (56, 57, 60, 61, 64, 65, 66, 67, 80, 81) and _avg_poly(pairs) <= 2.0:
                prog, name = 29, "Overdriven Guitar"
            elif (52 <= prog <= 54) or (88 <= prog <= 95):
                prog, name = 48, "String Ensemble"
        elif st == "orchestra":
            if prog in (50, 51):
                prog, name = 48, "String Ensemble 1"
            elif 88 <= prog <= 95:
                prog, name = 49, "String Ensemble 2"
            elif 80 <= prog <= 87:
                prog, name = (40, "Violin") if med_p >= 60 else (60, "French Horn")
            elif 32 <= prog <= 39:
                prog, name = 43, "Contrabass"
            elif 2 <= prog <= 5:
                prog, name = 46, "Orchestral Harp"
            elif prog in (29, 30, 31):
                prog, name = 61, "Brass Section"
        elif st == "jazz":
            if 16 <= prog <= 23:
                prog, name = 4, "Electric Piano (Rhodes)"
            elif 32 <= prog <= 39:
                prog, name = 32, "Acoustic Upright Bass"
            elif prog in (24, 25, 26, 27, 28):
                prog, name = 26, "Jazz Electric Guitar"
            elif 80 <= prog <= 87:
                prog, name = (65, "Alto Sax") if med_p >= 60 else (66, "Tenor Sax")
            elif prog in (48, 49, 50, 51, 52, 53, 54, 88, 90, 91):
                prog, name = 89, "Warm Synth Pad"
        elif st == "acoustic":
            if 24 <= prog <= 31:
                prog, name = 25, "Acoustic Steel Guitar"
            elif (16 <= prog <= 23) or prog in (50, 51, 52, 53, 54, 88, 89, 90, 91, 92, 93, 94, 95):
                prog, name = (48, "String Ensemble") if med_p >= 55 else (42, "Cello")
            elif 32 <= prog <= 39:
                prog, name = 32, "Acoustic Bass"
            elif 80 <= prog <= 87:
                prog, name = 73, "Flute"
        elif st == "vietnamese":
            if prog == 46:
                prog, name = 107, "Dan Tranh (Zither)"
            elif prog in (24, 25):
                prog, name = (107, "Dan Tranh (Zither)") if med_p >= 60 else (106, "Dan Nguyet / Ty Ba (Lute)")
            elif 72 <= prog <= 79:
                prog, name = 77, "Sao Truc (Bamboo Flute)"
            elif prog in (40, 41):
                prog, name = 110, "Dan Nhi (Fiddle)"
            elif 8 <= prog <= 15:
                prog, name = 15, "Dan Tam Thap Luc (Dulcimer)"
            elif 16 <= prog <= 23:
                prog, name = 89, "Warm Synth Pad"
        elif st == "east_asian":
            if prog == 46:
                prog, name = 107, "Koto / Guzheng"
            elif prog in (24, 25):
                prog, name = (107, "Koto / Guzheng") if med_p >= 60 else (106, "Shamisen / Pipa")
            elif 72 <= prog <= 79:
                prog, name = 77, "Shakuhachi / Dizi"
            elif prog in (40, 41):
                prog, name = 110, "Erhu / Fiddle"
            elif 8 <= prog <= 15:
                prog, name = 15, "Yangqin / Dulcimer"
            elif prog in (68, 69, 70, 71):
                prog, name = 111, "Suona / Shanai"
            elif 16 <= prog <= 23:
                prog, name = 89, "Warm Synth Pad"
        elif st == "chiptune":
            if (0 <= prog <= 5) or (24 <= prog <= 31) or (40 <= prog <= 46) or (72 <= prog <= 87):
                prog, name = (81, "Sawtooth Lead (8-Bit)") if med_p >= 68 else (80, "Square Lead (8-Bit)")
            elif (16 <= prog <= 23) or (48 <= prog <= 63) or (88 <= prog <= 95):
                prog, name = 90, "Polysynth Pad"
            elif 32 <= prog <= 39:
                prog, name = 39, "Synth Bass 2 (8-Bit)"
            elif 8 <= prog <= 15:
                prog, name = 9, "Glockenspiel (Chiptune Bell)"

        t_new = dict(t)
        t_new["program"] = prog
        t_new["name"] = name
        remapped.append(t_new)

    # Merge tracks that mapped onto the same (is_drum, program, name)
    merged_map: Dict[Tuple[bool, int, str], dict] = {}
    ordered_keys: List[Tuple[bool, int, str]] = []
    for t in remapped:
        key = (t["is_drum"], -1 if t["is_drum"] else t["program"], t["name"])
        if key not in merged_map:
            merged_map[key] = dict(t)
            merged_map[key]["pairs"] = list(t["pairs"])
            ordered_keys.append(key)
        else:
            merged_map[key]["pairs"].extend(t["pairs"])
    for key in ordered_keys:
        merged_map[key]["pairs"].sort(key=lambda x: (x[0], x[2]))
    merged_res = [merged_map[k] for k in ordered_keys]
    mel_res = [t for t in merged_res if not t["is_drum"]]
    drums_t = [t for t in merged_res if t["is_drum"]]
    if len(mel_res) > 14:
        # Merge smallest overflow tracks into closest family/largest melodic track instead of dropping notes
        mel_res.sort(key=lambda x: len(x["pairs"]), reverse=True)
        kept = mel_res[:14]
        for extra in mel_res[14:]:
            e_prog = int(extra["program"])
            parent = next(
                (
                    k for k in kept
                    if (32 <= e_prog <= 39 and 32 <= int(k["program"]) <= 39)
                    or (24 <= e_prog <= 31 and 24 <= int(k["program"]) <= 31)
                    or (e_prog <= 7 and int(k["program"]) <= 7)
                    or (40 <= e_prog <= 55 and 40 <= int(k["program"]) <= 55)
                ),
                kept[0],
            )
            parent["pairs"].extend(extra["pairs"])
            parent["pairs"].sort(key=lambda x: (x[0], x[2]))
        return kept + drums_t
    return merged_res


def _deduplicate_cross_track(note_tracks: List[dict], tick_to_sec, tol: float = 0.045) -> List[dict]:
    """Remove identical-pitch simultaneous duplicates across tracks, keeping the strongest velocity."""
    entries = []
    for ti, t in enumerate(note_tracks):
        if t["is_drum"]:
            continue
        for ni, (ts, te, p, vel) in enumerate(t["pairs"]):
            entries.append((tick_to_sec(ts), p, vel, ti, ni))
    entries.sort(key=lambda x: (x[0], x[1]))
    drop: Dict[int, set] = defaultdict(set)
    # Cluster by same pitch within +/- tol seconds across distinct tracks
    by_p: Dict[int, list] = defaultdict(list)
    for t_s, p, vel, ti, ni in entries:
        by_p[p].append((t_s, vel, ti, ni))
    for p, lst in by_p.items():
        i = 0
        while i < len(lst):
            t0 = lst[i][0]
            group = [lst[i]]
            j = i + 1
            while j < len(lst) and (lst[j][0] - t0) <= tol:
                group.append(lst[j])
                j += 1
            if len({g[2] for g in group}) > 1:
                best = max(group, key=lambda g: (g[1], -g[2]))
                for g in group:
                    if g[2] != best[2]:
                        drop[g[2]].add(g[3])
            i = j
    out = []
    for ti, t in enumerate(note_tracks):
        if t["is_drum"] or not drop.get(ti):
            out.append(t)
        else:
            dset = drop[ti]
            kept = [pair for ni, pair in enumerate(t["pairs"]) if ni not in dset]
            if kept:
                nt = dict(t)
                nt["pairs"] = kept
                out.append(nt)
    return out


def _reconstruct_midi_velocities_and_polish(
    raw_midi_bytes: bytes,
    wav_tensor,
    sr: int,
    clean_level: str,
    split_hands: bool,
    solo_spec: Optional[Tuple[int, str]] = None,
    stitch_boundaries: bool = True,
    playability: bool = True,
    style: str = "auto",
    dedup_cross_track: bool = False,
    mix_profile: str = "auto",
    role_gains: Optional[str] = None,
) -> Tuple[bytes, int, int, float]:
    """Add dynamic audio-driven note velocities, clean micro-glitches, and split piano hands."""
    import mido
    import numpy as np
    import torch

    mid = mido.MidiFile(file=io.BytesIO(raw_midi_bytes))
    ppq = max(1, int(mid.ticks_per_beat))

    # Read bar_offset inserted by muscriptor.utils.midi.notes_to_midi so audio timing stays aligned
    bar_offset = 0.0
    for trk in mid.tracks:
        for msg in trk:
            if msg.is_meta and msg.type == "marker" and msg.text.startswith("muscriptor:bar_offset="):
                try:
                    bar_offset = float(msg.text.split("=", 1)[1])
                except ValueError:
                    bar_offset = 0.0
                break
        if bar_offset != 0.0:
            break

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

    # Precompute window-normalized STFT magnitude so 0 dBFS = full-scale amplitude
    mono_t = wav_tensor.detach().cpu().float().reshape(-1)
    n_fft = 2048
    hop = 256
    win = torch.hann_window(n_fft)
    win_norm = max(1.0, float(win.sum().item()) * 0.5)
    if mono_t.numel() >= n_fft:
        stft = torch.stft(mono_t, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        mag = torch.abs(stft).numpy() / win_norm
    else:
        mag = np.ones((n_fft // 2 + 1, 1), dtype=np.float32) * 0.05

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

    def measure_db(pitch: int, start_sec: float, is_drum: bool) -> float:
        f0 = max(0, min(n_frames - 1, int(round(start_sec * fps))))
        f1 = max(f0 + 1, min(n_frames, int(math.ceil((start_sec + (0.045 if is_drum else 0.080)) * fps))))
        if is_drum:
            lo_hz, hi_hz = (40.0, 140.0) if pitch in (35, 36) else ((4500.0, 7500.0) if pitch >= 42 else (180.0, 2500.0))
            b0 = max(1, min(n_bins - 1, int(lo_hz / hz_per_bin)))
            b1 = max(b0 + 1, min(n_bins, int(hi_hz / hz_per_bin) + 1))
            energy = float(np.max(mag[b0:b1, f0:f1]))
            return 20.0 * math.log10(max(1e-7, energy))
        f0_hz = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        _ = f0_hz
        return perceptual_note_db(mag, sr, n_fft, hop, pitch, start_sec, 0.085)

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
                if msg.type in ("set_tempo", "time_signature", "key_signature", "marker"):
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
            audio_s0 = max(0.0, s0 - bar_offset)
            db_val = measure_db(p, audio_s0, is_drum)
            filtered_pairs.append((ts, te, p, db_val))
        bass_sub_ratio = (
            sum(1 for _ts, _te, p, _v in filtered_pairs if p < 28) / float(max(1, len(filtered_pairs)))
            if (not is_drum and 32 <= prog <= 39 and filtered_pairs)
            else 0.0
        )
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
                    end1_audio = tick_to_sec(te1) - bar_offset
                    st2_audio = tick_to_sec(ts2) - bar_offset
                    near_bnd = end1_audio >= 4.9 and abs(end1_audio - round(end1_audio / 5.0) * 5.0) <= 0.08
                    if near_bnd and (-0.02 <= (st2_audio - end1_audio) <= 0.08):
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
                    "bass_sub_ratio": bass_sub_ratio,
                }
            )

    # Perceptual multi-instrument mix calibration (CC7 + equal-loudness balanced velocities)
    for t in note_tracks:
        t["pairs_sec_db"] = [
            (tick_to_sec(ts), tick_to_sec(te), int(p), float(dbv), 0)
            for ts, te, p, dbv in t["pairs"]
        ]
    calibrate_multitrack_mix(
        note_tracks,
        stem_perc_chunks=None,
        chunk_sec=5.0,
        mix_profile=mix_profile,
        role_gains_db=parse_role_gains_arg(role_gains),
    )
    for t in note_tracks:
        t["pairs"] = [
            (ts, te, p, vel)
            for (ts, te, p, _dbv), vel in zip(t["pairs"], t["calibrated_vels"])
        ]

    if playability:
        for t in note_tracks:
            t["pairs"] = _apply_playability_constraints(t["pairs"], int(t["program"]), t["is_drum"], tick_to_sec)
        note_tracks = [t for t in note_tracks if t["pairs"]]

    if solo_spec is None:
        note_tracks = _apply_style_palette(note_tracks, style=style, tick_to_sec=tick_to_sec)
        if dedup_cross_track:
            note_tracks = _deduplicate_cross_track(note_tracks, tick_to_sec=tick_to_sec)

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
    mel_only_n = sum(1 for t in note_tracks if not t["is_drum"])
    can_split_piano_ch = mel_only_n < len(mel_channels)
    mel_i = 0
    total_notes = 0
    written_tracks = 0

    def _emit_track(
        name: str,
        ch: int,
        prog: int,
        is_drum: bool,
        pairs: List[Tuple[int, int, int, int]],
        cc7: int = 100,
    ) -> None:
        nonlocal total_notes, written_tracks
        if not pairs:
            return
        trk = mido.MidiTrack()
        trk.append(mido.MetaMessage("track_name", name=name, time=0))
        if not is_drum:
            trk.append(mido.Message("program_change", channel=ch, program=prog & 0x7F, time=0))
        trk.append(mido.Message("control_change", channel=ch, control=7, value=max(1, min(127, int(cc7))), time=0))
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
        cc7_t = int(t.get("cc7", 100))
        if t["is_drum"]:
            _emit_track("Drum Kit", 9, 0, True, t["pairs"], cc7=cc7_t)
            continue
        ch = mel_channels[mel_i % len(mel_channels)]
        mel_i += 1
        prog = t["program"]
        if split_hands and prog <= 1:
            rh = [p for p in t["pairs"] if p[2] >= 60]
            lh = [p for p in t["pairs"] if p[2] < 60]
            if rh and lh:
                ch_lh = mel_channels[mel_i % len(mel_channels)] if can_split_piano_ch else ch
                if can_split_piano_ch:
                    mel_i += 1
                _emit_track(
                    "Piano Right Hand" if len(t["name"]) < 20 else f"{t['name']} (RH)",
                    ch, prog, False, rh, cc7=min(127, cc7_t + 4),
                )
                _emit_track(
                    "Piano Left Hand" if len(t["name"]) < 20 else f"{t['name']} (LH)",
                    ch_lh, prog, False, lh, cc7=max(48, cc7_t - 6),
                )
            elif rh:
                _emit_track("Piano Right Hand" if len(t["name"]) < 20 else f"{t['name']} (RH)", ch, prog, False, rh, cc7=cc7_t)
            elif lh:
                _emit_track("Piano Left Hand" if len(t["name"]) < 20 else f"{t['name']} (LH)", ch, prog, False, lh, cc7=cc7_t)
        else:
            _emit_track(t["name"].title(), ch, prog, False, t["pairs"], cc7=cc7_t)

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


_INSTRUMENT_FAMILIES: Dict[str, str] = {
    "acoustic_piano": "piano",
    "electric_piano": "piano",
    "chromatic_percussion": "percussion",
    "organ": "organ",
    "acoustic_guitar": "guitar",
    "clean_electric_guitar": "guitar",
    "distorted_electric_guitar": "guitar",
    "acoustic_bass": "bass",
    "electric_bass": "bass",
    "violin": "strings",
    "viola": "strings",
    "cello": "strings",
    "contrabass": "bass",
    "orchestral_harp": "harp",
    "timpani": "drums",
    "string_ensemble": "strings",
    "synth_strings": "strings",
    "voice": "voice",
    "orchestra_hit": "brass",
    "trumpet": "brass",
    "trombone": "brass",
    "tuba": "brass",
    "french_horn": "brass",
    "brass_section": "brass",
    "soprano_and_alto_sax": "winds",
    "tenor_sax": "winds",
    "baritone_sax": "winds",
    "oboe": "winds",
    "english_horn": "winds",
    "bassoon": "winds",
    "clarinet": "winds",
    "flutes": "winds",
    "synth_lead": "synth_lead",
    "synth_pad": "strings",
    "drums": "drums",
}


def _instrument_family(inst: str) -> str:
    return _INSTRUMENT_FAMILIES.get(inst, inst)


class _DrumOnsetVerifier:
    """Fast transient & band-energy check for recovered drum hits at 16 kHz."""

    def __init__(self, wav_tensor, sr: int = 16000):
        import numpy as np
        import torch

        mono = wav_tensor.detach().cpu().float().reshape(wav_tensor.shape[0], -1).mean(0)
        n_fft = 2048
        hop = 256
        stft = torch.stft(mono, n_fft=n_fft, hop_length=hop, window=torch.hann_window(n_fft), return_complex=True)
        mag = torch.abs(stft).numpy()
        self.np = np
        self.fps = sr / float(hop)
        self.nf = mag.shape[1]
        hz = sr / float(n_fft)

        def _band_curve(lo_hz: float, hi_hz: float):
            b0 = max(1, int(lo_hz / hz))
            b1 = min(mag.shape[0], int(hi_hz / hz) + 1)
            curve = mag[b0:b1].mean(axis=0)
            floor = float(np.percentile(curve, 30)) if curve.size else 0.0
            peak = float(np.percentile(curve, 97)) if curve.size else 0.0
            return curve, max(1e-7, floor), max(1e-6, peak)

        self.bands = {
            "kick": _band_curve(40.0, 150.0),
            "snare": _band_curve(150.0, 2500.0),
            "hat": _band_curve(3500.0, 7800.0),
        }

    def verify(self, pitch: int, t: float) -> bool:
        band_key = "kick" if pitch in (35, 36) else ("hat" if pitch >= 42 else "snare")
        curve, floor, peak = self.bands[band_key]
        if self.nf < 2 or peak <= floor * 1.4:
            return False
        f0 = max(0, min(self.nf - 1, int((t - 0.045) * self.fps)))
        f1 = max(f0 + 1, min(self.nf, int((t + 0.055) * self.fps) + 1))
        local_max = float(self.np.max(curve[f0:f1]))
        return local_max >= max(floor * 1.8, peak * 0.14)


class _DrumHitIndex:
    """Deduplication index for drum hits (pitch-aware within +/- tol seconds)."""

    def __init__(self):
        import bisect

        self._bisect = bisect
        self.by_pitch: Dict[int, List[float]] = defaultdict(list)

    def add(self, pitch: int, t: float) -> None:
        self._bisect.insort(self.by_pitch[pitch], t)

    def is_novel(self, pitch: int, t: float, tol: float = 0.035) -> bool:
        lst = self.by_pitch.get(pitch)
        if not lst:
            return True
        i = self._bisect.bisect_left(lst, t)
        if i > 0 and abs(lst[i - 1] - t) <= tol:
            return False
        if i < len(lst) and abs(lst[i] - t) <= tol:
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


def _group_chunk_spans(chunks: List[int]) -> List[Tuple[int, int]]:
    """Group sorted chunk indices into contiguous spans (bridging 1-chunk gaps)."""
    if not chunks:
        return []
    spans: List[Tuple[int, int]] = []
    s0 = prev = chunks[0]
    for k in chunks[1:]:
        if k - prev <= 2:
            prev = k
        else:
            spans.append((s0, prev))
            s0 = prev = k
    spans.append((s0, prev))
    return spans


def _recover_missed_instruments(
    model,
    wav_tensor,
    base_events,
    json_progress: bool,
    size_lbl: str,
    recog_manifest: Optional[dict] = None,
):
    """Family-aware, chunk-scoped & drum-capable recovery of genuinely missed instruments.
    Uses Stage-1 YourMT3+ chunk map when available, or falls back to MuScriptor's own scout pass.
    Returns (extra_events, {instrument: count}).
    """
    import numpy as np
    import torch
    from muscriptor.events import NoteEndEvent, NoteStartEvent

    seg = 80000
    base_starts = [e for e in base_events if isinstance(e, NoteStartEvent)]
    base_pairs = _events_to_pairs(base_events)
    base_count: Dict[str, int] = defaultdict(int)
    base_fam_chunks: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    drum_idx = _DrumHitIndex()
    for e in base_starts:
        base_count[e.instrument] += 1
        ck = max(0, int(math.floor(e.start_time / 5.0)))
        base_fam_chunks[ck][_instrument_family(e.instrument)] += 1
        if e.instrument == "drums":
            drum_idx.add(e.pitch, e.start_time)

    base_idx = _NoteIndex()
    for s, e, p, _i in base_pairs:
        base_idx.add(s, e, p)

    sal: Optional[_Salience] = None
    drum_ver: Optional[_DrumOnsetVerifier] = None

    wav = wav_tensor.detach().float()
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    n_chunks = max(1, int(np.ceil(wav.shape[-1] / seg)))
    dur_sec = float(wav.shape[-1]) / 16000.0

    # Path A: Guided surgical span recovery using Stage-1 HTDemucs_6s + YourMT3+ evidence
    if recog_manifest and (recog_manifest.get("song_counts") or recog_manifest.get("stem_chunk_rms")):
        song_counts: Dict[str, int] = recog_manifest.get("song_counts", {})
        chunk_counts: List[Dict[str, int]] = recog_manifest.get("chunk_counts", [])
        mix_ck: List[float] = recog_manifest.get("mix_chunk_rms", [])
        stem_ck: Dict[str, List[float]] = recog_manifest.get("stem_chunk_rms", {})
        piano_absent: List[bool] = recog_manifest.get("piano_absent_chunks", [])
        guitar_dist: List[bool] = recog_manifest.get("guitar_distorted_chunks", [])
        stem_wav_paths: Dict[str, str] = recog_manifest.get("stem_wav_paths", {})
        min_song = 12 if dur_sec >= 30.0 else 5

        by_fam: Dict[str, Tuple[int, str, set, int]] = {}
        min_miss_chunks = 2 if n_chunks >= 6 else 1

        def _reg_cand(inst: str, chunks_list: List[int], prio: int, bonus_notes: int) -> None:
            if not chunks_list:
                return
            fam = _instrument_family(inst)
            prev = by_fam.get(fam)
            if prev is None:
                by_fam[fam] = (prio, inst, set(chunks_list), bonus_notes)
            else:
                p_prio, p_inst, p_set, p_bn = prev
                merged = p_set | set(chunks_list)
                # Prefer stronger note count / distorted distinction
                chosen_inst = inst if bonus_notes > p_bn else p_inst
                by_fam[fam] = (max(p_prio, prio), chosen_inst, merged, p_bn + bonus_notes)

        for inst, scnt in sorted(song_counts.items(), key=lambda kv: -kv[1]):
            if int(scnt) < min_song:
                continue
            fam = _instrument_family(inst)
            min_ck = 3 if inst in ("drums", "acoustic_piano", "acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar") else 2
            max_base_fam = 1 if inst in ("drums", "electric_bass", "acoustic_bass") else 0
            miss_chunks = [
                k
                for k in range(min(n_chunks, len(chunk_counts)))
                if chunk_counts[k].get(inst, 0) >= min_ck
                and base_fam_chunks[k].get(fam, 0) <= max_base_fam
                and not (inst in ("acoustic_piano", "electric_piano") and k < len(piano_absent) and piano_absent[k])
            ]
            if miss_chunks:
                miss_notes = sum(chunk_counts[k].get(inst, 0) for k in miss_chunks)
                prio = 2 if fam in ("drums", "bass", "guitar") else 1
                _reg_cand(inst, miss_chunks, prio, miss_notes)

        # Physical HTDemucs_6s stem missing-span candidates (catches loud climax Guitar, Drums, Bass, Piano)
        if mix_ck and stem_ck:
            g_ck = stem_ck.get("guitar", [])
            if g_ck:
                g_miss = [
                    k
                    for k in range(min(n_chunks, len(mix_ck), len(g_ck)))
                    if g_ck[k] >= mix_ck[k] - 12.0 and g_ck[k] >= -32.0 and base_fam_chunks[k].get("guitar", 0) <= 2
                ]
                if g_miss:
                    dist_hits = sum(1 for k in g_miss if k < len(guitar_dist) and guitar_dist[k])
                    g_inst = (
                        "distorted_electric_guitar"
                        if (dist_hits * 2 >= len(g_miss) or song_counts.get("distorted_electric_guitar", 0) >= 15)
                        else "clean_electric_guitar"
                    )
                    _reg_cand(g_inst, g_miss, 2, len(g_miss) * 15)

            d_ck = stem_ck.get("drums", [])
            if d_ck:
                d_miss = [
                    k
                    for k in range(min(n_chunks, len(mix_ck), len(d_ck)))
                    if d_ck[k] >= mix_ck[k] - 12.0 and d_ck[k] >= -32.0 and base_fam_chunks[k].get("drums", 0) <= 2
                ]
                if d_miss:
                    _reg_cand("drums", d_miss, 2, len(d_miss) * 15)

            b_ck = stem_ck.get("bass", [])
            if b_ck:
                b_miss = [
                    k
                    for k in range(min(n_chunks, len(mix_ck), len(b_ck)))
                    if b_ck[k] >= mix_ck[k] - 12.0 and b_ck[k] >= -32.0 and base_fam_chunks[k].get("bass", 0) <= 1
                ]
                if b_miss:
                    _reg_cand("electric_bass", b_miss, 2, len(b_miss) * 12)

            p_ck = stem_ck.get("piano", [])
            if p_ck:
                p_miss = [
                    k
                    for k in range(min(n_chunks, len(mix_ck), len(p_ck)))
                    if not (k < len(piano_absent) and piano_absent[k])
                    and p_ck[k] >= mix_ck[k] - 10.0
                    and p_ck[k] >= -32.0
                    and base_fam_chunks[k].get("piano", 0) == 0
                ]
                if p_miss:
                    _reg_cand("acoustic_piano", p_miss, 1, len(p_miss) * 12)

        ranked_cands = [
            (prio, len(ck_set) * 10 + bn, inst, sorted(ck_set))
            for _fam, (prio, inst, ck_set, bn) in by_fam.items()
            if len(ck_set) >= min_miss_chunks
        ]
        ranked_cands.sort(key=lambda x: (-x[0], -x[1]))
        chosen: List[Tuple[str, List[int]]] = [(inst, chs) for _p, _sc, inst, chs in ranked_cands[:6]]

        print(
            f"[recover-hybrid] base={dict(base_count)} targets={[(i, len(c)) for i, c in chosen]}",
            file=sys.stderr,
            flush=True,
        )
        if not chosen:
            return [], {}

        from muscriptor.utils.audio import load_audio

        stem_key_for_inst = {
            "drums": "drums",
            "electric_bass": "bass",
            "acoustic_bass": "bass",
            "acoustic_guitar": "guitar",
            "clean_electric_guitar": "guitar",
            "distorted_electric_guitar": "guitar",
        }
        stem_wav_cache: Dict[str, torch.Tensor] = {}

        total_span_chunks = sum((b - a + 1) for _inst, chs in chosen for a, b in _group_chunk_spans(chs))
        done_chunks = 0
        kept_events: list = []
        counts: Dict[str, int] = defaultdict(int)
        index_base = 10_000_000

        for inst, miss_chunks in chosen:
            src_wav = wav
            s_key = stem_key_for_inst.get(inst)
            if s_key and s_key in stem_wav_paths and os.path.isfile(stem_wav_paths[s_key]):
                if s_key not in stem_wav_cache:
                    sw = load_audio(stem_wav_paths[s_key], target_sr=16000).detach().float()
                    if sw.dim() == 1:
                        sw = sw.unsqueeze(0)
                    stem_wav_cache[s_key] = sw
                src_wav = stem_wav_cache[s_key]

            spans = _group_chunk_spans(miss_chunks)
            for a, b in spans:
                span_wav = src_wav[:, a * seg : (b + 1) * seg]
                if span_wav.shape[-1] == 0:
                    continue
                span_n = b - a + 1

                def pcb(done, _tot, _inst=inst, _base=done_chunks):
                    cur = min(total_span_chunks, _base + done)
                    _emit(
                        json_progress,
                        0.76 + 0.12 * cur / float(max(1, total_span_chunks)),
                        f"MuScriptor {size_lbl} recovering {_inst.replace('_', ' ')} ({cur}/{total_span_chunks} chunks)...",
                    )

                pcb(0, span_n)
                evs = _collect_masked(model, span_wav, [inst], [inst], _auto_batch(4), False, pcb)
                done_chunks += span_n
                offset_sec = float(a) * 5.0
                ends = {id(ev.start_event): ev for ev in evs if isinstance(ev, NoteEndEvent)}
                for ev in sorted((x for x in evs if isinstance(x, NoteStartEvent)), key=lambda x: x.start_time):
                    ev.start_time += offset_sec
                    end_ev = ends.get(id(ev))
                    if end_ev is not None:
                        end_ev.end_time += offset_sec
                    if ev.instrument != inst:
                        continue
                    if inst == "drums":
                        if drum_ver is None:
                            drum_ver = _DrumOnsetVerifier(wav_tensor)
                        if not drum_idx.is_novel(ev.pitch, ev.start_time) or not drum_ver.verify(ev.pitch, ev.start_time):
                            continue
                        drum_idx.add(ev.pitch, ev.start_time)
                    else:
                        if sal is None:
                            sal = _Salience(wav_tensor)
                        if not base_idx.is_novel(ev.pitch, ev.start_time, tol=0.055) or not sal.verify(ev.pitch, ev.start_time):
                            continue
                        end_t = end_ev.end_time if end_ev is not None else ev.start_time + 0.5
                        base_idx.add(ev.start_time, end_t, ev.pitch)
                    ev.index += index_base
                    kept_events.append(ev)
                    if end_ev is not None:
                        kept_events.append(end_ev)
                    counts[inst] += 1
                    base_fam_chunks[max(0, int(math.floor(ev.start_time / 5.0)))][_instrument_family(inst)] += 1
                index_base += 1_000_000

        return kept_events, dict(counts)

    # Path B: Fallback self-scout pass (CPU or when ai_venv is unavailable)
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

    _emit(json_progress, 0.72, "Scanning for instruments the main pass may have missed...")
    sample_events = _collect(model, sample, None, _auto_batch(4), False)
    found: Dict[str, int] = defaultdict(int)
    for e in sample_events:
        if isinstance(e, NoteStartEvent):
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
    ends = {id(e.start_event): e for e in evs if isinstance(e, NoteEndEvent)}
    kept_events: list = []
    counts: Dict[str, int] = defaultdict(int)
    for e in sorted((x for x in evs if isinstance(x, NoteStartEvent)), key=lambda x: x.start_time):
        if e.instrument not in detected:
            continue
        end_ev = ends.get(id(e))
        if e.instrument == "drums":
            if drum_ver is None:
                drum_ver = _DrumOnsetVerifier(wav_tensor)
            if not drum_idx.is_novel(e.pitch, e.start_time) or not drum_ver.verify(e.pitch, e.start_time):
                continue
            drum_idx.add(e.pitch, e.start_time)
        else:
            if sal is None:
                sal = _Salience(wav_tensor)
            if not base_idx.is_novel(e.pitch, e.start_time, tol=0.05) or not sal.verify(e.pitch, e.start_time):
                continue
            end_t = end_ev.end_time if end_ev is not None else e.start_time + 0.5
            base_idx.add(e.start_time, end_t, e.pitch)
        e.index += 10_000_000
        kept_events.append(e)
        if end_ev is not None:
            kept_events.append(end_ev)
        counts[e.instrument] += 1
    return kept_events, dict(counts)


def _find_ai_python(override: Optional[str] = None) -> Optional[str]:
    """Locate the ai_venv Python interpreter carrying HTDemucs_6s."""
    candidates: List[str] = []
    if override and override.strip():
        candidates.append(override.strip())
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sub = os.path.join("Scripts", "python.exe") if sys.platform == "win32" else os.path.join("bin", "python")
    candidates.append(os.path.join(repo_root, "ai_venv", sub))
    if sys.platform == "win32":
        data_base = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "GrandVirtuoso")
    else:
        data_base = os.path.join(os.environ.get("XDG_DATA_HOME", os.path.expanduser("~/.local/share")), "GrandVirtuoso")
    candidates.append(os.path.join(data_base, "ai_venv", sub))
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    return None


def _run_stem_separation(
    input_audio: str,
    tmp_dir: str,
    device: str,
    ai_python: Optional[str],
    mode: str = "vocal-clean",
) -> Optional[dict]:
    """Run HTDemucs inside ai_venv subprocess so CUDA memory is completely released afterward."""
    ai_py = _find_ai_python(ai_python)
    helper = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stem_split_helper.py")
    if not ai_py or not os.path.isfile(helper):
        return None
    stem_dir = os.path.join(tmp_dir, "stems_sep")
    proc = subprocess.run(
        [ai_py, helper, input_audio, stem_dir, "--device", device, "--mode", mode],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    manifest_p = os.path.join(stem_dir, "manifest.json")
    if proc.returncode != 0 or not os.path.isfile(manifest_p):
        err_tail = (proc.stderr or "").strip().splitlines()[-3:]
        print(f"Warning: stem separation failed; falling back to full mix ({' | '.join(err_tail)})", file=sys.stderr)
        return None
    try:
        return json.loads(Path(manifest_p).read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Warning: failed reading stem manifest ({exc}); falling back to full mix", file=sys.stderr)
        return None


def _run_instrument_recognizer(
    input_audio: str,
    tmp_dir: str,
    device: str,
    ai_python: Optional[str],
) -> Optional[dict]:
    """Run HTDemucs_6s + YourMT3+ hybrid per-chunk instrument recognizer in ai_venv (frees VRAM afterward)."""
    ai_py = _find_ai_python(ai_python)
    helper = os.path.join(os.path.dirname(os.path.abspath(__file__)), "instrument_recognizer_helper.py")
    if not ai_py or not os.path.isfile(helper):
        return None
    out_json = os.path.join(tmp_dir, "recog_manifest.json")
    stem_dir = os.path.join(tmp_dir, "recog_stems")
    proc = subprocess.run(
        [ai_py, helper, input_audio, out_json, "--device", device, "--stem-dir", stem_dir],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0 or not os.path.isfile(out_json):
        err_tail = (proc.stderr or "").strip().splitlines()[-3:]
        print(f"Warning: hybrid instrument recognizer skipped ({' | '.join(err_tail)})", file=sys.stderr, flush=True)
        return None
    try:
        data = json.loads(Path(out_json).read_text(encoding="utf-8"))
        print(
            f"[recog-hybrid] song={data.get('song_counts', {})} piano_absent={data.get('piano_absent_chunks', [])}",
            file=sys.stderr,
            flush=True,
        )
        return data
    except Exception as exc:
        print(f"Warning: failed reading recognizer manifest ({exc})", file=sys.stderr, flush=True)
        return None


def _collect_union_guided(
    model,
    wav,
    recog_manifest: dict,
    batch_size: int,
    prelude: bool,
    json_progress: bool = False,
    size_lbl: str = "1.3B",
    quant_lbl: str = "",
) -> list:
    """Two-phase union-guided decoding with per-chunk anti-piano-collapse protection."""
    import gc
    import torch
    import torch.nn.functional as F
    from muscriptor.events import NoteStartEvent, ProgressEvent, decode_model_tokens
    from muscriptor.tokenizer.mt3 import MT3_FULL_PLUS_GROUP_NAMES, instrument_group_from_names

    def _scout_cb(done, tot):
        _emit(
            json_progress,
            0.18 + 0.12 * done / float(max(1, tot)),
            f"MuScriptor {size_lbl} quick acoustic scout ({done}/{tot} chunks)...",
        )

    _emit(json_progress, 0.18, f"MuScriptor {size_lbl} quick acoustic scout...")
    scout_evs = _collect(model, wav, None, _auto_batch(4), False, _scout_cb)

    wav_dev = model._load_wav(wav, 16000)
    total_samples = wav_dev.shape[-1]
    seg_samples = 80000
    num_chunks = max(1, math.ceil(total_samples / seg_samples))

    scout_ck: List[Counter] = [Counter() for _ in range(num_chunks)]
    for ev in scout_evs:
        if isinstance(ev, NoteStartEvent):
            ck = max(0, min(num_chunks - 1, int(ev.start_time // 5.0)))
            scout_ck[ck][ev.instrument] += 1

    mix_ck: List[float] = recog_manifest.get("mix_chunk_rms", [])
    stem_ck: Dict[str, List[float]] = recog_manifest.get("stem_chunk_rms", {})
    piano_absent: List[bool] = recog_manifest.get("piano_absent_chunks", [])
    guitar_dist: List[bool] = recog_manifest.get("guitar_distorted_chunks", [])
    ymt_prompts: List[List[str]] = recog_manifest.get("chunk_prompts", [])
    ymt_ck: List[Dict[str, int]] = recog_manifest.get("chunk_counts", [])
    song_counts: Dict[str, int] = recog_manifest.get("song_counts", {})

    d_ck = stem_ck.get("drums", [])
    b_ck = stem_ck.get("bass", [])
    g_ck = stem_ck.get("guitar", [])
    o_ck = stem_ck.get("other", [])

    all_conditions = []
    seek_times: List[float] = []
    p_abs_flags: List[bool] = []

    for k in range(num_chunks):
        chunk = wav_dev[:, k * seg_samples : (k + 1) * seg_samples]
        if chunk.shape[-1] < seg_samples:
            chunk = F.pad(chunk, (0, seg_samples - chunk.shape[-1]))

        mix_k = mix_ck[k] if k < len(mix_ck) else -25.0
        is_p_abs = bool(piano_absent[k]) if k < len(piano_absent) else False
        is_g_dist = bool(guitar_dist[k]) if k < len(guitar_dist) else False
        p_abs_flags.append(is_p_abs)

        cand: Counter = Counter()
        for inst in (ymt_prompts[k] if k < len(ymt_prompts) else []):
            cnt_y = ymt_ck[k].get(inst, 3) if k < len(ymt_ck) else 3
            cand[inst] += max(3, int(cnt_y))
        for inst, cnt in scout_ck[k].items():
            if cnt >= 3:
                cand[inst] += int(cnt)

        if k < len(d_ck) and d_ck[k] >= mix_k - 13.0 and d_ck[k] >= -34.0:
            cand["drums"] += 12
        if k < len(b_ck) and b_ck[k] >= mix_k - 13.0 and b_ck[k] >= -34.0:
            cand["electric_bass"] += 12
        if k < len(g_ck) and g_ck[k] >= mix_k - 14.0 and g_ck[k] >= -34.0:
            g_inst = (
                "distorted_electric_guitar"
                if (is_g_dist or (song_counts.get("distorted_electric_guitar", 0) >= 15 and g_ck[k] >= mix_k - 10.0))
                else "clean_electric_guitar"
            )
            cand[g_inst] += 15 if g_ck[k] >= mix_k - 10.0 else 10

        if is_p_abs:
            cand.pop("acoustic_piano", None)
            cand.pop("electric_piano", None)

        valid = [inst for inst, _sc in cand.most_common(8) if inst in MT3_FULL_PLUS_GROUP_NAMES]
        other_active = k < len(o_ck) and o_ck[k] >= mix_k - 16.0
        if other_active and valid and set(valid) <= {"drums", "electric_bass", "acoustic_bass"}:
            inst_group = None
        else:
            inst_group = instrument_group_from_names(valid) if valid else None

        all_conditions.append(model._build_conditions(chunk, inst_group)[0])
        seek_times.append(k * 5.0)

    no_piano_allowed = [g for g in MT3_FULL_PLUS_GROUP_NAMES if g not in ("acoustic_piano", "electric_piano")]
    forbid_piano = torch.tensor(
        model._tokenizer.forbidden_token_ids(no_piano_allowed),
        device=model._device,
        dtype=torch.long,
    )

    events_out: list = []
    idx = 0
    span_id = 0
    while idx < num_chunks:
        j = idx + 1
        while j < num_chunks and p_abs_flags[j] == p_abs_flags[idx]:
            j += 1
        forbid = forbid_piano if p_abs_flags[idx] else None
        span_conds = all_conditions[idx:j]
        span_seeks = seek_times[idx:j]
        bs = max(1, int(batch_size))
        span_evs: list = []
        while True:
            try:
                span_evs = []
                for ev in decode_model_tokens(
                    model._generate_token_stream(
                        span_conds,
                        span_seeks,
                        batch_size=bs,
                        max_gen_len=2000,
                        use_sampling=False,
                        temperature=1.0,
                        cfg_coef=1.0,
                        no_eos_is_ok=True,
                        prelude_forcing=bool(prelude and bs == 1),
                        beam_size=1,
                        forbidden_tokens=forbid,
                    ),
                    model._tokenizer._vocab,
                    model._instrument_for_program,
                    frame_rate=model._tokenizer.frame_rate,
                ):
                    if isinstance(ev, ProgressEvent):
                        done_g = min(num_chunks, idx + ev.completed)
                        _emit(
                            json_progress,
                            0.30 + 0.44 * done_g / float(max(1, num_chunks)),
                            f"MuScriptor {size_lbl} ({quant_lbl}) transcribing ({done_g}/{num_chunks} chunks)...",
                        )
                    else:
                        if isinstance(ev, NoteStartEvent):
                            ev.index += span_id * 1_000_000
                        span_evs.append(ev)
                break
            except torch.cuda.OutOfMemoryError:
                gc.collect()
                torch.cuda.empty_cache()
                if bs <= 1:
                    raise
                bs = max(1, bs // 2)
                print(f"[union-guided] CUDA OOM -> retrying with batch_size={bs}", file=sys.stderr, flush=True)
        events_out.extend(span_evs)
        idx = j
        span_id += 1

    return events_out


def _collect_masked(
    model,
    wav,
    allowed_instruments: Optional[List[str]],
    prompt_instruments: Optional[List[str]],
    batch_size: int,
    prelude: bool,
    progress_cb=None,
) -> list:
    """Transcribe wav while cleanly separating ClassConditioner prompts from logit-level masks."""
    import gc
    import math
    import torch
    import torch.nn.functional as F
    from muscriptor.events import ProgressEvent, decode_model_tokens
    from muscriptor.tokenizer.mt3 import instrument_group_from_names

    wav_dev = model._load_wav(wav, 16000)
    total_samples = wav_dev.shape[-1]
    seg_samples = 80000
    num_chunks = max(1, math.ceil(total_samples / seg_samples))

    inst_group = instrument_group_from_names(prompt_instruments) if prompt_instruments else None
    forbidden_tokens = (
        torch.tensor(model._tokenizer.forbidden_token_ids(allowed_instruments), device=model._device, dtype=torch.long)
        if allowed_instruments
        else None
    )

    all_conditions = []
    seek_times: List[float] = []
    for i in range(num_chunks):
        chunk = wav_dev[:, i * seg_samples : (i + 1) * seg_samples]
        if chunk.shape[-1] < seg_samples:
            chunk = F.pad(chunk, (0, seg_samples - chunk.shape[-1]))
        all_conditions.append(model._build_conditions(chunk, inst_group)[0])
        seek_times.append(i * 5.0)

    bs = max(1, int(batch_size))
    while True:
        try:
            events = []
            for ev in decode_model_tokens(
                model._generate_token_stream(
                    all_conditions,
                    seek_times,
                    batch_size=bs,
                    max_gen_len=2000,
                    use_sampling=False,
                    temperature=1.0,
                    cfg_coef=1.0,
                    no_eos_is_ok=True,
                    prelude_forcing=bool(prelude and bs == 1),
                    beam_size=1,
                    forbidden_tokens=forbidden_tokens,
                ),
                model._tokenizer._vocab,
                model._instrument_for_program,
                frame_rate=model._tokenizer.frame_rate,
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
            print(f"[6stem] CUDA OOM -> retrying with batch_size={bs}", file=sys.stderr, flush=True)


def _transcribe_6stems(
    model,
    manifest: dict,
    speed: str,
    json_progress: bool,
    size_lbl: str,
    quant_lbl: str,
    keep_vocals: bool = False,
) -> list:
    """Decode each active isolated stem cleanly: single-instrument prompts on pure stems, mask-only on multi-timbre stems."""
    from muscriptor.events import NoteEndEvent, NoteStartEvent
    from muscriptor.tokenizer.mt3 import MT3_FULL_PLUS_GROUP_NAMES
    from muscriptor.utils.audio import load_audio

    n_chunks = int(manifest.get("num_chunks", 1))
    mix_rms = manifest.get("mix_chunk_rms", [-120.0] * n_chunks)
    stems_meta = manifest.get("stems", {})
    min_active = 2 if n_chunks >= 3 else 1

    def _active_spans(s_name: str, min_rms: float, max_drop: float):
        meta = stems_meta.get(s_name)
        if not meta or not os.path.isfile(meta.get("path", "")):
            return None, [], 0
        c_rms = meta.get("chunk_rms", [])
        act = [
            k
            for k in range(min(n_chunks, len(c_rms)))
            if c_rms[k] >= min_rms and c_rms[k] >= (mix_rms[k] if k < len(mix_rms) else -120.0) - max_drop
        ]
        if len(act) < min_active:
            print(f"[6stem] skip {s_name} (active={len(act)}/{n_chunks}, rms={meta.get('rms_dbfs')})", file=sys.stderr, flush=True)
            return None, [], 0
        spans: List[Tuple[int, int]] = []
        s0 = prev = act[0]
        for k in act[1:]:
            if k - prev <= 2:
                prev = k
            else:
                spans.append((s0, prev))
                s0 = prev = k
        spans.append((s0, prev))
        return meta["path"], spans, len(act)

    # Scan single-instrument stems first so `other` excludes only genuinely active stems
    pre_routes = [
        ("piano", ["acoustic_piano"], ["acoustic_piano", "electric_piano"], -38.0, 18.0),
        ("guitar", None, ["acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar", "orchestral_harp"], -38.0, 18.0),
        ("bass", ["electric_bass"], ["electric_bass"], -40.0, 20.0),
        ("drums", ["drums"], ["drums"], -40.0, 20.0),
    ]
    active_names = set()
    active_specs = []
    total_active_chunks = 0

    for s_name, prompt_insts, allowed_insts, min_rms, max_drop in pre_routes:
        s_path, spans, act_cnt = _active_spans(s_name, min_rms, max_drop)
        if s_path is None:
            continue
        active_names.add(s_name)
        total_active_chunks += sum((b - a + 1) for a, b in spans)
        active_specs.append((s_name, s_path, prompt_insts, allowed_insts, spans, act_cnt))

    # Multi-timbre `other` stem: prompt=None so model naturally identifies synths/pads/strings/folk instruments
    s_path, spans, act_cnt = _active_spans("other", -36.0, 18.0)
    if s_path is not None:
        excluded_other = {"drums", "electric_bass", "acoustic_bass", "voice"}
        if "piano" in active_names:
            excluded_other.add("acoustic_piano")
        if "guitar" in active_names:
            excluded_other.update({"acoustic_guitar", "clean_electric_guitar", "distorted_electric_guitar"})
        other_allowed = [g for g in MT3_FULL_PLUS_GROUP_NAMES if g not in excluded_other]
        total_active_chunks += sum((b - a + 1) for a, b in spans)
        active_specs.append(("other", s_path, None, other_allowed, spans, act_cnt))

    if keep_vocals:
        v_path, v_spans, v_act = _active_spans("vocals", -36.0, 16.0)
        if v_path is not None:
            total_active_chunks += sum((b - a + 1) for a, b in v_spans)
            active_specs.append(("vocals", v_path, ["voice"], ["voice"], v_spans, v_act))

    if not active_specs or total_active_chunks <= 0:
        return []

    seg = 80000
    all_events: list = []
    done_chunks_global = 0
    index_base = 0
    use_fast = speed == "fast"

    for s_name, s_path, prompt_insts, allowed_insts, spans, act_cnt in active_specs:
        stem_wav = load_audio(s_path, target_sr=16000)
        if stem_wav.dim() == 1:
            stem_wav = stem_wav.unsqueeze(0)
        stem_notes = 0
        for a, b in spans:
            span_wav = stem_wav[:, a * seg : (b + 1) * seg]
            if span_wav.shape[-1] == 0:
                continue
            span_n = b - a + 1
            bs = _auto_batch(4) if use_fast else 1
            pre = not use_fast

            def pcb(done, _tot, _sn=s_name, _sn_tot=span_n, _base=done_chunks_global):
                cur = min(total_active_chunks, _base + done)
                _emit(
                    json_progress,
                    0.22 + 0.66 * (cur / float(max(1, total_active_chunks))),
                    f"MuScriptor {size_lbl} ({quant_lbl}) transcribing {_sn} stem ({cur}/{total_active_chunks} chunks)...",
                )

            pcb(0, span_n)
            evs = _collect_masked(model, span_wav, allowed_insts, prompt_insts, bs, pre, pcb)
            offset_sec = float(a) * 5.0
            for ev in evs:
                if isinstance(ev, NoteStartEvent):
                    ev.start_time += offset_sec
                    ev.index += index_base
                    stem_notes += 1
                elif isinstance(ev, NoteEndEvent):
                    ev.end_time += offset_sec
            all_events.extend(evs)
            index_base += 1_000_000
            done_chunks_global += span_n

        print(
            f"[6stem] {s_name}: active={act_cnt}/{n_chunks} chunks, spans={spans} -> {stem_notes} notes",
            file=sys.stderr,
            flush=True,
        )

    return all_events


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
    stem_split: str = "off",
    playability: bool = True,
    style: str = "auto",
    ai_python: Optional[str] = None,
    mix_profile: str = "auto",
    role_gains: Optional[str] = None,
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
        manifest = None
        used_6stem = False
        used_split_mode = "off"
        if mode == "full" and stem_split in ("auto", "vocal-clean", "6stem") and _find_ai_python(ai_python):
            req_sep = "6stem" if stem_split == "6stem" else "vocal-clean"
            stage_sep = (
                "Separating 6 isolated stems via HTDemucs_6s..."
                if req_sep == "6stem"
                else "Cleaning vocals from mix via HTDemucs (keeping coherent instrumental)..."
            )
            _emit(json_progress, 0.06, stage_sep)
            manifest = _run_stem_separation(input_audio, tmpd, device=device, ai_python=ai_python, mode=req_sep)
            if manifest is not None and req_sep == "6stem" and os.path.isfile(manifest.get("mix_path", "")):
                used_6stem = True
                used_split_mode = "6stem"
                wav_path = manifest["mix_path"]
                dur_sec = float(manifest.get("duration_sec", 0.0))
            elif manifest is not None and req_sep == "vocal-clean" and os.path.isfile(manifest.get("mix_path", "")):
                mix_rms = float(manifest.get("mix_rms_dbfs", -60.0))
                voc_rms = float(manifest.get("vocals_rms_dbfs", -120.0))
                inst_p = manifest.get("inst_path", "")
                if voc_rms >= mix_rms - 14.0 and os.path.isfile(inst_p):
                    wav_path = inst_p
                    used_split_mode = "vocal-clean"
                else:
                    wav_path = manifest["mix_path"]
                    used_split_mode = "off"
                dur_sec = float(manifest.get("duration_sec", 0.0))
                print(
                    f"[vocal-clean] mix={mix_rms:.1f} dBFS, vocals={voc_rms:.1f} dBFS -> using {used_split_mode}",
                    file=sys.stderr,
                    flush=True,
                )
            elif stem_split in ("vocal-clean", "6stem"):
                print("Warning: stem separation unavailable; falling back to direct full-mix MuScriptor", file=sys.stderr)

        if manifest is None:
            wav_path, dur_sec = _decode_to_temp_wav(input_audio, tmpd)

        recog_manifest: Optional[dict] = None
        if (
            mode == "full"
            and not used_6stem
            and recover == "auto"
            and speed != "fast"
            and dev != "cpu"
            and _find_ai_python(ai_python)
        ):
            _emit(json_progress, 0.08, "Analyzing stems & recognizing instruments (HTDemucs + YourMT3+)...")
            recog_manifest = _run_instrument_recognizer(wav_path, tmpd, device=device, ai_python=ai_python)

        size_lbl = {"large": "1.3B", "medium": "300M", "small": "100M"}.get(model_size, model_size)
        _emit(json_progress, 0.10, f"Analyzing beat & tempo grid before loading {size_lbl}...")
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
            collected_events = []
            if used_6stem and manifest is not None:
                collected_events = _transcribe_6stems(
                    model,
                    manifest,
                    speed=speed,
                    json_progress=json_progress,
                    size_lbl=size_lbl,
                    quant_lbl=quant_lbl,
                )
                if not collected_events:
                    print("Warning: 6-stem decode returned 0 notes; falling back to full mix", file=sys.stderr)
                    used_6stem = False

            if not used_6stem:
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
                elif recog_manifest and recog_manifest.get("chunk_prompts") and not inst_filter:
                    collected_events = _collect_union_guided(
                        model,
                        wav_tensor,
                        recog_manifest,
                        1,
                        True,
                        json_progress=json_progress,
                        size_lbl=size_lbl,
                        quant_lbl=quant_lbl,
                    )
                else:
                    collected_events = _collect(model, wav_tensor, inst_filter, 1, True, main_cb)

                if do_recover:
                    try:
                        extra, recovered = _recover_missed_instruments(
                            model,
                            wav_tensor,
                            collected_events,
                            json_progress,
                            size_lbl,
                            recog_manifest=recog_manifest,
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
                playability=playability,
                style=style,
                dedup_cross_track=bool(used_6stem),
                mix_profile=mix_profile,
                role_gains=role_gains,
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
        "guided_instruments": sorted((recog_manifest or {}).get("song_counts", {}).keys()),
        "stem_split": used_split_mode,
        "playability": bool(playability),
        "style": style,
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
    parser.add_argument("--stem-split", choices=["off", "vocal-clean", "auto", "6stem"], default="off")
    parser.add_argument("--playability", choices=["on", "off"], default="on")
    parser.add_argument("--style", choices=list(STYLE_CHOICES), default="auto")
    parser.add_argument("--ai-python", default=None, help="Optional path to ai_venv Python for 6-stem isolation")
    parser.add_argument("--clean", choices=["off", "balanced", "strict"], default="balanced")
    parser.add_argument("--split-hands", dest="split_hands", action="store_true", default=True)
    parser.add_argument("--no-split-hands", dest="split_hands", action="store_false")
    parser.add_argument("--hf-token", default=None, help="Optional Hugging Face read token")
    parser.add_argument("--mix-profile", choices=list(MIX_PROFILES), default="auto")
    parser.add_argument("--role-gains", default=None, help="Optional per-role dB/% adjustments")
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
            stem_split=args.stem_split,
            playability=(args.playability == "on"),
            style=args.style,
            ai_python=args.ai_python,
            clean_level=args.clean,
            split_hands=args.split_hands,
            hf_token=args.hf_token,
            mix_profile=args.mix_profile,
            role_gains=args.role_gains,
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
