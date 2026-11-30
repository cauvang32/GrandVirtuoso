"""Hardware & Compute Profile Inspection (NVIDIA CUDA, AMD ROCm, Integrated GPU, CPU Auto Mode)."""

from __future__ import annotations

import gc
import os
import sys
from typing import Any, Dict, Optional


def _get_system_ram_gb() -> float:
    try:
        if sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(float(stat.ullTotalPhys) / (1024.0 ** 3), 1)
        elif os.path.isfile("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(float(kb) / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    return 0.0


def _compute_tier_params(
    backend: str,
    gpu_vendor: str,
    device_name: str,
    vram_mb: int,
    cpu_cores: int,
    ram_gb: float,
) -> Dict[str, Any]:
    if backend in ("cuda", "rocm"):
        if vram_mb >= 6000:
            tier = "high"
            bsz = 8
            shifts = 1
            rec_mode = "ensemble"
        elif vram_mb >= 3500:
            tier = "medium"
            bsz = 4
            shifts = 1
            rec_mode = "solo"
        else:
            tier = "integrated"
            bsz = 2
            shifts = 0
            rec_mode = "solo"
        disp_label = "AMD GPU" if backend == "rocm" else "NVIDIA GPU"
        short_name = device_name.replace("NVIDIA GeForce ", "").replace("AMD Radeon ", "")
        badge = f"{disp_label} ({short_name}) • {vram_mb} MB (Auto: {tier.capitalize()})"
    elif backend in ("xpu", "directml", "mps"):
        tier = "integrated"
        bsz = 2
        shifts = 0
        rec_mode = "solo"
        disp_label = "Integrated GPU"
        badge = f"{gpu_vendor} • {device_name} (Auto: Balanced)"
    else:
        tier = "cpu"
        bsz = 1
        shifts = 0
        rec_mode = "solo"
        disp_label = "CPU"
        ram_str = f" • {ram_gb} GB RAM" if ram_gb > 0 else ""
        badge = f"CPU • {cpu_cores} Cores{ram_str} (Auto: Low-Memory)"

    return {
        "tier": tier,
        "yourmt3_bsz": bsz,
        "demucs_shifts": shifts,
        "recommended_mode": rec_mode,
        "display_label": disp_label,
        "badge_text": badge,
    }


def _detect_hardware() -> Dict[str, Any]:
    cpu_cores = os.cpu_count() or 4
    ram_gb = _get_system_ram_gb()
    hw: Dict[str, Any] = {
        "cuda_available": False,
        "rocm_available": False,
        "xpu_available": False,
        "directml_available": False,
        "mps_available": False,
        "igpu_available": False,
        "backend": "cpu",
        "gpu_vendor": "CPU",
        "device_name": f"CPU ({cpu_cores} cores)",
        "vram_mb": 0,
        "cpu_cores": cpu_cores,
        "ram_gb": ram_gb,
        "torch_version": "unknown",
    }
    try:
        import torch

        hw["torch_version"] = torch.__version__

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            name = str(torch.cuda.get_device_name(0))
            vram = int(props.total_memory // (1024 * 1024))
            is_rocm = bool(getattr(torch.version, "hip", None))
            hw["cuda_available"] = not is_rocm
            hw["rocm_available"] = is_rocm
            hw["backend"] = "rocm" if is_rocm else "cuda"
            hw["gpu_vendor"] = "AMD GPU" if is_rocm else "NVIDIA GPU"
            hw["device_name"] = name
            hw["vram_mb"] = vram

        if hasattr(torch, "xpu") and torch.xpu.is_available():
            hw["xpu_available"] = True
            hw["igpu_available"] = True
            if hw["backend"] == "cpu":
                x_name = "Intel Integrated / Arc GPU"
                x_vram = 0
                try:
                    x_name = str(torch.xpu.get_device_name(0))
                    x_props = torch.xpu.get_device_properties(0)
                    x_vram = int(getattr(x_props, "total_memory", 0) // (1024 * 1024))
                except Exception:
                    pass
                hw["backend"] = "xpu"
                hw["gpu_vendor"] = "Integrated / Intel GPU"
                hw["device_name"] = x_name
                hw["vram_mb"] = x_vram

        try:
            import torch_directml  # type: ignore

            if torch_directml.is_available():
                hw["directml_available"] = True
                hw["igpu_available"] = True
                if hw["backend"] == "cpu":
                    d_name = "DirectML Integrated GPU"
                    try:
                        d_name = str(torch_directml.device_name(0))
                    except Exception:
                        pass
                    hw["backend"] = "directml"
                    hw["gpu_vendor"] = "Integrated GPU (DirectML)"
                    hw["device_name"] = d_name
        except ImportError:
            pass

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            hw["mps_available"] = True
            hw["igpu_available"] = True
            if hw["backend"] == "cpu":
                hw["backend"] = "mps"
                hw["gpu_vendor"] = "Integrated GPU (Apple MPS)"
                hw["device_name"] = "Apple Silicon GPU"
    except Exception as exc:
        hw["error"] = str(exc)

    return hw


def get_gpu_info() -> Dict[str, Any]:
    """Return JSON-serializable hardware capabilities and Auto compute profile."""
    hw = _detect_hardware()
    prof = _compute_tier_params(
        backend=hw["backend"],
        gpu_vendor=hw["gpu_vendor"],
        device_name=hw["device_name"],
        vram_mb=hw["vram_mb"],
        cpu_cores=hw["cpu_cores"],
        ram_gb=hw["ram_gb"],
    )
    hw["auto_profile"] = prof
    return hw


def resolve_compute_profile(requested: str = "auto") -> Dict[str, Any]:
    """Resolve user request ('auto', 'cuda', 'igpu', 'xpu', 'directml', 'mps', 'cpu') into runtime profile."""
    req = (requested or "auto").strip().lower()
    hw = _detect_hardware()

    chosen_backend = "cpu"
    gpu_vendor = "CPU"
    device_name = f"CPU ({hw['cpu_cores']} cores)"
    vram_mb = 0
    torch_dev: Any = "cpu"

    def _select_cuda_or_rocm() -> bool:
        nonlocal chosen_backend, gpu_vendor, device_name, vram_mb, torch_dev
        if hw["cuda_available"] or hw["rocm_available"]:
            chosen_backend = "rocm" if hw["rocm_available"] else "cuda"
            gpu_vendor = hw["gpu_vendor"] if hw["backend"] in ("cuda", "rocm") else "NVIDIA GPU"
            try:
                import torch

                props = torch.cuda.get_device_properties(0)
                device_name = str(torch.cuda.get_device_name(0))
                vram_mb = int(props.total_memory // (1024 * 1024))
            except Exception:
                device_name = str(hw["device_name"])
                vram_mb = int(hw["vram_mb"])
            torch_dev = "cuda"
            return True
        return False

    def _select_igpu(preferred: Optional[str] = None) -> bool:
        nonlocal chosen_backend, gpu_vendor, device_name, vram_mb, torch_dev
        order = [preferred] if preferred in ("xpu", "directml", "mps") else ["xpu", "directml", "mps"]
        for cand in order:
            if cand == "xpu" and hw["xpu_available"]:
                chosen_backend = "xpu"
                gpu_vendor = "Integrated / Intel GPU"
                torch_dev = "xpu"
                try:
                    import torch

                    device_name = str(torch.xpu.get_device_name(0))
                    vram_mb = int(getattr(torch.xpu.get_device_properties(0), "total_memory", 0) // (1024 * 1024))
                except Exception:
                    device_name = "Intel Integrated / Arc GPU"
                return True
            if cand == "directml" and hw["directml_available"]:
                try:
                    import torch_directml  # type: ignore

                    chosen_backend = "directml"
                    gpu_vendor = "Integrated GPU (DirectML)"
                    torch_dev = torch_directml.device()
                    device_name = str(torch_directml.device_name(0))
                    return True
                except Exception:
                    continue
            if cand == "mps" and hw["mps_available"]:
                chosen_backend = "mps"
                gpu_vendor = "Integrated GPU (Apple MPS)"
                device_name = "Apple Silicon GPU"
                torch_dev = "mps"
                return True
        return False

    if req == "auto":
        if not _select_cuda_or_rocm():
            _select_igpu()
    elif req in ("cuda", "rocm", "gpu"):
        if not _select_cuda_or_rocm():
            _select_igpu()
    elif req in ("igpu", "xpu", "directml", "mps"):
        _select_igpu(None if req == "igpu" else req)

    if chosen_backend == "cpu":
        try:
            import torch

            torch.set_num_threads(max(1, min(int(hw["cpu_cores"]), 8)))
        except Exception:
            pass

    params = _compute_tier_params(
        backend=chosen_backend,
        gpu_vendor=gpu_vendor,
        device_name=device_name,
        vram_mb=vram_mb,
        cpu_cores=int(hw["cpu_cores"]),
        ram_gb=float(hw["ram_gb"]),
    )
    params.update(
        {
            "requested": req,
            "backend": chosen_backend,
            "gpu_vendor": gpu_vendor,
            "device_name": device_name,
            "vram_mb": vram_mb,
            "cpu_cores": hw["cpu_cores"],
            "ram_gb": hw["ram_gb"],
            "torch_device": torch_dev,
            "is_cpu": chosen_backend == "cpu",
        }
    )
    return params


def clear_accelerator_cache(backend: str) -> None:
    """Release accelerator memory caches cleanly across CUDA/ROCm/XPU/MPS."""
    gc.collect()
    try:
        import torch

        if backend in ("cuda", "rocm") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif backend == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()
        elif backend == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
    except Exception:
        pass
