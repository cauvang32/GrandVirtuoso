"""GPU / CUDA device inspection helper."""

from __future__ import annotations

from typing import Dict


def get_gpu_info() -> Dict[str, object]:
    info: Dict[str, object] = {
        "cuda_available": False,
        "device_name": "CPU",
        "vram_mb": 0,
        "torch_version": "unknown",
    }
    try:
        import torch

        info["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["cuda_available"] = True
            info["device_name"] = torch.cuda.get_device_name(0)
            info["vram_mb"] = int(props.total_memory // (1024 * 1024))
    except Exception as exc:
        info["error"] = str(exc)
    return info
