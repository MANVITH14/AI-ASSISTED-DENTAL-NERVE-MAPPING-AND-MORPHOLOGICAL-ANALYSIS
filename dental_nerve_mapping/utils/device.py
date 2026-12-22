import torch
import logging
from typing import Tuple


def auto_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1024 ** 3
        logging.info(f"CUDA available: {gpu_name} ({gpu_mem:.1f} GB)")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        logging.info("MPS (Apple Silicon) available")
    else:
        device = torch.device("cpu")
        logging.info("No GPU found, using CPU")
    return device


def device_summary(device: torch.device) -> dict:
    info = {"device": str(device), "type": "cpu"}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update({
            "type": "cuda",
            "name": props.name,
            "memory_gb": round(props.total_mem / 1024 ** 3, 2),
            "cuda_version": torch.version.cuda,
            "compute_capability": f"{props.major}.{props.minor}",
        })
    elif device.type == "mps":
        info.update({"type": "mps"})
    return info


def get_optimal_precision(device: torch.device) -> torch.dtype:
    if device.type == "cuda":
        cap = torch.cuda.get_device_capability(device)
        if cap[0] >= 7:
            return torch.float16
        return torch.float32
    return torch.float32


def get_amp_context(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    elif device.type == "mps":
        return torch.amp.autocast(device_type="mps", dtype=torch.float16)
    return torch.amp.autocast(device_type="cpu", enabled=False)


def estimate_batch_size(image_size: Tuple[int, int],
                        model_params_m: float = 10,
                        target_memory_gb: float = 12) -> int:
    h, w = image_size
    mem_per_sample = (h * w * 3 * 4 * 3) / 1024 ** 3
    overhead_gb = 2.0 + model_params_m * 0.002
    available = target_memory_gb - overhead_gb
    bs = max(1, int(available / mem_per_sample))
    return min(bs, 32)
