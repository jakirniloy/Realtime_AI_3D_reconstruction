"""
Utility: GPU helpers
Detect and log GPU availability for PyTorch.
"""

import logging
log = logging.getLogger("GPU")


def get_device(use_gpu: bool = True):
    """Return the best available torch device."""
    try:
        import torch
        if use_gpu and torch.cuda.is_available():
            device = torch.device("cuda")
        elif use_gpu and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")  # Apple Silicon
        else:
            device = torch.device("cpu")
        return device
    except ImportError:
        return "cpu"


def print_gpu_info(device):
    """Log GPU memory and name."""
    try:
        import torch
        if str(device) == "cuda":
            name = torch.cuda.get_device_name(0)
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            log.info(f"GPU: {name} ({total:.1f} GB VRAM)")
        elif str(device) == "mps":
            log.info("GPU: Apple Silicon MPS")
        else:
            log.info("Running on CPU (no CUDA/MPS detected)")
    except Exception:
        pass
