"""Selection of the PyTorch device used for training."""

import torch


def select_device(device: str = "auto") -> torch.device:
    """Return the requested device, or with ``"auto"`` the best one available.

    ``"auto"`` prefers CUDA, then Apple's MPS, then the CPU. An explicitly requested
    accelerator that this machine lacks raises ``ValueError`` instead of silently
    falling back to the CPU.

    Args:
        device: ``"auto"`` or any PyTorch device string, such as ``"cpu"``,
            ``"cuda"``, ``"cuda:1"`` or ``"mps"``.
    """
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if selected.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is not available")
    return selected
