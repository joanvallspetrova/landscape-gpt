"""Data conversion, device selection, and checkpoint I/O shared by the CLIs."""

from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save_atomic(value, path):
    # A complete file replaces the old checkpoint only after serialization.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(value, temporary)
        # Windows can briefly lock a checkpoint while another process reads it.
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                break
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 5:
                    raise
                time.sleep(0.05 * 2**attempt)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path):
    if not path.is_file():
        raise ValueError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def to_images(array, device):
    return torch.from_numpy(np.array(array, copy=True)).to(device).permute(0, 3, 1, 2).float() / 255


def device_for(choice):
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation.")
    return torch.device(choice)


def autocast_for(device):
    # Keep weights and optimizer state in FP32. BF16 reduces temporary memory
    # on supported GPUs and has enough range to train without a loss scaler.
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()
