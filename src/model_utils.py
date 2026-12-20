from __future__ import annotations

from pathlib import Path
import math
import pickle
from threading import RLock

import torch

from src.models import ProbabilityEnsemble, build_model

INFERENCE_RUNTIME_VERSION = 2

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = ROOT_DIR / "exp_convnext" / "best_model.pth"


def configure_runtime() -> None:
    """Avoid oversubscribing CPU cores for small interactive batches."""
    import os
    import cv2

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    cv2.setNumThreads(2)


def load_checkpoint(checkpoint_path: str | Path, device: torch.device):
    # Training checkpoints contain NumPy metric values as well as tensors.
    # Only load checkpoints produced by this project or another trusted source.
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except (pickle.UnpicklingError, EOFError, RuntimeError, UnicodeDecodeError) as error:
        raise ValueError(
            f"Checkpoint is unreadable or corrupted: {checkpoint_path}. "
            "Restore the original binary .pth file; copying it as text destroys model weights."
        ) from error
    model_name = checkpoint.get("model_name", "resnet50") if isinstance(checkpoint, dict) else "resnet50"
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    temperature = float(checkpoint.get("temperature", 1.0)) if isinstance(checkpoint, dict) else 1.0
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Checkpoint score temperature must be finite and positive.")
    if isinstance(checkpoint, dict) and "class_to_idx" in checkpoint:
        if checkpoint["class_to_idx"] != {"real": 0, "fake": 1}:
            raise ValueError("Checkpoint labels do not match real=0, fake=1.")
    if model_name == "ensemble":
        names = checkpoint.get("member_model_names", [])
        if not 1 <= len(names) <= 4:
            raise ValueError("Ensemble checkpoint must declare one to four member architectures.")
        calibration = checkpoint.get("fusion_calibration", {})
        model = ProbabilityEnsemble([build_model(name, pretrained=False) for name in names],
                                    checkpoint["member_weights"], checkpoint["member_temperatures"],
                                    calibration.get("temperature", 1.0), calibration.get("bias", 0.0))
    else:
        model = build_model(model_name=model_name, pretrained=False)
    model.load_state_dict(state_dict)
    if isinstance(model, ProbabilityEnsemble):
        model.validate_configuration()
    model.to(device)
    if torch.device(device).type == "cuda":
        model.to(memory_format=torch.channels_last)
    model.eval()
    model.score_temperature = temperature
    # Streamlit shares cached models between sessions. Grad-CAM installs hooks,
    # so predictions and explanations must not use the same model concurrently.
    model.inference_lock = RLock()
    return model, model_name
