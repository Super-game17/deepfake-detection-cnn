from __future__ import annotations

from pathlib import Path
import math
import pickle
from threading import RLock

import torch

from src.models import ProbabilityEnsemble, build_model

INFERENCE_RUNTIME_VERSION = 3

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = ROOT_DIR / "exp_convnext" / "best_model.pth"


def configure_runtime() -> None:
    """Avoid oversubscribing CPU cores for small interactive batches."""
    import os
    import cv2

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    cv2.setNumThreads(2)


def valid_bounds(bounds, default=(0.4, 0.6)):
    """(low, high) of the UNCERTAIN zone; anything malformed falls back to ``default``."""
    try:
        low, high = float(bounds["low"]), float(bounds["high"])
    except (TypeError, KeyError, ValueError):
        return default
    return (low, high) if 0 < low <= 0.5 <= high < 1 else default


def load_checkpoint(checkpoint_path: str | Path, device: torch.device, allow_pickle: bool = True):
    """Load a project checkpoint. Exported app models (src/finalize_model.py)
    hold only tensors, numbers and strings and load without pickle code.
    Training checkpoints also hold NumPy values and need ``allow_pickle``:
    only use that for files this project produced. Downloaded files must be
    loaded with ``allow_pickle=False``."""
    try:
        try:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError:
            if not allow_pickle:
                raise ValueError(f"{checkpoint_path} contains Python objects besides weights; "
                                 "refusing to load a file that may come from a download.") from None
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
    stored = checkpoint if isinstance(checkpoint, dict) else {}
    model.decision_thresholds = valid_bounds(stored.get("decision_thresholds"))
    model.video_decision_thresholds = valid_bounds(stored.get("video_decision_thresholds"),
                                                   model.decision_thresholds)
    # Streamlit shares cached models between sessions. Grad-CAM installs hooks,
    # so predictions and explanations must not use the same model concurrently.
    model.inference_lock = RLock()
    return model, model_name
