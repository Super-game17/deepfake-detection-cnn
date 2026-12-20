from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch

from src.inference import predict_faces
from src.model_utils import DEFAULT_CHECKPOINT, configure_runtime, load_checkpoint
from src.model_registry import active_checkpoint

ROOT_DIR = Path(__file__).resolve().parent.parent


def predict_image(
    image_path: str | Path,
    checkpoint_path: str | Path | None = None,
    threshold: float = 0.5,
    device_name: str | None = None,
) -> dict:
    configure_runtime()
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    device = torch.device(device_name or "cpu")
    image_path = Path(image_path)
    checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else active_checkpoint()

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Image impossible a lire: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    model, model_name = load_checkpoint(checkpoint_path, device)
    fake_probability = float(predict_faces(model, [image], str(device))[0])

    prediction = "FAKE" if fake_probability >= threshold else "REAL"
    return {
        "image": str(image_path),
        "model": model_name,
        "prediction": prediction,
        "fake_probability": fake_probability,
        "real_probability": 1.0 - fake_probability,
        "threshold": threshold,
        "device": str(device),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predire REAL ou FAKE pour une image.")
    parser.add_argument("--image", required=True, help="Chemin vers l'image a classifier.")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        raise SystemExit("--threshold doit etre compris entre 0 et 1.")
    print(predict_image(args.image, args.checkpoint, args.threshold, args.device))
