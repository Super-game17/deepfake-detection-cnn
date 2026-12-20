from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch
from src.inference import gradcam_overlay
from src.model_utils import DEFAULT_CHECKPOINT, configure_runtime, load_checkpoint
from src.model_registry import active_checkpoint


ROOT_DIR = Path(__file__).resolve().parent.parent


def generate_gradcam(
    image_path: str | Path,
    checkpoint_path: str | Path,
    output_path: str | Path,
    device_name: str | None = None,
    target_label: str = "auto",
):
    configure_runtime()
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _ = load_checkpoint(checkpoint_path or active_checkpoint(), device)
    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Image impossible a lire: {image_path}")

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    probability, _, overlay_rgb = gradcam_overlay(model, image_rgb, str(device), target_label=target_label)
    predicted_label = "fake" if probability >= 0.5 else "real"
    selected_label = predicted_label if target_label == "auto" else target_label
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write heatmap: {output_path}")
    return {
        "image": str(image_path),
        "output": str(output_path),
        "fake_probability": probability,
        "real_probability": 1.0 - probability,
        "prediction": predicted_label,
        "target": selected_label,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Générer une heatmap Grad-CAM")
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default=str(ROOT_DIR / "outputs" / "gradcam_result.jpg"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--target", choices=["auto", "real", "fake"], default="auto")
    args = parser.parse_args()
    print(generate_gradcam(args.image, args.checkpoint, args.output, args.device, args.target))
