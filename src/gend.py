"""Offline adapter for the authors' GenD CLIP model (WACV 2026, MIT).

Architecture and preprocessing follow https://github.com/yermandy/GenD at the
revision recorded in assets/gend_clip/provenance.json. No remote Python code is
executed, no redundant CLIP text weights are downloaded, and safetensors loads
strictly into the expected vision encoder and normalized two-class head.
"""

import json
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


DEFAULT_DIR = Path(__file__).resolve().parents[1] / "assets/gend_clip"


def align_gend_face(frame_bgr, landmarks, scale=1.3):
    """Five-point alignment following the authors' detector.py template/scale.

    Landmarks come from bundled YuNet rather than upstream RetinaFace. That
    detector substitution is recorded in the comparison and must be evaluated.
    """
    points = np.asarray(landmarks, dtype=np.float32).copy()
    if points.shape != (5, 2) or not np.isfinite(points).all() or scale <= 0:
        raise ValueError("Alignment requires five finite landmarks and a positive scale.")
    points[:2] = points[:2][np.argsort(points[:2, 0])]
    points[3:] = points[3:][np.argsort(points[3:, 0])]
    template = np.array([[0.34, 0.46], [0.66, 0.46], [0.5, 0.64],
                         [0.37, 0.82], [0.63, 0.82]], dtype=np.float32)
    pairs = np.triu_indices(5, k=1)
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1)[pairs]
    reference = np.linalg.norm(template[:, None] - template[None, :], axis=-1)[pairs]
    size = int(round(float(np.mean(distances / reference)) * scale))
    if not 16 <= size <= 8192:
        raise ValueError("Landmarks produce an invalid aligned face size.")
    destination = (template + (scale - 1) / 2) / scale * size
    transform, _ = cv2.estimateAffinePartial2D(points, destination, method=cv2.LMEDS)
    if transform is None or not np.isfinite(transform).all():
        raise ValueError("Could not align these facial landmarks.")
    return cv2.warpAffine(frame_bgr, transform, (size, size), flags=cv2.INTER_LINEAR)


def gend_crops(frame_bgr, detector, max_faces=4):
    """Return RGB aligned faces, largest first, from the local YuNet detector."""
    height, width = frame_bgr.shape[:2]
    scale = min(1.0, 640.0 / max(height, width))
    size = (max(32, round(width * scale)), max(32, round(height * scale)))
    image = cv2.resize(frame_bgr, size) if size != (width, height) else frame_bgr
    with detector.lock:
        detector.detector.setInputSize(size)
        _, rows = detector.detector.detect(image)
    if rows is None:
        return []
    crops = []
    for row in sorted(rows, key=lambda item: float(item[2] * item[3]), reverse=True):
        if (not np.isfinite(row).all() or row[-1] < 0.5 or
                min(row[2] * width / size[0], row[3] * height / size[1]) < 40):
            continue
        landmarks = row[4:14].reshape(5, 2).copy()
        landmarks[:, 0] *= width / size[0]
        landmarks[:, 1] *= height / size[1]
        try:
            aligned = align_gend_face(frame_bgr, landmarks)
        except ValueError:
            continue
        crops.append(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))
        if len(crops) == max_faces:
            break
    return crops


class GenDCLIP(nn.Module):
    def __init__(self, vision_config, processor):
        super().__init__()
        from transformers import CLIPVisionConfig, CLIPVisionModel

        config = CLIPVisionConfig(**vision_config)
        self.encoder = CLIPVisionModel(config)
        self.classifier = nn.Linear(config.hidden_size, 2)
        self.processor = processor
        self.score_temperature = 1.0
        self.inference_lock = RLock()

    def preprocess_face(self, rgb):
        return self.processor(images=Image.fromarray(np.asarray(rgb, dtype=np.uint8)),
                              return_tensors="pt")["pixel_values"][0]

    def forward(self, batch):
        features = self.encoder(pixel_values=batch).pooler_output
        logits = self.classifier(F.normalize(features, p=2, dim=1)).float()
        # sigmoid(fake_logit - real_logit) equals two-class softmax(fake_logit).
        return (logits[:, 1] - logits[:, 0]).unsqueeze(1)


def map_gend_state(state):
    mapped = {}
    for key, value in state.items():
        if key.startswith("feature_extractor.vision_model."):
            mapped["encoder.vision_model." + key.removeprefix("feature_extractor.vision_model.")] = value
        elif key.startswith("model.linear."):
            mapped["classifier." + key.removeprefix("model.linear.")] = value
        elif key != "feature_extractor.visual_projection.weight":
            raise ValueError(f"Unexpected tensor in GenD checkpoint: {key}")
    return mapped


def load_gend(device_name="cpu", model_dir=DEFAULT_DIR):
    from safetensors.torch import load_file
    from transformers import CLIPImageProcessor

    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    if config.get("backbone") != "openai/clip-vit-large-patch14" or config.get("head") != "LinearNorm":
        raise ValueError("The GenD adapter requires the published CLIP-L/14 LinearNorm checkpoint.")
    vision_config = json.loads((model_dir / "clip_config.json").read_text())["vision_config"]
    processor = CLIPImageProcessor.from_json_file(model_dir / "preprocessor_config.json")
    model = GenDCLIP(vision_config, processor)
    model.load_state_dict(map_gend_state(load_file(str(model_dir / "model.safetensors"))), strict=True)
    model.to(device_name).eval()
    return model


def predict_gend(model, crops, device_name="cpu", batch_size=16):
    if not crops:
        return np.empty(0, dtype=np.float32)
    scores = []
    for offset in range(0, len(crops), batch_size):
        batch = torch.stack([model.preprocess_face(crop) for crop in crops[offset:offset + batch_size]]).to(device_name)
        with model.inference_lock, torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device_name).startswith("cuda")):
                score = torch.sigmoid(model(batch)).reshape(-1).cpu().float().numpy()
        scores.append(score)
    return np.concatenate(scores)
