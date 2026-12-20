"""Prediction and explanation helpers without training-time imports."""

from contextlib import nullcontext

import cv2
import numpy as np
import torch

INFERENCE_RUNTIME_VERSION = 3

MIN_CONFIDENCE = 0.50
MIN_FACE_SIZE = 60
MAX_FACES = 4
# Margins around a YuNet box that reproduce the geometry of the stored SCRFD
# training crops (SCRFD box + 10% per side). Measured on 3,000 stored crops:
# YuNet's box covers a median 80.7% of the crop width and 90.3% of its height.
# See reports/crop-geometry.json for the measurement and its re-detection check.
CROP_MARGIN_X = 0.1005
CROP_MARGIN_Y = 0.0870
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32) * 255
INV_STD = 1 / (np.array((0.229, 0.224, 0.225), dtype=np.float32) * 255)


def to_tensor(face_rgb):
    # Training crops were shrunk with area interpolation when they were exported;
    # use the same filter for downscaling so inference does not add aliasing.
    height, width = face_rgb.shape[:2]
    interpolation = cv2.INTER_AREA if height > 224 or width > 224 else cv2.INTER_LINEAR
    image = cv2.resize(face_rgb, (224, 224), interpolation=interpolation)
    image = (image.astype(np.float32) - MEAN) * INV_STD
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))


def face_crop_box(bbox, width, height):
    """Return the clamped crop rectangle used for training-compatible crops."""
    x1, y1, x2, y2 = (float(value) for value in bbox[:4])
    box_w, box_h = x2 - x1, y2 - y1
    left = int(round(x1 - box_w * CROP_MARGIN_X))
    right = int(round(x2 + box_w * CROP_MARGIN_X))
    top = int(round(y1 - box_h * CROP_MARGIN_Y))
    bottom = int(round(y2 + box_h * CROP_MARGIN_Y))
    return max(0, left), max(0, top), min(width, right), min(height, bottom)


def detect_faces(frame_bgr, detector, max_faces=MAX_FACES):
    """Detect usable faces, largest first. Returns (crops_rgb, boxes, usable_count)."""
    faces = sorted(detector.get(frame_bgr),
                   key=lambda f: float(np.prod(f.bbox[2:4] - f.bbox[:2])), reverse=True)
    height, width = frame_bgr.shape[:2]
    crops, boxes = [], []
    usable = 0
    for face in faces:
        if not np.isfinite(face.bbox).all() or not np.isfinite(face.det_score):
            continue
        box_w, box_h = float(face.bbox[2] - face.bbox[0]), float(face.bbox[3] - face.bbox[1])
        if face.det_score < MIN_CONFIDENCE or min(box_w, box_h) < MIN_FACE_SIZE:
            continue
        left, top, right, bottom = face_crop_box(face.bbox, width, height)
        if left >= right or top >= bottom:
            continue
        usable += 1
        if max_faces is None or len(crops) < max_faces:
            crops.append(cv2.cvtColor(frame_bgr[top:bottom, left:right], cv2.COLOR_BGR2RGB))
            boxes.append((left, top, right, bottom))
    return crops, boxes, usable


def crop_faces_bgr(frame_bgr, detector, max_faces=MAX_FACES):
    crops, _, usable = detect_faces(frame_bgr, detector, max_faces)
    return crops, usable


def model_lock(model):
    return getattr(model, "inference_lock", nullcontext())


def predict_faces(model, crops, device_name):
    if not crops:
        return np.empty(0, dtype=np.float32)
    batch = torch.stack([to_tensor(crop) for crop in crops]).to(device_name)
    if torch.device(device_name).type == "cuda":
        batch = batch.contiguous(memory_format=torch.channels_last)
    with model_lock(model), torch.inference_mode():
        return torch.sigmoid(model(batch) / getattr(model, "score_temperature", 1.0)).reshape(-1).cpu().numpy()


class RealClassTarget:
    def __call__(self, model_output):
        return -model_output[0] if model_output.ndim == 1 else -model_output[:, 0]


def _target_layer(network):
    if hasattr(network, "layer4"):
        return network.layer4[-1]
    if hasattr(network, "features"):
        return network.features[-1][-1]
    raise ValueError("Heatmaps support ResNet-50 and ConvNeXt-Tiny.")


def gradcam_overlay(model, face_rgb, device_name, fake_probability=None, target_label="auto"):
    """Grad-CAM over the face. For an ensemble, each member's map is computed
    on its own logit and the maps are averaged with the ensemble weights, so
    every model that contributes to the score also contributes to the map."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    tensor = to_tensor(face_rgb).unsqueeze(0).to(device_name)
    members = list(getattr(model, "members", []))
    weights = getattr(model, "weights", None)
    parts = ([(member, float(weight)) for member, weight in zip(members, weights.tolist()) if weight > 0]
             if members else [(model, 1.0)])
    with model_lock(model), torch.enable_grad():
        if fake_probability is None:
            with torch.no_grad():
                fake_probability = torch.sigmoid(model(tensor) / getattr(model, "score_temperature", 1.0)).item()
        label = ("fake" if fake_probability >= 0.5 else "real") if target_label == "auto" else target_label
        if label not in {"real", "fake"}:
            raise ValueError("Choose auto, real, or fake for the heatmap target.")
        target = ClassifierOutputTarget(0) if label == "fake" else RealClassTarget()
        cam = np.zeros((224, 224), dtype=np.float32)
        try:
            for network, weight in parts:
                with GradCAM(model=network, target_layers=[_target_layer(network)]) as cam_generator:
                    cam += weight * cam_generator(input_tensor=tensor, targets=[target])[0]
        finally:
            model.zero_grad(set_to_none=True)
        cam /= max(1e-8, sum(weight for _, weight in parts))
        if cam.max() > 0:
            cam = cam / cam.max()
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    base = cv2.resize(face_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    return float(fake_probability), base, cv2.addWeighted(base, 0.55, heat, 0.45, 0)
