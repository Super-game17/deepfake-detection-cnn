"""Prediction and explanation helpers without training-time imports."""

from contextlib import nullcontext

import cv2
import numpy as np
import torch

INFERENCE_RUNTIME_VERSION = 2

MIN_CONFIDENCE = 0.50
MIN_FACE_SIZE = 60
MAX_FACES = 4
MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32) * 255
INV_STD = 1 / (np.array((0.229, 0.224, 0.225), dtype=np.float32) * 255)


def to_tensor(face_rgb):
    # Match the training/evaluation transform: linear resize, ImageNet normalize.
    image = cv2.resize(face_rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    image = (image.astype(np.float32) - MEAN) * INV_STD
    return torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))


def crop_faces_bgr(frame_bgr, detector, max_faces=MAX_FACES):
    faces = sorted(detector.get(frame_bgr),
                   key=lambda f: float(np.prod(f.bbox[2:] - f.bbox[:2])), reverse=True)
    height, width = frame_bgr.shape[:2]
    crops = []
    usable = 0
    for face in faces:
        if not np.isfinite(face.bbox).all() or not np.isfinite(face.det_score):
            continue
        x1, y1, x2, y2 = face.bbox.astype(int)
        box_w, box_h = x2 - x1, y2 - y1
        if face.det_score < MIN_CONFIDENCE or min(box_w, box_h) < MIN_FACE_SIZE:
            continue
        margin_x, margin_y = int(box_w * 0.1), int(box_h * 0.1)
        left, right = max(0, x1 - margin_x), min(width, x2 + margin_x)
        top, bottom = max(0, y1 - margin_y), min(height, y2 + margin_y)
        if left >= right or top >= bottom:
            continue
        usable += 1
        if max_faces is None or len(crops) < max_faces:
            crops.append(cv2.cvtColor(frame_bgr[top:bottom, left:right], cv2.COLOR_BGR2RGB))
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


def gradcam_overlay(model, face_rgb, device_name, fake_probability=None, target_label="auto"):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    tensor = to_tensor(face_rgb).unsqueeze(0).to(device_name)
    explanation_model = getattr(model, "explanation_model", model)
    if hasattr(explanation_model, "layer4"):
        layer = explanation_model.layer4[-1]
    elif hasattr(explanation_model, "features"):
        layer = explanation_model.features[-1][-1]
    else:
        raise ValueError("Heatmaps support ResNet-50 and ConvNeXt-Tiny.")
    with model_lock(model), torch.enable_grad():
        if fake_probability is None:
            with torch.no_grad():
                fake_probability = torch.sigmoid(model(tensor) / getattr(model, "score_temperature", 1.0)).item()
        label = ("fake" if fake_probability >= 0.5 else "real") if target_label == "auto" else target_label
        if label not in {"real", "fake"}:
            raise ValueError("Choose auto, real, or fake for the heatmap target.")
        target = ClassifierOutputTarget(0) if label == "fake" else RealClassTarget()
        try:
            with GradCAM(model=model, target_layers=[layer]) as cam_generator:
                cam = cam_generator(input_tensor=tensor, targets=[target])[0]
        finally:
            model.zero_grad(set_to_none=True)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    base = cv2.resize(face_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    return float(fake_probability), base, cv2.addWeighted(base, 0.55, heat, 0.45, 0)
