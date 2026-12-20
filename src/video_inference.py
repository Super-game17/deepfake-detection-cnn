from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from src.face_detector import create_face_detector
from src.inference import MAX_FACES, crop_faces_bgr, predict_faces
from src.model_utils import DEFAULT_CHECKPOINT, configure_runtime, load_checkpoint
from src.model_registry import active_checkpoint

INFERENCE_RUNTIME_VERSION = 2

FRAME_INTERVAL = 15
DEFAULT_MAX_FRAMES = 24


def sample_frame_indices(total_frames, max_frames=DEFAULT_MAX_FRAMES, frame_interval=FRAME_INTERVAL):
    if max_frames < 1 or frame_interval < 1:
        raise ValueError("Frame count and frame interval must be positive.")
    if total_frames <= 0:
        return []
    count = min(max_frames, max(1, (total_frames + frame_interval - 1) // frame_interval))
    return np.linspace(0, total_frames - 1, count, dtype=int).tolist()


def analyze_video_frames(video_path, model, detector, device_name, *,
                         max_frames=DEFAULT_MAX_FRAMES, frame_interval=FRAME_INTERVAL,
                         progress_callback=None, batch_size=16):
    """Sample across the entire clip and classify faces in bounded batches."""
    if max_frames < 1 or frame_interval < 1 or batch_size < 1:
        raise ValueError("Frame limits, interval, and batch size must be positive.")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError("The video file could not be opened.")
    start = time.perf_counter()
    scores, pending, owners = [], [], []
    best_crop, best_gap, best_probability = None, -1.0, None
    sampled = 0

    def flush():
        nonlocal best_crop, best_gap, best_probability
        if not pending:
            return
        probabilities = predict_faces(model, pending, device_name)
        for crop, owner, probability in zip(pending, owners, probabilities):
            scores[owner].append(float(probability))
            gap = abs(float(probability) - 0.5)
            if gap > best_gap:
                best_crop, best_gap, best_probability = crop, gap, float(probability)
        pending.clear()
        owners.clear()

    try:
        total_frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        indices = sample_frame_indices(total_frames, max_frames, frame_interval)
        # Some containers do not report a frame count. Read a bounded prefix.
        if not indices:
            indices = [i * frame_interval for i in range(max_frames)]
        next_frame = 0
        for position, index in enumerate(indices):
            if total_frames and index != next_frame:
                if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                    raise ValueError("This video cannot seek to sampled frames. Try converting it to MP4.")
            elif not total_frames:
                while next_frame < index:
                    if not capture.grab():
                        break
                    next_frame += 1
            success, frame = capture.read()
            if not success:
                break
            next_frame = index + 1
            sampled += 1
            crops, _ = crop_faces_bgr(frame, detector, MAX_FACES)
            if crops:
                owner = len(scores)
                scores.append([])
                for crop in crops:
                    pending.append(crop)
                    owners.append(owner)
                    if len(pending) >= batch_size:
                        flush()
            if progress_callback:
                progress_callback(0.95 * (position + 1) / len(indices), sampled)
        flush()
    finally:
        capture.release()
    if progress_callback:
        progress_callback(1.0, sampled)
    frame_scores = [float(np.mean(values)) for values in scores if values]
    return {
        "fake_probability": float(np.mean(frame_scores)) if frame_scores else None,
        "frames": len(frame_scores), "sampled_frames": sampled,
        "total_frames": total_frames, "best_crop": best_crop,
        "best_probability": best_probability,
        "elapsed_seconds": time.perf_counter() - start,
    }


def analyze_video(video_path: str | Path, checkpoint_path: str | Path | None = None,
                  frame_interval: int = FRAME_INTERVAL, device_name: str | None = None,
                  max_frames: int = DEFAULT_MAX_FRAMES, detector_backend: str = "auto"):
    configure_runtime()
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, model_name = load_checkpoint(checkpoint_path or active_checkpoint(), device)
    detector = create_face_detector(str(device), detector_backend)
    result = analyze_video_frames(video_path, model, detector, str(device),
                                  frame_interval=frame_interval, max_frames=max_frames)
    probability = result["fake_probability"]
    return {
        "video": str(video_path), "model": model_name, "detector": detector.name,
        "frames_with_faces": result["frames"], "sampled_frames": result["sampled_frames"],
        "fake_probability": probability,
        "real_probability": None if probability is None else 1.0 - probability,
        "prediction": "no_face" if probability is None else ("fake" if probability >= 0.5 else "real"),
        "elapsed_seconds": result["elapsed_seconds"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze a bounded sample across a video.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--frame-interval", type=int, default=FRAME_INTERVAL)
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--detector", choices=["auto", "yunet", "scrfd"], default="auto")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    print(analyze_video(args.video, args.checkpoint, args.frame_interval, args.device,
                        args.max_frames, args.detector))
