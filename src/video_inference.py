from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from src.face_detector import create_face_detector
from src.inference import MAX_FACES, detect_faces, predict_faces
from src.model_utils import DEFAULT_CHECKPOINT, configure_runtime, load_checkpoint
from src.model_registry import ensure_active_checkpoint, may_be_downloaded

INFERENCE_RUNTIME_VERSION = 3

FRAME_INTERVAL = 15
DEFAULT_MAX_FRAMES = 24


def sample_frame_indices(total_frames, max_frames=DEFAULT_MAX_FRAMES, frame_interval=FRAME_INTERVAL):
    if max_frames < 1 or frame_interval < 1:
        raise ValueError("Frame count and frame interval must be positive.")
    if total_frames <= 0:
        return []
    count = min(max_frames, max(1, (total_frames + frame_interval - 1) // frame_interval))
    return np.linspace(0, total_frames - 1, count, dtype=int).tolist()


TRACK_MIN_IOU = 0.2


def _iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, right - left) * max(0, bottom - top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _similarity(a, b):
    """IoU, or a weaker match when centres stay within 80% of the face size
    (sampled frames can be far apart, so faces may move between samples)."""
    overlap = _iou(a, b)
    if overlap >= TRACK_MIN_IOU:
        return overlap
    size = ((a[2] - a[0]) + (a[3] - a[1]) + (b[2] - b[0]) + (b[3] - b[1])) / 4
    distance = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
    return 0.1 if distance < 0.8 * size else 0.0


def assign_tracks(tracks, boxes):
    """Greedy one-to-one matching of this frame's boxes to existing face tracks."""
    pairs = sorted(((_similarity(track["last_box"], box), t, b) for t, track in enumerate(tracks)
                    for b, box in enumerate(boxes)), reverse=True)
    owner, used = {}, set()
    for score, t, b in pairs:
        if score <= 0 or b in owner or t in used:
            continue
        owner[b] = t
        used.add(t)
    for b, box in enumerate(boxes):
        if b not in owner:
            tracks.append(dict(id=len(tracks) + 1, last_box=box, scores=[], times=[], frames=[],
                               best_crop=None, best_score=-1.0, preview=None, preview_area=0))
            owner[b] = len(tracks) - 1
        tracks[owner[b]]["last_box"] = box
    return [owner[b] for b in range(len(boxes))]


def _person(tracks, label, person_id):
    entries = sorted((time_, frame, score, track) for track in tracks
                     for time_, frame, score in zip(track["times"], track["frames"], track["scores"]))
    best = max(tracks, key=lambda track: track["best_score"])
    preview = max(tracks, key=lambda track: track["preview_area"])
    scores = [entry[2] for entry in entries]
    return dict(id=person_id, label=label, frames=len(scores), fake_probability=float(np.mean(scores)),
                max_probability=float(np.max(scores)), times=[entry[0] for entry in entries],
                frame_indices=[entry[1] for entry in entries], scores=scores,
                best_crop=best["best_crop"], preview=preview["preview"], counts_for_verdict=True)


def summarize_people(tracks, most_faces_in_a_frame):
    tracks = [track for track in tracks if track["scores"]]
    if not tracks:
        return []
    if most_faces_in_a_frame == 1:
        return [_person(tracks, "Person 1", 1)]
    steady = [track for track in tracks if len(track["scores"]) >= 2]
    brief = [track for track in tracks if len(track["scores"]) < 2]
    people = [_person([track], f"Person {number}", number) for number, track in enumerate(steady, 1)]
    if brief:
        pooled = _person(brief, "Faces seen only once" if len(brief) > 1 else f"Person {len(steady) + 1}",
                         len(steady) + 1)
        # One crop alone only decides when nothing else was seen.
        pooled["counts_for_verdict"] = pooled["frames"] >= 2 or not steady
        people.append(pooled)
    return people


def analyze_video_frames(video_path, model, detector, device_name, *,
                         max_frames=DEFAULT_MAX_FRAMES, frame_interval=FRAME_INTERVAL,
                         progress_callback=None, batch_size=16):
    """Sample across the clip, follow each face over time and score it.

    Each person (face track) gets its own score: the mean over the frames where
    it appears. If every sampled frame shows at most one face, all faces form
    one person. Faces seen in only one sampled frame (fast motion, cuts) are
    pooled into one group instead of being dropped or scored alone. The video
    score is the highest person score, so one swapped face is not diluted by
    real faces around it, and a single crop never decides on its own when
    other frames exist.
    """
    if max_frames < 1 or frame_interval < 1 or batch_size < 1:
        raise ValueError("Frame limits, interval, and batch size must be positive.")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError("The video file could not be opened.")
    start = time.perf_counter()
    tracks, pending = [], []
    sampled = 0
    frames_with_faces = 0
    most_faces_in_a_frame = 0

    def flush():
        if not pending:
            return
        probabilities = predict_faces(model, [item[0] for item in pending], device_name)
        for (crop, track_index, frame_index, seconds, area), probability in zip(pending, probabilities):
            track = tracks[track_index]
            track["scores"].append(float(probability))
            track["times"].append(seconds)
            track["frames"].append(frame_index)
            if probability > track["best_score"]:
                track["best_crop"], track["best_score"] = crop, float(probability)
            if area > track["preview_area"]:
                track["preview"], track["preview_area"] = crop, area
        pending.clear()

    try:
        total_frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        fps = fps if math.isfinite(fps) and fps > 0 else 25.0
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
            crops, boxes, _ = detect_faces(frame, detector, MAX_FACES)
            if crops:
                frames_with_faces += 1
                most_faces_in_a_frame = max(most_faces_in_a_frame, len(crops))
                # Tracks must be updated in frame order, so score pending crops of
                # earlier frames before matching (scores do not affect matching).
                owners = assign_tracks(tracks, boxes)
                for crop, box, owner in zip(crops, boxes, owners):
                    area = (box[2] - box[0]) * (box[3] - box[1])
                    pending.append((crop, owner, index, index / fps, area))
                    if len(pending) >= batch_size:
                        flush()
            if progress_callback:
                progress_callback(0.95 * (position + 1) / len(indices), sampled)
        flush()
    finally:
        capture.release()
    if progress_callback:
        progress_callback(1.0, sampled)
    people = summarize_people(tracks, most_faces_in_a_frame)
    candidates = [person for person in people if person["counts_for_verdict"]]
    decisive = max(candidates, key=lambda person: person["fake_probability"]) if candidates else None
    return {
        "fake_probability": decisive["fake_probability"] if decisive else None,
        "frames": frames_with_faces, "sampled_frames": sampled,
        "total_frames": total_frames, "fps": fps, "people": people,
        "decisive_person": decisive["id"] if decisive else None,
        "decisive_label": decisive["label"] if decisive else None,
        "best_crop": decisive["best_crop"] if decisive else None,
        "best_probability": decisive["max_probability"] if decisive else None,
        "elapsed_seconds": time.perf_counter() - start,
    }


def analyze_video(video_path: str | Path, checkpoint_path: str | Path | None = None,
                  frame_interval: int = FRAME_INTERVAL, device_name: str | None = None,
                  max_frames: int = DEFAULT_MAX_FRAMES, detector_backend: str = "auto"):
    configure_runtime()
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if checkpoint_path is None:
        model, model_name = load_checkpoint(ensure_active_checkpoint(), device, allow_pickle=not may_be_downloaded())
    else:
        model, model_name = load_checkpoint(checkpoint_path, device)
    low, high = getattr(model, "video_decision_thresholds", getattr(model, "decision_thresholds", (0.4, 0.6)))
    detector = create_face_detector(str(device), detector_backend)
    result = analyze_video_frames(video_path, model, detector, str(device),
                                  frame_interval=frame_interval, max_frames=max_frames)
    probability = result["fake_probability"]
    return {
        "video": str(video_path), "model": model_name, "detector": detector.name,
        "frames_with_faces": result["frames"], "sampled_frames": result["sampled_frames"],
        "people": [dict(id=person["id"], label=person["label"], frames=person["frames"],
                        fake_probability=person["fake_probability"], counts_for_verdict=person["counts_for_verdict"],
                        timeline=[dict(seconds=round(t, 2), score=round(v, 4))
                                  for t, v in zip(person["times"], person["scores"])])
                   for person in result["people"]],
        "fake_probability": probability,
        "real_probability": None if probability is None else 1.0 - probability,
        "prediction": "no_face" if probability is None else (
            "likely_fake" if probability >= high else "likely_real" if probability <= low else "uncertain"),
        "decision_thresholds": [low, high],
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
