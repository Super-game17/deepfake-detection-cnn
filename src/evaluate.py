"""Evaluation harness: per-dataset image/video metrics with confidence intervals,
EER, per-method recall, robustness to image degradations, and a skin-tone
breakdown. Scores use the checkpoint's calibration, exactly as the app does.

Example:
    python -m src.evaluate --checkpoint exp_v8_final/best_model.pth --manifest exp_v8_data/manifest.csv.gz \
        --output reports/eval_v8_final.json
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset

from src.inference import to_tensor
from src.model_utils import ROOT_DIR, load_checkpoint

BOOTSTRAP_REPS = 500


def _jpeg(image, quality):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if ok else image


def _rescale(image, side):
    small = cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)


def _reupload(image):
    h, w = image.shape[:2]
    image = cv2.resize(image, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    image = _jpeg(image, 70)
    image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
    return _jpeg(image, 80)


def _screenshot(image):
    h, w = image.shape[:2]
    image = cv2.resize(image, (int(w * 0.75), int(h * 0.75)), interpolation=cv2.INTER_LINEAR)
    lut = np.clip(((np.arange(256) / 255.0) ** 0.9) * 255, 0, 255).astype(np.uint8)
    image = cv2.LUT(image, lut)
    blurred = cv2.GaussianBlur(image, (0, 0), 1.0)
    image = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)
    return cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)


def _noise(image, index):
    rng = np.random.default_rng(index)
    return np.clip(image.astype(np.float32) + rng.normal(0, 8, image.shape), 0, 255).astype(np.uint8)


CORRUPTIONS = {
    "clean": lambda image, index: image,
    "jpeg_q50": lambda image, index: _jpeg(image, 50),
    "jpeg_q30": lambda image, index: _jpeg(image, 30),
    "downscale_64px": lambda image, index: _rescale(image, 64),
    "downscale_32px": lambda image, index: _rescale(image, 32),
    "blur_sigma2": lambda image, index: cv2.GaussianBlur(image, (0, 0), 2.0),
    "noise_std8": _noise,
    "reupload_resize_jpeg": lambda image, index: _reupload(image),
    "screenshot_like": lambda image, index: _screenshot(image),
}


class EvalDataset(Dataset):
    def __init__(self, paths, corruption="clean"):
        self.paths = list(paths)
        self.corruption = corruption

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = cv2.imread(str(ROOT_DIR / self.paths[index]))
        if image is None:
            raise FileNotFoundError(self.paths[index])
        image = CORRUPTIONS[self.corruption](image, index)
        return to_tensor(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), index


def score_paths(model, paths, device, corruption="clean", batch_size=128, workers=4):
    loader = DataLoader(EvalDataset(paths, corruption), batch_size=batch_size, num_workers=workers,
                        pin_memory=device.type == "cuda", persistent_workers=False)
    scores = np.empty(len(paths), dtype=np.float64)
    temperature = getattr(model, "score_temperature", 1.0)
    with torch.inference_mode():
        for batch, indices in loader:
            batch = batch.to(device, non_blocking=True)
            if device.type == "cuda":
                batch = batch.contiguous(memory_format=torch.channels_last)
            logits = model(batch).float().reshape(-1) / temperature
            scores[indices.numpy()] = torch.sigmoid(logits).cpu().numpy()
    return scores


def equal_error_rate(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    fnr = 1 - tpr
    index = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[index] + fnr[index]) / 2)


def point_metrics(labels, scores, threshold=0.5):
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predicted = scores >= threshold
    tp = int(((labels == 1) & predicted).sum())
    tn = int(((labels == 0) & ~predicted).sum())
    fp = int(((labels == 0) & predicted).sum())
    fn = int(((labels == 1) & ~predicted).sum())
    both = tp + fn > 0 and tn + fp > 0
    fake_recall = tp / (tp + fn) if tp + fn else None
    real_recall = tn / (tn + fp) if tn + fp else None
    precision = tp / (tp + fp) if tp + fp else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return dict(
        n_real=tn + fp, n_fake=tp + fn,
        auc=float(roc_auc_score(labels, scores)) if both else None,
        eer=equal_error_rate(labels, scores) if both else None,
        balanced_accuracy=(fake_recall + real_recall) / 2 if both else None,
        accuracy=float((predicted == labels).mean()) if len(labels) else None,
        precision_fake=precision, recall_fake=fake_recall, recall_real=real_recall, f1_fake=f1,
        confusion=[[tn, fp], [fn, tp]])


def bootstrap(labels, scores, unit_of_item, seed=0, reps=BOOTSTRAP_REPS):
    """Cluster bootstrap: resample whole identity groups (people, or a source
    photo with its swaps) so correlated units stay together. 95% intervals."""
    unit_codes, unit_index = np.unique(unit_of_item, return_inverse=True)
    members = [np.flatnonzero(unit_index == code) for code in range(len(unit_codes))]
    rng = np.random.default_rng(seed)
    draws = {"auc": [], "balanced_accuracy": [], "recall_fake": [], "recall_real": []}
    for _ in range(reps):
        chosen = rng.integers(0, len(members), len(members))
        index = np.concatenate([members[i] for i in chosen])
        y, s = labels[index], scores[index]
        if len(np.unique(y)) < 2:
            continue
        m = point_metrics(y, s)
        for key in draws:
            draws[key].append(m[key])
    return {key: [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]
            for key, values in draws.items() if values}


def cluster_column(frame):
    return frame["source_group"] if "source_group" in frame else frame["source_video"]


def video_scores(frame, scores):
    """One unit per source video (single photos for InSwapper): mean crop score."""
    frame = frame.assign(score=scores, cluster=cluster_column(frame).astype(str))
    return frame.groupby("source_video", observed=True).agg(
        label=("label_binary", "first"), score=("score", "mean"), dataset=("dataset", "first"),
        method=("manipulation_method", "first"), cluster=("cluster", "first")).reset_index()


def summarize(frame, scores, with_ci=True):
    """Image-level and video-level (mean score per source video) metrics."""
    labels = frame["label_binary"].to_numpy(dtype=int)
    result = {"image": point_metrics(labels, scores)}
    videos = video_scores(frame, scores)
    result["video"] = point_metrics(videos["label"].to_numpy(), videos["score"].to_numpy())
    if with_ci and len(videos["label"].unique()) == 2:
        result["image"]["ci95"] = bootstrap(labels, scores, cluster_column(frame).astype(str).to_numpy())
        result["video"]["ci95"] = bootstrap(videos["label"].to_numpy(), videos["score"].to_numpy(),
                                            videos["cluster"].to_numpy())
        result["video"]["identity_groups"] = int(videos["cluster"].nunique())
    return result, videos


def by_dataset(frame, scores, with_ci=True):
    report, all_videos = {}, []
    for dataset, index in frame.groupby("dataset", observed=True).indices.items():
        part = frame.iloc[index]
        result, videos = summarize(part, scores[index], with_ci)
        report[dataset] = result
        all_videos.append(videos)
    videos = pd.concat(all_videos, ignore_index=True)
    methods = {}
    for (dataset, method), group in videos[videos["label"] == 1].groupby(["dataset", "method"]):
        reals = videos[(videos["dataset"] == dataset) & (videos["label"] == 0)]
        both = pd.concat([group, reals])
        methods[f"{dataset}/{method}"] = dict(
            fake_videos=len(group),
            recall_fake=float((group["score"] >= 0.5).mean()),
            auc_vs_same_dataset_reals=float(roc_auc_score(both["label"], both["score"])) if len(reals) else None)
    aucs = [value["video"]["auc"] for value in report.values() if value["video"]["auc"] is not None]
    return {"by_dataset": report, "by_method": methods,
            "macro_video_auc": float(np.mean(aucs)) if aucs else None}


def individual_typology_angle(path):
    """Skin-tone proxy from two cheek patches (CIELAB ITA, degrees)."""
    image = cv2.imread(str(ROOT_DIR / path))
    h, w = image.shape[:2]
    patches = [image[int(0.52 * h):int(0.66 * h), int(0.22 * w):int(0.36 * w)],
               image[int(0.52 * h):int(0.66 * h), int(0.64 * w):int(0.78 * w)]]
    lab = cv2.cvtColor(np.concatenate([p.reshape(-1, 1, 3) for p in patches]), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    lightness = np.median(lab[:, 0]) * 100 / 255
    yellow = np.median(lab[:, 2]) - 128
    return math.degrees(math.atan2(lightness - 50, yellow))


def skin_tone_breakdown(frame, scores):
    frame = frame.assign(score=scores, cluster=cluster_column(frame).astype(str))
    frame["ita"] = [individual_typology_angle(path) for path in frame["image_path"]]
    videos = frame.groupby("source_video").agg(label=("label_binary", "first"), score=("score", "mean"),
                                               ita=("ita", "median"), cluster=("cluster", "first")).reset_index()
    bins = [(-90, 10, "brown_or_dark (ITA<10)"), (10, 28, "tan (10-28)"),
            (28, 41, "intermediate (28-41)"), (41, 90, "light (ITA>41)")]
    report = {}
    for low, high, name in bins:
        part = videos[(videos["ita"] >= low) & (videos["ita"] < high)]
        entry = dict(videos=len(part), real=int((part["label"] == 0).sum()), fake=int((part["label"] == 1).sum()))
        if entry["real"] and entry["fake"]:
            entry.update(point_metrics(part["label"], part["score"]))
            entry["ci95"] = bootstrap(part["label"].to_numpy(), part["score"].to_numpy(), part["cluster"].to_numpy())
        entry["too_small"] = entry["real"] < 30 or entry["fake"] < 30
        report[name] = entry
    return report


def decision_thresholds(labels, scores, target=0.90):
    """Bounds of the UNCERTAIN zone, assuming a 50/50 prior (calibration used
    class-balanced weights): scores >= ``high`` are called Likely fake and at
    least ``target`` of them are fake; scores <= ``low`` are called Likely real
    and at least ``target`` of them are real. If a side cannot reach the target,
    it falls back to 0.9 / 0.1 and ``met`` says so."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    fakes, reals = np.sort(scores[labels == 1]), np.sort(scores[labels == 0])
    candidates = np.unique(np.round(scores, 4))
    high, high_precision, high_met = 0.9, None, False
    for t in candidates[(candidates >= 0.5) & (candidates < 1)]:
        tpr = 1 - np.searchsorted(fakes, t, "left") / len(fakes)   # fakes >= t
        fpr = 1 - np.searchsorted(reals, t, "left") / len(reals)   # reals >= t
        if tpr + fpr > 0 and tpr / (tpr + fpr) >= target:
            high, high_precision, high_met = float(t), float(tpr / (tpr + fpr)), True
            break
    low, low_precision, low_met = 0.1, None, False
    for t in candidates[(candidates <= 0.5) & (candidates > 0)][::-1]:
        tnr = np.searchsorted(reals, t, "right") / len(reals)      # reals <= t
        fnr = np.searchsorted(fakes, t, "right") / len(fakes)      # fakes <= t
        if tnr + fnr > 0 and tnr / (tnr + fnr) >= target:
            low, low_precision, low_met = float(t), float(tnr / (tnr + fnr)), True
            break
    return {"low": low, "high": high, "target_precision": target,
            "low_precision": low_precision, "high_precision": high_precision,
            "met": {"low": low_met, "high": high_met}, "units": int(len(labels)),
            "rule": "class-balanced prior; scores <= low are Likely real, scores >= high Likely fake"}


def conservative_thresholds(frame, scores, video=False, target=0.90):
    """Bounds that reach ``target`` on every dataset separately: a pooled
    estimate would be dominated by the easiest, largest dataset."""
    if video:
        units = video_scores(frame, scores)
        groups = {name: (part["label"], part["score"]) for name, part in units.groupby("dataset")}
    else:
        groups = {name: (frame["label_binary"].iloc[index], np.asarray(scores)[index])
                  for name, index in frame.groupby("dataset").indices.items()}
    per_dataset = {name: decision_thresholds(labels, values, target)
                   for name, (labels, values) in groups.items() if len(set(labels)) == 2}
    return {"low": min(bounds["low"] for bounds in per_dataset.values()),
            "high": max(bounds["high"] for bounds in per_dataset.values()),
            "target_precision": target,
            "met": {"low": all(b["met"]["low"] for b in per_dataset.values()),
                    "high": all(b["met"]["high"] for b in per_dataset.values())},
            "rule": "widest per-dataset bounds; each dataset reaches the target on each side (class-balanced prior)",
            "per_dataset": per_dataset}


def regression_cases(model, device, folder=ROOT_DIR / "data/regression_cases"):
    """Score user-annotated examples (excluded from training). Not a benchmark."""
    from src.face_detector import create_face_detector
    from src.inference import detect_faces, predict_faces

    detector = create_face_detector("cpu", "yunet")
    results = {}
    for record_path in sorted(Path(folder).glob("*.json")):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        image = cv2.imread(str(record_path.parent / record["image"]))
        if image is None:
            continue
        crops, boxes, _ = detect_faces(image, detector, max_faces=16)
        labels = record.get("labels_left_to_right", [])
        if len(crops) != len(labels):
            results[record["image"]] = dict(error=f"{len(crops)} faces detected, {len(labels)} annotated")
            continue
        order = np.argsort([box[0] for box in boxes])
        scores = predict_faces(model, [crops[i] for i in order], device.type)
        results[record["image"]] = [dict(label=label, score=float(score)) for label, score in zip(labels, scores)]
    return results


def run(checkpoint, manifest, output, device_name=None, splits=("test", "historical_test"),
        robustness=True, skin_tone=True, workers=4):
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, model_name = load_checkpoint(checkpoint, device)
    frame = pd.read_csv(manifest, low_memory=False)
    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    result = dict(checkpoint=str(Path(checkpoint)), checkpoint_sha256=digest, model=model_name,
                  manifest=str(Path(manifest)), threshold=0.5, units="video = mean crop score per source video; "
                  "deepguard_inswapper units are single photos", partitions={})
    for split in splits:
        part = frame[frame["split"] == split].reset_index(drop=True)
        if part.empty:
            continue
        scores = score_paths(model, part["image_path"], device, workers=workers)
        entry = by_dataset(part, scores)
        if split == "test" and skin_tone:
            entry["skin_tone"] = skin_tone_breakdown(part, scores)
        result["partitions"][split] = entry
    if robustness:
        part = frame[frame["split"] == "test"].reset_index(drop=True)
        result["robustness"] = {}
        for name in CORRUPTIONS:
            scores = score_paths(model, part["image_path"], device, name, workers=workers)
            entry = by_dataset(part, scores, with_ci=False)
            result["robustness"][name] = {
                dataset: {key: values["video"][key] for key in ("auc", "balanced_accuracy", "recall_fake", "recall_real")}
                for dataset, values in entry["by_dataset"].items()}
    result["regression_cases"] = regression_cases(model, device)
    val = frame[frame["split"] == "val"].reset_index(drop=True)
    if not val.empty:
        scores = score_paths(model, val["image_path"], device, workers=workers)
        result["validation_decision_thresholds"] = conservative_thresholds(val, scores)
        result["validation_video_decision_thresholds"] = conservative_thresholds(val, scores, video=True)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-robustness", action="store_true")
    parser.add_argument("--no-skin-tone", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--splits", nargs="+", default=["test", "historical_test"],
                        help="Partitions to report; add val for model-selection decisions.")
    args = parser.parse_args()
    run(args.checkpoint, args.manifest, args.output, args.device, splits=tuple(args.splits),
        robustness=not args.no_robustness, skin_tone=not args.no_skin_tone, workers=args.workers)
