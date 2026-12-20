"""Reproducible accuracy checks on labeled crops, separate from UI tests."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch

from src.inference import predict_faces
from src.model_utils import DEFAULT_CHECKPOINT, ROOT_DIR, configure_runtime, load_checkpoint


def select_audit_rows(metadata_path, split="val", per_bucket=64, seed=42):
    """Sample one frame per video, then balance each dataset/class bucket."""
    if per_bucket < 1 or split not in {"val", "test"}:
        raise ValueError("Use val/test and a positive per-bucket sample count.")
    rng = random.Random(seed)
    videos, counts = {}, {}
    groups = {name: set() for name in ("train", "val", "test")}
    with Path(metadata_path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] in groups and row.get("source_group"):
                groups[row["split"]].add(row["source_group"])
            if row["split"] != split:
                continue
            if int(row["label_binary"]) != int(row["label"] == "fake"):
                raise ValueError("The metadata contains inconsistent real/fake labels.")
            key = (row["dataset"], row["label_binary"], row["source_video"])
            counts[key] = counts.get(key, 0) + 1
            if rng.randrange(counts[key]) == 0:
                videos[key] = row
    buckets = {}
    for (dataset, label, _), row in sorted(videos.items()):
        buckets.setdefault((dataset, label), []).append(row)
    selected = []
    for _, values in sorted(buckets.items()):
        rng.shuffle(values)
        selected.extend(values[:per_bucket])
    overlaps = {f"{a}/{b}": len(groups[a] & groups[b]) for a, b in
                (("train", "val"), ("train", "test"), ("val", "test"))}
    return selected, overlaps


def score_metrics(labels, scores):
    truth = np.asarray(labels, dtype=int)
    predicted = np.asarray(scores) >= 0.5
    tn = int(np.sum((truth == 0) & ~predicted))
    fp = int(np.sum((truth == 0) & predicted))
    fn = int(np.sum((truth == 1) & ~predicted))
    tp = int(np.sum((truth == 1) & predicted))
    real_recall = tn / (tn + fp) if tn + fp else None
    fake_recall = tp / (tp + fn) if tp + fn else None
    return {
        "samples": len(truth), "real": tn + fp, "fake": tp + fn,
        "accuracy": (tn + tp) / len(truth) if len(truth) else None,
        "balanced_accuracy": (real_recall + fake_recall) / 2
        if real_recall is not None and fake_recall is not None else None,
        "real_recall": real_recall, "fake_recall": fake_recall,
        "false_positives": fp, "false_negatives": fn,
        "confusion_matrix_real_fake": [[tn, fp], [fn, tp]],
    }


def audit_model(metadata_path, checkpoint_path=DEFAULT_CHECKPOINT, split="val",
                per_bucket=64, seed=42, device_name="cpu"):
    configure_runtime()
    rows, overlaps = select_audit_rows(metadata_path, split, per_bucket, seed)
    model, model_name = load_checkpoint(checkpoint_path, torch.device(device_name))
    scored, missing = [], []
    for offset in range(0, len(rows), 16):
        batch_rows, crops = [], []
        for row in rows[offset:offset + 16]:
            image = cv2.imread(str(ROOT_DIR / row["image_path"]))
            if image is None:
                missing.append(row["image_path"])
                continue
            crops.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            batch_rows.append(row)
        probabilities = predict_faces(model, crops, device_name)
        scored.extend({"image_path": row["image_path"], "dataset": row["dataset"],
                       "source_video": row["source_video"], "label_binary": int(row["label_binary"]),
                       "fake_score": float(score)} for row, score in zip(batch_rows, probabilities))
    if not scored:
        raise ValueError("No readable labeled images were found for the audit.")
    results = {}
    for dataset in ["all"] + sorted({row["dataset"] for row in scored}):
        subset = [row for row in scored if dataset == "all" or row["dataset"] == dataset]
        results[dataset] = score_metrics([row["label_binary"] for row in subset],
                                         [row["fake_score"] for row in subset])
    with Path(checkpoint_path).open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        checkpoint_hash = digest.hexdigest()
    return {
        "model": model_name, "checkpoint": str(Path(checkpoint_path).resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "metadata": str(Path(metadata_path).resolve()), "split": split, "seed": seed,
        "sampling": "One randomly selected frame per video; up to per_bucket videos per dataset/class.",
        "per_bucket": per_bucket, "label_mapping": {"real": 0, "fake": 1},
        "shared_source_groups_between_splits": overlaps,
        "missing_images": missing, "metrics": results,
        "limitations": [
            "This is a small, balanced crop audit, not full-dataset evaluation or probability calibration.",
            "Different videos may share an identity. Shared groups are reported explicitly.",
            "Results do not establish accuracy on unseen manipulation methods or end-to-end face detection.",
            "No threshold, weight, or score is adjusted using this audit.",
        ],
        "samples": scored,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=ROOT_DIR / "data/processed/metadata.csv")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--per-bucket", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "reports/model_audit.json")
    args = parser.parse_args()
    report = audit_model(args.metadata, args.checkpoint, args.split,
                         args.per_bucket, args.seed, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(args.output), "metrics": report["metrics"]}, indent=2))
