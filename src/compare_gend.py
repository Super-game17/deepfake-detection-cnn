"""Compare one pinned published detector under the recorded Celeb-DF protocol."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

from src.audit_model import score_metrics
from src.face_detector import create_face_detector
from src.gend import DEFAULT_DIR, gend_crops, load_gend, predict_gend
from src.inference import crop_faces_bgr, predict_faces
from src.model_registry import active_checkpoint
from src.model_utils import ROOT_DIR, configure_runtime, load_checkpoint


def metrics(frame, scores):
    scored = frame[["source_video", "label_binary"]].copy()
    scored["score"] = scores
    video = scored.groupby(["source_video", "label_binary"])["score"].mean().reset_index()
    result = {}
    for name, values in (("image", scored), ("video", video)):
        result[name] = score_metrics(values.label_binary, values.score)
        result[name]["roc_auc"] = float(roc_auc_score(values.label_binary, values.score))
    return result


def candidate_checks(candidate, baseline, validation=False):
    image, video, old = candidate["image"], candidate["video"], baseline["video"]
    result = dict(video_auc=video["roc_auc"] >= 0.9,
                  real_recall=video["real_recall"] >= 0.8,
                  fake_recall=video["fake_recall"] >= (0.8 if validation else 0.85),
                  balanced_accuracy=video["balanced_accuracy"] >= 0.8)
    if validation:
        result.update(image_balanced_accuracy=image["balanced_accuracy"] >= 0.8,
                      auc_regression=video["roc_auc"] >= old["roc_auc"] - 0.02)
    else:
        result["fake_recall_regression"] = video["fake_recall"] >= old["fake_recall"] - 0.03
    return result


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def score_frames(model, frame, policy, device, output, tag):
    detector = create_face_detector() if policy == "aligned" else None
    fallback_count = 0
    result = []
    started = time.monotonic()

    def prepare(path):
        bgr = cv2.imread(str(ROOT_DIR / path))
        if bgr is None:
            raise FileNotFoundError(path)
        if detector is not None:
            crops = gend_crops(bgr, detector, max_faces=1)
            if crops:
                return crops[0], False
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), detector is not None

    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0, len(frame), 16):
            prepared = list(pool.map(prepare, frame.image_path.iloc[offset:offset + 16]))
            fallback_count += sum(missing for _, missing in prepared)
            result.extend(predict_gend(model, [rgb for rgb, _ in prepared], device).tolist())
            if offset % 256 == 0:
                write_json(output / "status.json", dict(stage=tag, images=min(offset + 16, len(frame)),
                           total=len(frame), elapsed_seconds=time.monotonic() - started))
                print(f"{tag}: {min(offset + 16, len(frame))}/{len(frame)}", flush=True)
    scored = frame.copy()
    scored["fake_score"] = result
    scored.to_csv(output / f"{tag}_predictions.csv.gz", index=False)
    return np.asarray(result), dict(alignment_fallbacks=fallback_count,
                                    elapsed_seconds=time.monotonic() - started)


def compare(args):
    configure_runtime()
    cv2.setNumThreads(2)
    output = ROOT_DIR / args.output
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT_DIR / "exp_robust_v3/manifest.csv.gz"
    frame = pd.read_csv(source)
    frame = frame[(frame.dataset == "celeb_df") & frame.split.isin(["val", "test", "historical_test"])].copy()
    validation = frame[frame.split == "val"].reset_index(drop=True)
    report = dict(manifest_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  provenance=json.loads((DEFAULT_DIR / "provenance.json").read_text()),
                  protocol="reports/gend-comparison-plan.md", evaluated_dataset="celeb_df",
                  threshold=0.5, calibration_fitted=False, candidate_preprocessing={})
    baseline, _ = load_checkpoint(active_checkpoint(), "cpu")
    old_scores = []
    for offset in range(0, len(validation), 16):
        rows = validation.iloc[offset:offset + 16]
        crops = [cv2.cvtColor(cv2.imread(str(ROOT_DIR / path)), cv2.COLOR_BGR2RGB) for path in rows.image_path]
        old_scores.extend(predict_faces(baseline, crops, "cpu").tolist())
    report["baseline_validation"] = metrics(validation, old_scores)
    del baseline
    model = load_gend(args.device)
    for policy in ("stored", "aligned"):
        scores, details = score_frames(model, validation, policy, args.device, output, f"validation_{policy}")
        report["candidate_preprocessing"][policy] = dict(metrics=metrics(validation, scores), **details)
        write_json(output / "comparison.json", report)
    selected = max(report["candidate_preprocessing"], key=lambda name: (
        report["candidate_preprocessing"][name]["metrics"]["video"]["roc_auc"],
        report["candidate_preprocessing"][name]["metrics"]["video"]["balanced_accuracy"], name == "stored"))
    selected_metrics = report["candidate_preprocessing"][selected]["metrics"]
    validation_checks = candidate_checks(selected_metrics, report["baseline_validation"], validation=True)
    report.update(selected_preprocessing=selected, validation_checks=validation_checks,
                  validation_passed=all(validation_checks.values()), eligible_for_default=False)
    if report["validation_passed"]:
        report["holdouts"] = {}
        # Strict and historical overlap; evaluate unique images only once.
        holdouts = frame[frame.split != "val"].copy()
        unique = holdouts.drop_duplicates("image_path").reset_index(drop=True)
        scores, details = score_frames(model, unique, selected, args.device, output, "holdout_unique")
        score_map = dict(zip(unique.image_path, scores))
        report["holdout_preparation"] = details
        for split in ("test", "historical_test"):
            part = holdouts[holdouts.split == split]
            candidate = metrics(part, part.image_path.map(score_map))
            old = pd.read_csv(ROOT_DIR / f"exp_robust_v3/{split}_predictions.csv.gz")
            old = old[old.dataset == "celeb_df"]
            old_by_path = old.set_index("image_path").fake_score
            reference = metrics(part, part.image_path.map(old_by_path))
            checks = candidate_checks(candidate, reference)
            report["holdouts"][split] = dict(candidate=candidate, baseline=reference,
                                               checks=checks, passed=all(checks.values()))
        strict, historical = report["holdouts"]["test"], report["holdouts"]["historical_test"]
        default_checks = dict(
            strict_nonregression=strict["candidate"]["video"]["balanced_accuracy"] >= strict["baseline"]["video"]["balanced_accuracy"],
            historical_improvement=historical["candidate"]["video"]["balanced_accuracy"] >= historical["baseline"]["video"]["balanced_accuracy"] + 0.01,
            strict_passed=strict["passed"], historical_passed=historical["passed"])
        report.update(default_checks=default_checks, eligible_for_default=all(default_checks.values()))
    write_json(output / "comparison.json", report)
    # Only examine the supplied regression picture after validation/holdout decisions.
    if args.sample:
        bgr = cv2.imread(str(args.sample))
        if bgr is None:
            raise FileNotFoundError(args.sample)
        detector = create_face_detector()
        crops = gend_crops(bgr, detector) if selected == "aligned" else crop_faces_bgr(bgr, detector)[0]
        scores = predict_gend(model, crops, args.device).tolist()
        report["regression_example"] = dict(path=str(args.sample), user_labels=[0, 1], scores=scores,
                                              correct_at_0_5=len(scores) == 2 and scores[0] < 0.5 <= scores[1],
                                              not_used_for_fitting_or_acceptance=True)
    report["limitations"] = ["Existing benchmark reused; not a blind independent replication.",
                              "GenD training used FF++; this comparison excludes the project's FF++ portion.",
                              "Current stored crops differ from the authors' raw-video preprocessing.",
                              "Aligned option uses YuNet rather than the authors' RetinaFace detector.",
                              "Movie example is known beforehand and cannot establish general accuracy."]
    write_json(output / "comparison.json", report)
    write_json(output / "status.json", dict(stage="complete", eligible_for_default=report["eligible_for_default"]))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="exp_gend_v1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sample", type=Path)
    compare(parser.parse_args())
