"""Package a trained checkpoint for the app.

1. Derive the UNCERTAIN zone from validation crops only.
2. Store weights in FP16 (half the size; scores are checked against FP32).
3. Save only tensors, numbers and strings, so the file loads with
   ``torch.load(weights_only=True)``.
4. Point ``active_model.json`` at the new file.

Example:
    python -m src.finalize_model --checkpoint exp_v8_final/best_model.pth \
        --manifest exp_v8_data/manifest.csv.gz --output models/deepfake_detector_v8.pth \
        --evaluation reports/eval_v8_final.json
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluate import conservative_thresholds, score_paths
from src.inference import CROP_MARGIN_X, CROP_MARGIN_Y
from src.model_registry import REGISTRY_PATH, ROOT_DIR, file_sha256
from src.model_utils import load_checkpoint


def plain(value):
    """Convert NumPy scalars/arrays so the checkpoint stays weights_only-safe."""
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def finalize(checkpoint, manifest, output, evaluation=None, experiment=None, url=None, max_diff=0.01):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model, model_name = load_checkpoint(checkpoint, device)
    frame = pd.read_csv(manifest, low_memory=False)
    val = frame[frame["split"] == "val"].reset_index(drop=True)
    val_scores = score_paths(model, val["image_path"], device)
    thresholds = conservative_thresholds(val, val_scores)
    video_thresholds = conservative_thresholds(val, val_scores, video=True)
    for name, bounds in (("face", thresholds), ("video", video_thresholds)):
        if not all(bounds["met"].values()):
            print(f"Warning: {name}-level bounds did not reach {bounds['target_precision']:.0%} on one side; "
                  f"using the conservative fallback there: {bounds}")

    packed = dict(
        format="deepfake-detector/v8", model_name=model_name,
        # Halve only large weight tensors; small control tensors (ensemble
        # weights, temperatures) keep full precision.
        state_dict={key: (value.half() if value.is_floating_point() and value.numel() > 1024 else value)
                    for key, value in source["state_dict"].items()},
        temperature=float(source.get("temperature", 1.0)),
        class_to_idx={"real": 0, "fake": 1},
        decision_thresholds=plain(thresholds), video_decision_thresholds=plain(video_thresholds),
        preprocessing=dict(size=[224, 224], color="RGB", normalization="ImageNet",
                           crop_margin_x=CROP_MARGIN_X, crop_margin_y=CROP_MARGIN_Y,
                           face_detector="YuNet 2023mar"),
        trained_from=str(Path(checkpoint).as_posix()), best_epoch=plain(source.get("epoch")),
        validation_metrics=plain(source.get("metrics", {})),
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    for key in ("member_model_names", "member_weights", "member_temperatures", "fusion_calibration"):
        if key in source:
            packed[key] = plain(source[key])
    output = ROOT_DIR / output
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(packed, output)
    torch.load(output, map_location="cpu", weights_only=True)  # must not need pickle

    compact, _ = load_checkpoint(output, device)
    sample = val.sample(min(2000, len(val)), random_state=0)
    difference = np.abs(score_paths(compact, sample["image_path"], device) - val_scores[sample.index.to_numpy()])
    if difference.max() > max_diff:
        raise ValueError(f"FP16 export changes scores by up to {difference.max():.4f}.")

    record = dict(checkpoint=output.relative_to(ROOT_DIR).as_posix(), sha256=file_sha256(output),
                  model_name=model_name, experiment=experiment or Path(checkpoint).parent.name,
                  promoted_at=datetime.now(timezone.utc).isoformat(), decision_thresholds=plain(thresholds),
                  video_decision_thresholds=plain(video_thresholds),
                  fp16_max_score_difference=float(difference.max()))
    if url:
        record["url"] = url
    if evaluation:
        record["evaluation_report"] = Path(evaluation).as_posix()
    REGISTRY_PATH.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--evaluation", default=None)
    parser.add_argument("--experiment", default=None)
    parser.add_argument("--url", default=None, help="Optional download URL for deployments without the file.")
    args = parser.parse_args()
    finalize(args.checkpoint, args.manifest, args.output, args.evaluation, args.experiment, args.url)
