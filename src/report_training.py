"""Render completed training evidence, with an optional external image check."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.face_detector import create_face_detector
from src.inference import crop_faces_bgr, predict_faces
from src.model_utils import DEFAULT_CHECKPOINT, ROOT_DIR, configure_runtime, load_checkpoint


def render_report(experiment, sample_path=None, expected_manipulation=False):
    experiment = Path(experiment).resolve()
    summary = json.loads((experiment / "training_summary.json").read_text(encoding="utf-8"))
    if summary["model"] == "ensemble":
        histories = [(Path(member).name, json.loads((Path(member) / "history.json").read_text(encoding="utf-8")))
                     for member in summary["member_experiments"]]
    else:
        histories = [(summary["model"], json.loads((experiment / "history.json").read_text(encoding="utf-8")))]
    integrity = json.loads((experiment / "integrity_report.json").read_text(encoding="utf-8"))
    report_dir = ROOT_DIR / "reports"
    report_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.7), constrained_layout=True)
    for color, (label, history) in zip(["#2563eb", "#9333ea"], histories):
        epochs = [item["epoch"] for item in history]
        axes[0].plot(epochs, [item["training_loss"] for item in history], color=color, linewidth=2, label=label)
        axes[1].plot(epochs, [item["validation"]["macro_video_auc"] for item in history],
                     color=color, linewidth=2, label=f"{label}: macro AUC")
        axes[1].plot(epochs, [item["validation"]["video"]["balanced_accuracy"] for item in history],
                     color=color, linestyle="--", linewidth=1.5, label=f"{label}: balanced accuracy")
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Smoothed-label binary cross entropy")
    if summary["model"] != "ensemble":
        axes[1].axvline(summary["best_epoch"], color="#64748b", linestyle=":", label="Selected checkpoint")
    else:
        axes[0].legend(fontsize=8)
    axes[1].set(title="Validation only", xlabel="Epoch", ylabel="Score", ylim=(0.45, 1.01))
    axes[1].legend(loc="lower right", fontsize=8)
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    curve_path = report_dir / "robust-training-curves.png"
    figure.savefig(curve_path, dpi=160)
    plt.close(figure)
    strict = summary["evaluation"]["test"]
    candidate = summary["evaluation"]["historical_test"]
    baseline = summary.get("historical_baseline")
    rows = []
    for label, result in [("Previous model, historical holdout", baseline),
                           ("Retrained model, same historical holdout", candidate),
                           ("Retrained model, strict actor holdout", strict)]:
        if result is None:
            continue
        metric = result["video"]
        tn, fp = metric["confusion_matrix"][0]
        fn, tp = metric["confusion_matrix"][1]
        rows.append(f"| {label} | {metric['samples']} | {metric['balanced_accuracy']:.2%} | "
                    f"{result['macro_video_auc']:.4f} | {tn/(tn+fp):.2%} | {tp/(tp+fn):.2%} |")
    sample_lines, sample_result = [], None
    if sample_path:
        configure_runtime()
        image = cv2.imread(str(sample_path))
        if image is None:
            raise ValueError(f"Could not read the external example: {sample_path}")
        detector = create_face_detector("cpu", "yunet")
        crops, _ = crop_faces_bgr(image, detector)
        scores = {}
        for label, path in [("previous", DEFAULT_CHECKPOINT), ("retrained", Path(summary["best_model_path"]))]:
            model, _ = load_checkpoint(path, torch.device("cpu"))
            scores[label] = predict_faces(model, crops, "cpu").tolist()
            del model
        sample_result = dict(file=Path(sample_path).name, fake_scores=scores,
                             used_for_training_or_selection=False,
                             user_reports_manipulation=expected_manipulation,
                             known_miss=bool(expected_manipulation and all(score < 0.5 for score in scores["retrained"])),
                             note="One user-provided comparison is not a generalization benchmark.")
        sample_lines = ["\n## External comparison image\n",
                        "This image was excluded from training, selection, calibration, and promotion. "
                        "These are model scores, not verified probabilities. Face order matches the app.\n",
                        "| Face | Previous manipulation score | Retrained manipulation score |",
                        "| --- | ---: | ---: |"]
        for index, (old, new) in enumerate(zip(scores["previous"], scores["retrained"]), 1):
            sample_lines.append(f"| {index} | {old:.2%} | {new:.2%} |")
        if sample_result["known_miss"]:
            sample_lines.append("\n**Unresolved failure:** all face scores remain below 0.5, so the user-reported "
                                "manipulation is still missed. Better benchmark results did not resolve this "
                                "example. It was not used for fitting, selection, or promotion.")
        (experiment / "external_example.json").write_text(json.dumps(sample_result, indent=2), encoding="utf-8")
    promotion_path = experiment / "promotion.json"
    promotion = json.loads(promotion_path.read_text()) if promotion_path.exists() else {"eligible": False, "reasons": ["Not assessed yet."]}
    model_name = {"convnext_tiny": "ConvNeXt-Tiny", "resnet50": "ResNet-50",
                  "ensemble": "ConvNeXt-Tiny + ResNet-50"}.get(summary["model"], summary["model"])
    if summary["model"] == "ensemble":
        member_names = [{"convnext_tiny": "ConvNeXt-Tiny", "resnet50": "ResNet-50"}[name]
                        for name in summary["member_model_names"]]
        description = (f"Selected **{' + '.join(member_names)}** checkpoints from member epochs {summary['member_epochs']}, "
                       f"with validation-selected weights {summary['member_weights']}. The fusion model "
                       "was not separately trained; the curves show its members' actual training histories. "
                       "A weight of zero removes that member from inference. ")
    else:
        description = (f"Trained {model_name} from clean ImageNet weights. Selected epoch **{summary['best_epoch']}** "
                       f"from **{len(histories[0][1])}** completed validation epochs; stop reason: `{summary['stop_reason']}`. ")
    if summary["model"] == "ensemble":
        calibration = summary["fusion_calibration"]
        calibration_description = (f"Member temperatures: {summary['member_temperatures']}. "
            f"Fusion calibration: temperature **{calibration['temperature']:.4f}**, "
            f"intercept **{calibration['bias']:.4f}**, applied: **{calibration['applied']}**. ")
        calibration_description += ("The extra coefficients were fit on separate calibration examples and "
            "passed validation. The learned intercept can change the operating point; it was not chosen "
            "to force the supplied picture or pass test results. " if calibration["applied"] else
            "The extra temperature/intercept proposal was rejected by validation. The deployed model uses "
            "the component temperatures with no additional fusion offset. ")
    else:
        calibration_description = (f"A scalar temperature of **{summary['temperature']:.4f}** "
                                   "was fit on separate calibration crops. ")
    text = ["# Robust retraining results\n",
            description +
            f"Run time including calibration/evaluation: **{summary['elapsed_seconds']/60:.1f} minutes**.\n",
            "| Model and evaluation protocol | Videos | Balanced accuracy | Macro video AUC | Real recall | Fake recall |",
            "| --- | ---: | ---: | ---: | ---: | ---: |", *rows,
            "\nBalanced accuracy averages the correct-real and correct-fake rates. "
            "Macro AUC averages per-dataset video ranking AUC; it is not percent classification accuracy. "
            "Videos average the sigmoid scores of their sampled crops.\n",
            "Strict test people were held out from new training. The historical comparison uses videos "
            "excluded from all new fitting/selection/calibration. The two test protocols overlap; "
            "they are not independent replications. The old model is compared only on its historical holdout. "
            "These held-out benchmarks were reused to compare two architectures and a validation-selected "
            "fusion; they are excluded from fitting, but the final comparison is not a new blind replication.\n",
            f"## Data and selection\n\nSelected {integrity['remaining_images']:,} verified image records after "
            "deduplication, conflicting-label filtering, and separation of known actor IDs. "
            "Legacy filename collisions left some manipulation-method provenance unverified. "
            "YouTube real clips have video separation but no verified person identities. "
            "Frame labels inherit their video labels.\n",
            calibration_description +
            "No decision threshold was tuned using test results. "
            "Current results do not prove detection on unseen generators, movie footage, or arbitrary uploads.\n",
            f"## App selection\n\nCandidate passed promotion gates: **{promotion['eligible']}**. "
            f"Details: `{experiment.name}/promotion.json`. Original checkpoint files were preserved.\n",
            "![Training and validation curves](robust-training-curves.png)", *sample_lines,
            f"\n## Reproducibility\n\nRecipe, data records, manifest checksum, epoch history, selected weights, "
            f"and full subgroup metrics are stored in `{experiment.name}/`. "
            "See its README for the complete recipe and limitations.\n"]
    report_path = report_dir / "robust-training-results.md"
    report_path.write_text("\n".join(text), encoding="utf-8")
    checkpoint = Path(summary["best_model_path"])
    digest = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    (experiment / "best_model.sha256").write_text(f"{digest.hexdigest()}  {checkpoint.name}\n", encoding="utf-8")
    return {"report": str(report_path), "curves": str(curve_path), "external_example": sample_result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default=str(ROOT_DIR / "exp_robust_v1"))
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--expected-manipulation", action="store_true")
    args = parser.parse_args()
    print(json.dumps(render_report(args.experiment, args.sample, args.expected_manipulation), indent=2))
