"""Report the completed paired-data experiments without mixing evaluation units."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.inference import crop_faces_bgr, predict_faces
from src.face_detector import create_face_detector
from src.model_registry import active_checkpoint
from src.model_utils import ROOT_DIR, configure_runtime, load_checkpoint
from src.prediction import summarize_prediction
from src.train_robust import summarize_evaluation


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def recalls(result):
    (tn, fp), (fn, tp) = result["confusion_matrix"]
    return tn / max(1, tn + fp), tp / max(1, tp + fn)


def percentage(value):
    return f"{value:.2%}"


def baseline_on_expanded_test():
    manifest = pd.read_csv(ROOT_DIR / "exp_robust_v6/manifest.csv.gz", low_memory=False)
    test = manifest[manifest.split == "test"].copy()
    old = pd.read_csv(ROOT_DIR / "exp_robust_v3/test_predictions.csv.gz")
    scores = dict(zip(old.image_path, old.fake_score))
    public = test[test.dataset == "deepguard_inswapper"]
    baseline, _ = load_checkpoint(ROOT_DIR / "exp_robust_v3/best_model.pth", "cpu")
    for offset in range(0, len(public), 16):
        paths = public.image_path.iloc[offset:offset + 16]
        crops = [cv2.cvtColor(cv2.imread(str(ROOT_DIR / path)), cv2.COLOR_BGR2RGB) for path in paths]
        scores.update(zip(paths, predict_faces(baseline, crops, "cpu").tolist()))
    test["fake_score"] = test.image_path.map(scores)
    if test.fake_score.isna().any():
        raise ValueError("The prior predictor is missing some protected test records.")
    values = test.fake_score.clip(1e-12, 1 - 1e-12).to_numpy(dtype=float)
    results = summarize_evaluation(test, np.log(values / (1 - values)))
    (ROOT_DIR / "exp_robust_v6/baseline_expanded_test.json").write_text(json.dumps(results, indent=2))
    test.to_csv(ROOT_DIR / "exp_robust_v6/baseline_expanded_test_predictions.csv.gz", index=False)
    return results


def curves(first, second, destination):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for name, experiment, color in (("ConvNeXt-Tiny", first, "#2864e9"), ("ResNet-50", second, "#a52bea")):
        history = load_json(experiment / "history.json")
        epochs = [row["epoch"] for row in history]
        axes[0].plot(epochs, [row["training_loss"] for row in history], color=color, label=name)
        axes[1].plot(epochs, [row["validation"]["macro_video_auc"] for row in history], color=color, label=name)
    axes[0].set(title="Training loss", ylabel="Smoothed binary cross entropy", xlabel="Epoch")
    axes[1].set(title="Validation only", ylabel="Macro per-dataset AUC", xlabel="Epoch", ylim=(0.5, 1.005))
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend()
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def report(sample=None):
    configure_runtime()
    first, second, fusion = [ROOT_DIR / f"exp_robust_v{number}" for number in (4, 5, 6)]
    experiments = {"ConvNeXt-Tiny": first, "ResNet-50": second, "Validation-selected fusion": fusion}
    if (ROOT_DIR / "exp_robust_v7/training_summary.json").is_file():
        experiments["Previous and new models combined"] = ROOT_DIR / "exp_robust_v7"
    summaries = {name: load_json(path / "training_summary.json") for name, path in experiments.items()}
    decision = load_json(fusion / "deployment_selection.json")
    data = load_json(first / "public_data_summary.json")
    baseline_path = fusion / "baseline_expanded_test.json"
    baseline = load_json(baseline_path) if baseline_path.exists() else baseline_on_expanded_test()
    prior = load_json(ROOT_DIR / "exp_robust_v3/training_summary.json")
    selected = active_checkpoint()
    text = ["# Expanded paired-data retraining results", "",
            f"Active predictor: `{selected.relative_to(ROOT_DIR).as_posix()}`.", "",
            "Promotion decision: " + ("a new candidate passed all recorded requirements." if decision["selected_experiment"] else
                                       "no new candidate passed every requirement; the previous active predictor was preserved."), "",
            "## Data and protocol", "",
            f"The public InSwapper corpus supplied {data['metadata_pairs']:,} linked pairs, of which {data['accepted_pairs']:,} "
            f"survived preparation. {data['duplicate_public_rows_removed']} duplicate crop records were removed. "
            f"New crop records by partition: `{data['public_images_per_split']}`. "
            f"Corresponding connected source-photo groups: `{data['public_group_counts']}`. "
            "Multiple images in one such group are related samples, not independent sources.", "",
            "Original legacy memberships were preserved exactly. New partitions keep connected source/target-photo IDs "
            "and exact duplicates together; those IDs are not verified person identities. Public-photo identities may also overlap "
            "legacy holdout people, so person-level disjointness across the combined corpora is not established. Each pair uses the same original-derived "
            "crop box and JPEG quality. Public labels inherit the author's generation metadata and were not all manually verified. "
            "This adds one face-swap generator, not all possible methods.", "",
            "Checkpoint and fusion selection used validation; calibration used its separate partition. Test sets were then reused "
            "for the two architectures and the fixed-grid, validation-selected combinations. These are research comparisons, not independent "
            "blind replications. The supplied movie picture was excluded from fitting, calibration, and checkpoint/fusion selection.", "",
            f"Expanded-stage training/calibration/evaluation time: {max(value['elapsed_seconds'] for value in summaries.values())/60:.1f} minutes.", "",
            "## Strict evaluation by dataset", "",
            "The original corpora aggregate sampled frames per video. The new corpus contains still images, so its units are images. "
            "An overall score combining these different units is intentionally omitted here.", "",
            "| Predictor | Dataset | Unit | Balanced accuracy | AUC | Real recall | Fake recall |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    combination = ROOT_DIR / "exp_robust_v7/fusion_selection.json"
    if combination.is_file():
        previous_weight = load_json(combination)["selected"]["first_weight"]
        text[-2:-2] = [
            f"The previous/new mixture search selected {previous_weight:.0%} of the previous group on validation. "
            "A zero weight exports the new pair alone: it is the same predictor as the new fusion, "
            "not a separate successful four-model ensemble.", ""]
    results = {"Previous active ensemble": baseline} | {name: summary["evaluation"]["test"] for name, summary in summaries.items()}
    for name, result in results.items():
        for dataset, values in result["video_by_dataset"].items():
            real, fake = recalls(values)
            unit = "image" if dataset == "deepguard_inswapper" else "video"
            text.append(f"| {name} | {dataset} | {unit} | {percentage(values['balanced_accuracy'])} | {values['roc_auc']:.4f} | {percentage(real)} | {percentage(fake)} |")
    text += ["", "## Same historical comparison", "",
             "These are the same historical videos across predictors; this partition overlaps the legacy strict evaluation.", "",
             "| Predictor | Balanced accuracy | Macro video AUC | Real recall | Fake recall |",
             "| --- | ---: | ---: | ---: | ---: |"]
    historical = {"Previous active ensemble": prior["evaluation"]["historical_test"]} | {
        name: summary["evaluation"]["historical_test"] for name, summary in summaries.items()}
    for name, values in historical.items():
        real, fake = recalls(values["video"])
        text.append(f"| {name} | {percentage(values['video']['balanced_accuracy'])} | {values['macro_video_auc']:.4f} | {percentage(real)} | {percentage(fake)} |")
    if sample:
        image = cv2.imread(str(sample))
        if image is None:
            raise FileNotFoundError(sample)
        crops, _ = crop_faces_bgr(image, create_face_detector())
        if len(crops) != 2:
            raise ValueError("The known comparison must contain exactly two usable faces.")
        comparison = dict(image_sha256=hashlib.sha256(Path(sample).read_bytes()).hexdigest(),
                          user_labels=["original", "manipulated"], known_regression_not_blind_test=True, models={})
        candidates = {"Previous active ensemble": ROOT_DIR / "exp_robust_v3/best_model.pth"} | {
            name: Path(summary["best_model_path"]) for name, summary in summaries.items()}
        text += ["", "## Known movie comparison", "",
                 "User labels: first face original, second manipulated. This known picture is a regression check, not a blind test. "
                 "Scores and app labels are shown below; binary 0.5-threshold checks are recorded in `external_example.json`. "
                 "Every tested predictor still misses the manipulated second face. ResNet-50 also falsely flags the first face.", "",
                 "| Predictor | First face manipulation score | Second face manipulation score | Second face app label |",
                 "| --- | ---: | ---: | --- |"]
        for name, checkpoint in candidates.items():
            model, _ = load_checkpoint(checkpoint, "cpu")
            scores = predict_faces(model, crops, "cpu").tolist()
            labels = [summarize_prediction(score).label for score in scores]
            comparison["models"][name] = dict(scores=scores, app_labels=labels,
                binary_pair_correct=len(scores) == 2 and scores[0] < 0.5 <= scores[1],
                app_flags_manipulated_second=len(scores) == 2 and scores[1] > 0.6)
            text.append(f"| {name} | {percentage(scores[0])} | {percentage(scores[1])} | {labels[1]} |")
            del model
        (fusion / "external_example.json").write_text(json.dumps(comparison, indent=2))
    curves(first, second, ROOT_DIR / "reports/expanded-training-curves.png")
    text += ["", "![Actual training and validation histories](expanded-training-curves.png)", "",
             "Detailed data checks, immutable manifest checksum, histories, subgroup metrics, calibration, and promotion decisions "
             "are recorded in `exp_robust_v4` through `exp_robust_v7`. Source: "
             "[author's public paired dataset](https://huggingface.co/datasets/Sowaiba01/Deepfake)."]
    destination = ROOT_DIR / "reports/expanded-training-results.md"
    destination.write_text("\n".join(text) + "\n", encoding="utf-8")
    print(json.dumps(dict(report=str(destination), active_checkpoint=str(selected), new_candidate_selected=bool(decision["selected_experiment"]))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path)
    report(parser.parse_args().sample)
