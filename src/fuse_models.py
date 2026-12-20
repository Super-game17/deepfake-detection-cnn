"""Select probability fusion on validation, then apply the existing promotion gates."""

import argparse
import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from src.model_utils import ROOT_DIR, configure_runtime, load_checkpoint
from src.models import ProbabilityEnsemble
from src.train_robust import (CropDataset, atomic_json, atomic_torch_save, cpu_state_dict,
                              evaluate_logits, make_loader, summarize_evaluation)


def fusion_logit(first_logits, second_logits, first_temperature, second_temperature, first_weight):
    first = 1 / (1 + np.exp(-np.clip(np.asarray(first_logits, dtype=np.float64) / first_temperature, -60, 60)))
    second = 1 / (1 + np.exp(-np.clip(np.asarray(second_logits, dtype=np.float64) / second_temperature, -60, 60)))
    scores = np.clip(first_weight * first + (1 - first_weight) * second, 1e-6, 1 - 1e-6)
    return np.log(scores / (1 - scores)).astype(np.float32)


def select_fusion_weight(frame, first_logits, second_logits, temperatures):
    records = []
    for weight in [0.0, 0.25, 0.5, 0.75, 1.0]:
        logits = fusion_logit(first_logits, second_logits, *temperatures, weight)
        metrics = summarize_evaluation(frame, logits)
        records.append(dict(first_weight=weight, validation=metrics))
    # AUC is primary, balanced accuracy breaks ties. Exact performance ties
    # prefer one model to avoid an unnecessary second inference pass.
    selected = max(records, key=lambda value: (value["validation"]["macro_video_auc"],
                                               value["validation"]["video"]["balanced_accuracy"],
                                               abs(value["first_weight"] - 0.5)))
    return selected, records


def fit_fusion_calibration(labels, logits):
    """Regularized, bounded Platt-style calibration on calibration data only."""
    labels, logits = np.asarray(labels, dtype=np.float64), np.asarray(logits, dtype=np.float64)
    counts = np.bincount(labels.astype(int), minlength=2)
    if not np.isfinite(logits).all() or (counts == 0).any():
        raise ValueError("Calibration needs finite scores and both classes.")
    weights = len(labels) / (2 * counts[labels.astype(int)])

    def objective(parameters):
        log_temperature, bias = parameters
        scaled = logits * np.exp(-log_temperature)
        z = scaled + bias
        difference = 1 / (1 + np.exp(-np.clip(z, -60, 60))) - labels
        loss = np.mean(weights * (np.logaddexp(0, z) - labels * z)) + 0.01 * np.sum(parameters ** 2)
        gradient = np.array([-np.mean(weights * difference * scaled), np.mean(weights * difference)]) + 0.02 * parameters
        return float(loss), gradient

    result = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B",
                      bounds=[(np.log(0.5), np.log(5.0)), (-1.0, 1.0)])
    before = objective(np.zeros(2))[0]
    if result.success and result.fun < before:
        return {"temperature": float(np.exp(result.x[0])), "bias": float(result.x[1]),
                "calibration_objective_before": before, "calibration_objective_after": float(result.fun)}
    return {"temperature": 1.0, "bias": 0.0, "calibration_objective_before": before,
            "calibration_objective_after": before}


def build_fusion(first_experiment, second_experiment, output_dir, device_name="cuda"):
    start = time.monotonic()
    configure_runtime()
    first_experiment, second_experiment = Path(first_experiment).resolve(), Path(second_experiment).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = [json.loads((path / "training_summary.json").read_text(encoding="utf-8"))
                 for path in [first_experiment, second_experiment]]
    completed_training_seconds = sum(summary["elapsed_seconds"] for summary in summaries)
    if summaries[0]["training_config"]["manifest_sha256"] != summaries[1]["training_config"]["manifest_sha256"]:
        raise ValueError("Fusion members must have been evaluated on exactly the same manifest.")
    for name in ["manifest.csv.gz", "integrity_report.json", "data_summary.json", "actor_folds.json"]:
        shutil.copyfile(first_experiment / name, output_dir / name)
    if (first_experiment / "public_data_summary.json").is_file():
        shutil.copyfile(first_experiment / "public_data_summary.json", output_dir / "public_data_summary.json")
    manifest = pd.read_csv(output_dir / "manifest.csv.gz")
    device = torch.device(device_name)
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    models, names = [], []
    for summary in summaries:
        model, name = load_checkpoint(summary["best_model_path"], device)
        models.append(model)
        names.append(name)
    temperatures = [model.score_temperature for model in models]
    frame = manifest[manifest["split"] == "val"].reset_index(drop=True)
    loader = make_loader(CropDataset(frame), 64, 2)
    atomic_json(output_dir / "status.json", dict(state="selecting_fusion", elapsed_seconds=completed_training_seconds + time.monotonic() - start))
    validation_logits = [evaluate_logits(model, loader, frame, device, amp_dtype) for model in models]
    del loader
    selected, options = select_fusion_weight(frame, *validation_logits, temperatures)
    atomic_json(output_dir / "fusion_selection.json", {"selected": selected, "options": options,
                "note": "Weights selected on validation only; tests are reused benchmarks, not independent blind replications."})
    weight = selected["first_weight"]
    active_indices = [index for index, value in enumerate([weight, 1 - weight]) if value > 0]
    active_weights = [[weight, 1 - weight][index] for index in active_indices]
    active_temperatures = [temperatures[index] for index in active_indices]
    active_names = [names[index] for index in active_indices]
    active_experiments = [str([first_experiment, second_experiment][index]) for index in active_indices]
    ensemble = ProbabilityEnsemble([models[index] for index in active_indices], active_weights,
                                   active_temperatures).to(device).eval()
    # Fit the two calibration coefficients without opening the test partitions.
    calibration_frame = manifest[manifest["split"] == "calibration"].reset_index(drop=True)
    calibration_loader = make_loader(CropDataset(calibration_frame), 64, 2)
    calibration_logits = evaluate_logits(ensemble, calibration_loader, calibration_frame, device, amp_dtype)
    del calibration_loader
    calibration = fit_fusion_calibration(calibration_frame["label_binary"], calibration_logits)
    transformed_validation = (fusion_logit(*validation_logits, *temperatures, weight) /
                              calibration["temperature"] + calibration["bias"])
    calibrated_validation = summarize_evaluation(frame, transformed_validation)
    calibration["applied"] = (calibration["calibration_objective_after"] < calibration["calibration_objective_before"] - 1e-10
                              and calibrated_validation["macro_video_auc"] >= selected["validation"]["macro_video_auc"] - 0.002
                              and calibrated_validation["video"]["balanced_accuracy"] >= selected["validation"]["video"]["balanced_accuracy"])
    if calibration["applied"]:
        with torch.no_grad():
            ensemble.fusion_temperature.fill_(calibration["temperature"])
            ensemble.fusion_bias.fill_(calibration["bias"])
        final_validation = calibrated_validation
    else:
        calibration["temperature"], calibration["bias"] = 1.0, 0.0
        final_validation = selected["validation"]
    atomic_json(output_dir / "fusion_calibration.json", calibration)
    checkpoint_path = output_dir / "best_model.pth"
    atomic_torch_save(checkpoint_path, dict(model_name="ensemble", state_dict=cpu_state_dict(ensemble),
        member_model_names=active_names, member_weights=active_weights, member_temperatures=active_temperatures,
        fusion_calibration=calibration,
        temperature=1.0, class_to_idx={"real": 0, "fake": 1}, metrics=final_validation,
        member_experiments=active_experiments))
    atomic_json(output_dir / "status.json", dict(state="testing", elapsed_seconds=completed_training_seconds + time.monotonic() - start))
    evaluation = {}
    for split in ["test", "historical_test"]:
        frame = manifest[manifest["split"] == split].reset_index(drop=True)
        loader = make_loader(CropDataset(frame), 64, 2)
        logits = evaluate_logits(ensemble, loader, frame, device, amp_dtype)
        evaluation[split] = summarize_evaluation(frame, logits)
        records = frame[["image_path", "source_video", "dataset", "label_binary"]].copy()
        records["logit"] = logits
        records["fake_score"] = 1 / (1 + np.exp(-np.clip(logits, -60, 60)))
        records.to_csv(output_dir / f"{split}_predictions.csv.gz", index=False, compression="gzip")
        del loader
    summary = dict(model="ensemble", best_epoch=None,
        member_experiments=active_experiments, member_model_names=active_names,
        member_epochs=[summaries[index]["best_epoch"] for index in active_indices],
        best_validation_auc=final_validation["macro_video_auc"],
        validation=final_validation, stop_reason="validation_selected_fusion", temperature=1.0,
        fusion_calibration=calibration,
        member_weights=active_weights, member_temperatures=active_temperatures,
        elapsed_seconds=completed_training_seconds + time.monotonic() - start,
        best_model_path=str(checkpoint_path), evaluation=evaluation,
        historical_baseline=summaries[0]["historical_baseline"],
        historical_baseline_checkpoint=summaries[0].get("historical_baseline_checkpoint"),
        training_config=dict(manifest_sha256=summaries[0]["training_config"]["manifest_sha256"],
            selection="Fixed five-weight grid; validation macro video AUC only",
            test_reuse="The same benchmarks were reused for two architectures and a validation-selected fusion. They are excluded from fitting, but are not an independent blind replication."))
    atomic_json(output_dir / "training_summary.json", summary)
    result = dict(selected_experiment=str(output_dir), fusion_created=len(active_indices) > 1,
                  calibrated_predictor_created=True, validation_weight=weight)
    atomic_json(output_dir / "selected_experiment.json", result)
    atomic_json(output_dir / "status.json", dict(state="complete", elapsed_seconds=summary["elapsed_seconds"]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", default=str(ROOT_DIR / "exp_robust_v1"))
    parser.add_argument("--second", default=str(ROOT_DIR / "exp_robust_v2"))
    parser.add_argument("--output-dir", default=str(ROOT_DIR / "exp_robust_v3"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(json.dumps(build_fusion(args.first, args.second, args.output_dir, args.device), indent=2))
