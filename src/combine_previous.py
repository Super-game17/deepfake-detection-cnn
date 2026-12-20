"""Validation-only combination of the fixed previous and expanded predictors."""

import json
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import torch

from src.fuse_models import fit_fusion_calibration, select_fusion_weight
from src.model_utils import ROOT_DIR, load_checkpoint
from src.models import ProbabilityEnsemble
from src.train_robust import (CropDataset, atomic_json, atomic_torch_save, cpu_state_dict,
                              evaluate_logits, make_loader, summarize_evaluation)


def combine_previous(device_name="cuda"):
    started = time.monotonic()
    previous, current, output = [ROOT_DIR / f"exp_robust_v{number}" for number in (3, 6, 7)]
    output.mkdir(parents=True, exist_ok=True)
    old_summary = json.loads((previous / "training_summary.json").read_text())
    new_summary = json.loads((current / "training_summary.json").read_text())
    atomic_json(output / "status.json", dict(state="selecting_fusion", elapsed_seconds=new_summary["elapsed_seconds"]))
    for name in ("manifest.csv.gz", "integrity_report.json", "data_summary.json", "public_data_summary.json", "actor_folds.json"):
        shutil.copyfile(current / name, output / name)
    manifest = pd.read_csv(output / "manifest.csv.gz", low_memory=False)
    device = torch.device(device_name)
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    old, _ = load_checkpoint(old_summary["best_model_path"], device)
    new, _ = load_checkpoint(new_summary["best_model_path"], device)
    if (float(old.fusion_temperature) != 1 or float(old.fusion_bias) != 0):
        raise ValueError("The declared previous predictor no longer has the expected zero-offset probability fusion.")
    # Select a new top-level mixture of calibrated members. Any former extra
    # calibration of the new group is replaced by the single calibration below.
    with torch.no_grad():
        new.fusion_temperature.fill_(1)
        new.fusion_bias.fill_(0)
    frame = manifest[manifest.split == "val"].reset_index(drop=True)
    loader = make_loader(CropDataset(frame), 64, 2)
    logits = [evaluate_logits(model, loader, frame, device, amp_dtype) for model in (old, new)]
    del loader
    selected, options = select_fusion_weight(frame, *logits, [1, 1])
    old_weight = selected["first_weight"]
    all_members = list(old.members) + list(new.members)
    all_weights = [old_weight * float(value) for value in old.weights] + [(1 - old_weight) * float(value) for value in new.weights]
    all_temperatures = old.temperatures.tolist() + new.temperatures.tolist()
    all_names = old_summary["member_model_names"] + new_summary["member_model_names"]
    all_experiments = old_summary["member_experiments"] + new_summary["member_experiments"]
    all_epochs = old_summary["member_epochs"] + new_summary["member_epochs"]
    indices = [index for index, weight in enumerate(all_weights) if weight > 0]
    weights = [all_weights[index] for index in indices]
    temperatures = [all_temperatures[index] for index in indices]
    model = ProbabilityEnsemble([all_members[index] for index in indices], weights, temperatures).to(device).eval()
    loader = make_loader(CropDataset(frame), 64, 2)
    actual_validation_logits = evaluate_logits(model, loader, frame, device, amp_dtype)
    uncalibrated_validation = summarize_evaluation(frame, actual_validation_logits)
    del loader
    calibration_frame = manifest[manifest.split == "calibration"].reset_index(drop=True)
    loader = make_loader(CropDataset(calibration_frame), 64, 2)
    calibration_logits = evaluate_logits(model, loader, calibration_frame, device, amp_dtype)
    del loader
    calibration = fit_fusion_calibration(calibration_frame.label_binary, calibration_logits)
    adjusted_validation = summarize_evaluation(frame, actual_validation_logits / calibration["temperature"] + calibration["bias"])
    calibration["applied"] = (
        calibration["calibration_objective_after"] < calibration["calibration_objective_before"] - 1e-10 and
        adjusted_validation["macro_video_auc"] >= uncalibrated_validation["macro_video_auc"] - 0.002 and
        adjusted_validation["video"]["balanced_accuracy"] >= uncalibrated_validation["video"]["balanced_accuracy"])
    if calibration["applied"]:
        with torch.no_grad():
            model.fusion_temperature.fill_(calibration["temperature"])
            model.fusion_bias.fill_(calibration["bias"])
        final_validation = adjusted_validation
    else:
        calibration["temperature"], calibration["bias"] = 1.0, 0.0
        final_validation = uncalibrated_validation
    atomic_json(output / "fusion_selection.json", dict(selected=selected, options=options,
                uncalibrated_actual_validation=uncalibrated_validation,
                note="Old-group weight chosen on validation only; new group's former extra offset is replaced by one final guarded calibration."))
    atomic_json(output / "fusion_calibration.json", calibration)
    checkpoint = output / "best_model.pth"
    atomic_torch_save(checkpoint, dict(model_name="ensemble", state_dict=cpu_state_dict(model),
        member_model_names=[all_names[index] for index in indices], member_weights=weights,
        member_temperatures=temperatures, fusion_calibration=calibration, temperature=1.0,
        class_to_idx={"real":0,"fake":1}, metrics=final_validation,
        member_experiments=[all_experiments[index] for index in indices]))
    evaluation = {}
    atomic_json(output / "status.json", dict(state="testing",elapsed_seconds=new_summary["elapsed_seconds"] + time.monotonic() - started))
    for split in ("test", "historical_test"):
        part = manifest[manifest.split == split].reset_index(drop=True)
        loader = make_loader(CropDataset(part), 64, 2)
        scores = evaluate_logits(model, loader, part, device, amp_dtype)
        evaluation[split] = summarize_evaluation(part, scores)
        records = part[["image_path","source_video","dataset","label_binary"]].copy()
        records["logit"] = scores
        records["fake_score"] = 1 / (1 + np.exp(-np.clip(scores,-60,60)))
        records.to_csv(output / f"{split}_predictions.csv.gz",index=False)
        del loader
    summary = dict(model="ensemble", best_epoch=None, member_epochs=[all_epochs[index] for index in indices],
        member_model_names=[all_names[index] for index in indices], member_weights=weights,
        member_temperatures=temperatures, member_experiments=[all_experiments[index] for index in indices],
        validation=final_validation, best_validation_auc=final_validation["macro_video_auc"],
        fusion_calibration=calibration, stop_reason="validation_selected_previous_new_combination", temperature=1.0,
        elapsed_seconds=new_summary["elapsed_seconds"] + time.monotonic() - started,
        best_model_path=str(checkpoint), evaluation=evaluation,
        historical_baseline=new_summary["historical_baseline"],
        historical_baseline_checkpoint=new_summary["historical_baseline_checkpoint"],
        training_config=dict(manifest_sha256=new_summary["training_config"]["manifest_sha256"],
                             selection="Fixed validation grid over previous and new probability groups; guarded separate calibration.",
                             test_reuse="Four candidates reuse these benchmarks; not independent blind replications."))
    atomic_json(output / "training_summary.json",summary)
    atomic_json(output / "status.json",dict(state="complete",elapsed_seconds=summary["elapsed_seconds"]))
    return summary


if __name__ == "__main__":
    print(json.dumps(combine_previous(),indent=2))
