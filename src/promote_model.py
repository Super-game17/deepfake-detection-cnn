"""Promote a completed candidate only when predefined evaluation checks pass."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from src.model_registry import ROOT_DIR, REGISTRY_PATH
from src.train_robust import atomic_json


def assess_candidate(summary):
    baseline = summary.get("historical_baseline")
    if baseline is None:
        return {"eligible": False, "reasons": ["No baseline comparison was completed."]}
    strict = summary["evaluation"]["test"]
    historical = summary["evaluation"]["historical_test"]
    def recalls(result):
        (tn, fp), (fn, tp) = result["video"]["confusion_matrix"]
        return tn / max(1, tn + fp), tp / max(1, tp + fn)
    strict_real, strict_fake = recalls(strict)
    _, historical_fake = recalls(historical)
    _, baseline_fake = recalls(baseline)
    checks = {
        "strict_test_video_auc_at_least_0_90": strict["macro_video_auc"] >= 0.90,
        "strict_test_balanced_accuracy_at_least_0_80": strict["video"]["balanced_accuracy"] >= 0.80,
        "strict_test_real_recall_at_least_0_80": strict_real >= 0.80,
        "strict_test_fake_recall_at_least_0_85": strict_fake >= 0.85,
        "historical_balanced_accuracy_improves_by_0_005":
            historical["video"]["balanced_accuracy"] >= baseline["video"]["balanced_accuracy"] + 0.005,
        "historical_macro_auc_decreases_by_no_more_than_0_02":
            historical["macro_video_auc"] >= baseline["macro_video_auc"] - 0.02,
        "historical_fake_recall_decreases_by_no_more_than_0_03": historical_fake >= baseline_fake - 0.03,
    }
    return {"eligible": all(checks.values()), "checks": checks,
            "reasons": [key for key, passed in checks.items() if not passed],
            "note": "These are promotion checks for this experiment, not a guarantee for unseen deepfakes."}


def promote_if_better(experiment):
    experiment = Path(experiment).resolve()
    summary = json.loads((experiment / "training_summary.json").read_text(encoding="utf-8"))
    assessment = assess_candidate(summary)
    assessment["updated_at"] = datetime.now(timezone.utc).isoformat()
    candidate = Path(summary["best_model_path"]).resolve()
    if not candidate.is_relative_to(ROOT_DIR) or not candidate.is_file():
        raise ValueError("Candidate must be an existing checkpoint inside this project.")
    if assessment["eligible"]:
        import torch
        from src.model_utils import configure_runtime, load_checkpoint
        configure_runtime()
        model, model_name = load_checkpoint(candidate, torch.device("cpu"))
        if model_name != summary["model"] or any(not torch.isfinite(value).all() for value in model.parameters()):
            raise ValueError("Candidate weights do not match the report or contain non-finite values.")
        del model
        with candidate.open("rb") as handle:
            digest = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if REGISTRY_PATH.exists():
            previous = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            atomic_json(ROOT_DIR / "active_model.previous.json", previous)
        atomic_json(REGISTRY_PATH, {
            "checkpoint": candidate.relative_to(ROOT_DIR).as_posix(), "sha256": digest.hexdigest(),
            "model_name": summary["model"],
            "experiment": experiment.relative_to(ROOT_DIR).as_posix(),
            "promoted_at": assessment["updated_at"], "assessment": assessment,
        })
    atomic_json(experiment / "promotion.json", assessment)
    return assessment


def select_after_fusion(first, second, fusion):
    first, second, fusion = Path(first).resolve(), Path(second).resolve(), Path(fusion).resolve()
    selection = json.loads((fusion / "fusion_selection.json").read_text(encoding="utf-8"))
    validation = {}
    for option in selection["options"]:
        if option["first_weight"] == 1.0:
            validation[first] = option["validation"]
        elif option["first_weight"] == 0.0:
            validation[second] = option["validation"]
    experiments = [first, second]
    if (fusion / "training_summary.json").exists():
        experiments.append(fusion)
        fused_summary = json.loads((fusion / "training_summary.json").read_text(encoding="utf-8"))
        validation[fusion] = fused_summary["validation"]
    records = []
    for experiment in experiments:
        summary = json.loads((experiment / "training_summary.json").read_text(encoding="utf-8"))
        assessment = assess_candidate(summary)
        assessment["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(experiment / "promotion.json", assessment)
        records.append(dict(experiment=str(experiment), model=summary["model"], assessment=assessment,
                            validation_macro_auc=validation[experiment]["macro_video_auc"],
                            validation_balanced_accuracy=validation[experiment]["video"]["balanced_accuracy"]))
    eligible = [record for record in records if record["assessment"]["eligible"]]
    chosen = max(eligible, key=lambda record: (record["validation_macro_auc"],
                                               record["validation_balanced_accuracy"])) if eligible else None
    if chosen:
        promote_if_better(chosen["experiment"])
    result = dict(selected_experiment=chosen["experiment"] if chosen else None, candidates=records,
                  note="Candidates are ordered by validation after fixed held-out safety gates. Benchmarks were reused; this is not an independent blind replication.")
    atomic_json(fusion / "deployment_selection.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default=str(ROOT_DIR / "exp_robust_v1"))
    parser.add_argument("--select-after-fusion", action="store_true")
    parser.add_argument("--first", default=str(ROOT_DIR / "exp_robust_v1"))
    parser.add_argument("--second", default=str(ROOT_DIR / "exp_robust_v2"))
    parser.add_argument("--fusion", default=str(ROOT_DIR / "exp_robust_v3"))
    args = parser.parse_args()
    result = select_after_fusion(args.first, args.second, args.fusion) if args.select_after_fusion else promote_if_better(args.experiment)
    print(json.dumps(result, indent=2))
