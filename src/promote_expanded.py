"""Select expanded-data candidates while protecting each legacy dataset."""

import argparse
import json
from pathlib import Path

from src.model_registry import ROOT_DIR, REGISTRY_PATH
from src.promote_model import assess_candidate, promote_if_better
from src.train_robust import atomic_json


def recalls(metrics):
    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    return tn / max(1, tn + fp), tp / max(1, tp + fn)


def assess_expanded_candidate(summary, reference):
    base = assess_candidate(summary)
    checks = base.get("checks", {}).copy()
    checks["original_promotion_checks"] = base["eligible"]
    baseline_path = summary.get("historical_baseline_checkpoint")
    checks["compared_with_previous_active_v3"] = bool(baseline_path) and (
        Path(baseline_path).resolve() == (ROOT_DIR / "exp_robust_v3/best_model.pth").resolve())
    datasets = summary["evaluation"]["test"]["video_by_dataset"]
    prior = reference["evaluation"]["test"]["video_by_dataset"]
    for name in ("celeb_df", "faceforensics", "deepguard_inswapper"):
        if name not in datasets:
            checks[f"{name}_evaluated"] = False
            continue
        real, fake = recalls(datasets[name])
        checks[f"{name}_real_recall_at_least_0_80"] = real >= 0.80
        checks[f"{name}_fake_recall_at_least_0_85"] = fake >= 0.85
        if name in prior:
            checks[f"{name}_strict_balanced_accuracy_nonregression"] = (
                datasets[name]["balanced_accuracy"] >= prior[name]["balanced_accuracy"] - 0.02)
    public = datasets.get("deepguard_inswapper", {})
    # Each public source here is a still image; its per-source metrics are image metrics.
    checks["new_photo_group_holdout_balanced_accuracy_at_least_0_85"] = public.get("balanced_accuracy", 0) >= 0.85
    return dict(eligible=all(checks.values()), checks=checks,
                reasons=[key for key, passed in checks.items() if not passed],
                note="Legacy benchmarks were reused. New source-photo groups do not establish unseen-person or unseen-generator accuracy.")


def select_expanded(first, second, fusion, blend=None):
    first, second, fusion = [Path(path).resolve() for path in (first, second, fusion)]
    reference = json.loads((ROOT_DIR / "exp_robust_v3/training_summary.json").read_text())
    selection = json.loads((fusion / "fusion_selection.json").read_text())
    validation = {}
    for option in selection["options"]:
        if option["first_weight"] == 1.0:
            validation[first] = option["validation"]
        elif option["first_weight"] == 0.0:
            validation[second] = option["validation"]
    experiments = [first, second, fusion]
    if blend and (Path(blend) / "training_summary.json").is_file():
        experiments.append(Path(blend).resolve())
    expected_manifest = json.loads((fusion / "training_summary.json").read_text())["training_config"]["manifest_sha256"]
    records = []
    for experiment in experiments:
        summary = json.loads((experiment / "training_summary.json").read_text())
        if summary["training_config"]["manifest_sha256"] != expected_manifest:
            raise ValueError("Expanded candidates must share the same protected evaluation manifest.")
        results = summary["validation"] if experiment not in (first, second) else validation[experiment]
        assessment = assess_expanded_candidate(summary, reference)
        atomic_json(experiment / "expanded_promotion.json", assessment)
        records.append(dict(experiment=str(experiment), assessment=assessment,
                            validation_auc=results["macro_video_auc"],
                            validation_balanced_accuracy=results["video"]["balanced_accuracy"],
                            active_members=len(summary.get("member_model_names",[summary["model"]]))))
    eligible = [record for record in records if record["assessment"]["eligible"]]
    chosen = max(eligible, key=lambda record: (record["validation_auc"], record["validation_balanced_accuracy"],
                                              -record["active_members"])) if eligible else None
    if chosen:
        existing = json.loads(REGISTRY_PATH.read_text()) if REGISTRY_PATH.exists() else {}
        desired = Path(chosen["experiment"]) / "best_model.pth"
        if (ROOT_DIR / existing.get("checkpoint", "")).resolve() != desired.resolve():
            result = promote_if_better(chosen["experiment"])
            if not result["eligible"]:
                raise RuntimeError("Expanded and original promotion decisions disagree.")
        active = json.loads(REGISTRY_PATH.read_text())
        active["assessment"] = chosen["assessment"]
        atomic_json(REGISTRY_PATH, active)
    result = dict(selected_experiment=chosen["experiment"] if chosen else None, candidates=records)
    atomic_json(fusion / "deployment_selection.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", default=str(ROOT_DIR / "exp_robust_v4"))
    parser.add_argument("--second", default=str(ROOT_DIR / "exp_robust_v5"))
    parser.add_argument("--fusion", default=str(ROOT_DIR / "exp_robust_v6"))
    parser.add_argument("--blend", default=str(ROOT_DIR / "exp_robust_v7"))
    args = parser.parse_args()
    print(json.dumps(select_expanded(args.first, args.second, args.fusion, args.blend), indent=2))
