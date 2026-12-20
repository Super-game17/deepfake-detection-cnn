import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src import model_registry
from src.evaluate import CORRUPTIONS, by_dataset, decision_thresholds, equal_error_rate, point_metrics
from src.model_utils import load_checkpoint


class MetricTests(unittest.TestCase):
    def test_point_metrics_confusion_and_recalls(self):
        labels = np.array([0, 0, 0, 1, 1, 1, 1])
        scores = np.array([0.1, 0.2, 0.7, 0.8, 0.9, 0.3, 0.6])
        result = point_metrics(labels, scores)
        self.assertEqual(result["confusion"], [[2, 1], [1, 3]])
        self.assertAlmostEqual(result["recall_fake"], 0.75)
        self.assertAlmostEqual(result["recall_real"], 2 / 3)
        self.assertAlmostEqual(result["balanced_accuracy"], (0.75 + 2 / 3) / 2)

    def test_single_class_has_no_auc(self):
        result = point_metrics([1, 1], [0.2, 0.9])
        self.assertIsNone(result["auc"])
        self.assertEqual(result["recall_fake"], 0.5)

    def test_eer_is_zero_for_perfect_separation(self):
        self.assertEqual(equal_error_rate([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 0.0)

    def test_video_scores_are_mean_of_crops(self):
        frame = pd.DataFrame(dict(source_video=["a", "a", "b", "b"], label_binary=[0, 0, 1, 1],
                                  dataset="x", manipulation_method=["original", "original", "m", "m"],
                                  image_path=["1", "2", "3", "4"]))
        report = by_dataset(frame, np.array([0.1, 0.3, 0.6, 1.0]), with_ci=False)
        video = report["by_dataset"]["x"]["video"]
        self.assertEqual((video["n_real"], video["n_fake"]), (1, 1))
        self.assertEqual(report["by_method"]["x/m"]["recall_fake"], 1.0)

    def test_uncertain_zone_meets_balanced_precision_with_unequal_classes(self):
        # 500 real vs 4000 fake: raw precision on the fake side would be inflated
        # by the class ratio; the bounds must hold under a 50/50 prior.
        rng = np.random.default_rng(0)
        reals, fakes = rng.normal(0.3, 0.15, 500).clip(0, 1), rng.normal(0.7, 0.15, 4000).clip(0, 1)
        labels = np.r_[np.zeros(500), np.ones(4000)].astype(int)
        bounds = decision_thresholds(labels, np.r_[reals, fakes], target=0.9)
        self.assertTrue(all(bounds["met"].values()))
        tpr, fpr = (fakes >= bounds["high"]).mean(), (reals >= bounds["high"]).mean()
        tnr, fnr = (reals <= bounds["low"]).mean(), (fakes <= bounds["low"]).mean()
        self.assertGreaterEqual(tpr / (tpr + fpr), 0.9)
        self.assertGreaterEqual(tnr / (tnr + fnr), 0.9)
        self.assertLess(bounds["high"], 1)

    def test_bounds_hold_on_the_hardest_dataset(self):
        from src.evaluate import conservative_thresholds
        rng = np.random.default_rng(2)
        rows, scores = [], []
        for dataset, spread in (("easy", 0.05), ("hard", 0.2)):
            for label, centre in ((0, 0.3), (1, 0.7)):
                values = rng.normal(centre, spread, 1000).clip(0.001, 0.999)
                scores.extend(values)
                rows += [dict(dataset=dataset, label_binary=label, source_video=f"{dataset}{label}{i}",
                              manipulation_method="m") for i in range(1000)]
        frame, scores = pd.DataFrame(rows), np.array(scores)
        bounds = conservative_thresholds(frame, scores)
        hard = bounds["per_dataset"]["hard"]
        self.assertEqual((bounds["low"], bounds["high"]), (hard["low"], hard["high"]))
        self.assertLess(bounds["per_dataset"]["easy"]["high"], hard["high"])

    def test_unreachable_target_is_reported(self):
        labels = np.array([0, 1] * 50)
        bounds = decision_thresholds(labels, np.full(100, 0.5))
        self.assertFalse(bounds["met"]["high"])
        self.assertEqual((bounds["low"], bounds["high"]), (0.1, 0.9))

    def test_bootstrap_keeps_identity_groups_together(self):
        from src.evaluate import bootstrap
        labels = np.array([0, 1] * 20)
        scores = np.linspace(0, 1, 40)
        one_group = bootstrap(labels, scores, np.zeros(40), reps=50)
        # A single group is always drawn whole, so every resample is the full data.
        self.assertEqual(one_group["auc"][0], one_group["auc"][1])

    def test_corruptions_keep_shape_and_type(self):
        image = np.random.default_rng(1).integers(0, 256, (224, 224, 3), dtype=np.uint8)
        for name, corrupt in CORRUPTIONS.items():
            output = corrupt(image, 3)
            self.assertEqual(output.shape, image.shape, name)
            self.assertEqual(output.dtype, np.uint8, name)


class RegistryTests(unittest.TestCase):
    def test_download_rejects_wrong_checksum_and_keeps_no_file(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.bin"
            source.write_bytes(b"weights")
            destination = Path(folder) / "model.pth"
            with self.assertRaisesRegex(ValueError, "checksum"):
                model_registry.download(source.as_uri(), destination, "0" * 64)
            self.assertFalse(destination.exists())
            self.assertFalse(destination.with_suffix(".pth.download").exists())
            model_registry.download(source.as_uri(), destination, model_registry.file_sha256(source))
            self.assertEqual(destination.read_bytes(), b"weights")

    def test_downloaded_checkpoint_cannot_run_pickle_code(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pth"
            torch.save(dict(model_name="resnet50", state_dict={}, extra=np.float64(1.0)), path)
            with self.assertRaisesRegex(ValueError, "refusing"):
                load_checkpoint(path, "cpu", allow_pickle=False)

    def test_checkpoint_bounds_are_loaded_and_validated(self):
        from src.model_utils import valid_bounds
        self.assertEqual(valid_bounds({"low": 0.2, "high": 0.8}), (0.2, 0.8))
        for bad in (None, {"low": 0.6, "high": 0.8}, {"low": 0.2, "high": 1.0}, {"low": "x", "high": 0.7}):
            self.assertEqual(valid_bounds(bad), (0.4, 0.6))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pth"
            from src.models import build_model
            torch.save(dict(model_name="resnet50", state_dict=build_model("resnet50", pretrained=False).state_dict(),
                            decision_thresholds={"low": 0.25, "high": 0.7},
                            video_decision_thresholds={"low": 0.3, "high": 0.65}), path)
            model, _ = load_checkpoint(path, "cpu", allow_pickle=False)
            self.assertEqual(model.decision_thresholds, (0.25, 0.7))
            self.assertEqual(model.video_decision_thresholds, (0.3, 0.65))

    def test_environment_url_marks_model_as_downloadable(self):
        with patch.dict(os.environ, {"MODEL_URL": "https://example.invalid/model.pth"}):
            self.assertTrue(model_registry.may_be_downloaded())


if __name__ == "__main__":
    unittest.main()
