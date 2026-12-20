import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
import torch

from src.inference import predict_faces
from src.preprocess import make_output_prefix
from src.robust_augmentations import local_face_blend
from src.training_data import (assign_identity_folds, balanced_sample_weights,
                               verify_manifest_images, video_identities)
from src.train_robust import classification_metrics, fit_temperature


class TrainingTests(unittest.TestCase):
    def test_both_swapped_identities_are_recognized(self):
        self.assertEqual(video_identities(r"Celeb-DF-v2\Celeb-synthesis\id0_id16_0000.mp4", "celeb_df"),
                         ("celeb:id0", "celeb:id16"))
        self.assertEqual(video_identities(r"FaceForensics++\DeepFakeDetection\01_02__scene.mp4", "faceforensics"),
                         ("dfd:01", "dfd:02"))

    def test_ff_originals_and_manipulated_pairs_stay_together(self):
        videos = {}
        for person in range(30):
            videos[f"original/{person:03}.mp4"] = "faceforensics"
        for person in range(0, 30, 2):
            videos[f"Deepfakes/{person:03}_{person+1:03}.mp4"] = "faceforensics"
        folds, _, actors = assign_identity_folds(videos)
        for person in range(0, 30, 2):
            self.assertEqual(actors[f"ff:{person:03}"], actors[f"ff:{person+1:03}"])
            self.assertNotEqual(folds[f"Deepfakes/{person:03}_{person+1:03}.mp4"], "cross_identity")

    def test_cross_fold_celeb_pairs_are_rejected(self):
        videos = {f"real/id{person}_0000.mp4": "celeb_df" for person in range(30)}
        videos.update({f"fake/id{a}_id{b}_0000.mp4": "celeb_df" for a in range(30) for b in range(a+1, 30)})
        folds, people, assignments = assign_identity_folds(videos)
        rejected = 0
        for video, ids in people.items():
            if len({assignments[person] for person in ids}) > 1:
                self.assertEqual(folds[video], "cross_identity")
                rejected += 1
        self.assertGreater(rejected, 0)

    def test_long_videos_do_not_dominate_sampling(self):
        rows = []
        for label in [0, 1]:
            for dataset in ["a", "b"]:
                for video, count in [("short", 1), ("long", 100)]:
                    for index in range(count):
                        rows.append(dict(image_path=f"{index}.jpg", label_binary=label,
                                         dataset=dataset, manipulation_method="method", source_video=video))
        frame = pd.DataFrame(rows)
        weights = balanced_sample_weights(frame)
        for label in [0, 1]:
            self.assertAlmostEqual(float(weights[frame.label_binary == label].sum()), 0.5)
        for name in ["short", "long"]:
            self.assertAlmostEqual(float(weights[frame.source_video == name].sum()), 0.5)

    def test_synthetic_sampling_keeps_expected_labels_balanced(self):
        frame = pd.DataFrame([dict(image_path=f"{label}.jpg", label_binary=label, dataset="a",
                                  manipulation_method="method", source_video=str(label)) for label in [0, 1]])
        weights = balanced_sample_weights(frame, synthetic_probability=0.15)
        self.assertAlmostEqual(float(weights[0]) * 0.85, 0.5)

    def test_tiny_legacy_methods_are_not_oversampled_like_large_methods(self):
        rows = []
        for label in [0, 1]:
            for method, videos in [("major", 100), ("tiny", 1)]:
                for video in range(videos):
                    rows.append(dict(image_path=f"{label}-{method}-{video}.jpg", label_binary=label,
                                     dataset="a", manipulation_method=method, source_video=f"{method}-{video}"))
        frame = pd.DataFrame(rows)
        weights = balanced_sample_weights(frame)
        self.assertLess(float(weights[frame.manipulation_method == "tiny"].sum()), 0.05)

    def test_exports_cannot_overwrite_another_manipulation_method(self):
        entry = dict(dataset="faceforensics", label="fake", path=Path("000_003.mp4"))
        first = make_output_prefix(dict(entry, manipulation_method="Deepfakes"))
        second = make_output_prefix(dict(entry, manipulation_method="FaceSwap"))
        self.assertNotEqual(first, second)

    def test_local_blend_preserves_valid_rgb_image_shape(self):
        image = np.random.default_rng(1).integers(0, 256, (224, 224, 3), dtype=np.uint8)
        blended = local_face_blend(image, np.random.default_rng(42))
        self.assertEqual(blended.shape, image.shape)
        self.assertEqual(blended.dtype, np.uint8)
        self.assertFalse(np.array_equal(blended, image))

    def test_calibration_reduces_overconfident_error_without_changing_ranking(self):
        labels, logits = np.array([0, 0, 1, 1]), np.array([-10, 10, -10, 10])
        temperature = fit_temperature(labels, logits)
        before = classification_metrics(labels, logits)
        after = classification_metrics(labels, logits, temperature)
        self.assertLess(after["log_loss"], before["log_loss"])
        self.assertEqual(after["roc_auc"], before["roc_auc"])
        self.assertEqual(after["balanced_accuracy"], before["balanced_accuracy"])

    def test_inference_respects_checkpoint_temperature(self):
        class Constant(torch.nn.Module):
            score_temperature = 2.0
            def forward(self, batch):
                return torch.full((len(batch), 1), 2.0)
        scores = predict_faces(Constant(), [np.zeros((224, 224, 3), np.uint8)], "cpu")
        self.assertAlmostEqual(float(scores[0]), float(torch.sigmoid(torch.tensor(1.0))), places=6)

    def test_pixel_duplicates_and_conflicting_labels_cannot_leak_into_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "experiment"
            output.mkdir()
            rows = []
            for split_index, split in enumerate(["train", "val", "calibration", "test", "historical_test"]):
                for label in [0, 1]:
                    name = f"{split}-{label}.png"
                    cv2.imwrite(str(root / name), np.full((40, 40, 3), split_index * 40 + label * 10, np.uint8))
                    rows.append(dict(image_path=name, label_binary=label, split=split,
                                     source_video=f"{split}-{label}.mp4", identity_ids=f"{split}:{label}",
                                     original_split="train" if split == "train" else "val" if split in ["val", "calibration"] else "test"))
            shutil.copyfile(root / "test-0.png", root / "leaked.png")
            rows.append(dict(rows[0], image_path="leaked.png", source_video="extra.mp4"))
            for label in [0, 1]:
                name = f"conflict-{label}.png"
                cv2.imwrite(str(root / name), np.full((40, 40, 3), 250, np.uint8))
                rows.append(dict(rows[label], image_path=name, source_video=f"conflict-{label}.mp4"))
            pd.DataFrame(rows).to_csv(output / "manifest.csv.gz", index=False, compression="gzip")
            with patch("src.training_data.ROOT_DIR", root):
                result = verify_manifest_images(output, workers=2)
            cleaned = pd.read_csv(output / "manifest.csv.gz")
            self.assertEqual(result["conflicting_pixel_label_rows_removed"], 2)
            self.assertEqual(result["exact_cross_partition_duplicate_rows_removed"], 1)
            self.assertNotIn("leaked.png", set(cleaned.image_path))
            self.assertIn("test-0.png", set(cleaned.image_path))


if __name__ == "__main__":
    unittest.main()
