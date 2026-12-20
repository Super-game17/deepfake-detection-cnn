import csv
from pathlib import Path
import tempfile
import unittest

from src.audit_model import score_metrics, select_audit_rows


class AuditTests(unittest.TestCase):
    def test_false_negatives_and_class_balance_are_reported(self):
        metrics = score_metrics([0, 0, 1, 1], [0.1, 0.7, 0.2, 0.9])
        self.assertEqual(metrics["confusion_matrix_real_fake"], [[1, 1], [1, 1]])
        self.assertEqual(metrics["balanced_accuracy"], 0.5)

    def test_sampling_never_reuses_a_video_or_reads_training_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "metadata.csv"
            fields = ["image_path", "dataset", "label", "label_binary", "split", "source_video", "source_group"]
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for split in ["train", "val"]:
                    for label in [0, 1]:
                        for video in range(4):
                            for frame in range(3):
                                writer.writerow(dict(image_path=f"{split}-{label}-{video}-{frame}.jpg",
                                    dataset="sample", label="fake" if label else "real", label_binary=label,
                                    split=split, source_video=f"{split}/{label}/{video}", source_group=f"{label}/{video}"))
            rows, overlaps = select_audit_rows(path, per_bucket=2)
            self.assertEqual(len(rows), 4)
            self.assertEqual(len({row["source_video"] for row in rows}), 4)
            self.assertTrue(all(row["split"] == "val" for row in rows))
            self.assertEqual(overlaps["train/val"], 8)
            self.assertEqual(select_audit_rows(path, per_bucket=2)[0], rows)


if __name__ == "__main__":
    unittest.main()
