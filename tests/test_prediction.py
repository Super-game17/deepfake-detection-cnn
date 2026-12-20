from pathlib import Path
import tempfile
import unittest

from src.model_utils import load_checkpoint
from src.prediction import summarize_prediction


class PredictionTests(unittest.TestCase):
    def test_low_score_never_verifies_authenticity(self):
        for score in [0.0, 0.008, 0.1, 0.323]:
            summary = summarize_prediction(score)
            self.assertEqual(summary.label, "Authenticity unverified")
            self.assertEqual(summary.level, "warning")

    def test_decision_boundary_is_inconclusive(self):
        for score in [0.4, 0.5, 0.6]:
            self.assertEqual(summarize_prediction(score).label, "Inconclusive")

    def test_high_score_is_a_suspicion(self):
        self.assertEqual(summarize_prediction(0.99).label, "Manipulation suspected")

    def test_invalid_scores_are_rejected(self):
        for score in [-1, 2, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                summarize_prediction(score)

    def test_corrupted_checkpoint_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "corrupt.pth"
            path.write_bytes(b"/PK\x03\x04\xef\xbf\xbd")
            with self.assertRaisesRegex(ValueError, "Restore the original binary"):
                load_checkpoint(path, "cpu")


if __name__ == "__main__":
    unittest.main()
