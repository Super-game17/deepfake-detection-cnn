from pathlib import Path
import tempfile
import unittest

from src.model_utils import load_checkpoint
from src.prediction import summarize_prediction


class PredictionTests(unittest.TestCase):
    def test_low_score_is_likely_real_but_never_proof(self):
        for score in [0.0, 0.008, 0.1, 0.323, 0.4]:
            summary = summarize_prediction(score)
            self.assertEqual(summary.label, "Likely real")
            self.assertIn("can still miss", summary.message)
            self.assertIn("not proof", summary.message)

    def test_decision_boundary_is_uncertain(self):
        for score in [0.41, 0.5, 0.59]:
            self.assertEqual(summarize_prediction(score).label, "Uncertain")

    def test_high_score_is_likely_fake(self):
        self.assertEqual(summarize_prediction(0.6).label, "Likely fake")
        self.assertEqual(summarize_prediction(0.99).level, "error")

    def test_checkpoint_bounds_move_the_uncertain_zone(self):
        self.assertEqual(summarize_prediction(0.3, low=0.2, high=0.7).label, "Uncertain")
        self.assertEqual(summarize_prediction(0.75, low=0.2, high=0.7).label, "Likely fake")
        with self.assertRaises(ValueError):
            summarize_prediction(0.5, low=0.6, high=0.7)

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
