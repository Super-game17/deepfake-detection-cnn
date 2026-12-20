import unittest

from src.promote_model import assess_candidate


class PromotionTests(unittest.TestCase):
    def summary(self):
        return {"evaluation": {
            "test": {"macro_video_auc": 0.95, "video": {"balanced_accuracy": 0.85, "confusion_matrix": [[80,20],[10,90]]}},
            "historical_test": {"macro_video_auc": 0.94, "video": {"balanced_accuracy": 0.90, "confusion_matrix": [[90,10],[10,90]]}}},
            "historical_baseline": {"macro_video_auc": 0.95, "video": {"balanced_accuracy": 0.85, "confusion_matrix": [[80,20],[10,90]]}}}

    def test_weak_candidate_cannot_replace_the_app_model(self):
        summary = self.summary()
        summary["evaluation"]["test"]["video"]["balanced_accuracy"] = 0.6
        self.assertFalse(assess_candidate(summary)["eligible"])

    def test_baseline_comparison_is_required(self):
        summary = self.summary()
        summary["historical_baseline"] = None
        self.assertFalse(assess_candidate(summary)["eligible"])

    def test_historical_regression_blocks_promotion(self):
        summary = self.summary()
        summary["evaluation"]["historical_test"]["macro_video_auc"] = 0.8
        self.assertFalse(assess_candidate(summary)["eligible"])

    def test_improved_candidate_passes_the_predefined_checks(self):
        self.assertTrue(assess_candidate(self.summary())["eligible"])

    def test_high_average_accuracy_cannot_hide_poor_fake_recall(self):
        summary = self.summary()
        summary["evaluation"]["test"]["video"]["confusion_matrix"] = [[100,0],[40,60]]
        self.assertFalse(assess_candidate(summary)["eligible"])

    def test_more_missed_fakes_blocks_historical_promotion(self):
        summary = self.summary()
        summary["evaluation"]["historical_test"]["video"]["confusion_matrix"] = [[100,0],[20,80]]
        self.assertFalse(assess_candidate(summary)["eligible"])


if __name__ == "__main__":
    unittest.main()
