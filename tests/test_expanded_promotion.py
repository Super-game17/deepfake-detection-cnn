import copy
import unittest

from src.promote_expanded import assess_expanded_candidate
from src.model_registry import ROOT_DIR


def video(tn=90, fp=10, fn=5, tp=95):
    return dict(confusion_matrix=[[tn,fp],[fn,tp]],
                balanced_accuracy=(tn/(tn+fp)+tp/(tp+fn))/2)


def fixture():
    strict=dict(macro_video_auc=0.97,video=video(),
                video_by_dataset={name:video() for name in ("celeb_df","faceforensics","deepguard_inswapper")})
    summary=dict(evaluation=dict(test=strict,historical_test=dict(macro_video_auc=0.98,video=video(96,4,2,98))),
                 historical_baseline_checkpoint=str(ROOT_DIR / "exp_robust_v3/best_model.pth"),
                 historical_baseline=dict(macro_video_auc=0.97,video=video(94,6,4,96)))
    return summary,dict(evaluation=dict(test=copy.deepcopy(strict)))


class ExpandedPromotionTests(unittest.TestCase):
    def test_all_declared_groups_must_pass(self):
        summary,reference=fixture()
        self.assertTrue(assess_expanded_candidate(summary,reference)["eligible"])

    def test_an_older_weaker_baseline_cannot_replace_the_declared_reference(self):
        summary,reference=fixture()
        summary["historical_baseline_checkpoint"]=str(ROOT_DIR / "exp_convnext/best_model.pth")
        self.assertFalse(assess_expanded_candidate(summary,reference)["eligible"])

    def test_strong_overall_average_cannot_hide_weak_new_fakes(self):
        summary,reference=fixture()
        summary["evaluation"]["test"]["video_by_dataset"]["deepguard_inswapper"]=video(98,2,60,40)
        result=assess_expanded_candidate(summary,reference)
        self.assertFalse(result["eligible"])
        self.assertFalse(result["checks"]["deepguard_inswapper_fake_recall_at_least_0_85"])

    def test_legacy_regression_cannot_be_hidden_by_new_images(self):
        summary,reference=fixture()
        summary["evaluation"]["test"]["video_by_dataset"]["celeb_df"]=video(85,15,15,85)
        result=assess_expanded_candidate(summary,reference)
        self.assertFalse(result["eligible"])
        self.assertFalse(result["checks"]["celeb_df_strict_balanced_accuracy_nonregression"])


if __name__ == "__main__":
    unittest.main()
