import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from src.fuse_models import fit_fusion_calibration, fusion_logit, select_fusion_weight
from src.models import ProbabilityEnsemble
from src.model_utils import load_checkpoint


class Constant(torch.nn.Module):
    def __init__(self, logit):
        super().__init__()
        self.value = torch.nn.Parameter(torch.tensor(float(logit)))
    def forward(self, batch):
        return self.value.expand(len(batch), 1)


class EnsembleTests(unittest.TestCase):
    def test_four_members_preserve_the_two_probability_groups(self):
        old = ProbabilityEnsemble([Constant(2),Constant(-2)],[0.5,0.5],[2,2])
        new = ProbabilityEnsemble([Constant(3),Constant(-4)],[0.75,0.25],[1.5,1])
        flat = ProbabilityEnsemble(list(old.members)+list(new.members),
                                   [0.125,0.125,0.5625,0.1875],[2,2,1.5,1])
        batch=torch.zeros(2,3,8,8)
        expected=0.25*old(batch).sigmoid()+0.75*new(batch).sigmoid()
        torch.testing.assert_close(flat(batch).sigmoid(),expected)

    def test_four_member_checkpoint_loads_for_app_inference(self):
        original=ProbabilityEnsemble([Constant(value) for value in (2,-2,3,-4)],
                                     [0.125,0.125,0.5625,0.1875],[2,2,1.5,1])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"four.pth"
            torch.save(dict(model_name="ensemble",state_dict=original.state_dict(),
                            member_model_names=["a","b","c","d"],
                            member_weights=[0.125,0.125,0.5625,0.1875],member_temperatures=[2,2,1.5,1]),path)
            with patch("src.model_utils.build_model",side_effect=lambda *a,**kw:Constant(0)):
                restored,name=load_checkpoint(path,"cpu")
            batch=torch.zeros(2,3,8,8)
            torch.testing.assert_close(restored(batch),original(batch))
            self.assertEqual(name,"ensemble")

    def test_combination_uses_member_temperatures_and_normalized_weights(self):
        model = ProbabilityEnsemble([Constant(2), Constant(-2)], [0.25, 0.75], [2, 2])
        scores = torch.sigmoid(model(torch.zeros(2, 3, 224, 224)))
        expected = 0.25 * torch.sigmoid(torch.tensor(1.0)) + 0.75 * torch.sigmoid(torch.tensor(-1.0))
        torch.testing.assert_close(scores, expected.expand(2, 1))
        self.assertIs(model.explanation_model, model.members[1])

    def test_saturated_members_produce_finite_logits_and_gradients(self):
        model = ProbabilityEnsemble([Constant(100), Constant(100)], [0.5, 0.5], [1, 1])
        output = model(torch.zeros(1, 3, 224, 224))
        self.assertTrue(torch.isfinite(output).all())
        output.sum().backward()
        self.assertTrue(all(torch.isfinite(value.grad).all() for value in model.parameters()))

    def test_invalid_weights_are_rejected(self):
        with self.assertRaises(ValueError):
            ProbabilityEnsemble([Constant(1), Constant(2)], [1, 1], [1, 1])

    def test_fusion_calibration_is_applied_once(self):
        model = ProbabilityEnsemble([Constant(2), Constant(-2)], [0.25, 0.75], [2, 2],
                                    fusion_temperature=2, fusion_bias=0.3)
        raw_logit = float(fusion_logit([2], [-2], 2, 2, 0.25)[0])
        expected = torch.sigmoid(torch.tensor(raw_logit / 2 + 0.3))
        actual = torch.sigmoid(model(torch.zeros(1, 3, 224, 224)))
        torch.testing.assert_close(actual, expected.expand(1, 1))

    def test_regularized_calibration_uses_labels_to_reduce_its_loss(self):
        result = fit_fusion_calibration([0, 0, 1, 1], [-1, 0, 2, 3])
        self.assertLess(result["calibration_objective_after"], result["calibration_objective_before"])
        self.assertLessEqual(abs(result["bias"]), 1)
        self.assertGreaterEqual(result["temperature"], 0.5)

    def test_offline_fusion_calculation_matches_inference(self):
        model = ProbabilityEnsemble([Constant(2), Constant(-2)], [0.25, 0.75], [2, 2])
        actual = model(torch.zeros(1, 3, 224, 224)).detach().numpy().reshape(-1)
        expected = fusion_logit([2], [-2], 2, 2, 0.25)
        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_selection_uses_validation_ranking(self):
        frame = pd.DataFrame(dict(source_video=["a", "b", "c", "d"], dataset=["sample"] * 4,
                                  label_binary=[0, 0, 1, 1], manipulation_method=["real", "real", "fake", "fake"]))
        selected, records = select_fusion_weight(frame, [-4, -3, 3, 4], [4, 3, -3, -4], [1, 1])
        self.assertEqual(selected["first_weight"], 1.0)
        self.assertEqual(len(records), 5)

    def test_checkpoint_round_trip_preserves_combined_predictions(self):
        original = ProbabilityEnsemble([Constant(2), Constant(-2)], [0.25, 0.75], [2, 2], 2.0, 0.3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ensemble.pth"
            torch.save(dict(model_name="ensemble", state_dict=original.state_dict(),
                            member_model_names=["first", "second"], member_weights=[0.25, 0.75],
                            member_temperatures=[2, 2], temperature=1.0,
                            fusion_calibration={"temperature": 2.0, "bias": 0.3},
                            class_to_idx={"real": 0, "fake": 1}), path)
            with patch("src.model_utils.build_model", side_effect=lambda *args, **kwargs: Constant(0)):
                restored, name = load_checkpoint(path, "cpu")
            batch = torch.zeros(2, 3, 224, 224)
            torch.testing.assert_close(restored(batch), original(batch))
            self.assertEqual(name, "ensemble")
            self.assertEqual(restored.score_temperature, 1.0)


if __name__ == "__main__":
    unittest.main()
