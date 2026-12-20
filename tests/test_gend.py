import importlib.util
import unittest

import numpy as np
import torch

from src.compare_gend import candidate_checks
from src.gend import GenDCLIP, align_gend_face, map_gend_state


@unittest.skipUnless(importlib.util.find_spec("transformers"), "Optional research dependencies not installed")
class GenDTests(unittest.TestCase):
    def make_model(self):
        from transformers import CLIPImageProcessor

        return GenDCLIP(dict(hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                             num_attention_heads=2, image_size=28, patch_size=14),
                        CLIPImageProcessor(size=28, crop_size=28)).eval()

    def test_binary_adapter_preserves_published_normalized_softmax(self):
        model = self.make_model()
        batch = torch.randn(2, 3, 28, 28)
        with torch.inference_mode():
            features = model.encoder(pixel_values=batch).pooler_output
            logits = model.classifier(torch.nn.functional.normalize(features, p=2, dim=1))
            expected = logits.softmax(dim=1)[:, 1]
            actual = model(batch).sigmoid().flatten()
        torch.testing.assert_close(actual, expected)

    def test_strict_state_mapping_keeps_all_inference_weights(self):
        model = self.make_model()
        published = {}
        for key, value in model.state_dict().items():
            if key.startswith("encoder.vision_model."):
                published["feature_extractor.vision_model." + key.removeprefix("encoder.vision_model.")] = value
            else:
                published["model.linear." + key.removeprefix("classifier.")] = value
        published["feature_extractor.visual_projection.weight"] = torch.zeros(8, 8)
        other = self.make_model()
        other.load_state_dict(map_gend_state(published), strict=True)
        batch = torch.randn(1, 3, 28, 28)
        torch.testing.assert_close(model(batch), other(batch))
        published["unexpected.weight"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "Unexpected tensor"):
            map_gend_state(published)

    def test_alignment_rejects_invalid_and_collapsed_landmarks(self):
        image = np.zeros((80, 80, 3), dtype=np.uint8)
        for points in (np.zeros((5, 2)), np.full((5, 2), np.nan), np.zeros((4, 2))):
            with self.assertRaises(ValueError):
                align_gend_face(image, points)

    def test_validation_cannot_hide_many_false_alarms(self):
        candidate = dict(image=dict(balanced_accuracy=0.9),
                         video=dict(roc_auc=0.98, real_recall=0.4, fake_recall=1.0, balanced_accuracy=0.7))
        baseline = dict(video=dict(roc_auc=0.99))
        checks = candidate_checks(candidate, baseline, validation=True)
        self.assertFalse(checks["real_recall"])
        self.assertFalse(all(checks.values()))


if __name__ == "__main__":
    unittest.main()
