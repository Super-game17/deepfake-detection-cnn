from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest
import torch

from src.face_detector import Face


class AppTests(unittest.TestCase):
    def setUp(self):
        buffer = BytesIO()
        Image.new("RGB", (80, 80), color=(100, 90, 80)).save(buffer, format="PNG")
        self.payload = buffer.getvalue()
        upload = SimpleNamespace(name="sample.png", getvalue=lambda: self.payload)
        detector = SimpleNamespace(name="Test detector", get=lambda _: [Face(np.array([0, 0, 80, 80]), 0.99)])
        model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 1))
        patches = [patch("src.app.st.file_uploader", return_value=upload),
                   patch("src.app.torch.cuda.is_available", return_value=False),
                   patch("src.app.load_classifier", return_value=model),
                   patch("src.app.load_detector", return_value=detector),
                   patch("src.app.gradcam_overlay", return_value=(0.4, np.zeros((224, 224, 3), np.uint8),
                                                                  np.zeros((224, 224, 3), np.uint8))),
                   patch("src.app.convert_video_for_preview")]
        mocks = [self.enterContext(item) for item in patches]
        self.classifier, self.heatmap, self.convert = mocks[2], mocks[4], mocks[5]
        self.app = AppTest.from_string("from src.app import main\nmain()", default_timeout=10).run()
        self.assertFalse(self.app.exception)

    def analyze(self):
        next(button for button in self.app.button if button.label == "Analyze image").click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.metric), 1)

    def test_result_does_not_wait_for_heatmap_and_survives_rerun(self):
        self.analyze()
        self.heatmap.assert_not_called()
        score = self.app.metric[0].value
        self.app.run()
        self.assertEqual(self.app.metric[0].value, score)
        self.classifier.assert_called_once()

    def test_heatmap_does_not_reanalyze_and_is_cached(self):
        self.analyze()
        next(button for button in self.app.button if button.label == "Generate heatmap").click().run()
        self.assertFalse(self.app.exception)
        self.heatmap.assert_called_once()
        self.assertEqual(len(self.app.metric), 1)
        self.app.run()
        self.heatmap.assert_called_once()

    def test_changing_crop_setting_invalidates_old_result(self):
        self.analyze()
        self.app.checkbox[0].check().run()
        self.assertEqual(len(self.app.metric), 0)

    def test_changing_file_invalidates_old_result(self):
        self.analyze()
        buffer = BytesIO()
        Image.new("RGB", (90, 90)).save(buffer, format="PNG")
        self.payload = buffer.getvalue()
        self.app.run()
        self.assertEqual(len(self.app.metric), 0)

    def test_video_does_not_transcode_before_analysis(self):
        with patch("src.app.st.file_uploader", return_value=SimpleNamespace(name="clip.avi", getvalue=lambda: b"video")):
            self.app.radio[0].set_value("Video").run()
        self.assertFalse(self.app.exception)
        self.convert.assert_not_called()

    def test_low_fake_score_does_not_claim_the_face_is_real(self):
        with patch("src.app.predict_faces", return_value=np.array([0.008])):
            self.analyze()
        self.assertEqual(self.app.metric[0].label, "Manipulation score")
        self.assertEqual(len(self.app.success), 0)
        self.assertIn("Authenticity unverified", [item.value for item in self.app.warning])
        self.assertFalse(any("Prediction: REAL" in item.value for item in self.app.markdown))


if __name__ == "__main__":
    unittest.main()
