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

    def test_video_shows_each_tracked_person_and_decides_by_the_most_suspicious(self):
        face = np.zeros((224, 224, 3), np.uint8)
        people = [dict(id=1, label="Person 1", counts_for_verdict=True, frames=3, fake_probability=0.1, max_probability=0.2, times=[0, 1, 2],
                       frame_indices=[0, 25, 50], scores=[0.1, 0.05, 0.15], best_crop=face, preview=face),
                  dict(id=2, label="Person 2", counts_for_verdict=True, frames=3, fake_probability=0.9, max_probability=0.95, times=[0, 1, 2],
                       frame_indices=[0, 25, 50], scores=[0.85, 0.9, 0.95], best_crop=face, preview=face)]
        result = dict(fake_probability=0.9, frames=3, sampled_frames=3, total_frames=60, fps=25.0,
                      people=people, decisive_person=2, best_crop=face, best_probability=0.95)
        with patch("src.app.st.file_uploader", return_value=SimpleNamespace(name="clip.mp4", getvalue=lambda: b"video")), \
             patch("src.app.analyze_video_frames", return_value=result):
            self.app.radio[0].set_value("Video").run()
            next(button for button in self.app.button if button.label == "Analyze video").click().run()
        self.assertFalse(self.app.exception)
        headers = [item.value for item in self.app.subheader]
        self.assertIn("Person 2 (decides the verdict)", headers)
        self.assertIn("Person 1", headers)
        self.assertEqual(self.app.metric[0].value, "90.0%")
        self.assertIn("Likely fake", [item.value for item in self.app.error])

    def test_low_fake_score_is_likely_real_with_caveat(self):
        with patch("src.app.predict_faces", return_value=np.array([0.008])):
            self.analyze()
        self.assertEqual(self.app.metric[0].label, "Manipulation score")
        self.assertIn("Likely real", [item.value for item in self.app.success])
        self.assertTrue(any("not proof" in item.value for item in self.app.caption))

    def test_uncertain_zone_comes_from_the_model(self):
        model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 1))
        model.decision_thresholds = (0.2, 0.8)
        self.classifier.return_value = model
        with patch("src.app.predict_faces", return_value=np.array([0.3])):
            self.analyze()
        self.assertIn("Uncertain", [item.value for item in self.app.warning])


if __name__ == "__main__":
    unittest.main()
