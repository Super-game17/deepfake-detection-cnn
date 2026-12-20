import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch

from src.face_detector import Face, create_face_detector
from src.inference import crop_faces_bgr, predict_faces, to_tensor
from src.video_inference import analyze_video_frames, sample_frame_indices


class MeanClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.batch_sizes = []

    def forward(self, batch):
        self.batch_sizes.append(len(batch))
        return batch.mean(dim=(1, 2, 3)).unsqueeze(1)


class InferenceTests(unittest.TestCase):
    def test_preprocessing_matches_training_transform(self):
        # 224 crops (how training crops are stored) and upscaled small faces use
        # the evaluation transform; larger faces are shrunk with area
        # interpolation, the filter used when the training crops were exported.
        from src.augmentations import get_eval_transform
        transform = get_eval_transform()
        rng = np.random.default_rng(42)
        for shape in [(80, 120, 3), (224, 224, 3)]:
            image = rng.integers(0, 256, shape, dtype=np.uint8)
            torch.testing.assert_close(to_tensor(image), transform(image=image)["image"], rtol=1e-5, atol=1e-6)
        image = rng.integers(0, 256, (1000, 500, 3), dtype=np.uint8)
        area = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
        torch.testing.assert_close(to_tensor(image), transform(image=area)["image"], rtol=1e-5, atol=1e-6)

    def test_crop_margins_follow_training_geometry(self):
        from src.inference import CROP_MARGIN_X, CROP_MARGIN_Y, face_crop_box
        left, top, right, bottom = face_crop_box((100, 100, 200, 300), 1000, 1000)
        self.assertEqual((left, right), (round(100 - 100 * CROP_MARGIN_X), round(200 + 100 * CROP_MARGIN_X)))
        self.assertEqual((top, bottom), (round(100 - 200 * CROP_MARGIN_Y), round(300 + 200 * CROP_MARGIN_Y)))
        self.assertEqual(face_crop_box((-50, -50, 40, 40), 100, 100)[:2], (0, 0))

    def test_empty_faces_do_not_invoke_classifier(self):
        model = MeanClassifier()
        self.assertEqual(predict_faces(model, [], "cpu").size, 0)
        self.assertEqual(model.batch_sizes, [])

    def test_crops_filter_invalid_boxes_and_preserve_rgb(self):
        frame = np.zeros((100, 300, 3), np.uint8)
        frame[:, :] = (10, 20, 30)
        faces = [Face(np.array(box, dtype=float), score) for box, score in [
            ([5, 5, 75, 75], 0.9), ([90, 0, 190, 90], 0.9),
            ([210, 0, 280, 70], 0.1), ([0, 0, 15, 15], 0.9),
            ([-200, 0, -100, 80], 0.9), ([float("nan"), 0, 80, 80], 0.9),
        ]]
        crops, total = crop_faces_bgr(frame, SimpleNamespace(get=lambda _: faces), max_faces=1)
        self.assertEqual(total, 2)
        self.assertEqual(len(crops), 1)
        self.assertGreater(crops[0].shape[1], 100)
        np.testing.assert_array_equal(crops[0][0, 0], [30, 20, 10])

    def test_bundled_detector_works_without_network(self):
        with patch("socket.socket.connect", side_effect=AssertionError("Unexpected network access")):
            detector = create_face_detector("cpu", "yunet")
            self.assertEqual(detector.get(np.zeros((128, 128, 3), np.uint8)), [])

    def test_missing_scrfd_falls_back_without_downloading(self):
        with patch("src.face_detector.find_scrfd_model", return_value=None), \
             patch("socket.socket.connect", side_effect=AssertionError("Unexpected network access")):
            self.assertIn("YuNet", create_face_detector("cpu").name)
            with self.assertRaises(FileNotFoundError):
                create_face_detector("cpu", "scrfd")

    def test_samples_span_the_whole_video_and_obey_limit(self):
        indices = sample_frame_indices(100_000, max_frames=24)
        self.assertEqual(len(indices), 24)
        self.assertEqual((indices[0], indices[-1]), (0, 99_999))
        self.assertEqual(len(set(indices)), 24)
        self.assertEqual(sample_frame_indices(1), [0])
        self.assertEqual(sample_frame_indices(0), [])
        with self.assertRaises(ValueError):
            sample_frame_indices(10, max_frames=0)

    def test_video_scores_each_face_track_and_bounds_batches(self):
        class Capture:
            def __init__(self):
                self.index = 0
                self.released = False
            def isOpened(self): return True
            def get(self, _): return 3
            def read(self):
                self.index += 1
                return True, np.full((80, 80, 3), self.index, dtype=np.uint8)
            def release(self): self.released = True
        capture = Capture()
        black, white = np.zeros((80, 80, 3), np.uint8), np.full((80, 80, 3), 255, np.uint8)
        left, right = (0, 0, 100, 100), (400, 0, 500, 100)
        model = MeanClassifier()
        updates = []
        detections = [([black], [left], 1), ([black, white], [left, right], 2), ([black, white], [(5, 0, 105, 100), right], 2)]
        with patch("src.video_inference.cv2.VideoCapture", return_value=capture), \
             patch("src.video_inference.detect_faces", side_effect=detections):
            result = analyze_video_frames("sample.mp4", model, None, "cpu", max_frames=3,
                                          frame_interval=1, batch_size=2,
                                          progress_callback=lambda *values: updates.append(values))
        black_score = float(predict_faces(model, [black], "cpu")[0])
        white_score = float(predict_faces(model, [white], "cpu")[0])
        people = {person["id"]: person for person in result["people"]}
        self.assertEqual(sorted((person["frames"] for person in people.values())), [2, 3])
        # The face that looks most manipulated decides the video; it is not averaged with the others.
        self.assertAlmostEqual(result["fake_probability"], max(black_score, white_score), places=6)
        self.assertEqual(result["frames"], 3)
        self.assertTrue(capture.released)
        self.assertTrue(all(size <= 2 for size in model.batch_sizes))
        self.assertEqual(updates[-1][0], 1.0)

    def test_moving_single_person_is_one_track_not_max_of_crops(self):
        capture = SimpleNamespace(isOpened=lambda: True, get=lambda _: 4, release=lambda: None,
                                  read=lambda: (True, np.zeros((80, 80, 3), np.uint8)))
        shades = [np.full((80, 80, 3), value, np.uint8) for value in (0, 40, 80, 255)]
        # The face jumps far between samples, so boxes never match.
        detections = [([shade], [(300 * i, 0, 300 * i + 100, 100)], 1) for i, shade in enumerate(shades)]
        model = MeanClassifier()
        with patch("src.video_inference.cv2.VideoCapture", return_value=capture), \
             patch("src.video_inference.detect_faces", side_effect=detections):
            result = analyze_video_frames("sample.mp4", model, None, "cpu", max_frames=4, frame_interval=1)
        self.assertEqual(len(result["people"]), 1)
        expected = float(predict_faces(model, shades, "cpu").mean())
        self.assertAlmostEqual(result["fake_probability"], expected, places=6)

    def test_faces_seen_once_are_pooled_not_dropped(self):
        capture = SimpleNamespace(isOpened=lambda: True, get=lambda _: 3, release=lambda: None,
                                  read=lambda: (True, np.zeros((80, 80, 3), np.uint8)))
        black, white = np.zeros((80, 80, 3), np.uint8), np.full((80, 80, 3), 255, np.uint8)
        anchor = (0, 0, 100, 100)
        # A steady face plus a second face that appears at a new place in each frame.
        detections = [([black, white], [anchor, (400 + 300 * i, 0, 500 + 300 * i, 100)], 2) for i in range(3)]
        model = MeanClassifier()
        with patch("src.video_inference.cv2.VideoCapture", return_value=capture), \
             patch("src.video_inference.detect_faces", side_effect=detections):
            result = analyze_video_frames("sample.mp4", model, None, "cpu", max_frames=3, frame_interval=1)
        pooled = next(person for person in result["people"] if person["label"] == "Faces seen only once")
        self.assertEqual(pooled["frames"], 3)
        self.assertTrue(pooled["counts_for_verdict"])
        self.assertAlmostEqual(result["fake_probability"], float(predict_faces(model, [white], "cpu")[0]), places=6)

    def test_single_frame_face_does_not_decide_when_others_are_tracked(self):
        capture = SimpleNamespace(isOpened=lambda: True, get=lambda _: 3, release=lambda: None,
                                  read=lambda: (True, np.zeros((80, 80, 3), np.uint8)))
        black, white = np.zeros((80, 80, 3), np.uint8), np.full((80, 80, 3), 255, np.uint8)
        steady = (0, 0, 100, 100)
        detections = [([black], [steady], 1), ([black, white], [steady, (400, 0, 500, 100)], 2), ([black], [steady], 1)]
        model = MeanClassifier()
        with patch("src.video_inference.cv2.VideoCapture", return_value=capture), \
             patch("src.video_inference.detect_faces", side_effect=detections):
            result = analyze_video_frames("sample.mp4", model, None, "cpu", max_frames=3, frame_interval=1)
        self.assertAlmostEqual(result["fake_probability"], float(predict_faces(model, [black], "cpu")[0]), places=6)
        self.assertEqual(len(result["people"]), 2)

    def test_video_without_faces_returns_no_score(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (80, 80))
            self.assertTrue(writer.isOpened())
            for _ in range(20):
                writer.write(np.zeros((80, 80, 3), np.uint8))
            writer.release()
            model = MeanClassifier()
            detector = SimpleNamespace(get=lambda _: [])
            result = analyze_video_frames(path, model, detector, "cpu", max_frames=4)
            self.assertIsNone(result["fake_probability"])
            self.assertEqual(result["frames"], 0)
            self.assertEqual(model.batch_sizes, [])

    def test_video_releases_capture_after_prediction_error(self):
        capture = SimpleNamespace(isOpened=lambda: True, get=lambda _: 1,
                                  read=lambda: (True, np.zeros((80, 80, 3), np.uint8)),
                                  release=unittest.mock.Mock())
        with patch("src.video_inference.cv2.VideoCapture", return_value=capture), \
             patch("src.video_inference.detect_faces", side_effect=RuntimeError("detector failed")):
            with self.assertRaisesRegex(RuntimeError, "detector failed"):
                analyze_video_frames("sample.mp4", MeanClassifier(), None, "cpu")
        capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
