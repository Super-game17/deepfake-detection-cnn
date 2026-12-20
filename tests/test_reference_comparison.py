from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.face_detector import Face
from src.reference_comparison import compare_versions, split_versions


def textured_image(seed=7):
    image = np.random.default_rng(seed).integers(30, 225, (360, 480, 3), dtype=np.uint8)
    return cv2.GaussianBlur(image, (3, 3), 0.6)


def detector():
    return SimpleNamespace(get=lambda _: [Face(np.array([180, 110, 300, 250]), 0.99)])


def edited_pair():
    reference = textured_image()
    candidate = reference.copy()
    candidate[150:220, 210:270] = [35, 185, 60]
    return reference, candidate


class ReferenceComparisonTests(unittest.TestCase):
    def test_identical_versions_have_no_changes(self):
        image = textured_image()
        result = compare_versions(image, image, detector())
        self.assertEqual(result["changed_fraction"], 0)
        self.assertFalse(result["face_regions"][0]["differences_located"])

    def test_local_edit_is_found_without_classifying_authenticity(self):
        reference, candidate = edited_pair()
        result = compare_versions(reference, candidate, detector())
        self.assertGreater(result["face_regions"][0]["changed_fraction"], 0.15)
        self.assertTrue(result["face_regions"][0]["differences_located"])
        self.assertLess(result["changed_fraction"], 0.05)
        self.assertGreater(result["alignment"]["inliers"], 50)
        self.assertNotIn("fake_probability", result)

    def test_jpeg_and_small_exposure_change_do_not_create_face_alert(self):
        reference = textured_image()
        lighter = np.clip(reference.astype(np.int16) + 8, 0, 255).astype(np.uint8)
        _, encoded = cv2.imencode(".jpg", lighter, [cv2.IMWRITE_JPEG_QUALITY, 70])
        candidate = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        result = compare_versions(reference, candidate, detector(), already_aligned=True)
        self.assertLess(result["changed_fraction"], 0.01)
        self.assertFalse(result["face_regions"][0]["differences_located"])

    def test_background_registration_handles_translation(self):
        reference = textured_image()
        candidate = cv2.warpAffine(reference, np.float32([[1, 0, 8], [0, 1, -4]]), (480, 360))
        result = compare_versions(reference, candidate, detector())
        self.assertGreater(result["overlap"], 0.9)
        self.assertLess(result["changed_fraction"], 0.01)
        self.assertFalse(result["face_regions"][0]["differences_located"])

    def test_unrelated_scenes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "line.*up|Shared details"):
            compare_versions(textured_image(1), textured_image(100), detector())

    def test_split_respects_original_side(self):
        reference, candidate = edited_pair()
        pair = np.concatenate([reference, candidate], axis=1)
        original, other = split_versions(pair, original_side="right")
        np.testing.assert_array_equal(original, candidate)
        np.testing.assert_array_equal(other, reference)
        with self.assertRaises(ValueError):
            split_versions(pair, split=0)

    def test_supplied_framing_requires_matching_dimensions(self):
        with self.assertRaisesRegex(ValueError, "dimensions"):
            compare_versions(textured_image(), textured_image()[:, :400], already_aligned=True)


class ComparisonUITests(unittest.TestCase):
    def setUp(self):
        reference, candidate = edited_pair()
        buffer = BytesIO()
        Image.fromarray(np.concatenate([reference, candidate], axis=1)).save(buffer, format="PNG")
        self.payload = buffer.getvalue()
        upload = SimpleNamespace(name="pair.png", getvalue=lambda: self.payload)
        self.enterContext(patch("src.app.st.file_uploader", return_value=upload))
        self.enterContext(patch("src.app.load_detector", return_value=detector()))
        self.classifier = self.enterContext(patch("src.app.load_classifier"))
        self.registry = self.enterContext(patch("src.app.ensure_active_checkpoint", side_effect=ValueError("No weights")))
        self.app = AppTest.from_string("from src.app import main\nmain()", default_timeout=15).run()
        self.app.radio[0].set_value("Compare versions").run()
        next(item for item in self.app.radio if item.label == "Comparison layout").set_value("Side-by-side image").run()
        self.registry.reset_mock()

    def compare(self):
        next(item for item in self.app.button if item.label == "Compare versions").click().run()
        self.assertFalse(self.app.exception)

    def test_comparison_needs_no_classifier_and_persists(self):
        self.compare()
        self.assertEqual(self.app.metric[0].label, "Area with visual differences")
        self.assertTrue(any("Local visual changes located" in item.value for item in self.app.info))
        score = self.app.metric[0].value
        self.app.run()
        self.assertEqual(self.app.metric[0].value, score)
        self.classifier.assert_not_called()
        self.registry.assert_not_called()

    def test_changing_original_side_invalidates_result(self):
        self.compare()
        next(item for item in self.app.radio if item.label == "Original is on the").set_value("Right").run()
        self.assertEqual(len(self.app.metric), 0)

    def test_changing_upload_invalidates_result(self):
        self.compare()
        self.payload = b"unreadable new image"
        self.app.run()
        self.assertEqual(len(self.app.metric), 0)
        self.assertTrue(self.app.error)


if __name__ == "__main__":
    unittest.main()
