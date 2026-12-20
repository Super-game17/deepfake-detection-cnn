import importlib
from io import BytesIO
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import streamlit as st
from streamlit.testing.v1 import AppTest
import torch

from src.app_runtime import ensure_inference_runtime


class AppRuntimeTests(unittest.TestCase):
    def test_app_entry_point_refreshes_stale_loader_and_analyzes(self):
        ensure_inference_runtime()
        models = importlib.import_module("src.models")
        loader = importlib.import_module("src.model_utils")
        def make_member():
            return torch.nn.Sequential(
                torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 1))
        ensemble = models.ProbabilityEnsemble([make_member(), make_member()], [0.5, 0.5], [1, 1])
        checkpoint = dict(model_name="ensemble", state_dict=ensemble.state_dict(),
                          member_model_names=["resnet50", "convnext_tiny"],
                          member_weights=[0.5, 0.5], member_temperatures=[1, 1])
        payload = BytesIO()
        Image.new("RGB", (80, 80), color=(100, 90, 80)).save(payload, format="PNG")
        upload = SimpleNamespace(name="face.png", getvalue=payload.getvalue)

        def legacy_loader(*args, **kwargs):
            return models.build_model("ensemble", pretrained=False)

        with (patch.object(loader, "INFERENCE_RUNTIME_VERSION", 1),
              patch.object(loader, "load_checkpoint", legacy_loader),
              patch.object(st, "file_uploader", return_value=upload)):
            entry_point = Path(__file__).resolve().parents[1] / "src/app.py"
            app = AppTest.from_file(str(entry_point), default_timeout=15).run()
            self.assertFalse(app.exception)
            self.assertIsNot(loader.load_checkpoint, legacy_loader)
            app.checkbox[0].check().run()
            with (patch.object(loader, "build_model", side_effect=lambda *a, **kw: make_member()),
                  patch.object(loader.torch, "load", return_value=checkpoint)):
                next(button for button in app.button if button.label == "Analyze image").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error, [item.value for item in app.error])
            self.assertEqual(len(app.metric), 1)

    def test_compatible_runtime_keeps_existing_modules(self):
        ensure_inference_runtime()
        with patch("src.app_runtime.importlib.reload") as reload_module:
            ensure_inference_runtime()
        reload_module.assert_not_called()

    def test_stale_single_model_loader_is_refreshed_before_ensemble_load(self):
        ensure_inference_runtime()
        models = importlib.import_module("src.models")
        loader = importlib.import_module("src.model_utils")
        inference = importlib.import_module("src.inference")
        video = importlib.import_module("src.video_inference")

        original = models.ProbabilityEnsemble(
            [torch.nn.Linear(3, 1), torch.nn.Linear(3, 1)], [0.5, 0.5], [1, 1])
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "ensemble.pth"
            torch.save(dict(model_name="ensemble", state_dict=original.state_dict(),
                            member_model_names=["resnet50", "convnext_tiny"],
                            member_weights=[0.5, 0.5], member_temperatures=[1, 1]), checkpoint)

            def legacy_loader(*args, **kwargs):
                return models.build_model("ensemble", pretrained=False)

            with (patch.object(models, "INFERENCE_RUNTIME_VERSION", 1),
                  patch.object(loader, "INFERENCE_RUNTIME_VERSION", 1),
                  patch.object(loader, "load_checkpoint", legacy_loader),
                  patch("src.app_runtime.importlib.reload", wraps=importlib.reload) as reload_module):
                with self.assertRaisesRegex(ValueError, "Unknown architecture: ensemble"):
                    loader.load_checkpoint(checkpoint, "cpu")
                ensure_inference_runtime()
                self.assertEqual([call.args[0].__name__ for call in reload_module.call_args_list],
                                 ["src.models", "src.model_utils", "src.inference", "src.video_inference"])
                self.assertIsNot(loader.load_checkpoint, legacy_loader)
                with patch.object(loader, "build_model", side_effect=lambda *a, **kw: torch.nn.Linear(3, 1)):
                    restored, architecture = loader.load_checkpoint(checkpoint, "cpu")
                batch = torch.randn(2, 3)
                torch.testing.assert_close(restored(batch), original(batch))
                self.assertEqual(architecture, "ensemble")
                self.assertEqual(inference.INFERENCE_RUNTIME_VERSION, 3)
                self.assertEqual(video.INFERENCE_RUNTIME_VERSION, 3)


if __name__ == "__main__":
    unittest.main()
