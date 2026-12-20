"""Refresh incompatible local inference code in a long-running app process."""

import importlib
from threading import RLock


_runtime_lock = RLock()
_inference_modules = (
    "src.model_registry",
    "src.prediction",
    "src.models",
    "src.model_utils",
    "src.inference",
    "src.video_inference",
)


def ensure_inference_runtime(required_version=3):
    """Reload old project helpers in dependency order before binding app imports.

    Streamlit may rerun app.py while retaining imported Python modules. A newly
    selected checkpoint can then reach an older loader. Refresh only incompatible
    local helpers and their dependents; compatible runs keep their cached models.
    """
    with _runtime_lock:
        refresh_dependents = False
        for name in _inference_modules:
            module = importlib.import_module(name)
            if (refresh_dependents or
                    getattr(module, "INFERENCE_RUNTIME_VERSION", 0) < required_version):
                importlib.invalidate_caches()
                module = importlib.reload(module)
                refresh_dependents = True
            if getattr(module, "INFERENCE_RUNTIME_VERSION", 0) < required_version:
                raise RuntimeError("Inference files have incompatible versions. Restore the complete app update.")
