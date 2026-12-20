"""Select a locally evaluated checkpoint without overwriting older weights."""

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
REGISTRY_PATH = ROOT_DIR / "active_model.json"
ORIGINAL_CHECKPOINT = ROOT_DIR / "exp_convnext/best_model.pth"


def active_checkpoint():
    if not REGISTRY_PATH.exists():
        return ORIGINAL_CHECKPOINT
    record = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    candidate = (ROOT_DIR / record["checkpoint"]).resolve()
    if not candidate.is_relative_to(ROOT_DIR) or not candidate.is_file():
        raise ValueError("The selected classifier file is missing or outside the project.")
    return candidate
