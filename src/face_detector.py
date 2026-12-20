"""Local-only face detectors; analysis never waits for a model download."""

from dataclasses import dataclass
import os
from pathlib import Path
from threading import RLock
import warnings

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
YUNET_PATH = ROOT_DIR / "assets" / "yunet" / "face_detection_yunet_2023mar.onnx"


@dataclass
class Face:
    bbox: np.ndarray
    det_score: float


class YuNetDetector:
    name = "YuNet (offline)"

    def __init__(self):
        if not YUNET_PATH.is_file():
            raise FileNotFoundError(f"Bundled face detector is missing: {YUNET_PATH}")
        self.detector = cv2.FaceDetectorYN.create(
            str(YUNET_PATH), "", (320, 320), score_threshold=0.7,
            nms_threshold=0.3, top_k=5000,
        )
        self.lock = RLock()

    def get(self, frame_bgr):
        height, width = frame_bgr.shape[:2]
        scale = min(1.0, 640.0 / max(height, width))
        size = (max(32, round(width * scale)), max(32, round(height * scale)))
        image = cv2.resize(frame_bgr, size) if size != (width, height) else frame_bgr
        with self.lock:
            self.detector.setInputSize(size)
            _, rows = self.detector.detect(image)
        if rows is None:
            return []
        faces = []
        for row in rows:
            x, y, w, h = row[:4]
            bbox = np.array([x, y, x + w, y + h], dtype=np.float32)
            bbox[[0, 2]] *= width / size[0]
            bbox[[1, 3]] *= height / size[1]
            faces.append(Face(bbox, float(row[-1])))
        return faces


def find_scrfd_model():
    configured = os.environ.get("DEEPFAKE_SCRFD_MODEL")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"DEEPFAKE_SCRFD_MODEL does not exist: {path}")
        return path
    cache = Path.home() / ".insightface" / "models"
    for path in (cache / "buffalo_l" / "det_10g.onnx",
                 cache / "antelopev2" / "scrfd_10g_bnkps.onnx"):
        if path.is_file():
            return path
    return None


class SCRFDDetector:
    def __init__(self, path, device_name):
        # Load the detection ONNX file directly, never the full buffalo pack.
        import onnxruntime as ort
        from insightface.model_zoo import get_model

        providers = ["CPUExecutionProvider"]
        if str(device_name).startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.detector = get_model(str(path), providers=providers, sess_options=options)
        if self.detector is None or self.detector.taskname != "detection":
            raise ValueError(f"Not a face detection model: {path}")
        use_cuda = "CUDAExecutionProvider" in self.detector.session.get_providers()
        self.detector.prepare(ctx_id=0 if use_cuda else -1, input_size=(640, 640))
        self.name = f"SCRFD ({'GPU' if use_cuda else 'CPU'})"
        self.lock = RLock()

    def get(self, frame_bgr):
        with self.lock:
            boxes, _ = self.detector.detect(frame_bgr)
        return [Face(box[:4], float(box[4])) for box in boxes]


def create_face_detector(device_name="cpu", backend="auto"):
    if backend not in {"auto", "yunet", "scrfd"}:
        raise ValueError("Choose auto, yunet, or scrfd as the face detector.")
    if backend != "yunet":
        path = find_scrfd_model()
        if path is not None:
            try:
                return SCRFDDetector(path, device_name)
            except Exception as error:
                if backend == "scrfd":
                    raise
                warnings.warn(f"SCRFD unavailable; using bundled YuNet: {error}", RuntimeWarning)
        elif backend == "scrfd":
            raise FileNotFoundError("Install a SCRFD ONNX file and set DEEPFAKE_SCRFD_MODEL to its path.")
    return YuNetDetector()
