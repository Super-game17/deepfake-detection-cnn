"""Select the classifier the app uses, and fetch it once when a deployment
(for example Streamlit Community Cloud) does not ship the weights.

``active_model.json`` names the checkpoint, its SHA-256 and optionally a
download URL. The ``MODEL_URL`` environment variable overrides the URL.
"""

import hashlib
import http.client
import json
import os
from pathlib import Path
import tempfile
import threading
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent
INFERENCE_RUNTIME_VERSION = 3
REGISTRY_PATH = ROOT_DIR / "active_model.json"
ORIGINAL_CHECKPOINT = ROOT_DIR / "exp_convnext/best_model.pth"
_verified = {}
# Streamlit sessions are threads of one process: only one may download at a time.
_download_lock = threading.Lock()


def _record():
    if not REGISTRY_PATH.exists():
        return None
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def _resolve(record):
    candidate = (ROOT_DIR / record["checkpoint"]).resolve()
    if not candidate.is_relative_to(ROOT_DIR):
        raise ValueError("The selected classifier must be inside the project folder.")
    return candidate


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _check(path, expected):
    """Hash once per file version; a corrupted or partial file must not load."""
    if not expected:
        return path
    info = path.stat()
    key = (str(path), info.st_mtime_ns, info.st_size)
    if _verified.get(key) != expected:
        actual = file_sha256(path)
        if actual != expected:
            raise ValueError(f"{path.name} does not match the expected checksum. Delete it and reload "
                             "to download it again, or restore the original file.")
        _verified[key] = expected
    return path


def may_be_downloaded():
    """True when the active classifier can come from a URL (load it without pickle)."""
    record = _record()
    return bool(os.getenv("MODEL_URL") or (record and record.get("url")))


def active_checkpoint():
    record = _record()
    if record is None:
        return ORIGINAL_CHECKPOINT
    candidate = _resolve(record)
    if not candidate.is_file():
        raise ValueError("The selected classifier file is missing.")
    return candidate


def download(url, destination, expected_sha256=None, timeout=120):
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=destination.name + ".", suffix=".download", dir=destination.parent)
    temporary = Path(temporary)
    try:
        written = 0
        with os.fdopen(handle, "wb") as output, urllib.request.urlopen(url, timeout=timeout) as response:
            expected_size = response.headers.get("Content-Length")
            while chunk := response.read(1 << 20):
                output.write(chunk)
                written += len(chunk)
        if written == 0 or (expected_size and written != int(expected_size)):
            raise ValueError("The classifier download was incomplete.")
        if expected_sha256 and file_sha256(temporary) != expected_sha256:
            raise ValueError("The downloaded classifier does not match the expected checksum.")
        os.replace(temporary, destination)
    except (http.client.HTTPException, OSError) as error:
        raise ValueError(f"Could not download the classifier: {error}") from error
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def ensure_active_checkpoint():
    """Return a verified local checkpoint, downloading it if a URL is configured."""
    record = _record()
    if record is None:
        return ORIGINAL_CHECKPOINT
    candidate = _resolve(record)
    override = os.getenv("MODEL_URL")
    url = override or record.get("url")
    # A URL from the environment may point at a different file than the
    # registry describes: its checksum comes from MODEL_SHA256 if set.
    expected = os.getenv("MODEL_SHA256") if override else record.get("sha256")
    with _download_lock:
        if not candidate.is_file():
            if not url:
                raise ValueError(f"Classifier missing: {record['checkpoint']}. Set MODEL_URL or restore the file.")
            download(url, candidate, expected)
    return _check(candidate, expected)
