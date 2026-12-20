"""Explicit, resumable download of the authors' pinned GenD CLIP checkpoint."""

import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
from threading import Lock
import time
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "assets/gend_clip"
REVISION = "891ce014a0308386c4d7d25b3dcf436a22db5504"
CODE_REVISION = "387a42266dd385fbe8f7626c5d3aa03eea3bfaab"
CLIP_REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
WEIGHT_SHA256 = "d76f0bdfd74a29fe1b1c1b84a80ac92486993e426878e8c7a3944281fbb96833"
WEIGHT_BYTES = 1215928160
URL = f"https://huggingface.co/yermandy/GenD_CLIP_L_14/resolve/{REVISION}/model.safetensors?download=true"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    metadata_urls = {
        "config.json": f"https://huggingface.co/yermandy/GenD_CLIP_L_14/resolve/{REVISION}/config.json",
        "clip_config.json": f"https://huggingface.co/openai/clip-vit-large-patch14/resolve/{CLIP_REVISION}/config.json",
        "preprocessor_config.json": f"https://huggingface.co/openai/clip-vit-large-patch14/resolve/{CLIP_REVISION}/preprocessor_config.json",
        "LICENSE": f"https://raw.githubusercontent.com/yermandy/GenD/{CODE_REVISION}/LICENSE",
    }
    for name, url in metadata_urls.items():
        with urllib.request.urlopen(url, timeout=60) as response:
            (MODEL_DIR / name).write_bytes(response.read())
    provenance = dict(model="yermandy/GenD_CLIP_L_14", revision=REVISION,
                      code_revision=CODE_REVISION, clip_revision=CLIP_REVISION,
                      weight_sha256=WEIGHT_SHA256, weight_bytes=WEIGHT_BYTES,
                      class_to_idx={"real": 0, "fake": 1},
                      source="https://github.com/yermandy/GenD",
                      license="MIT", purpose="Candidate comparison, not automatic deployment")
    (MODEL_DIR / "provenance.json").write_text(json.dumps(provenance, indent=2))
    destination = MODEL_DIR / "model.safetensors"
    if destination.exists():
        if sha256_file(destination) != WEIGHT_SHA256:
            raise ValueError("Existing GenD weights do not match the pinned checksum.")
        print("Pinned GenD weights already verified.", flush=True)
        return
    partial = destination.with_suffix(".safetensors.part")
    progress_file = MODEL_DIR / "download-progress.json"
    chunk_size = 32 * 1024 * 1024
    total_chunks = (WEIGHT_BYTES + chunk_size - 1) // chunk_size
    completed = set()
    if partial.exists() and progress_file.exists():
        progress = json.loads(progress_file.read_text())
        if progress["sha256"] != WEIGHT_SHA256 or partial.stat().st_size != WEIGHT_BYTES:
            raise ValueError("Interrupted download metadata does not match this checkpoint.")
        completed = set(progress["completed"])
    else:
        with partial.open("wb") as handle:
            handle.truncate(WEIGHT_BYTES)
    lock = Lock()
    started = time.monotonic()

    def fetch(index):
        start, end = index * chunk_size, min(WEIGHT_BYTES, (index + 1) * chunk_size) - 1
        for attempt in range(3):
            try:
                request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(request, timeout=90) as response:
                    expected_range = f"bytes {start}-{end}/{WEIGHT_BYTES}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                        raise ValueError("Server did not honor the requested byte range.")
                    written = 0
                    with partial.open("r+b") as handle:
                        handle.seek(start)
                        while data := response.read(min(1024 * 1024, end - start + 1 - written)):
                            handle.write(data)
                            written += len(data)
                            if written == end - start + 1:
                                break
                    if written != end - start + 1:
                        raise OSError("Incomplete checkpoint chunk.")
                with lock:
                    completed.add(index)
                    temporary = progress_file.with_suffix(".json.tmp")
                    temporary.write_text(json.dumps(dict(sha256=WEIGHT_SHA256, completed=sorted(completed))))
                    os.replace(temporary, progress_file)
                    print(f"Downloaded {len(completed)}/{total_chunks} chunks ({time.monotonic() - started:.0f}s)", flush=True)
                return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
    remaining = [index for index in range(total_chunks) if index not in completed]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for result in pool.map(fetch, remaining):
            pass
    if sha256_file(partial) != WEIGHT_SHA256:
        raise ValueError("Downloaded checkpoint checksum failed; weights were not activated.")
    os.replace(partial, destination)
    print("GenD download complete; author-published SHA-256 verified.", flush=True)


if __name__ == "__main__":
    download()
