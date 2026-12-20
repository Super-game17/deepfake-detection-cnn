"""Build the v8 manifest: recovered FF++ methods, SCRFD crops only, no DFD,
face-verified crops, and public InSwapper pairs re-cropped with the app's
canonical crop rule.

Partitions keep the actor folds of exp_robust_v3 and the public photo-group
splits of exp_robust_v4, so results stay comparable with earlier experiments.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import threading

import cv2
import numpy as np
import pandas as pd

from src.face_detector import YUNET_PATH
from src.inference import face_crop_box
from src.training_data import (ROOT_DIR, assert_disjoint_splits, prepare_manifest,
                               verify_manifest_images)

PUBLIC_ROOT = ROOT_DIR / "data/public_deepguard"
PUBLIC_SOURCE_MANIFEST = ROOT_DIR / "exp_robust_v4/manifest.csv.gz"
LEGACY_FOLDS = ROOT_DIR / "exp_robust_v3/actor_folds.json"
FACE_SCORE = 0.7
MIN_FACE_FRACTION = 0.5

_local = threading.local()


def yunet():
    if not hasattr(_local, "detector"):
        _local.detector = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (224, 224), 0.5, 0.3, 50)
    return _local.detector


def largest_face(image):
    detector = yunet()
    detector.setInputSize((image.shape[1], image.shape[0]))
    _, faces = detector.detect(image)
    if faces is None:
        return None
    return max(faces, key=lambda row: row[2] * row[3])


def crop_has_face(path):
    image = cv2.imread(str(ROOT_DIR / path))
    if image is None:
        return path, False
    face = largest_face(image)
    ok = (face is not None and face[-1] >= FACE_SCORE and
          face[3] / image.shape[0] >= MIN_FACE_FRACTION)
    return path, bool(ok)


def check_folds(manifest):
    """Every legacy video must sit in the partition its actors had in v3."""
    folds = json.loads(LEGACY_FOLDS.read_text(encoding="utf-8"))
    legacy = manifest[manifest["dataset"] != "deepguard_inswapper"]
    mismatched = 0
    for split in ("train", "val", "calibration", "test"):
        part = legacy[legacy["split"] == split]
        expected = "val" if split == "calibration" else split
        for ids in part["identity_ids"].unique():
            people = [person for person in ids.split("|") if not person.startswith("youtube-video:")]
            if any(folds.get(person) != expected for person in people):
                mismatched += 1
    if mismatched:
        raise ValueError(f"{mismatched} identity groups moved partition compared with exp_robust_v3.")


def recrop_public(source_rows, output_root):
    index = json.loads((PUBLIC_ROOT / "repository-index.json").read_text(encoding="utf-8"))
    file_index = {item["rfilename"]: item for item in index["siblings"]}
    pairs = source_rows.groupby("pair_id")
    rows, rejected = [], []

    def read(relative):
        content = (PUBLIC_ROOT / "repository" / relative).read_bytes()
        if hashlib.sha256(content).hexdigest() != file_index[relative]["lfs"]["sha256"]:
            raise ValueError(f"Public image checksum mismatch: {relative}")
        return cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)

    def work(item):
        pair_id, group = item
        number = int(pair_id)
        real = read(f"real/real_{number:05}.jpg")
        fake = read(f"fake/fake_{number:05}.jpg")
        if real is None or fake is None or real.shape != fake.shape:
            return pair_id, None, "unreadable_or_mismatched"
        face = largest_face(real)
        if face is None or face[-1] < 0.5 or min(face[2], face[3]) < 60:
            return pair_id, None, "no_usable_reference_face"
        x, y, w, h = face[:4]
        left, top, right, bottom = face_crop_box((x, y, x + w, y + h), real.shape[1], real.shape[0])
        made = []
        for label, image in ((0, real), (1, fake)):
            if not (group["label_binary"] == label).any():
                continue  # this image was an exact duplicate removed in exp_robust_v4
            kind = "real" if label == 0 else "fake"
            crop = image[top:bottom, left:right]
            crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA if max(crop.shape[:2]) > 224 else cv2.INTER_LINEAR)
            ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                return pair_id, None, "encode_failed"
            destination = output_root / kind / f"pair_{number:05}.jpg"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(encoded.tobytes())
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            base = group[group["label_binary"] == label].iloc[0].to_dict()
            base.update(image_path=destination.relative_to(ROOT_DIR).as_posix(), detector="paired_yunet_v8",
                        pixel_sha256=hashlib.sha256(decoded.tobytes()).hexdigest())
            made.append(base)
        if len(made) == 2 and made[0]["pixel_sha256"] == made[1]["pixel_sha256"]:
            return pair_id, None, "unchanged_crop_conflicting_labels"
        return pair_id, made, None

    with ThreadPoolExecutor(max_workers=6) as pool:
        for pair_id, made, reason in pool.map(work, pairs):
            if made:
                rows.extend(made)
            else:
                rejected.append(dict(pair_id=int(pair_id), reason=reason))
    return pd.DataFrame(rows), rejected


def build(output):
    output = ROOT_DIR / output
    if (output / "best_model.pth").exists() or (output / "last_checkpoint.pth").exists():
        raise ValueError("Refusing to rebuild a manifest after training has started.")
    output.mkdir(parents=True, exist_ok=True)
    _, summary = prepare_manifest(output, detectors=("scrfd",), recover_provenance=True,
                                  exclude_methods=("DeepFakeDetection",))
    integrity = verify_manifest_images(output)
    manifest = pd.read_csv(output / "manifest.csv.gz")
    check_folds(manifest)

    with ThreadPoolExecutor(max_workers=8) as pool:
        verdicts = dict(pool.map(crop_has_face, manifest["image_path"].unique()))
    has_face = manifest["image_path"].map(verdicts)
    face_check = {f"{split}/{dataset}/{label}": int(count) for (split, dataset, label), count in
                  manifest[~has_face].groupby(["split", "dataset", "label_binary"]).size().items()}
    manifest = manifest[has_face].copy()

    public_source = pd.read_csv(PUBLIC_SOURCE_MANIFEST, low_memory=False)
    public_source = public_source[public_source["dataset"] == "deepguard_inswapper"]
    public, rejected = recrop_public(public_source, PUBLIC_ROOT / "crops_v8")
    public = public.drop_duplicates(["split", "pixel_sha256"])
    legacy_hashes = set(manifest["pixel_sha256"])
    public = public[~public["pixel_sha256"].isin(legacy_hashes)]
    combined = pd.concat([manifest, public], ignore_index=True)
    assert_disjoint_splits(combined)
    for split in ("train", "val", "calibration", "test", "historical_test"):
        if set(combined.loc[combined["split"] == split, "label_binary"]) != {0, 1}:
            raise ValueError(f"{split} lacks one class after filtering.")
    path = output / "manifest.csv.gz"
    combined.to_csv(path, index=False, compression={"method": "gzip", "compresslevel": 1})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    videos = combined.drop_duplicates(["split", "source_video"])
    report = dict(
        manifest_sha256=digest, remaining_images=len(combined),
        legacy_integrity=integrity, crops_without_verified_face_removed=face_check,
        face_check_rule=f"YuNet score >= {FACE_SCORE} and face height >= {MIN_FACE_FRACTION:.0%} of the crop",
        public_pairs_recropped=int(public["pair_id"].nunique()), public_pairs_rejected=rejected,
        images_per_partition_dataset_label={"/".join(map(str, key)): int(value) for key, value in
                                            combined.groupby(["split", "dataset", "label_binary"]).size().items()},
        videos_per_partition_dataset_label={"/".join(map(str, key)): int(value) for key, value in
                                            videos.groupby(["split", "dataset", "label_binary"]).size().items()},
        fake_videos_per_method={"/".join(map(str, key)): int(value) for key, value in
                                videos[videos["label_binary"] == 1].groupby(["split", "manipulation_method"]).size().items()})
    (output / "integrity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    summary["protocol"] = summary["protocol"] + [
        "FF++ methods of overwritten crops recovered from export row order and confirmed by file time bands.",
        "Only SCRFD crops are used; Haar crops contained frames without a detectable face.",
        "DeepFakeDetection fakes are excluded because no DeepFakeDetection real videos exist in the data.",
        "Crops without a YuNet-verified face are removed.",
        "Public InSwapper pairs are re-cropped with the app's crop rule; their photo-group splits match exp_robust_v4.",
    ]
    (output / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="exp_v8_data")
    build(parser.parse_args().output)
