"""Verify public paired face swaps and extend the protected training manifest."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace
import urllib.request

import cv2
import numpy as np
import pandas as pd

from src.face_detector import create_face_detector
from src.inference import crop_faces_bgr
from src.training_data import ROOT_DIR, assert_disjoint_splits


DATASET_REVISION = "d8b189507fc026b3e0c794a06c318cb13d0c8743"


def download_public_dataset():
    """Fetch the pinned public release explicitly; never runs from app inference."""
    root = ROOT_DIR / "data/public_deepguard"
    repository = root / "repository"
    root.mkdir(parents=True, exist_ok=True)
    url = "https://huggingface.co/datasets/Sowaiba01/Deepfake"
    endpoint = f"https://huggingface.co/api/datasets/Sowaiba01/Deepfake/revision/{DATASET_REVISION}?blobs=true"
    with urllib.request.urlopen(endpoint, timeout=60) as response:
        index = json.load(response)
    if index.get("sha") != DATASET_REVISION:
        raise ValueError("Public dataset metadata did not match the pinned revision.")
    (root / "repository-index.json").write_text(json.dumps(index), encoding="utf-8")
    environment = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1")

    def git(*arguments, capture=False):
        return subprocess.run(["git", *map(str, arguments)], env=environment, check=True,
                              capture_output=capture, text=True)

    git("lfs", "version")
    if not repository.exists():
        git("clone", "--depth", "1", "--no-checkout", url, repository)
    if not (repository / ".git").is_dir():
        raise ValueError("The public dataset directory is not its own Git checkout.")
    origin = git("-C", repository, "remote", "get-url", "origin", capture=True).stdout.strip()
    if origin.rstrip("/").removesuffix(".git") != url:
        raise ValueError("The dataset checkout belongs to a different remote; it was preserved.")
    git("-C", repository, "fetch", "--depth", "1", "origin", DATASET_REVISION)
    git("-C", repository, "checkout", "--detach", DATASET_REVISION)
    git("-C", repository, "-c", "lfs.concurrenttransfers=16", "lfs", "fetch", "origin", DATASET_REVISION,
        "--include=fake/*.jpg,real/*.jpg")
    git("-C", repository, "lfs", "checkout")
    for filename in ("README.md", "metadata.csv"):
        with urllib.request.urlopen(f"{url}/resolve/{DATASET_REVISION}/{filename}", timeout=60) as response:
            (root / filename).write_bytes(response.read())


def shared_pair_crops(real, fake, detector):
    if real.shape != fake.shape:
        return []
    faces = sorted(detector.get(real), key=lambda face: float(np.prod(face.bbox[2:] - face.bbox[:2])), reverse=True)
    if not faces:
        return []
    fixed = SimpleNamespace(get=lambda _: faces[:1])
    real_crops, _ = crop_faces_bgr(real, fixed, max_faces=1)
    fake_crops, _ = crop_faces_bgr(fake, fixed, max_faces=1)
    return [real_crops[0], fake_crops[0]] if real_crops and fake_crops else []


class PhotoGroups:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left, right):
        self.parent[self.find(left)] = self.find(right)

    def members(self):
        result = defaultdict(set)
        for item in sorted(self.parent):
            result[self.find(item)].add(item)
        return result


def grouped_pair_splits(pairs, seed=91):
    groups = PhotoGroups()
    for pair in pairs:
        groups.union(str(pair["source_identity"]), str(pair["target_face"]))
    membership = groups.members()
    result = {}
    for pair in pairs:
        photos = sorted(membership[groups.find(str(pair["target_face"]))])
        digest = hashlib.sha256(f"{seed}/{'|'.join(photos)}".encode()).hexdigest()
        position = int(digest[:16], 16) / 2**64
        split = "train" if position < 0.8 else "val" if position < 0.87 else "calibration" if position < 0.9 else "test"
        result[int(pair["id"])] = dict(split=split, source_group=f"public-pair-group:{digest[:16]}",
                                       identity_ids="|".join(f"public-photo:{name}" for name in photos))
    return result


def prepare_public_manifest(output="exp_robust_v4"):
    output = ROOT_DIR / output
    output.mkdir(parents=True, exist_ok=True)
    if (output / "best_model.pth").exists() or (output / "last_checkpoint.pth").exists():
        raise ValueError("Refusing to change a manifest after training has started.")
    root = ROOT_DIR / "data/public_deepguard"
    index = json.loads((root / "repository-index.json").read_text())
    if index["sha"] != DATASET_REVISION:
        raise ValueError("Dataset revision changed; review it before preparation.")
    source = ROOT_DIR / "exp_robust_v3/manifest.csv.gz"
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    integrity = json.loads((ROOT_DIR / "exp_robust_v3/integrity_report.json").read_text())
    if source_digest != integrity["manifest_sha256"]:
        raise ValueError("The protected original manifest changed.")
    base = pd.read_csv(source)
    old_hashes = set(base.pixel_sha256)
    pairs = pd.read_csv(root / "metadata.csv").to_dict("records")
    file_index = {item["rfilename"]: item for item in index["siblings"]}
    if len({int(pair["id"]) for pair in pairs}) != len(pairs):
        raise ValueError("Duplicate pair IDs in public metadata.")
    for pair in pairs:
        number = int(pair["id"])
        expected = {"fake_file": f"fake/fake_{number:05}.jpg", "real_file": f"real/real_{number:05}.jpg"}
        if (any(pair[key] != value or value not in file_index for key, value in expected.items()) or
                int(pair["label_fake"]) != 1 or int(pair["label_real"]) != 0 or
                pair["method"] != "inswapper_128" or pair["source_identity"] == pair["target_face"] or
                any(not re.fullmatch(r"\d{5}\.jpg", pair[key]) for key in ("source_identity", "target_face"))):
            raise ValueError(f"Invalid pair metadata: {number}")
    detector = create_face_detector()
    cv2.setNumThreads(2)

    def inspect(pair):
        images = []
        source_hashes = []
        for field in ("real_file", "fake_file"):
            relative = pair[field]
            expected_hash = file_index[relative]["lfs"]["sha256"]
            cached = root / "repository/.git/lfs/objects" / expected_hash[:2] / expected_hash[2:4] / expected_hash
            content = (cached if cached.is_file() else root / "repository" / relative).read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest != file_index[relative]["lfs"]["sha256"]:
                raise ValueError(f"Public image checksum mismatch: {relative}")
            image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
            if image is None or min(image.shape[:2]) < 64:
                return pair, [], "unreadable_or_small"
            images.append(image)
            source_hashes.append(digest)
        real, fake = images
        if real.shape != fake.shape:
            return pair, [], "different_pair_dimensions"
        crops = shared_pair_crops(real, fake, detector)
        if not crops:
            return pair, [], "no_usable_reference_crop"
        rows = []
        for label, rgb, source_hash in zip((0, 1), crops, source_hashes):
            kind = "real" if label == 0 else "fake"
            destination = root / "crops" / kind / f"pair_{int(pair['id']):05}.jpg"
            destination.parent.mkdir(parents=True, exist_ok=True)
            valid, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not valid:
                raise ValueError("Could not encode a verified public crop.")
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            pixel_hash = hashlib.sha256(decoded.tobytes()).hexdigest()
            destination.write_bytes(encoded.tobytes())
            rows.append(dict(image_path=destination.relative_to(ROOT_DIR).as_posix(),
                dataset="deepguard_inswapper", label=kind, label_binary=label,
                source_video=f"public_deepguard/{kind}/pair_{int(pair['id']):05}.jpg",
                manipulation_method="real" if label == 0 else "inswapper_128", detector="paired_yunet",
                frame_index=0, pixel_sha256=pixel_hash, pair_id=int(pair["id"]), source_sha256=source_hash,
                source_identity=pair["source_identity"], target_face=pair["target_face"]))
        if rows[0]["pixel_sha256"] == rows[1]["pixel_sha256"]:
            return pair, [], "unchanged_crop_conflicting_labels"
        if any(row["pixel_sha256"] in old_hashes for row in rows):
            return pair, [], "overlap_with_protected_legacy_manifest"
        return pair, rows, None

    inspected, rejected = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index_number, result in enumerate(pool.map(inspect, pairs), 1):
            inspected.append(result)
            if index_number % 500 == 0:
                print(f"Verified and prepared {index_number}/{len(pairs)} pairs", flush=True)
    # Remove ambiguous pixel labels and link exact duplicate source photos before splitting.
    all_rows = [row for _, rows, _ in inspected for row in rows]
    hashes = defaultdict(set)
    for row in all_rows:
        hashes[row["pixel_sha256"]].add(row["label_binary"])
    conflicting = {key for key, labels in hashes.items() if len(labels) > 1}
    valid = []
    for pair, rows, reason in inspected:
        if any(row["pixel_sha256"] in conflicting for row in rows):
            reason = "conflicting_pixel_labels"
        if reason:
            rejected.append(dict(pair_id=int(pair["id"]), reason=reason))
        else:
            valid.append((pair, rows))
    groups = PhotoGroups()
    for pair, _ in valid:
        groups.union(pair["source_identity"], pair["target_face"])
    owners = {}
    for pair, rows in valid:
        for row in rows:
            digest = row["pixel_sha256"]
            if digest in owners:
                groups.union(pair["target_face"], owners[digest])
            owners[digest] = pair["target_face"]
    # Feed canonical component representatives into the splitter to retain pixel links.
    representatives = {name: min(values) for name, values in groups.members().items()}
    linked = [{**pair, "source_identity": representatives[groups.find(pair["source_identity"])],
                       "target_face": representatives[groups.find(pair["target_face"]) ]} for pair, _ in valid]
    assignment = grouped_pair_splits(linked)
    membership = groups.members()
    records = []
    for pair, rows in valid:
        part = assignment[int(pair["id"])]
        part["identity_ids"] = "|".join(f"public-photo:{name}" for name in sorted(membership[groups.find(pair["target_face"])]))
        records.extend({**row, **part, "original_split": part["split"]} for row in rows)
    public = pd.DataFrame(records)
    before_dedup = len(public)
    public = public.drop_duplicates(["split", "pixel_sha256"])
    manifest = pd.concat([base, public], ignore_index=True)
    assert_disjoint_splits(manifest)
    output_manifest = output / "manifest.csv.gz"
    manifest.to_csv(output_manifest, index=False, compression={"method": "gzip", "compresslevel": 1})
    digest = hashlib.sha256(output_manifest.read_bytes()).hexdigest()
    summary = dict(dataset="Sowaiba01/Deepfake", source_revision=DATASET_REVISION,
        source_manifest_sha256=source_digest, manifest_sha256=digest,
        metadata_pairs=len(pairs), published_card_pairs=5426, excluded_unlinked_images=148,
        accepted_pairs=len(valid), rejected_pairs=rejected, duplicate_public_rows_removed=before_dedup-len(public),
        public_images_per_split={str(key):int(value) for key,value in public.groupby("split").size().items()},
        combined_images_per_split={str(key):int(value) for key,value in manifest.groupby("split").size().items()},
        public_group_counts={str(key):int(value) for key,value in public.groupby("split").source_group.nunique().items()},
        protocol=["Original protected partitions remain unchanged.",
            "Verify every linked original file against the publisher's LFS SHA-256.",
            "Apply the same reference-original YuNet box and JPEG quality to each real/fake pair.",
            "Keep connected source-photo/target-photo IDs and exact pixel duplicates together.",
            "Photo IDs are not verified person identities; unseen-person performance is not established for the new corpus.",
            "Public-photo identities may overlap legacy holdout people; person-level disjointness across combined corpora is not established.",
            "Public labels inherit the author's generation metadata and are not all manually verified.",
            "No supplied movie comparison image is included in training, selection, or calibration."])
    (output / "public_data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    old_protocol = json.loads((ROOT_DIR / "exp_robust_v3/data_summary.json").read_text())["protocol"]
    data_summary = dict(seed=42, public_split_seed=91, selected_images=len(manifest),
        source_manifest_sha256=source_digest,
        images_per_partition_dataset_label={"/".join(map(str,key)):int(value) for key,value in
            manifest.groupby(["split","dataset","label_binary"]).size().items()},
        protocol=old_protocol+summary["protocol"])
    (output / "data_summary.json").write_text(json.dumps(data_summary, indent=2), encoding="utf-8")
    (output / "integrity_report.json").write_text(json.dumps(dict(manifest_sha256=digest,
        source_manifest_sha256=source_digest, remaining_images=len(manifest), verified_new_pairs=len(pairs),
        inherited_legacy_integrity="exp_robust_v3/integrity_report.json"),indent=2),encoding="utf-8")
    (output / "actor_folds.json").write_bytes((ROOT_DIR / "exp_robust_v3/actor_folds.json").read_bytes())
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="exp_robust_v4")
    parser.add_argument("--download", action="store_true", help="Explicitly download the pinned public release before preparation (requires Git LFS).")
    arguments = parser.parse_args()
    if arguments.download:
        download_public_dataset()
    prepare_public_manifest(arguments.output)
