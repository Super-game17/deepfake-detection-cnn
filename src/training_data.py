"""Prepare separate training, selection, calibration, and evaluation manifests."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np
import pandas as pd
import cv2

ROOT_DIR = Path(__file__).resolve().parent.parent
METADATA_PATHS = [ROOT_DIR / "data/processed/metadata.csv",
                  ROOT_DIR / "data/processed_scrfd/metadata_scrfd.csv"]


def video_identities(video, dataset):
    stem = Path(video.replace("\\", "/")).stem
    if dataset == "celeb_df":
        people = re.findall(r"(?:^|_)(id\d+)(?=_|$)", stem)
        return tuple(f"celeb:{person}" for person in people) or (f"youtube-video:{stem}",)
    pair = re.fullmatch(r"(\d{3})_(\d{3})", stem)
    if pair:
        return tuple(f"ff:{person}" for person in pair.groups())
    if re.fullmatch(r"\d{3}", stem):
        return (f"ff:{stem}",)
    pair = re.match(r"(\d{2})_(\d{2})__", stem)
    if pair:
        return tuple(f"dfd:{person}" for person in pair.groups())
    raise ValueError(f"Unknown video identity format; grouping must be reviewed: {video}")


def assign_identity_folds(videos, seed=42):
    # FF++ pairs are kept together as connected components. For Celeb-DF and
    # DFD, densely connected actor graphs are split by actor; cross-fold pairs
    # are discarded rather than allowing a source or target actor to leak.
    parent = {}

    def find(person):
        parent.setdefault(person, person)
        if parent[person] != person:
            parent[person] = find(parent[person])
        return parent[person]

    identities = {}
    for video, dataset in videos.items():
        people = video_identities(video, dataset)
        identities[video] = people
        if people[0].startswith("ff:"):
            for person in people:
                parent[find(person)] = find(people[0])
    buckets = defaultdict(set)
    for people in identities.values():
        for person in people:
            unit = find(person) if person.startswith("ff:") else person
            buckets[unit.split(":", 1)[0]].add(unit)
    assignments = {}
    rng = random.Random(seed)
    for namespace, values in sorted(buckets.items()):
        values = sorted(values)
        rng.shuffle(values)
        if len(values) < 10:
            raise ValueError(f"Too few independent groups in {namespace} to split safely.")
        train_end, val_end = int(0.8 * len(values)), int(0.9 * len(values))
        for index, unit in enumerate(values):
            assignments[unit] = "train" if index < train_end else "val" if index < val_end else "test"
    actor_folds = {person: assignments[find(person) if person.startswith("ff:") else person]
                   for people in identities.values() for person in people}
    folds = {}
    for video, people in identities.items():
        values = {actor_folds[person] for person in people}
        folds[video] = next(iter(values)) if len(values) == 1 else "cross_identity"
    return folds, identities, actor_folds


def cap_frames(dataframe, limit):
    selected = []
    for _, group in dataframe.groupby(["source_video", "detector"], sort=True, observed=True):
        ordered = group.sort_values(["frame_index", "image_path"])
        positions = np.linspace(0, len(ordered) - 1, min(limit, len(ordered)), dtype=int)
        selected.extend(ordered.index[positions].tolist())
    return dataframe.loc[selected].copy()


def assert_disjoint_splits(dataframe):
    subsets = {split: dataframe[dataframe["split"] == split] for split in
               ("train", "val", "calibration", "test")}
    for left, right in [(a, b) for i, a in enumerate(subsets) for b in list(subsets)[i + 1:]]:
        for column in ("image_path", "source_video"):
            overlap = set(subsets[left][column]) & set(subsets[right][column])
            if overlap:
                raise ValueError(f"{column} leakage between {left}/{right}: {len(overlap)}")
    # Selection/calibration can share identities, but never videos. Test people
    # and training people must be absent from the other held-out partitions.
    actors = {split: {person for value in rows["identity_ids"] for person in value.split("|")}
              for split, rows in subsets.items()}
    for left, right in [("train", "val"), ("train", "calibration"), ("train", "test"),
                        ("val", "test"), ("calibration", "test")]:
        if actors[left] & actors[right]:
            raise ValueError(f"Actor leakage between {left}/{right}")
    for split in ("train", "val", "calibration"):
        if (subsets[split]["original_split"] == "test").any():
            raise ValueError(f"Historical test images were included in {split}")


def balanced_sample_weights(dataframe, synthetic_probability=0.0):
    """Balance labels/datasets/videos; temper method imbalance without amplifying tiny buckets."""
    if not 0 <= synthetic_probability < 0.5:
        raise ValueError("Synthetic probability must be between 0 and 0.5.")
    frame = dataframe.reset_index(drop=True)
    key = ["label_binary", "dataset", "manipulation_method", "source_video"]
    frames_per_video = frame.groupby(key, observed=True)["image_path"].transform("count").to_numpy()
    video_counts = frame.groupby(key[:-1], observed=True)["source_video"].transform("nunique").to_numpy()
    support = frame.groupby(key[:-1], observed=True)["source_video"].nunique()
    # Square-root balancing helps less common methods. Below 20 videos, reduce
    # the boost so a few surviving legacy frames cannot dominate an epoch.
    method_mass = np.sqrt(support) * np.minimum(1.0, np.sqrt(support / 20.0))
    totals = method_mass.groupby(level=[0, 1]).sum()
    method_fraction = method_mass.reindex(pd.MultiIndex.from_frame(frame[key[:-1]])).to_numpy()
    method_total = totals.reindex(pd.MultiIndex.from_frame(frame[key[:2]])).to_numpy()
    dataset_counts = frame.groupby("label_binary", observed=True)["dataset"].transform("nunique").to_numpy()
    # Some sampled real images become synthetic fakes. Compensate so expected
    # effective labels remain 50/50 after augmentation, rather than double-weighting fakes.
    real_mass = 0.5 / (1.0 - synthetic_probability)
    mass = np.where(frame["label_binary"].to_numpy() == 0, real_mass, 1.0 - real_mass)
    weights = mass * method_fraction / (dataset_counts * method_total * video_counts * frames_per_video)
    return weights / weights.sum()


UNVERIFIED_METHOD = "unverified_overwritten_method"


def recover_overwritten_methods(export, root=ROOT_DIR):
    """Find which manipulation method's pixels survive in each overwritten crop.

    Legacy exports named crops ``{dataset}_{label}_{video stem}``, so every FF++
    method with the same stem wrote to the same file and the last write won.
    Rows are stored in processing order, so the last row claiming a path names
    the surviving pixels. File modification times independently confirm it:
    methods were processed one after another, so each method occupies its own
    time band (measured from paths that only one method ever claimed).
    Returns the export reduced to one row per path plus a provenance report.
    """
    export = export.reset_index(drop=True).copy()
    export["_row"] = np.arange(len(export))
    claims = export.groupby("image_path", sort=False)["manipulation_method"].nunique()
    ambiguous = set(claims.index[claims > 1])
    survivors = export.sort_values("_row").drop_duplicates("image_path", keep="last").copy()
    report = {"ambiguous_paths": len(ambiguous), "verified": 0, "unverified": 0, "verified_methods": {}}
    if not ambiguous:
        return survivors.drop(columns="_row"), report
    unique_rows = survivors[~survivors["image_path"].isin(ambiguous)]
    unique_rows = unique_rows[unique_rows["image_path"].isin(
        export.loc[export["manipulation_method"].isin(
            export.loc[export["image_path"].isin(ambiguous), "manipulation_method"].unique()), "image_path"])]

    def mtime(path):
        try:
            return (root / path).stat().st_mtime
        except OSError:
            return np.nan

    with ThreadPoolExecutor(max_workers=8) as pool:
        unique_times = np.array(list(pool.map(mtime, unique_rows["image_path"])))
    bands = (pd.DataFrame({"method": unique_rows["manipulation_method"].to_numpy(), "time": unique_times})
             .dropna().groupby("method")["time"].agg(["min", "max"]))
    target = survivors["image_path"].isin(ambiguous)
    with ThreadPoolExecutor(max_workers=8) as pool:
        times = np.array(list(pool.map(mtime, survivors.loc[target, "image_path"])))
    claimed = survivors.loc[target, "manipulation_method"].to_numpy()
    verified = np.array([
        method in bands.index and bands.at[method, "min"] <= value <= bands.at[method, "max"]
        for method, value in zip(claimed, times)])
    survivors.loc[target, "manipulation_method"] = np.where(verified, claimed, UNVERIFIED_METHOD)
    report.update(verified=int(verified.sum()), unverified=int((~verified).sum()),
                  verified_methods={key: int(value) for key, value in
                                    pd.Series(claimed[verified]).value_counts().items()},
                  method_time_bands={method: [float(row["min"]), float(row["max"])]
                                     for method, row in bands.iterrows()})
    return survivors.drop(columns="_row"), report


def prepare_manifest(output_dir, metadata_paths=METADATA_PATHS, seed=42,
                     train_frames_per_video=16, eval_frames_per_video=4,
                     detectors=("haar", "scrfd"), recover_provenance=False,
                     exclude_methods=()):
    """Build partitions. Folds are always assigned on the full legacy video set
    so that filtered manifests keep exactly the same actor/video partitions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = ["image_path", "dataset", "label", "label_binary", "split",
               "source_video", "source_group", "manipulation_method"]
    sources = []
    provenance_reports = {}
    duplicate_rows = 0
    for path in metadata_paths:
        export = pd.read_csv(path, usecols=columns)
        detector = "scrfd" if "scrfd" in str(path) else "haar"
        export["detector"] = detector
        if not (export.groupby("image_path")["label_binary"].nunique() <= 1).all():
            raise ValueError("Some image paths have conflicting real/fake labels.")
        if recover_provenance:
            before = len(export)
            export, provenance_reports[detector] = recover_overwritten_methods(export)
            duplicate_rows += before - len(export)
        sources.append(export)
    frame = pd.concat(sources, ignore_index=True).rename(columns={"split": "original_split"})
    if not (frame["label_binary"] == (frame["label"] == "fake").astype(int)).all():
        raise ValueError("Inconsistent real/fake labels in metadata.")
    input_count = len(frame) + duplicate_rows
    provenance = frame.groupby("image_path", sort=False).agg(
        label_count=("label_binary", "nunique"), method_count=("manipulation_method", "nunique"))
    if (provenance["label_count"] > 1).any():
        raise ValueError("Some image paths have conflicting real/fake labels.")
    ambiguous_paths = set(provenance.index[provenance["method_count"] > 1])
    duplicate_rows += len(frame) - frame["image_path"].nunique()
    frame = frame.drop_duplicates("image_path").copy()
    frame.loc[frame["image_path"].isin(ambiguous_paths), "manipulation_method"] = UNVERIFIED_METHOD
    # Video-level fake labels may include unrelated background faces. Use the
    # detector's first face consistently rather than labeling every face fake.
    face_index = frame["image_path"].str.extract(r"_face(\d+)\.", expand=False).astype(int)
    discarded_other_faces = int((face_index != 0).sum())
    frame = frame[face_index == 0].copy()
    frame["frame_index"] = frame["image_path"].str.extract(r"_f(\d+)_face", expand=False).astype(int)
    unique = frame[["source_video", "dataset"]].drop_duplicates().set_index("source_video")["dataset"].to_dict()
    if recover_provenance:
        # Recovery can change which method folder a surviving crop belongs to.
        # Assign folds on the legacy first-claim video set so partitions match.
        legacy = pd.concat([pd.read_csv(path, usecols=["source_video", "dataset"]) for path in metadata_paths])
        unique = legacy.drop_duplicates("source_video").set_index("source_video")["dataset"].to_dict()
    folds, identities, actor_folds = assign_identity_folds(unique, seed)
    frame["split"] = frame["source_video"].map(folds)
    frame["identity_ids"] = frame["source_video"].map({key: "|".join(value) for key, value in identities.items()})
    removed_by_filter = {}
    keep = frame["detector"].isin(detectors)
    removed_by_filter["other_detectors"] = int((~keep).sum())
    excluded = frame["manipulation_method"].isin(set(exclude_methods))
    removed_by_filter["excluded_methods"] = int((keep & excluded).sum())
    frame = frame[keep & ~excluded].copy()
    historical = cap_frames(frame[frame["original_split"] == "test"], eval_frames_per_video)
    historical["split"] = "historical_test"
    cross_count = int((frame["split"] == "cross_identity").sum())
    frame = frame[frame["split"] != "cross_identity"].copy()
    reserved_count = int(((frame["original_split"] == "test") & (frame["split"] != "test")).sum())
    frame = frame[(frame["original_split"] != "test") | (frame["split"] == "test")].copy()
    calibration_videos = {video for video in frame.loc[frame["split"] == "val", "source_video"].unique()
                          if int(hashlib.sha256(f"{seed}/{video}".encode()).hexdigest()[:8], 16) % 10 < 3}
    frame.loc[frame["source_video"].isin(calibration_videos), "split"] = "calibration"
    partitions = []
    for split in ("train", "val", "calibration", "test"):
        part = cap_frames(frame[frame["split"] == split],
                          train_frames_per_video if split == "train" else eval_frames_per_video)
        if set(part["label_binary"].unique()) != {0, 1}:
            raise ValueError(f"Partition {split} does not contain both real and fake samples.")
        partitions.append(part)
    manifest = pd.concat(partitions + [historical], ignore_index=True)
    assert_disjoint_splits(manifest)
    path = output_dir / "manifest.csv.gz"
    manifest.to_csv(path, index=False, compression={"method": "gzip", "compresslevel": 1})
    summary = {
        "seed": seed, "input_images": input_count, "selected_images": len(manifest),
        "detectors": list(detectors), "excluded_methods": sorted(exclude_methods),
        "rows_removed_by_detector_or_method_filter": removed_by_filter,
        "provenance_recovery": provenance_reports if recover_provenance else None,
        "duplicate_image_path_rows_removed": int(duplicate_rows),
        "image_paths_with_ambiguous_method_provenance": len(ambiguous_paths),
        "discarded_nonprimary_faces": discarded_other_faces,
        "cross_identity_images_excluded_from_strict_partitions": cross_count,
        "historical_test_images_reserved_from_training_and_selection": reserved_count,
        "images_per_partition_dataset_label": {"/".join(map(str, key)): int(count) for key, count in
            manifest.groupby(["split", "dataset", "label_binary"], observed=True).size().items()},
        "videos_per_partition": {key: int(value) for key, value in
                                 manifest.groupby("split")["source_video"].nunique().items()},
        "identity_assignment_counts": dict(Counter(actor_folds.values())),
        "protocol": [
            "Clean ImageNet initialization is required; historical deepfake weights have prior exposure.",
            "Recognized source and target actor IDs do not overlap training/strict validation/test folds.",
            "FF++ paired videos are assigned together using connected components.",
            "Cross-fold Celeb-DF/DFD actor pairs are excluded from strict partitions.",
            "All historical test videos are excluded from training, model selection, and calibration.",
            "Validation and calibration use separate videos, but may share held-out actors.",
            "YouTube real clips have no verified actor identities; they are separated by video IDs only.",
            "Historical test overlaps strict test; it is a comparison protocol, not an independent dataset.",
            "Stored frame labels inherit video labels; face-level labels have not been manually verified.",
            "Legacy export filename collisions made some method labels unreliable; these are marked unverified.",
        ],
    }
    (output_dir / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "actor_folds.json").write_text(json.dumps(actor_folds, sort_keys=True), encoding="utf-8")
    return path, summary


def verify_manifest_images(output_dir, workers=8):
    """Decode every selected crop, reject conflicting labels, prevent exact pixel leakage."""
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.csv.gz"
    frame = pd.read_csv(manifest_path)
    paths = sorted(frame["image_path"].unique())
    results = {}

    def inspect_image(path):
        try:
            data = (ROOT_DIR / path).read_bytes()
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None or min(image.shape[:2]) < 32:
                return path, None
            # Pixel hashes detect identical decoded images even if JPEG metadata differs.
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            return path, digest
        except OSError:
            return path, None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(paths), 2048):
            results.update(pool.map(inspect_image, paths[offset:offset + 2048]))
    frame["pixel_sha256"] = frame["image_path"].map(results)
    unreadable = frame.loc[frame["pixel_sha256"].isna(), "image_path"].unique().tolist()
    frame = frame[frame["pixel_sha256"].notna()].copy()
    conflicting = set(frame.groupby("pixel_sha256")["label_binary"].nunique().loc[lambda value: value > 1].index)
    conflicting_rows = int(frame["pixel_sha256"].isin(conflicting).sum())
    frame = frame[~frame["pixel_sha256"].isin(conflicting)].copy()
    ranks = {"test": 0, "historical_test": 0, "calibration": 1, "val": 2, "train": 3}
    frame["rank"] = frame["split"].map(ranks)
    minimum_rank = frame.groupby("pixel_sha256")["rank"].transform("min")
    leaked = frame["rank"] > minimum_rank
    leakage_removed = int(leaked.sum())
    frame = frame[~leaked].copy()
    before_dedup = len(frame)
    frame = frame.drop_duplicates(["split", "pixel_sha256"]).drop(columns="rank")
    assert_disjoint_splits(frame)
    for split in ("train", "val", "calibration", "test", "historical_test"):
        if set(frame.loc[frame["split"] == split, "label_binary"].unique()) != {0, 1}:
            raise ValueError(f"Integrity filtering left {split} without both classes.")
    temporary = output_dir / "manifest.verified.csv.gz"
    frame.to_csv(temporary, index=False, compression={"method": "gzip", "compresslevel": 1})
    temporary.replace(manifest_path)
    report = dict(unique_files_decoded=len(paths), unreadable_images=unreadable,
                  conflicting_pixel_label_rows_removed=conflicting_rows,
                  exact_cross_partition_duplicate_rows_removed=leakage_removed,
                  within_partition_duplicate_rows_removed=before_dedup - len(frame),
                  remaining_images=len(frame),
                  manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  images_per_partition={key: int(value) for key, value in frame.groupby("split").size().items()})
    (output_dir / "integrity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "exp_robust_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    _, report = prepare_manifest(args.output_dir, seed=args.seed)
    print(json.dumps(report, indent=2))
