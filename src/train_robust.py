"""Bounded, resumable training with actor-separated holdouts and balanced videos."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import traceback

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             log_loss, roc_auc_score)
from torch.utils.data import DataLoader, Dataset, Sampler
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from src.inference import to_tensor
from src.model_utils import DEFAULT_CHECKPOINT, ROOT_DIR, load_checkpoint
from src.models import build_model
from src.robust_augmentations import local_face_blend, training_transform
from src.training_data import (UNVERIFIED_METHOD, assert_disjoint_splits, balanced_sample_weights,
                               prepare_manifest, verify_manifest_images)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch_save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CropDataset(Dataset):
    def __init__(self, frame, training=False, synthetic_probability=0.0):
        self.paths = frame["image_path"].astype(str).to_numpy()
        self.labels = frame["label_binary"].to_numpy(dtype=np.float32)
        self.training = training
        self.transform = training_transform() if training else None
        self.synthetic_probability = synthetic_probability
        self.rng = None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = cv2.imread(str(ROOT_DIR / self.paths[index]))
        if image is None:
            raise FileNotFoundError(f"Training image is missing or unreadable: {self.paths[index]}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        label = self.labels[index]
        if self.training:
            if self.rng is None:
                self.rng = np.random.default_rng(torch.initial_seed() % (2 ** 32))
            if label == 0 and self.rng.random() < self.synthetic_probability:
                image = local_face_blend(image, self.rng)
                label = np.float32(1)
            tensor = self.transform(image=image)["image"]
        else:
            tensor = to_tensor(image)
        return tensor, float(label), index


def initialize_worker(worker_id):
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    info = torch.utils.data.get_worker_info()
    if info and getattr(info.dataset, "transform", None) is not None:
        info.dataset.transform.set_random_seed(seed)


class EpochSampler(Sampler):
    def __init__(self):
        self.indices = []

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def make_loader(dataset, batch_size, workers, sampler=None, training=False):
    kwargs = dict(batch_size=batch_size, num_workers=workers, pin_memory=torch.cuda.is_available(),
                  worker_init_fn=initialize_worker, persistent_workers=workers > 0,
                  drop_last=training)
    if workers:
        kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, sampler=sampler, **kwargs)


def classification_metrics(labels, logits, temperature=1.0):
    labels = np.asarray(labels, dtype=int)
    scores = 1 / (1 + np.exp(-np.clip(np.asarray(logits, dtype=float) / temperature, -60, 60)))
    predicted = scores >= 0.5
    both_labels = len(np.unique(labels)) == 2
    return {
        "samples": len(labels), "real": int((labels == 0).sum()), "fake": int((labels == 1).sum()),
        "accuracy": float(np.mean(labels == predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)) if both_labels else None,
        "roc_auc": float(roc_auc_score(labels, scores)) if both_labels else None,
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "log_loss": float(log_loss(labels, scores, labels=[0, 1])),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }


def summarize_evaluation(frame, logits, temperature=1.0):
    results = {"image": classification_metrics(frame["label_binary"], logits, temperature)}
    scored = frame[["source_video", "dataset", "label_binary", "manipulation_method"]].copy()
    scored["logit"] = logits
    scored["fake_score"] = 1 / (1 + np.exp(-np.clip(np.asarray(logits) / temperature, -60, 60)))
    videos = scored.groupby(["source_video", "dataset", "label_binary"], observed=True)["fake_score"].mean().reset_index()
    scores = np.clip(videos["fake_score"].to_numpy(dtype=float), 1e-12, 1 - 1e-12)
    videos["pooled_logit"] = np.log(scores / (1 - scores))
    results["video"] = classification_metrics(videos["label_binary"], videos["pooled_logit"])
    results["video_by_dataset"] = {}
    for name, group in videos.groupby("dataset", observed=True):
        results["video_by_dataset"][name] = classification_metrics(group["label_binary"], group["pooled_logit"])
    results["image_by_method"] = {name: classification_metrics(group["label_binary"], group["logit"], temperature)
                                  for name, group in scored.groupby("manipulation_method", observed=True)}
    aucs = [value["roc_auc"] for value in results["video_by_dataset"].values() if value["roc_auc"] is not None]
    results["macro_video_auc"] = float(np.mean(aucs)) if aucs else results["video"]["roc_auc"]
    return results


def evaluate_logits(model, loader, frame, device, amp_dtype):
    model.eval()
    result = np.empty(len(frame), dtype=np.float32)
    with torch.inference_mode():
        for batch, _, indices in loader:
            count = len(batch)
            # Fixed shapes avoid repeated, expensive cuDNN setup for short final batches.
            if device.type == "cuda" and count < loader.batch_size:
                batch = torch.cat([batch, batch[-1:].expand(loader.batch_size - count, -1, -1, -1)])
            batch = batch.to(device, non_blocking=True)
            if device.type == "cuda":
                batch = batch.contiguous(memory_format=torch.channels_last)
            use_amp = device.type == "cuda" and amp_dtype is not None
            context = torch.autocast("cuda", dtype=amp_dtype) if use_amp else nullcontext()
            with context:
                logits = model(batch).reshape(-1)[:count]
            result[indices.numpy()] = logits.float().cpu().numpy()
    return result


def fit_temperature(labels, logits):
    """Choose one positive temperature on calibration videos only."""
    y = torch.tensor(np.array(labels), dtype=torch.float64)
    values = torch.tensor(np.array(logits), dtype=torch.float64)
    counts = torch.bincount(y.long(), minlength=2).double()
    weights = len(y) / (2 * counts[y.long()].clamp_min(1))
    candidates = torch.logspace(math.log10(0.5), math.log10(10), 200, dtype=torch.float64)
    losses = torch.nn.functional.binary_cross_entropy_with_logits(
        values[None, :] / candidates[:, None], y.expand(len(candidates), -1), reduction="none")
    loss = (losses * weights).mean(dim=1)
    selected = float(candidates[loss.argmin()])
    baseline = float((torch.nn.functional.binary_cross_entropy_with_logits(values, y, reduction="none") * weights).mean())
    return selected if float(loss.min()) < baseline else 1.0


def optimizer_groups(model, backbone_lr, head_lr, weight_decay):
    groups = {}
    for name, parameter in model.named_parameters():
        head = name.startswith("classifier.") or name.startswith("fc.")
        decay = parameter.ndim > 1 and not name.endswith("bias")
        key = (head, decay)
        group = groups.setdefault(key, {"params": [], "lr": head_lr if head else backbone_lr,
                                         "weight_decay": weight_decay if decay else 0.0})
        group["params"].append(parameter)
    return list(groups.values())


def cpu_state_dict(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def run_training(args):
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.batch_size < 1 or args.samples_per_epoch % args.batch_size:
        raise ValueError("Samples per epoch must be a positive multiple of batch size.")
    if args.epochs < 1 or args.max_hours <= 0:
        raise ValueError("Epoch and time limits must be positive.")
    last_path = output / "last_checkpoint.pth"
    if last_path.exists() and not args.resume:
        raise ValueError("A run already exists here. Use --resume or choose a new output directory.")
    seed_everything(args.seed)
    torch.set_num_threads(8)
    cv2.setNumThreads(0)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Choose --device cpu explicitly for a CPU run.")
    torch.backends.cudnn.benchmark = device.type == "cuda"
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    manifest_path = output / "manifest.csv.gz"
    if args.manifest_from and not manifest_path.exists():
        source = Path(args.manifest_from).resolve()
        for name in ("manifest.csv.gz", "integrity_report.json", "data_summary.json", "actor_folds.json"):
            if (source / name).exists():
                (output / name).write_bytes((source / name).read_bytes())
    if not manifest_path.exists():
        prepare_manifest(output, seed=args.seed)
    integrity_path = output / "integrity_report.json"
    if not integrity_path.exists():
        verify_manifest_images(output)
    integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
    if integrity.get("manifest_sha256") != hashlib.sha256(manifest_path.read_bytes()).hexdigest():
        raise ValueError("The manifest changed after integrity checking; verify it before starting a new run.")
    manifest = pd.read_csv(manifest_path)
    assert_disjoint_splits(manifest)
    partitions = {split: manifest[manifest["split"] == split].reset_index(drop=True)
                  for split in ("train", "val", "calibration", "test", "historical_test")}
    # Cross-dataset / cross-method protocols restrict everything used for
    # fitting, checkpoint selection and calibration; test sets stay complete.
    for split in ("train", "val", "calibration"):
        part = partitions[split]
        if args.train_datasets:
            part = part[part["dataset"].isin(args.train_datasets)]
        if args.exclude_train_methods:
            # Crops whose FF++ method could not be verified may contain the held-out
            # method, so a cross-method run drops them too.
            held_out = set(args.exclude_train_methods) | {UNVERIFIED_METHOD}
            part = part[~((part["label_binary"] == 1) & part["manipulation_method"].isin(held_out))]
        if set(part["label_binary"].unique()) != {0, 1}:
            raise ValueError(f"The {split} partition lacks a class after dataset/method restrictions.")
        partitions[split] = part.reset_index(drop=True)
    frames = partitions["train"]
    weights = torch.from_numpy(balanced_sample_weights(frames, args.synthetic_probability))
    sampler = EpochSampler()
    train_loader = make_loader(CropDataset(frames, True, args.synthetic_probability),
                               args.batch_size, args.workers, sampler=sampler, training=True)
    validation_loader = make_loader(CropDataset(partitions["val"]), args.batch_size, args.workers)
    configuration = vars(args).copy()
    configuration["output_dir"] = str(output)
    configuration["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    configuration["initialization"] = "ImageNet-1K pretrained weights; no previous deepfake checkpoint"
    configuration["selection_metric"] = "macro average of per-dataset video ROC AUC on validation only"
    configuration["sampler_version"] = "class_dataset_video_balance_tempered_methods_v2"
    configuration["train_datasets"] = sorted(args.train_datasets or [])
    configuration["exclude_train_methods"] = sorted(args.exclude_train_methods or [])
    atomic_json(output / "run_config.json", configuration)
    print(json.dumps({"event": "starting", "config": configuration,
                      "partition_images": {key: len(value) for key, value in partitions.items()}}), flush=True)

    model = build_model(args.model, pretrained=not args.resume).to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay), use_buffers=True)
    optimizer = torch.optim.AdamW(optimizer_groups(model, args.lr, args.head_lr, args.weight_decay),
                                  fused=device.type == "cuda")
    base_learning_rates = [group["lr"] for group in optimizer.param_groups]
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    batches_per_epoch = args.samples_per_epoch // args.batch_size
    total_steps = args.epochs * batches_per_epoch
    start_epoch, next_batch, global_step, best_auc, bad_epochs = 0, 0, 0, -1.0, 0
    previous_elapsed, history = 0.0, []
    if args.resume:
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=False)
        old = checkpoint["config"]
        for key in ("model", "batch_size", "samples_per_epoch", "epochs", "seed", "manifest_sha256",
                    "lr", "head_lr", "weight_decay", "synthetic_probability", "ema_decay", "label_smoothing",
                    "sampler_version", "train_datasets", "exclude_train_methods"):
            if old.get(key, [] if key in ("train_datasets", "exclude_train_methods") else None) != configuration[key]:
                raise ValueError(f"Resume configuration changed: {key}")
        model.load_state_dict(checkpoint["model_state"])
        ema.load_state_dict(checkpoint["ema_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch, next_batch, global_step = checkpoint["epoch"], checkpoint["next_batch"], checkpoint["global_step"]
        best_auc, bad_epochs = checkpoint["best_auc"], checkpoint["bad_epochs"]
        previous_elapsed, history = checkpoint["elapsed_seconds"], checkpoint["history"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        random.setstate(checkpoint["python_rng"])
        np.random.set_state(checkpoint["numpy_rng"])
        del checkpoint
    run_start = time.monotonic()
    best_path = output / "best_model.pth"
    latest_validation = history[-1]["validation"] if history else None

    def elapsed():
        return previous_elapsed + time.monotonic() - run_start

    def status(state, **extra):
        value = dict(state=state, updated_at=datetime.now(timezone.utc).isoformat(),
                     elapsed_seconds=elapsed(), global_step=global_step,
                     total_steps=total_steps, epochs=args.epochs, best_validation_auc=best_auc,
                     latest_validation=latest_validation)
        value.update(extra)
        atomic_json(output / "status.json", value)

    def save_last(epoch, batch):
        atomic_torch_save(last_path, {
            "model_state": cpu_state_dict(model), "ema_state": cpu_state_dict(ema),
            "optimizer_state": optimizer.state_dict(), "scaler_state": scaler.state_dict(),
            "epoch": epoch, "next_batch": batch, "global_step": global_step,
            "best_auc": best_auc, "bad_epochs": bad_epochs, "elapsed_seconds": elapsed(),
            "history": history, "config": configuration, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        })

    stop_reason = "epochs_complete"
    for epoch in range(start_epoch, args.epochs):
        model.train()
        generator = torch.Generator().manual_seed(args.seed + epoch)
        indices = torch.multinomial(weights, args.samples_per_epoch, True, generator=generator).tolist()
        begin_batch = next_batch if epoch == start_epoch else 0
        sampler.indices = indices[begin_batch * args.batch_size:]
        running_loss, seen, epoch_start = 0.0, 0, time.monotonic()
        budget_reached = False
        for batch_index, (images, labels, _) in enumerate(train_loader, start=begin_batch):
            # One epoch of gradual warmup, followed by cosine decay.
            warmup = min(1.0, (global_step + 1) / max(1, batches_per_epoch))
            fraction = max(0.0, (global_step - batches_per_epoch) / max(1, total_steps - batches_per_epoch))
            factor = max(0.02, 0.5 * (1 + math.cos(math.pi * min(1.0, fraction)))) * warmup
            for group, base_lr in zip(optimizer.param_groups, base_learning_rates):
                group["lr"] = base_lr * factor
            images = images.to(device, non_blocking=True)
            if device.type == "cuda":
                images = images.contiguous(memory_format=torch.channels_last)
            labels = labels.to(device, non_blocking=True).float().reshape(-1)
            targets = labels * (1 - args.label_smoothing) + 0.5 * args.label_smoothing
            optimizer.zero_grad(set_to_none=True)
            context = torch.autocast("cuda", dtype=amp_dtype) if device.type == "cuda" else nullcontext()
            with context:
                logits = model(images).reshape(-1)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss; refusing to save invalid weights.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            ema.update_parameters(model)
            global_step += 1
            running_loss += float(loss.detach()) * len(labels)
            seen += len(labels)
            if (batch_index + 1) % 50 == 0 or batch_index == begin_batch:
                current = dict(epoch=epoch + 1, batch=batch_index + 1, batches_per_epoch=batches_per_epoch,
                               training_loss=running_loss / seen,
                               images_per_second=seen / max(0.001, time.monotonic() - epoch_start))
                status("training", **current)
                print(json.dumps({"event": "progress", **current}), flush=True)
            if (batch_index + 1) % args.checkpoint_every == 0:
                save_last(epoch, batch_index + 1)
            if elapsed() >= args.max_hours * 3600:
                budget_reached = True
                stop_reason = "time_budget_reached"
                break
        status("validating", epoch=epoch + 1)
        validation_logits = evaluate_logits(ema.module, validation_loader, partitions["val"], device, amp_dtype)
        latest_validation = summarize_evaluation(partitions["val"], validation_logits)
        score = latest_validation["macro_video_auc"]
        improved = score is not None and score > best_auc + 0.0005
        if improved:
            best_auc, bad_epochs = score, 0
            atomic_torch_save(best_path, dict(model_name=args.model, state_dict=cpu_state_dict(ema.module),
                metrics=latest_validation, epoch=epoch + 1, class_to_idx={"real": 0, "fake": 1},
                temperature=1.0, training_config=configuration,
                preprocessing=dict(size=[224, 224], color="RGB", normalization="ImageNet")))
        else:
            bad_epochs += 1
        record = dict(epoch=epoch + 1, training_loss=running_loss / max(1, seen),
                      validation=latest_validation, improved=improved, elapsed_seconds=elapsed())
        history.append(record)
        atomic_json(output / "history.json", history)
        print(json.dumps({"event": "epoch_complete", **record}), flush=True)
        save_last(epoch + 1, 0)
        if budget_reached or (epoch + 1 >= args.min_epochs and bad_epochs >= args.patience):
            if not budget_reached:
                stop_reason = "early_stopping"
            break
    if not best_path.exists():
        raise RuntimeError("No finite validation checkpoint was produced.")
    status("calibrating", stop_reason=stop_reason)
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["state_dict"])
    del ema, optimizer, train_loader, validation_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    calibration_frame = partitions["calibration"]
    calibration_loader = make_loader(CropDataset(calibration_frame), args.batch_size, args.workers)
    # FP32 like the final test scores, so the temperature fits the logits it is applied to.
    calibration_logits = evaluate_logits(model, calibration_loader, calibration_frame, device, None)
    temperature = fit_temperature(calibration_frame["label_binary"], calibration_logits)
    best["temperature"] = temperature
    atomic_torch_save(best_path, best)
    del calibration_loader
    # Only now, after checkpoint selection and calibration, open the test loaders.
    status("testing", stop_reason=stop_reason)
    evaluation = {}
    for split in ("test", "historical_test"):
        frame = partitions[split]
        loader = make_loader(CropDataset(frame), args.batch_size, args.workers)
        # Final test scores in FP32: BF16 rounding can create ties that move AUC.
        logits = evaluate_logits(model, loader, frame, device, None)
        evaluation[split] = summarize_evaluation(frame, logits, temperature)
        predictions = frame[["image_path", "source_video", "dataset", "label_binary"]].copy()
        predictions["logit"] = logits
        predictions["fake_score"] = 1 / (1 + np.exp(-np.clip(logits / temperature, -60, 60)))
        predictions.to_csv(output / f"{split}_predictions.csv.gz", index=False, compression="gzip")
        del loader
    baseline_evaluation = None
    if not args.skip_baseline:
        status("comparing_baseline")
        baseline, _ = load_checkpoint(args.baseline_checkpoint, device)
        frame = partitions["historical_test"]
        loader = make_loader(CropDataset(frame), args.batch_size, args.workers)
        baseline_logits = evaluate_logits(baseline, loader, frame, device, None)
        baseline_evaluation = summarize_evaluation(frame, baseline_logits,
                                                   getattr(baseline, "score_temperature", 1.0))
        del baseline, loader
    summary = dict(model=args.model, best_epoch=best["epoch"], best_validation_auc=best_auc,
                   stop_reason=stop_reason, elapsed_seconds=elapsed(), temperature=temperature,
                   best_model_path=str(best_path), evaluation=evaluation,
                   historical_baseline=baseline_evaluation,
                   historical_baseline_checkpoint=str(Path(args.baseline_checkpoint).resolve()),
                   training_config=configuration,
                   calibration_before=summarize_evaluation(calibration_frame, calibration_logits),
                   calibration_after=summarize_evaluation(calibration_frame, calibration_logits, temperature))
    atomic_json(output / "training_summary.json", summary)
    status("complete", summary_path=str(output / "training_summary.json"), stop_reason=stop_reason)
    print(json.dumps({"event": "complete", "summary": summary}), flush=True)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(ROOT_DIR / "exp_robust_v1"))
    parser.add_argument("--model", choices=["convnext_tiny", "resnet50"], default="convnext_tiny")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--samples-per-epoch", type=int, default=49152)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--synthetic-probability", type=float, default=0.15)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-epochs", type=int, default=6)
    parser.add_argument("--max-hours", type=float, default=2.5)
    parser.add_argument("--checkpoint-every", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--baseline-checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--manifest-from", default=None,
                        help="Experiment folder whose verified manifest is copied before training.")
    parser.add_argument("--train-datasets", nargs="*", default=None,
                        help="Restrict train/val/calibration to these datasets (cross-dataset test).")
    parser.add_argument("--exclude-train-methods", nargs="*", default=None,
                        help="Remove these fake methods from train/val/calibration (cross-method test).")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    try:
        run_training(arguments)
    except BaseException as error:
        output = Path(arguments.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / "status.json", dict(state="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                    updated_at=datetime.now(timezone.utc).isoformat(), error=str(error), traceback=traceback.format_exc()))
        raise
