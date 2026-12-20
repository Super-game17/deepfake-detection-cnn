# Robust retraining experiment

This run trains a new ConvNeXt-Tiny classifier from clean ImageNet weights. It does not resume the old deepfake model, and it does not use `Deepfake-Sample.jpg` for training, checkpoint selection, calibration, or promotion.

## Data preparation

- Read 970,675 metadata rows from the existing Haar and SCRFD exports.
- Remove 274,221 duplicate image-path rows. Mark 83,510 paths with ambiguous manipulation-method provenance, caused by legacy filenames being reused across different methods. Existing raw videos are unavailable here, so overwritten crops cannot be recovered by this run.
- Parse both source and target celebrity/DFD actor IDs. Keep FF++ pair components together. Separate known people between training, validation, and the strict test partition; discard cross-partition actor pairs.
- Reserve **all historical test videos** from training, validation selection, and calibration. Use a separate historical comparison partition so the previous model can be evaluated on the same images without newly training on them.
- Separate selection and calibration videos. These two held-out partitions can share actors, but they share no videos or images.
- Sample up to 16 frames per training video/detector and up to four per evaluation video/detector. Use the first detected face consistently because frame labels inherit the video label.
- Decode all 197,996 unique selected files. Remove identical-pixel examples with conflicting real/fake labels and exact duplicates that could leak between partitions.

After integrity filtering: **175,063 training crops**, **1,823 selection crops**, **787 calibration crops**, **2,977 strict test crops**, and **13,408 historical comparison crops**. Strict and historical test partitions overlap and must not be treated as independent datasets.

See `data_summary.json`, `integrity_report.json`, and `actor_folds.json` for the exact preparation records. Generated manifests and weights are excluded from Git.

YouTube real clips have no verified actor IDs; those clips are separated by video ID. Dataset labels have not been manually verified at the face level. These limitations remain explicit rather than being hidden by a headline accuracy.

## Recipe

- ConvNeXt-Tiny with clean cached ImageNet weights; SHA-256 `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d`.
- Batch size 64, up to 24 epochs, 49,152 balanced samples per epoch, a 2.5-hour training limit, and early stopping after five validation checks without improvement (minimum six epochs).
- Balance expected real/fake labels and datasets. Balance video contributions within methods, temper method imbalance, and suppress boosts for method buckets with fewer than 20 source videos. Long clips and tiny leftover method buckets cannot dominate sampling.
- Moderate crop, position, color, JPEG, resolution, blur, and noise augmentations, applied to both real and fake examples.
- Optional synthetic local face blends on 15% of sampled real training faces, labeled as fake. Sampling compensates to keep expected effective real/fake labels balanced. This is a simplified augmentation inspired by [self-blended image research](https://openaccess.thecvf.com/content/CVPR2022/html/Shiohara_Detecting_Deepfakes_With_Self-Blended_Images_CVPR_2022_paper.html), **not a reproduction of its landmark-based algorithm or published performance**.
- AdamW with a lower learning rate for the backbone, separate head learning rate, no decay on biases/normalization, warmup, cosine decay, mild label smoothing, clipping, and exponential moving average weights.
- CUDA BF16 mixed precision when available; fixed 224 × 224 batches and channels-last layout. FP32 model weights are saved for app inference.
- Choose the EMA checkpoint using macro per-dataset video ROC AUC on selection videos only. Video scores average frame/crop sigmoid scores to match the app's score aggregation.
- Fit one temperature on separate calibration crops. Do not choose thresholds using the test sets. Scores remain model outputs, not proof of authenticity.
- Evaluate strict test and historical comparison partitions only after checkpoint selection/calibration. Preserve the original model.

An initial sampler pilot was stopped before test evaluation when tiny surviving method buckets were found to receive excessive weight. Its artifacts are archived in `pilot_sampler/`. The main run starts fresh with the corrected sampler (`sampler_version` in `run_config.json`).

Primary implementation references: [PyTorch AMP](https://docs.pytorch.org/docs/stable/notes/amp_examples.html), [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html), and [Torchvision ConvNeXt](https://docs.pytorch.org/vision/stable/models/convnext.html).

## Progress, recovery, and results

The app sidebar refreshes training progress every 15 seconds. `status.json` contains the current stage; `history.json` records completed validation epochs. `last_checkpoint.pth` stores optimizer, EMA, RNG, epoch, batch position, and model state for recovery. Augmentation worker randomness can differ after a restart; resume is not claimed to be bit-for-bit identical.

```powershell
# Start a new run (refuses to overwrite an existing checkpoint).
.\run_training.ps1

# Resume the existing run with the same recipe.
.\run_training.ps1 -Resume
```

`training_summary.json` is written only after the final evaluations complete. A successful smoke test proves the training machinery works, not that the model is accurate.

## Promotion policy

The app only switches if the completed candidate passes all predefined checks:

1. Strict test macro video AUC ≥ 0.90.
2. Strict test video balanced accuracy ≥ 0.80.
3. Strict test real recall ≥ 0.80 and fake recall ≥ 0.85, so a high average cannot hide a weak class.
4. Historical comparison video balanced accuracy improves over the old model by at least 0.005.
5. Historical macro video AUC decreases by no more than 0.02.
6. Historical fake recall decreases by no more than 0.03, to guard against introducing more missed fakes.

These are experiment gates, not a guarantee of detection on unknown generators. Run the gate with:

```powershell
.\.venv\Scripts\python.exe -m src.promote_model --experiment exp_robust_v1
```

An eligible model is selected through `active_model.json`. Existing checkpoint files are never overwritten. The app and image/video/heatmap CLIs read this selection. Rename the selection file to disable it and return to the original ConvNeXt checkpoint.
