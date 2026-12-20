# Expanded paired-data training

The original movie comparison remains a known false negative. This experiment adds one public face-swap method to the original protected corpus, rather than fitting that picture. Public source: [Sowaiba01/Deepfake](https://huggingface.co/datasets/Sowaiba01/Deepfake), pinned revision `d8b189507fc026b3e0c794a06c318cb13d0c8743`. Its author labels originals and corresponding InSwapper_128 outputs. The card claims 5,426 pairs; only 5,352 have metadata, so the other 148 unlinked images are excluded.

All downloaded linked images must match their publisher LFS checksum, decode successfully, and yield a usable original-face crop. Both members of a pair use exactly the same original-derived crop box and JPEG quality. Remove unchanged/contradictory pixel labels and any pixel overlaps with the protected legacy manifest. Group connected source-photo/target-photo IDs and identical pixel hashes before assigning 80/7/3/10 percent train/validation/calibration/test partitions. These are source-photo groups, **not verified person identities**. Public-photo identities may also overlap people in a legacy holdout; person-level separation across the combined corpora is not established. Do not claim combined unseen-person evaluation or assume one generation method covers all face swaps.

Old train, validation, calibration, strict test, and historical test memberships remain fixed. Continue evaluating old actor holdouts separately. Public training uses only its new training groups; its test groups are withheld until final checkpoint selection and calibration. The supplied movie comparison is excluded from fitting, checkpoint selection, calibration, and fusion selection; check it only after benchmark decisions as a known regression example.

Train ConvNeXt-Tiny from clean ImageNet initialization with the existing robust recipe: batch 64, 49,152 balanced samples/epoch, maximum 24 epochs, patience 5, minimum 6, and an initial 0.8-hour limit. Datasets, labels, videos and supported methods are balanced using the existing tempered sampler. Prepare the same immutable manifest for a second ResNet-50 run if the first completes within the user's few-hour budget. Baseline is now the activated `exp_robust_v3` ensemble, not the pre-retraining model.

Before deployment, require the original seven promotion gates against that active baseline, plus per-dataset strict recall of at least 0.80 real / 0.85 fake, old-dataset strict balanced accuracy no worse by more than 0.02, and new-source image balanced accuracy >=0.85. These gates protect against a headline average hiding damage to a previous dataset. Compare any two members and a fixed-grid probability fusion on validation only, using the same calibration guard as before. Do not relax checks to make the supplied picture pass. Reused legacy benchmarks are not independent blind tests; the new photo-group holdout also does not establish unseen-person generalization.

While the first model was still training and before any new candidate's final test results were available, the comparison was extended to a fixed five-weight mixture of the previous v3 ensemble and the selected new pair. This is motivated by validation learning progress and preserving legacy behavior. It uses the same validation ranking and separate calibration guard. It flattens at most four single-architecture members into the existing offline inference format. All candidates must pass the same unchanged deployment checks; rank eligible candidates by final validation AUC, then balanced accuracy, then fewer active members for exact ties. This is another reused-benchmark comparison, not a separately trained model or a blind replication.

## Reproduce the extension

The protected v3 manifest/checkpoints and Git LFS must already be available. Downloads are explicit and pinned. Preparation refuses to overwrite an experiment that has started training; choose a new output directory for a new preparation.

```powershell
.\.venv\Scripts\python.exe -m src.public_pairs --download --output exp_robust_v4
.\run_expanded_training.ps1 -RegressionImage C:/Users/JEANJ/Downloads/Deepfake-Sample.jpg
```

The workflow skips completed training runs and resumes interrupted ones, compares the fixed validation combinations, applies all deployment checks, and writes `reports/expanded-training-results.md` with actual histories. Raw downloads, image crops, manifests, predictions and binary weights are kept locally and ignored by Git. The optional regression picture is evaluated only after model selection.
