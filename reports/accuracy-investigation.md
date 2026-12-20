# Incorrect result on Deepfake-Sample.jpg

This records the original ConvNeXt investigation before robust retraining. The speed changes did not establish model accuracy. That checkpoint misses the user-reported manipulated face in this comparison image. Subsequent retraining is recorded in [robust-training-results.md](robust-training-results.md); the selected new predictor also misses this example, despite improved benchmark results.

The later [paired-data experiments](expanded-training-results.md) also failed this example and did not replace v3. A separate [reference comparison](reference-comparison-results.md) now locates visible changes when the user supplies the original; it does not repair or override classifier scores.

## Reproduction

Using the original 1280 × 720 image, bundled YuNet, the existing checkpoint, CPU inference, and the original 0.5 classification threshold:

| Face, left to right | Manipulation score | Original UI verdict |
| --- | ---: | --- |
| Left | 0.322608 | REAL |
| Right | 0.007597 | REAL |

The metadata and training loss consistently use real = 0 and fake = 1. The labels are not reversed. Evaluation preprocessing matches the original training transform. Using the original Haar crop method, including area resizing, still produces scores below the fake threshold for both faces. Horizontal flipping also fails to resolve this example. Changing the threshold or cherry-picking preprocessing to make this single image say fake would not demonstrate better accuracy.

## Independent accuracy checks

Reproducible validation audits use one randomly sampled frame per source video, up to 64 videos per dataset/class bucket, seed 42. The buckets balance real/fake and the two datasets. A bucket can contain fewer than 64 available videos.

| Existing cropped dataset | Samples | Accuracy at 0.5 | Fake recall | Real recall | Missed fakes |
| --- | ---: | ---: | ---: | ---: | ---: |
| processed | 255 | 84.71% | 95.31% | 74.02% | 6 / 128 |
| processed_scrfd | 256 | 89.84% | 98.44% | 81.25% | 2 / 128 |

These are small crop-level validation audits, not full-dataset evaluation, end-to-end detector comparisons, or evidence of accuracy on movie face swaps. The two audits sample different stored crops. Neither audit uses the supplied comparison image, adjusts a threshold, or changes weights. Their exact selected paths, scores, checkpoint checksum, and split group overlaps are recorded in [model_audit_processed.json](model_audit_processed.json) and [model_audit_scrfd.json](model_audit_scrfd.json).

The metadata contains 42 shared source groups between train/test and 5 between validation/test. Train/validation has no shared source groups. Different clips can share an identity; these counts should be considered when designing an evaluation for unseen identities. Existing metadata and historical metrics were not rewritten.

## Alternative checkpoint

The root `best_model.pth` cannot be loaded. Its initial bytes are `/PK` instead of a normal archive header, and binary sections contain repeated UTF-8 replacement bytes (`EF BF BD`). This is consistent with binary data having been decoded/re-encoded as text; those replaced bytes cannot be reliably reconstructed. The original file was left untouched. A clean binary copy is needed to evaluate this ResNet checkpoint.

## Changes made

- Low manipulation scores now display **Authenticity unverified**, with an explicit explanation that deepfakes can be missed. Scores near the decision boundary display **Inconclusive**. High scores display **Manipulation suspected**.
- Removed the complementary "Real score": `1 - sigmoid(logit)` is not a measured probability of authenticity.
- Face images fit their columns rather than overflowing into scores in narrow/zoomed views.
- Added a repeatable accuracy audit distinct from functional UI tests, and a useful error for corrupt checkpoints.

The supplied example remains a model false negative. Resolving it reliably requires a clean, better-generalizing checkpoint or training on representative manipulations with an independent evaluation set. The score has not been changed to manufacture a desired answer.

## Repeat the audit

```powershell
.\.venv\Scripts\python.exe -m src.audit_model --metadata data/processed/metadata.csv --output reports/model_audit_processed.json
.\.venv\Scripts\python.exe -m src.audit_model --metadata data/processed_scrfd/metadata_scrfd.csv --output reports/model_audit_scrfd.json
```
