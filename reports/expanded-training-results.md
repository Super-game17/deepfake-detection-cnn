# Expanded paired-data retraining results

Active predictor: `exp_robust_v3/best_model.pth`.

Promotion decision: no new candidate passed every requirement; the previous active predictor was preserved.

## Data and protocol

The public InSwapper corpus supplied 5,352 linked pairs, of which 5,349 survived preparation. 53 duplicate crop records were removed. New crop records by partition: `{'calibration': 395, 'test': 1093, 'train': 8483, 'val': 674}`. Corresponding connected source-photo groups: `{'calibration': 188, 'test': 527, 'train': 4087, 'val': 321}`. Multiple images in one such group are related samples, not independent sources.

Original legacy memberships were preserved exactly. New partitions keep connected source/target-photo IDs and exact duplicates together; those IDs are not verified person identities. Public-photo identities may also overlap legacy holdout people, so person-level disjointness across the combined corpora is not established. Each pair uses the same original-derived crop box and JPEG quality. Public labels inherit the author's generation metadata and were not all manually verified. This adds one face-swap generator, not all possible methods.

Checkpoint and fusion selection used validation; calibration used its separate partition. Test sets were then reused for the two architectures and the fixed-grid, validation-selected combinations. These are research comparisons, not independent blind replications. The supplied movie picture was excluded from fitting, calibration, and checkpoint/fusion selection.

Expanded-stage training/calibration/evaluation time: 65.5 minutes.

## Strict evaluation by dataset

The original corpora aggregate sampled frames per video. The new corpus contains still images, so its units are images. An overall score combining these different units is intentionally omitted here.

The previous/new mixture search selected 0% of the previous group on validation. A zero weight exports the new pair alone: it is the same predictor as the new fusion, not a separate successful four-model ensemble.

| Predictor | Dataset | Unit | Balanced accuracy | AUC | Real recall | Fake recall |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Previous active ensemble | celeb_df | video | 96.33% | 0.9981 | 95.60% | 97.06% |
| Previous active ensemble | deepguard_inswapper | image | 70.98% | 0.7860 | 59.70% | 82.25% |
| Previous active ensemble | faceforensics | video | 90.82% | 0.9750 | 98.00% | 83.65% |
| ConvNeXt-Tiny | celeb_df | video | 98.90% | 0.9981 | 97.80% | 100.00% |
| ConvNeXt-Tiny | deepguard_inswapper | image | 98.99% | 0.9962 | 98.34% | 99.64% |
| ConvNeXt-Tiny | faceforensics | video | 89.57% | 0.9640 | 98.00% | 81.13% |
| ResNet-50 | celeb_df | video | 96.70% | 0.9981 | 93.41% | 100.00% |
| ResNet-50 | deepguard_inswapper | image | 98.72% | 0.9946 | 98.52% | 98.91% |
| ResNet-50 | faceforensics | video | 87.81% | 0.9513 | 97.00% | 78.62% |
| Validation-selected fusion | celeb_df | video | 98.90% | 0.9994 | 97.80% | 100.00% |
| Validation-selected fusion | deepguard_inswapper | image | 99.08% | 0.9957 | 98.52% | 99.64% |
| Validation-selected fusion | faceforensics | video | 90.38% | 0.9652 | 99.00% | 81.76% |
| Previous and new models combined | celeb_df | video | 98.90% | 0.9994 | 97.80% | 100.00% |
| Previous and new models combined | deepguard_inswapper | image | 99.08% | 0.9957 | 98.52% | 99.64% |
| Previous and new models combined | faceforensics | video | 90.38% | 0.9652 | 99.00% | 81.76% |

## Same historical comparison

These are the same historical videos across predictors; this partition overlaps the legacy strict evaluation.

| Predictor | Balanced accuracy | Macro video AUC | Real recall | Fake recall |
| --- | ---: | ---: | ---: | ---: |
| Previous active ensemble | 95.43% | 0.9892 | 93.22% | 97.64% |
| ConvNeXt-Tiny | 95.25% | 0.9868 | 92.94% | 97.57% |
| ResNet-50 | 95.89% | 0.9845 | 94.92% | 96.86% |
| Validation-selected fusion | 96.07% | 0.9893 | 94.63% | 97.50% |
| Previous and new models combined | 96.07% | 0.9893 | 94.63% | 97.50% |

## Known movie comparison

User labels: first face original, second manipulated. This known picture is a regression check, not a blind test. Scores and app labels are shown below; binary 0.5-threshold checks are recorded in `external_example.json`. Every tested predictor still misses the manipulated second face. ResNet-50 also falsely flags the first face.

| Predictor | First face manipulation score | Second face manipulation score | Second face app label |
| --- | ---: | ---: | --- |
| Previous active ensemble | 10.72% | 22.97% | Authenticity unverified |
| ConvNeXt-Tiny | 8.59% | 14.76% | Authenticity unverified |
| ResNet-50 | 65.43% | 19.07% | Authenticity unverified |
| Validation-selected fusion | 37.01% | 16.92% | Authenticity unverified |
| Previous and new models combined | 37.01% | 16.92% | Authenticity unverified |

![Actual training and validation histories](expanded-training-curves.png)

Detailed data checks, immutable manifest checksum, histories, subgroup metrics, calibration, and promotion decisions are recorded in `exp_robust_v4` through `exp_robust_v7`. Source: [author's public paired dataset](https://huggingface.co/datasets/Sowaiba01/Deepfake).
