# Robust retraining results

Selected **ConvNeXt-Tiny + ResNet-50** checkpoints from member epochs [12, 16], with validation-selected weights [0.5, 0.5]. The fusion model was not separately trained; the curves show its members' actual training histories. A weight of zero removes that member from inference. Run time including calibration/evaluation: **60.9 minutes**.

| Model and evaluation protocol | Videos | Balanced accuracy | Macro video AUC | Real recall | Fake recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous model, historical holdout | 1754 | 92.76% | 0.9846 | 86.16% | 99.36% |
| Retrained model, same historical holdout | 1754 | 95.43% | 0.9892 | 93.22% | 97.64% |
| Retrained model, strict actor holdout | 384 | 91.43% | 0.9865 | 96.86% | 86.01% |

Balanced accuracy averages the correct-real and correct-fake rates. Macro AUC averages per-dataset video ranking AUC; it is not percent classification accuracy. Videos average the sigmoid scores of their sampled crops.

Strict test people were held out from new training. The historical comparison uses videos excluded from all new fitting/selection/calibration. The two test protocols overlap; they are not independent replications. The old model is compared only on its historical holdout. These held-out benchmarks were reused to compare two architectures and a validation-selected fusion; they are excluded from fitting, but the final comparison is not a new blind replication.

## Data and selection

Selected 194,058 verified image records after deduplication, conflicting-label filtering, and separation of known actor IDs. Legacy filename collisions left some manipulation-method provenance unverified. YouTube real clips have video separation but no verified person identities. Frame labels inherit their video labels.

Member temperatures: [1.5232461994762376, 1.4559839437432833]. Fusion calibration: temperature **1.0000**, intercept **0.0000**, applied: **False**. The extra temperature/intercept proposal was rejected by validation. The deployed model uses the component temperatures with no additional fusion offset. No decision threshold was tuned using test results. Current results do not prove detection on unseen generators, movie footage, or arbitrary uploads.

## App selection

Candidate passed promotion gates: **True**. Details: `exp_robust_v3/promotion.json`. Original checkpoint files were preserved.

![Training and validation curves](robust-training-curves.png)

## External comparison image

This image was excluded from training, selection, calibration, and promotion. These are model scores, not verified probabilities. Face order matches the app.

| Face | Previous manipulation score | Retrained manipulation score |
| --- | ---: | ---: |
| 1 | 32.26% | 10.72% |
| 2 | 0.76% | 22.97% |

**Unresolved failure:** all face scores remain below 0.5, so the user-reported manipulation is still missed. Better benchmark results did not resolve this example. It was not used for fitting, selection, or promotion.

## Reproducibility

Recipe, data records, manifest checksum, epoch history, selected weights, and full subgroup metrics are stored in `exp_robust_v3/`. See its README for the complete recipe and limitations.
