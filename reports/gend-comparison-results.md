# GenD comparison: candidate rejected

The authors' pinned GenD CLIP-L/14 model was compared under [the protocol recorded before running it](gend-comparison-plan.md). No new weights, calibration, or decision thresholds were fitted. The app selector remains `exp_robust_v3/best_model.pth`.

## Validation results

Same 582 Celeb-DF validation crops from 74 videos: 53 real videos and 21 fake videos. Video scores average the sampled crop scores. These are this project's existing exports and repeated validation comparisons, not the authors' reported benchmark performance or a new independent replication.

| Predictor and preparation | Image balanced accuracy | Video balanced accuracy | Video AUC | False alarms on real videos | Missed fake videos |
| --- | ---: | ---: | ---: | ---: | ---: |
| Active local ensemble, stored crops | 93.57% | 97.17% | 1.0000 | 3 / 53 | 0 / 21 |
| GenD, stored crops and official CLIP processor | 74.61% | 79.69% | 0.9200 | 19 / 53 | 1 / 21 |
| GenD, YuNet five-point alignment and official CLIP processor | 62.23% | 60.38% | 0.9128 | 42 / 53 | 0 / 21 |

Alignment follows the authors' 1.3-scale template but substitutes local YuNet for their RetinaFace detector. The stored crops lack the surrounding original frame; alignment cannot restore that context. Eighteen aligned validation inputs lacked a suitable detection and retained the stored crop, as declared. These preprocessing differences limit claims about the upstream model itself.

Stored crops won the validation preparation comparison, but failed acceptance because real recall, image/video balanced accuracy, and AUC nonregression were insufficient. Strict and historical test sets were consequently **not inspected for this candidate**. It was not promoted and no app default was changed.

## Known comparison image

Only after the validation decision, the supplied picture was checked with the selected preparation. The user confirms the first face is original and the second is manipulated.

| Face | Active ensemble manipulation score | GenD manipulation score |
| --- | ---: | ---: |
| Original first face | 10.72% | 25.68% |
| Manipulated second face | 22.97% | 35.18% |

Both predictors still miss the manipulated face at the unchanged 0.5 decision threshold. The picture was already known and is a regression example, not evidence of general accuracy. It was not used for local fitting, acceptance, or selecting preparation. Current-ensemble diagnostics also tested tighter/wider crops, square crops, and horizontal flips; none detected the manipulated face. See `current-model-crop-diagnostic.json`.

## Implementation checks

The candidate checksum matched the authors' published LFS SHA-256. State loading is strict, real=0/fake=1 was checked in the authors' dataset code, preprocessing uses the pinned official CLIP processor, and tests verify equivalence to the published normalized two-class softmax. On the authors' own two sanity images, fake scored 96.70% and real scored 31.92%, both on the expected side of 0.5. Those samples may be seen training examples and are only an adapter check, not accuracy evidence.

All 54 project tests pass. Detailed source revisions, validation scores, alignment fallback counts, and decisions are in `exp_gend_v1/comparison.json`; upstream sanity checks are in `exp_gend_v1/upstream_sanity.json`. The candidate download and comparison can be repeated without altering the app:

```powershell
.\.venv\Scripts\python.exe -m src.download_gend
.\.venv\Scripts\python.exe -m src.compare_gend --sample C:/Users/JEANJ/Downloads/Deepfake-Sample.jpg
```

## Next useful improvement

More iterations on this one picture cannot establish better detection. Build additional paired originals/manipulations that represent the intended uploads, preserve full-resolution sources and source-video relationships, label the actually changed face, and reserve entire people/source videos for final evaluation. A subsequent training run can then address failures that are absent or poorly represented in the current export. See [the collection guide](../docs/collect-training-data.md).
