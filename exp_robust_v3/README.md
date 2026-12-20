# Activated retrained predictor

This export combines ConvNeXt-Tiny and ResNet-50 with equal weights. Each member was trained from clean ImageNet initialization on the same integrity-checked, actor-separated manifest. ConvNeXt completed 17 epochs and selected epoch 12; ResNet completed 21 epochs and selected epoch 16. Total training, calibration, evaluation, and fusion time was about 61 minutes. Early stopping ended both runs when validation stopped improving.

The complete recipe and data preparation are documented in [the first run](../exp_robust_v1/README.md). [The second run](../exp_robust_v2/README.md) records the architecture comparison and fusion selection rules. The supplied comparison picture was excluded from fitting, checkpoint selection, calibration, fusion selection, and promotion.

## Export and selection

- Choose fusion weights from the fixed validation grid: ConvNeXt weight 0, 0.25, 0.5, 0.75, or 1. The chosen weight was 0.5.
- Apply the member temperatures recorded in `training_summary.json`. The extra fusion temperature/intercept proposal was rejected by its validation guard; the exported fusion uses temperature 1 and intercept 0.
- Select the highest-validation-AUC candidate that passes the previously declared promotion gates. All gates passed for this predictor. Test results were not used to tune weights or thresholds, but were reused for architecture/promotion comparisons; this is not a new blind replication.
- `active_model.json` at the project root selects `exp_robust_v3/best_model.pth`. Original checkpoint files remain available. Rename that selector to return to the original ConvNeXt model.
- Checkpoint SHA-256: `066eac693165212038844b3fd0fa9afecf76c7fefbdc3536b443b058f5fc79c5`.
- Manifest SHA-256: `49199417ee4226737d20b4550d2c0fca1e8c07ce94bb44278b58cec510f2c145`.

## Results and limitations

Historical holdout video balanced accuracy improved from 92.76% to 95.43% on the same 1,754 videos. Strict actor-holdout video balanced accuracy was 91.43% on 384 videos, with 96.86% real recall and 86.01% fake recall. These two evaluation partitions overlap and are not independent replications. Labels inherit video labels; unknown YouTube identities and legacy overwritten manipulation-method provenance remain limitations.

**The user-supplied movie face swap remains a false negative.** Its manipulation score increased from 0.76% to 22.97%, still below the decision threshold. This export does not resolve that example or establish reliability on arbitrary uploads. Full metrics, actual learning curves, and the external example are in [the results report](../reports/robust-training-results.md).

The user subsequently identified the project `data` folder as the available dataset. A complete file inventory found 696,454 JPG crops and two metadata CSV files, all under `processed` and `processed_scrfd`. These are the existing exports already used for retraining. No original video, archive, or separate clean backup was present there, so this folder cannot restore overwritten crops. See `data_folder_audit.json`.

The actual Streamlit app was tested with the selected weights, two-face upload, cached analysis, and a generated heatmap. First analysis took 0.58 seconds and cached analysis 0.18 seconds on this laptop, excluding app/Python startup. All 47 regression tests passed.
