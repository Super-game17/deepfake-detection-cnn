# Second architecture: ResNet-50

The first ConvNeXt run improved historical holdout balanced accuracy from 92.76% to 95.93%, but strict test fake recall was 84.46%, below the unchanged 85% promotion requirement. It was not promoted.

This second run uses clean ImageNet ResNet-50 initialization (SHA-256 `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`). It uses the same immutable, integrity-checked manifest and protected actor/video splits as `exp_robust_v1`, with training seed 1337. Actor split seed remains 42. The recipe is otherwise the same, with a 1.25-hour training limit to stay within the user's total few-hour budget.

The root legacy ResNet checkpoint is corrupted and is not used. The supplied comparison picture is not used for training, checkpoint selection, calibration, fusion weight selection, or promotion.

## Predeclared comparison

After both training runs finish, compare calibrated probability fusion with ConvNeXt weights `0, 0.25, 0.5, 0.75, 1`. Choose the weight using validation macro video AUC, then balanced accuracy for ties, then prefer one model for exact ties to avoid an unnecessary second inference pass.

Calibrate the validation-selected predictor (whether it uses one or two active members) with a bounded, regularized Platt-style temperature/intercept on the separate calibration data. Keep it only if calibration loss improves, validation macro AUC falls by no more than 0.002, and validation balanced accuracy does not fall. This extra calibration can change the operating point and is recorded explicitly. It is learned from labeled calibration examples, not chosen to force a supplied picture or to pass test results. The method is based on [standard sigmoid calibration](https://scikit-learn.org/stable/modules/calibration.html); the bounds and regularization are implementation choices for this experiment. Zero-weight members are removed from the exported predictor, so a pure-model winner does not incur two model forward passes.

Apply the existing promotion gates to the two individual candidates and the one validation-selected fusion. Select the highest-validation-AUC eligible candidate. Do not relax the fake-recall requirement if a candidate misses it. Checkpoints that fail remain available for research without automatically replacing the app model.

The held-out benchmarks are reused for these architecture comparisons. They remain excluded from fitting, but repeated comparisons are **not independent blind replications**; results must be reported as such. The fusion is a probability average of the two separately trained models and is not claimed as another independently trained model.

```powershell
# Resume only if this run is interrupted:
.\.venv\Scripts\python.exe -u -m src.train_robust --output-dir exp_robust_v2 --model resnet50 --seed 1337 --max-hours 1.25 --resume

# Compare fixed fusion weights on validation after both runs finish:
.\.venv\Scripts\python.exe -m src.fuse_models
```
