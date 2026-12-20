# Previous and expanded models combined

This is an optional validation-selected probability combination, not another training run. Its comparison was recorded while v4 was still training and before any new candidate's final test results were available. See [the expanded-stage protocol](../exp_robust_v4/README.md).

Compare previous-group weights 0, 0.25, 0.5, 0.75, and 1 on the fixed expanded validation partition. The previous group is the unchanged v3 predictor; the new group uses v6's selected member weights and member temperatures, with its optional extra group offset removed. Flatten active single-architecture members (maximum four), then fit one extra temperature/intercept on the separate calibration partition using the existing validation guard. Use the same unchanged overall and per-dataset acceptance checks and validation ranking as v4-v6. The provided movie comparison remains excluded from fitting, calibration, and selection.
