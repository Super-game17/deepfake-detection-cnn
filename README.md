# Deepfake Detector

Streamlit app for face-based deepfake detection in images and videos, using a retrained ConvNeXt-Tiny + ResNet-50 ensemble and optional Grad-CAM explanations. A separate reference comparison mode highlights changes between two versions of the same frame.

## Run on Windows

From the project folder:

```powershell
.\run_app.ps1
```

Open http://localhost:8501. The launcher uses this project's `.venv` even if another Python installation is on your PATH. Alternatively:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src/app.py
```

For a new environment (Python 3.10+):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
```

Place your trusted classifier checkpoint at `exp_convnext/best_model.pth`. Classifier weights and datasets are intentionally excluded from Git. For training/preprocessing dependencies, use `requirements.txt` instead. A CUDA-enabled PyTorch build is needed for GPU processing; CPU works without CUDA.

## Faster analysis

- **No model downloads during analysis.** A 233 KB YuNet face detector is bundled with its MIT license. The previous loader attempted to download the entire 289 MB `buffalo_l` pack, including unused face recognition and landmark models.
- **Scores appear before heatmaps.** Click **Generate heatmap** for an individual face when needed. Heatmaps and predictions stay visible across Streamlit reruns; changing the upload, detector, processing device, or crop setting invalidates the old result.
- **Automatic processing** uses CPU for small image batches, avoiding the first CUDA convolution startup. Videos use GPU when available. You can choose CPU or GPU in the sidebar.
- **Models are reused**, faces are classified in batches, and inference does not import training, TensorBoard, or data augmentation packages. Preprocessing matches the training transform (224 × 224, linear resize, ImageNet normalization).
- **Video work is bounded.** By default, up to 24 frames are sampled across the whole clip and up to four faces per frame are scored. Use the frame slider for more or fewer samples. Preview conversion is optional and does not block analysis. Temporary files and video handles are released after errors too.
- Videos with no detected faces return **no result**, rather than incorrectly reporting a real video with a zero fake score.

Measured locally on the two-face `Deepfake-Sample.jpg` (1280 × 720), Core Ultra 9 275HX, existing ConvNeXt weights: **0.84 s** for the first CPU analysis including detector/classifier loading, then **0.18–0.20 s** with cached models. With the activated retrained ensemble, the full app test measured **0.58 s** for first analysis and **0.18 s** for a cached analysis. These timings exclude app/Python startup. Warm GPU scoring with the original single model took **0.04–0.06 s**, but first CUDA scoring took about **19 s**, which is why automatic image processing uses CPU. Results depend on hardware, image size, and model availability.

### Existing SCRFD models

Choose **SCRFD (local model)** in the sidebar to use an installed detector. Only its detection ONNX file is loaded. Standard cache locations are supported:

```text
~/.insightface/models/buffalo_l/det_10g.onnx
~/.insightface/models/antelopev2/scrfd_10g_bnkps.onnx
```

Or set `DEEPFAKE_SCRFD_MODEL` to a local detection ONNX file before starting the app. This optional mode requires `insightface` and a compatible ONNX Runtime. Install only one of `onnxruntime` and `onnxruntime-gpu` in an environment to avoid their shared files overwriting each other. Missing SCRFD files produce an error immediately, without starting a download. Video CLI `--detector auto` prefers an installed SCRFD model and otherwise uses bundled YuNet.

## Compare with a known original

Choose **Compare versions**. Upload **Two files**, assigning the original reference yourself, or choose **Side-by-side image**, upload the comparison and indicate whether the original is on the **Left** or **Right**. Set the split between the versions, then click **Compare versions**. Use two versions of the same frame with enough shared background for automatic alignment. The optional matching-framing checkbox bypasses registration only when the images already line up.

The tool aligns background features, adjusts small exposure differences and maps local pixel changes. It uses CPU and bundled face detection, without loading classifier weights. Percentages describe changed image area, not a probability of forgery. The supplied original is not independently authenticated; movement, lighting and ordinary edits can also create differences. Unrelated scenes or insufficient shared detail are rejected.

On the user's known comparison, with the left version supplied as original, this located changes in 17.8% of the face region in **0.33 s** during the app check. This is a useful comparison with a reference, not a correction of the single-image classifier's false negative. See [the reference comparison check](reports/reference-comparison-results.md).

## Command line

Classify an **already cropped face** (CPU default; add `--device cuda` to override):

```powershell
.\.venv\Scripts\python.exe -m src.predict_image --image path/to/face.jpg
```

Analyze a bounded sample across a video:

```powershell
.\.venv\Scripts\python.exe -m src.video_inference --video path/to/video.mp4 --max-frames 24 --detector yunet
```

Generate a heatmap for a face crop:

```powershell
.\.venv\Scripts\python.exe -m src.gradcam --image path/to/face.jpg --device cpu
```

## Verification

The regression tests require the training augmentation dependencies from `requirements.txt` to verify numerical preprocessing parity:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Checks cover offline detection, preprocessing parity, input changes and result persistence, optional heatmaps, whole-video sampling, bounded batches, per-frame score aggregation, no-face videos, and resource cleanup after errors.

## Stronger training

The robust training pipeline prepares actor-separated holdouts, checks every selected image, removes conflicting labels/exact duplicates, balances videos and classes, and trains from clean ImageNet weights. It saves recoverable checkpoints, uses separate validation/calibration/test partitions, and compares the candidate with the original model before a possible switch.

**Completed run:** a 50/50 ConvNeXt-Tiny + ResNet-50 predictor is selected by `active_model.json`. Historical holdout video balanced accuracy improved from 92.76% to 95.43%; strict actor-holdout balanced accuracy was 91.43%, including 86.01% fake recall. These are reused research benchmarks, not a blind independent replication. See [the results and remaining failure](reports/robust-training-results.md). The user-supplied face-swap image still falls below the fake threshold.

**Additional paired-data run completed:** 5,349 public original/InSwapper pairs were prepared, keeping connected source-photo groups together. Two more models and validation-selected combinations were evaluated after approximately 65 minutes. The new fusion reached 99.08% balanced accuracy on the new image holdout, but FaceForensics fake recall declined from 83.65% to 81.76%, and it still missed the movie example. No candidate passed every deployment requirement, so **v3 remains active**. Source-photo grouping does not establish unseen-person accuracy. See [the expanded results and limitations](reports/expanded-training-results.md) and [the reproducible recipe](exp_robust_v4/README.md).

See [the complete experiment recipe](exp_robust_v1/README.md), including data limitations and the promotion policy. The app sidebar displays live training progress. A training run is not complete until `training_summary.json` is written.

```powershell
.\run_training.ps1
# Recover an interrupted run:
.\run_training.ps1 -Resume
```

Future exports include the manipulation method in crop filenames, preventing different methods with the same video stem from overwriting one another. Existing overwritten crops cannot be recovered without the raw videos.

## Interpretation

Scores are experimental model outputs, not verified probabilities or proof of authenticity. Low scores display **Authenticity unverified**, scores near the decision boundary display **Inconclusive**, and high scores display **Manipulation suspected**. The active classifier combines two newly trained models; its scores use calibration fitted on held-out crops. YuNet and SCRFD can produce different crops, which can change classification scores; validation metrics obtained with one detector do not establish performance with the other. Sampling may miss brief manipulations. Compression, tiny faces, and manipulation methods absent from training can reduce reliability.

**Known accuracy failure:** the original model, active retrained predictor and expanded-data candidates all miss the user-reported manipulated face in `Deepfake-Sample.jpg`. The active predictor gives that face a manipulation score of 22.97%, still below the fake threshold. Functional tests and improved benchmark performance do not establish correctness on this example. The separate **Compare versions** mode can locate visible changes when an original reference is available. See [the original accuracy investigation](reports/accuracy-investigation.md) and [the expanded retraining results](reports/expanded-training-results.md).

Run a separate, reproducible accuracy audit on labeled validation crops:

```powershell
.\.venv\Scripts\python.exe -m src.audit_model --metadata data/processed/metadata.csv
```

The audit balances dataset/class buckets and samples one frame per video. It does not change thresholds or weights, and does not measure performance on unknown manipulation methods.

Bundled detector: [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), with source, checksum, and license in `assets/yunet/`.
