# Deepfake Detector

Face-based deepfake detection for images and videos: a face detector (YuNet) finds faces, a CNN
(ConvNeXt-Tiny) scores each face, and Grad-CAM shows which regions drove the score. A Streamlit app
wraps it, and a separate mode compares two versions of the same frame.

> **A detector score is evidence, not proof.** The model only knows the manipulation methods it was
> trained on (FaceForensics++ methods, Celeb-DF, InSwapper). It can miss new generators,
> diffusion-made faces and heavily compressed media, and it can flag real faces. Read the
> [results](#results) and [limitations](#limitations) before relying on it.

## Run the app

Windows, from the project folder (uses the project's `.venv`):

```powershell
.\run_app.ps1
```

New environment (Python 3.10+):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run src/app.py
```

Open http://localhost:8501.

### Model file

`active_model.json` names the classifier the app loads, with its SHA-256. The current model,
`models/deepfake_detector_v8.pth` (ConvNeXt-Tiny, FP16, 56 MB), is committed to the repository, so
Streamlit Community Cloud works without extra setup. If you host the file elsewhere, add `"url"` to
`active_model.json` or set the `MODEL_URL` environment variable: the app downloads it once, checks the
SHA-256 (registry URL only), and loads it **without pickle code** (`torch.load(weights_only=True)`).
Only point `MODEL_URL` at a file you trust.

## What the app shows

- **Per face:** a calibrated manipulation score and a verdict: **Likely fake**, **Uncertain** or
  **Likely real**. The *Uncertain* zone is not hard-coded: it is derived on validation data so that, on
  that data, at least 90% of faces called *Likely fake* are fake and at least 90% called *Likely real*
  are real (class-balanced). The bounds are stored in the model file.
- **Videos:** frames are sampled across the whole clip and each face is **tracked as a person**. Each
  person gets a score (mean over the frames where they appear). The video verdict comes from the
  **most suspicious person** seen in at least two sampled frames, so one swapped face is not diluted by
  real faces around it. A **score timeline** per person shows when the score is high.
- **Heatmap (Grad-CAM):** on demand. For an ensemble, member heatmaps are averaged with the ensemble
  weights. Heatmaps show what influenced the score; they do not prove where a manipulation is.
- **Compare versions:** with a known original, aligns the two images and maps changed regions. See
  [the reference comparison check](reports/reference-comparison-results.md).

## Results

Full tables (per method, robustness, skin tone, historical holdout):
[reports/v8-results.md](reports/v8-results.md), generated from the evaluation JSON files in `reports/`.
Units are videos (mean crop score) for FF++ and Celeb-DF and single photos for InSwapper; 95% intervals
resample whole identity groups.

**Held-out test sets** (people never seen in training; threshold 0.5):

| Model | FF++ AUC | Celeb-DF AUC | InSwapper AUC | FF++ fake recall |
|---|---|---|---|---|
| **v8 (this app)** | 0.960 [0.942–0.977] | 0.995 [0.980–1.000] | 0.998 [0.993–1.000] | 84.6% |
| v3 ensemble (previous app model) | 0.965 [0.943–0.982] | 0.997 [0.989–1.000] | 0.781 [0.760–0.800] | 85.1% |

- On FF++ and Celeb-DF, v8 and v3 are equivalent: the intervals overlap.
- On InSwapper photos, v8 is much better because it was trained on other InSwapper photos. v3 never saw
  that method.
- v8 is one ConvNeXt-Tiny (56 MB in FP16) instead of a two-model ensemble, so it loads and runs faster.

**Cross-dataset check (closest to unseen content):** a model trained on FF++ only reaches AUC
0.796 [0.604–0.916] on Celeb-DF and 0.893 [0.878–0.910] on InSwapper. Without synthetic blends it reaches
0.697 and 0.822. Blends were therefore kept for v8. The choice was made on validation data
([reports/v8-blend-decision.json](reports/v8-blend-decision.json)), not test data. Expect accuracy well
below the in-domain numbers on manipulation methods the model has not seen.

**Weak spots:**
- **FF++ NeuralTextures:** 78.9% fake recall. It changes expressions, not identity.
- **FaceSwap and Deepfakes:** too few test videos (3 and 1) to measure.
- **Strong down-scaling:** a face resized to 64 px drops InSwapper AUC to about 0.5 (chance) and FF++
  AUC to 0.83.
- **Blur:** blur (sigma 2) drops FF++ AUC to 0.77 and InSwapper AUC to 0.73.
- **JPEG:** quality 30 lowers FF++ AUC to 0.89; Celeb-DF and InSwapper change little. Screenshot-like
  processing changes little.

**Known miss:** in the user-annotated movie face swap (`data/regression_cases/`), v8 scores the swapped
face 4.5%, which is a miss. v3 scored it 17.4%. The FF++-only models scored it 43.8% (with blends) and
80.2% (without). This is one example, so it was not used to choose a model. It shows that a face swap
unlike the training data can get a low score.

**Uncertain zone** (stored in the model, derived per dataset on validation):
- Faces: *Likely real* at or below 11.3%, *Likely fake* at or above 62.5%.
- Videos: *Likely real* at or below 26.3%, *Likely fake* at or above 58.3%.

## How the model was trained (v8)

All steps are scripted and reproducible:

1. **Data** (`python -m src.prepare_v8`): FaceForensics++ (c23) and Celeb-DF v2 face crops, plus
   5,349 public original/InSwapper photo pairs.
   - FF++ crops of different manipulation methods had been exported to the same file names, so later
     methods overwrote earlier ones and their labels were wrong. Method labels are **recovered** from
     export order and confirmed with file timestamps (`data_summary.json → provenance_recovery`).
   - Only SCRFD crops are kept. Haar crops include frames where no face is found.
   - DeepFakeDetection fakes are dropped: the data has **no** DeepFakeDetection real videos, so the
     model could learn "this studio = fake".
   - Every crop must contain a face confirmed by YuNet.
   - InSwapper pairs are re-cropped with the **same crop rule as the app** (`reports/crop-geometry.json`).
     A real photo and its fake share one crop box.
2. **Splits:** people (actors) never cross train / validation / calibration / test. Photo groups of the
   InSwapper pairs never cross splits. The partitions are the same as for the earlier v3 model.
3. **Training** (`python -m src.train_robust`): ImageNet-pretrained ConvNeXt-Tiny, balanced sampling
   over dataset, class and video, augmentations for compression/resizing/blur, optional synthetic
   blends, EMA weights. The checkpoint is chosen **on validation only**; scores are calibrated
   (temperature) on a separate calibration split. Test sets are opened once, at the end.
4. **Evaluation** (`python -m src.evaluate`): per dataset and per manipulation method, video-level
   AUC, balanced accuracy, recalls, EER, bootstrap 95% intervals, a robustness suite (JPEG,
   down-scaling, blur, noise, re-upload, screenshot-like) and a skin-tone breakdown.
5. **Packaging** (`python -m src.finalize_model`): validation-derived decision bounds, FP16 weights
   (scores checked against FP32), registry update.

Reproduce:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe -m src.prepare_v8 --output exp_v8_data
.\.venv\Scripts\python.exe -m src.train_robust --output-dir exp_v8_final --manifest-from exp_v8_data --synthetic-probability 0.15 --skip-baseline --max-hours 1.0
.\.venv\Scripts\python.exe -m src.evaluate --checkpoint exp_v8_final/best_model.pth --manifest exp_v8_data/manifest.csv.gz --output reports/eval_v8_final.json
.\.venv\Scripts\python.exe -m src.finalize_model --checkpoint exp_v8_final/best_model.pth --manifest exp_v8_data/manifest.csv.gz --output models/deepfake_detector_v8.pth --evaluation reports/eval_v8_final.json
```

Cross-dataset check: add `--train-datasets faceforensics` to train on FF++ only, then read the
Celeb-DF and InSwapper rows of the evaluation. The raw data is not in the repository.

## Limitations

- **Unknown generators:** no diffusion-made, GAN-generated or recent face-swap tools are in the
  training or test data. Expect lower accuracy on them.
- **FF++ coverage:** the recovered data has very few *Deepfakes* and *FaceSwap* videos (most of
  their crops were overwritten before this work). Re-exporting crops from the raw videos would fix it.
- **Resolution:** training crops are 224×224 from compressed (c23) video. Fine detail at higher
  resolution is not used.
- **Benchmarks are not the real world:** test sets come from the same datasets as training. The
  cross-dataset rows are the better guide to unseen content.
- **Faces only:** a manipulated background, voice or body is not analysed. Tiny, profile or occluded
  faces may be skipped or scored unreliably.
- **Skin tone:** the breakdown uses a rough colour proxy (ITA) and small groups. It cannot show that
  the model is fair.
- **Multi-person videos:** the video verdict is the highest person score, which catches one swapped
  face among real ones but also raises false alarms when many real people appear. The video bounds were
  derived on single-person validation videos. Fast motion or cuts can split one person into several
  short tracks; faces seen only once are pooled.

## Command line

```powershell
# Already-cropped face
.\.venv\Scripts\python.exe -m src.predict_image --image path/to/face.jpg
# Video (samples frames across the clip)
.\.venv\Scripts\python.exe -m src.video_inference --video path/to/video.mp4 --max-frames 24 --detector yunet
# Heatmap for a face crop
.\.venv\Scripts\python.exe -m src.gradcam --image path/to/face.jpg --device cpu
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Repository layout

- `src/` – app, inference, training, evaluation. Older experiment scripts (`train_model.py`,
  `preprocess*.py`, `fuse_models.py`, …) are kept for the history of earlier models.
- `exp_v8_*` – v8 run configurations, histories and summaries (weights and manifests are not committed).
- `exp_robust_v*`, `exp_gend_v1` – earlier experiments and their write-ups.
- `reports/` – evaluation results; `reports/original_model/` holds the first model's metrics.
- `assets/yunet/` – bundled [OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
  face detector (MIT licence, checksum included).

### Optional SCRFD detector

Choose **SCRFD (local model)** in the sidebar to use an installed InsightFace detector
(`~/.insightface/models/buffalo_l/det_10g.onnx`, or set `DEEPFAKE_SCRFD_MODEL`). It needs
`insightface` and ONNX Runtime. The app never downloads it. The v8 crop rule was measured for YuNet;
SCRFD boxes differ slightly, which can change scores.
