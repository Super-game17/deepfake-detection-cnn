import hashlib
import json
from io import BytesIO
from pathlib import Path
import subprocess
import tempfile
import time

import cv2
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import torch

from src.app_runtime import ensure_inference_runtime

# Refresh before binding function aliases: the server may predate the selected
# checkpoint format even when Streamlit has rerun this entry point.
INFERENCE_RUNTIME_VERSION = 3
ensure_inference_runtime(INFERENCE_RUNTIME_VERSION)

from src.face_detector import create_face_detector
from src.inference import MAX_FACES, crop_faces_bgr, gradcam_overlay, predict_faces
from src.model_utils import DEFAULT_CHECKPOINT, configure_runtime, load_checkpoint
from src.model_registry import ensure_active_checkpoint, may_be_downloaded
from src.prediction import summarize_prediction
from src.video_inference import analyze_video_frames

ROOT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = DEFAULT_CHECKPOINT
VIDEO_MIME_TYPES = {".avi": "video/x-msvideo", ".mov": "video/quicktime", ".mp4": "video/mp4"}


@st.cache_resource(show_spinner=False)
def load_classifier(checkpoint_path, device_name, checkpoint_version=None):
    configure_runtime()
    return load_checkpoint(checkpoint_path, torch.device(device_name), allow_pickle=not may_be_downloaded())[0]


@st.cache_resource(show_spinner=False)
def load_detector(device_name, backend="yunet"):
    return create_face_detector(device_name, backend)


def get_video_mime_type(filename):
    return VIDEO_MIME_TYPES.get(Path(filename).suffix.lower(), "video/mp4")


@st.cache_data(show_spinner=False, max_entries=2, ttl=600)
def convert_video_for_preview(video_bytes, suffix):
    """Only convert when requested; preview must never delay analysis."""
    import imageio_ffmpeg

    with tempfile.TemporaryDirectory(prefix="deepfake-preview-") as folder:
        input_path = Path(folder) / f"input{suffix}"
        output_path = Path(folder) / "preview.mp4"
        input_path.write_bytes(video_bytes)
        try:
            subprocess.run([
                imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                "-i", str(input_path), "-c:v", "libx264", "-preset", "veryfast",
                "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac",
                "-movflags", "+faststart", str(output_path),
            ], check=True, capture_output=True, timeout=90)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Preview conversion timed out. You can still analyze the original video.") from error
        except subprocess.CalledProcessError as error:
            raise RuntimeError("Could not convert this preview. You can still analyze the original video.") from error
        return output_path.read_bytes()


def show_verdict(fake_prob, thresholds=(0.4, 0.6)):
    low, high = thresholds
    summary = summarize_prediction(float(fake_prob), low, high)
    st.metric("Manipulation score", f"{fake_prob:.1%}")
    getattr(st, summary.level)(summary.label)
    st.caption(summary.message)
    st.caption(f"Calibrated model score. Uncertain between {low:.0%} and {high:.0%}. "
               "A detector score is evidence, not proof.")


def timeline_figure(people, high):
    """Per-person score over time. Matplotlib avoids Streamlit's pyarrow charts."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7, 2.6), dpi=110)
    axis = figure.subplots()
    for person in people:
        axis.plot(person["times"], person["scores"], marker="o", markersize=3, linewidth=1.5,
                  label=person.get("label", f"Person {person['id']}"))
    axis.axhline(high, color="0.4", linestyle="--", linewidth=1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Time in video (s)")
    axis.set_ylabel("Manipulation score")
    axis.grid(alpha=0.3)
    if len(people) > 1:
        axis.legend(loc="upper right", fontsize=8, frameon=False)
    figure.tight_layout()
    return figure


def model_thresholds(model, video=False):
    """Uncertain-zone bounds from the checkpoint: face-level for images, and
    bounds fitted on per-video mean scores for videos when the model has them."""
    face = tuple(getattr(model, "decision_thresholds", (0.4, 0.6)))
    return tuple(getattr(model, "video_decision_thresholds", face)) if video else face


@st.fragment(run_every="15s")
def training_status_panel():
    paths = list(ROOT_DIR.glob("exp_*/status.json"))
    if not paths:
        return
    path = max(paths, key=lambda candidate: candidate.stat().st_mtime)
    try:
        status = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    labels = {"training": "Training a new model", "validating": "Checking validation data",
              "calibrating": "Calibrating model scores", "testing": "Testing the candidate",
              "selecting_fusion": "Comparing model combinations",
              "comparing_baseline": "Comparing with the previous model", "complete": "Training finished",
              "failed": "Training needs attention", "interrupted": "Training interrupted"}
    state = status.get("state", "training")
    st.caption(labels.get(state, state))
    if state == "training":
        st.caption(f"Epoch {status.get('epoch', 1)} of up to {status.get('epochs', 24)}")
        total = max(1, status.get("total_steps", 1))
        st.progress(min(1.0, status.get("global_step", 0) / total))
    st.caption(f"Elapsed: {status.get('elapsed_seconds', 0) / 60:.0f} minutes")


def show_heatmap(result, face, index, model_version, device_name):
    overlays = result.setdefault("heatmaps", {})
    if index not in overlays and st.button("Generate heatmap", key=f"heatmap-{result['key']}-{index}"):
        try:
            with st.spinner("Generating explanation..."):
                model = load_classifier(CHECKPOINT_PATH, device_name, model_version)
                _, _, overlay = gradcam_overlay(model, face, device_name,
                                                result["probabilities"][index])
                overlays[index] = overlay
        except Exception as error:
            st.warning(f"The prediction is ready, but its heatmap could not be generated: {error}")
    if index in overlays:
        st.image(overlays[index], caption="Grad-CAM: regions influencing this prediction", width=300)


def image_panel(device_name, model_version, detector_backend="yunet"):
    uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"], key="image-upload")
    already_cropped = st.checkbox("This image is already a cropped face (skip face detection)")
    if uploaded is None:
        st.session_state.pop("image_result", None)
        return
    image_bytes = uploaded.getvalue()
    key = hashlib.sha256(image_bytes + str((already_cropped, model_version, device_name, detector_backend)).encode()).hexdigest()
    if st.session_state.get("image_result", {}).get("key") != key:
        st.session_state.pop("image_result", None)
    try:
        image_rgb = np.array(ImageOps.exif_transpose(Image.open(BytesIO(image_bytes))).convert("RGB"))
    except Exception as error:
        st.error(f"Unreadable image: {error}")
        return
    preview = Image.fromarray(image_rgb)
    preview.thumbnail((600, 600))
    st.image(preview, caption="Original image", width="content")
    if st.button("Analyze image", type="primary"):
        start = time.perf_counter()
        try:
            with st.status("Analyzing image...", expanded=True) as status:
                if already_cropped:
                    crops, total, detector_name = [image_rgb], 1, "Cropped face"
                else:
                    st.write("Finding faces...")
                    detector = load_detector(device_name, detector_backend)
                    crops, total = crop_faces_bgr(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), detector)
                    detector_name = detector.name
                thresholds = (0.4, 0.6)
                if crops:
                    st.write("Scoring faces... First use may take longer while the classifier starts.")
                    model = load_classifier(CHECKPOINT_PATH, device_name, model_version)
                    probabilities = predict_faces(model, crops, device_name).tolist()
                    thresholds = model_thresholds(model)
                else:
                    probabilities = []
                st.session_state.image_result = {
                    "key": key, "crops": crops, "total": total, "probabilities": probabilities,
                    "thresholds": thresholds,
                    "detector": detector_name, "elapsed_seconds": time.perf_counter() - start,
                }
                status.update(label="Analysis complete", state="complete", expanded=False)
        except Exception as error:
            st.error(f"Could not analyze this image: {error}")
    result = st.session_state.get("image_result")
    if not result:
        return
    st.caption(f"Completed in {result['elapsed_seconds']:.2f} s · Face detector: {result['detector']}")
    if not result["crops"]:
        st.warning("No usable face detected. For a close-up face crop, tick the checkbox above and try again.")
        return
    if result["total"] > 1:
        st.info(f"{result['total']} usable faces found. Showing up to {MAX_FACES}, largest first.")
    for index, (face, probability) in enumerate(zip(result["crops"], result["probabilities"])):
        st.subheader(f"Face {index + 1}")
        left, right = st.columns([1, 2])
        face_preview = Image.fromarray(face)
        face_preview.thumbnail((224, 280))
        left.image(face_preview, caption="Analyzed face", width="content")
        with right:
            show_verdict(probability, result.get("thresholds", (0.4, 0.6)))
        show_heatmap(result, face, index, model_version, device_name)


def video_panel(device_name, model_version, detector_backend="yunet"):
    uploaded = st.file_uploader("Choose a video", type=["mp4", "avi", "mov"], key="video-upload")
    max_frames = st.select_slider("Frames to sample", options=[8, 12, 24, 40, 60], value=24,
                                 help="More samples cover more moments, but take longer. Samples span the whole clip.")
    if uploaded is None:
        st.session_state.pop("video_result", None)
        return
    video_bytes = uploaded.getvalue()
    suffix = Path(uploaded.name).suffix.lower()
    if suffix not in VIDEO_MIME_TYPES:
        st.error("Unsupported video format.")
        return
    key = hashlib.sha256(video_bytes + str((max_frames, model_version, device_name, detector_backend)).encode()).hexdigest()
    if st.session_state.get("video_result", {}).get("key") != key:
        st.session_state.pop("video_result", None)
    st.video(video_bytes, format=get_video_mime_type(uploaded.name))
    with st.expander("Preview does not play?"):
        st.caption("Analysis works without a playable preview. Convert a copy only if needed.")
        if st.button("Create compatible preview"):
            try:
                with st.spinner("Preparing preview..."):
                    st.video(convert_video_for_preview(video_bytes, suffix), format="video/mp4")
            except Exception as error:
                st.warning(str(error))
    if st.button("Analyze video", type="primary"):
        start = time.perf_counter()
        try:
            with st.status("Analyzing video...", expanded=True) as status:
                st.write("Preparing classifier and face detector...")
                model = load_classifier(CHECKPOINT_PATH, device_name, model_version)
                detector = load_detector(device_name, detector_backend)
                progress = st.progress(0.0, text="Sampling frames across the clip...")
                with tempfile.TemporaryDirectory(prefix="deepfake-video-") as folder:
                    video_path = Path(folder) / f"upload{suffix}"
                    video_path.write_bytes(video_bytes)
                    result = analyze_video_frames(
                        video_path, model, detector, device_name, max_frames=max_frames,
                        progress_callback=lambda value, count: progress.progress(
                            value, text=f"Sampled {count} frames"),
                    )
                result.update(key=key, detector=detector.name, thresholds=model_thresholds(model, video=True),
                              elapsed_seconds=time.perf_counter() - start)
                st.session_state.video_result = result
                status.update(label="Analysis complete", state="complete", expanded=False)
        except Exception as error:
            st.error(f"Could not analyze this video: {error}")
    result = st.session_state.get("video_result")
    if not result:
        return
    st.caption(f"Completed in {result['elapsed_seconds']:.2f} s · Face detector: {result['detector']}")
    if result["fake_probability"] is None:
        st.warning("No usable face detected in the sampled frames.")
        return
    thresholds = result.get("thresholds", (0.4, 0.6))
    people = result.get("people", [])
    st.subheader("Video verdict")
    st.caption("Decided by the most suspicious person. Faces that could not be followed across sampled "
               "frames are pooled; one face seen once never decides alone when other frames have faces.")
    show_verdict(result["fake_probability"], thresholds)
    st.write(f"Faces found in {result['frames']} of {result['sampled_frames']} sampled frames.")
    if people:
        st.subheader("Score timeline")
        st.pyplot(timeline_figure(people, thresholds[1]), clear_figure=True)
        st.caption(f"Dashed line: {thresholds[1]:.0%}. Scores above it look manipulated at that moment; "
                   "sampling can miss short manipulations.")
    for person in sorted(people, key=lambda item: item["fake_probability"], reverse=True):
        label = person.get("label", f"Person {person['id']}")
        if person["id"] == result.get("decisive_person"):
            label += " (decides the verdict)"
        elif not person.get("counts_for_verdict", True):
            label += " (seen once; not used for the verdict)"
        st.subheader(label)
        left, right = st.columns([1, 2])
        left.image(person["preview"], caption=f"Seen in {person['frames']} sampled frames", width=180)
        with right:
            show_verdict(person["fake_probability"], thresholds)
    face = result["best_crop"]
    st.subheader("Explanation")
    st.image(face, caption="Most suspicious moment of the deciding person", width=224)
    result["probabilities"] = [result["best_probability"]]
    show_heatmap(result, face, 0, model_version, device_name)


def main():
    global CHECKPOINT_PATH
    st.set_page_config(page_title="Deepfake Detector", page_icon="🔎", layout="wide")
    st.title("Deepfake Detector")
    st.caption("Analyze faces in images and videos. Generate a heatmap when you want an explanation.")
    mode = st.radio("Input type", ["Image", "Video", "Compare versions"], horizontal=True)
    if mode == "Compare versions":
        from src.comparison_ui import comparison_panel

        st.sidebar.write("Processing: **CPU**")
        st.sidebar.caption("Compare two versions using a supplied original reference.")
        configure_runtime()
        comparison_panel(load_detector)
        return
    has_gpu = torch.cuda.is_available()
    choices = ["Automatic", "GPU", "CPU"] if has_gpu else ["Automatic", "CPU"]
    processing = st.sidebar.selectbox("Processing preference", choices)
    # Small image batches finish sooner on CPU than waiting for CUDA's first
    # convolution setup. Video batches benefit from the available GPU.
    device_name = "cuda" if has_gpu and (processing == "GPU" or
                  (processing == "Automatic" and mode == "Video")) else "cpu"
    st.sidebar.write(f"Processing: **{'GPU' if device_name == 'cuda' else 'CPU'}**")
    if has_gpu:
        st.sidebar.caption(torch.cuda.get_device_name())
    st.sidebar.caption("Automatic uses CPU for quick image results and GPU for video batches when available.")
    detection = st.sidebar.selectbox("Face detection", ["Fast (offline)", "SCRFD (local model)"],
                                    help="Fast works immediately. SCRFD needs an already installed model and may produce different crops.")
    detector_backend = "yunet" if detection == "Fast (offline)" else "scrfd"
    st.sidebar.caption("Predictions stay visible while you explore heatmaps. Models are reused between analyses.")
    with st.sidebar:
        training_status_panel()
    try:
        with st.spinner("Preparing the classifier (first start downloads it once)..."):
            CHECKPOINT_PATH = ensure_active_checkpoint()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Could not open the selected classifier: {error}")
        return
    st.sidebar.caption("Prediction model: retrained" if CHECKPOINT_PATH != DEFAULT_CHECKPOINT else "Prediction model: original")
    if not CHECKPOINT_PATH.is_file():
        st.error("Classifier missing. See README: Model file.")
        return
    info = CHECKPOINT_PATH.stat()
    model_version = (info.st_mtime_ns, info.st_size, INFERENCE_RUNTIME_VERSION)
    if mode == "Image":
        image_panel(device_name, model_version, detector_backend)
    else:
        video_panel(device_name, model_version, detector_backend)
    st.divider()
    st.caption("This classifier can miss manipulated faces. A low score does not verify authenticity. "
               "Cropping, compression, face size, "
               "and manipulation methods outside the training data can affect results.")


if __name__ == "__main__":
    main()
