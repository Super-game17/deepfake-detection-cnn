"""Streamlit flow for comparing a supplied original with another version."""

import hashlib
from io import BytesIO
import time

import numpy as np
from PIL import Image, ImageOps
import streamlit as st

from src.reference_comparison import compare_versions, split_versions


def _read_image(payload):
    return np.array(ImageOps.exif_transpose(Image.open(BytesIO(payload))).convert("RGB"))


def comparison_panel(load_detector):
    st.subheader("Compare with an original")
    st.write("Use two versions of the same frame. Supply the version you trust as the original; "
             "this tool lines up the background and highlights visible changes.")
    layout = st.radio("Comparison layout", ["Two files", "Side-by-side image"], horizontal=True)
    settings = [layout]
    payloads = []
    if layout == "Two files":
        original = st.file_uploader("Original reference", type=["jpg", "jpeg", "png"], key="compare-original")
        candidate = st.file_uploader("Version to compare", type=["jpg", "jpeg", "png"], key="compare-candidate")
        if original is not None and candidate is not None:
            payloads = [original.getvalue(), candidate.getvalue()]
    else:
        upload = st.file_uploader("Image containing both versions", type=["jpg", "jpeg", "png"], key="compare-pair")
        side = st.radio("Original is on the", ["Left", "Right"], horizontal=True)
        split = st.slider("Split position (%)", 10, 90, 50,
                          help="Place the divider between the two versions.")
        settings.extend([side, split])
        if upload is not None:
            payloads = [upload.getvalue()]
    already_aligned = st.checkbox("The images already line up", key="compare-aligned",
                                 help="Only select this for matching dimensions and exactly the same framing. "
                                      "Otherwise the background is used to line them up automatically.")
    settings.append(already_aligned)
    if not payloads:
        st.session_state.pop("comparison_result", None)
        return
    # Hash each file separately so different pairs cannot share a concatenation.
    key = hashlib.sha256((str(settings) + str([hashlib.sha256(item).hexdigest()
                                              for item in payloads])).encode()).hexdigest()
    if st.session_state.get("comparison_result", {}).get("key") != key:
        st.session_state.pop("comparison_result", None)
    try:
        if layout == "Two files":
            reference, candidate = map(_read_image, payloads)
        else:
            pair = _read_image(payloads[0])
            preview = Image.fromarray(pair)
            preview.thumbnail((800, 450))
            st.image(preview, caption="Supplied comparison", width="content")
            reference, candidate = split_versions(pair, split / 100, side.lower())
    except Exception as error:
        st.error(f"Could not read the comparison: {error}")
        return
    if st.button("Compare versions", type="primary"):
        start = time.perf_counter()
        try:
            with st.status("Comparing versions...", expanded=True) as status:
                st.write("Lining up the scene and locating visual differences...")
                result = compare_versions(reference, candidate, load_detector("cpu", "yunet"), already_aligned)
                result.update(key=key, elapsed_seconds=time.perf_counter() - start)
                st.session_state.comparison_result = result
                status.update(label="Comparison complete", state="complete", expanded=False)
        except Exception as error:
            st.error(f"Could not compare these versions: {error}")
    result = st.session_state.get("comparison_result")
    if not result:
        return
    st.caption(f"Completed in {result['elapsed_seconds']:.2f} s · Reference comparison · CPU")
    left, right = st.columns(2)
    for column, field, caption in [(left, "reference", "Supplied original reference"),
                                   (right, "aligned_candidate", "Other version, lined up with the reference")]:
        preview = Image.fromarray(result[field])
        preview.thumbnail((440, 440))
        column.image(preview, caption=caption, width="content")
    if result["limited_background"]:
        st.warning("Too little background is visible to separate face changes from general image differences.")
    st.metric("Area with visual differences", f"{result['changed_fraction']:.1%}")
    if any(region["differences_located"] for region in result["face_regions"]):
        st.info("Local visual changes located in a face region.")
    elif result["face_regions"]:
        st.info("No clear local face change located. This does not verify authenticity.")
    else:
        st.info("No face region found. The map shows differences across the scene.")
    preview = Image.fromarray(result["overlay"])
    preview.thumbnail((640, 720))
    st.image(preview, caption="Red: visual differences after alignment and exposure adjustment", width="content")
    for index, region in enumerate(result["face_regions"], start=1):
        if region["comparable"]:
            st.caption(f"Face region {index}: {region['changed_fraction']:.1%} of its visible area differs.")
        else:
            st.caption(f"Face region {index}: insufficient overlap or background for a local conclusion.")
    alignment = result["alignment"]
    if alignment["method"] == "background_features":
        st.caption(f"Background alignment: {alignment['inliers']} consistent matches out of "
                   f"{alignment['matches']} · Shared area: {result['overlap']:.0%}")
    st.caption("These percentages measure changed pixels, not a probability of manipulation. "
               "Motion, lighting, compression and ordinary edits can also create differences. "
               "The supplied reference is not independently authenticated.")

