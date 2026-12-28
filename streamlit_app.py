"""
Streamlit demo: upload a solar cell EL image, get an instant defect
classification with a Grad-CAM visual explanation.

Run with: streamlit run app/streamlit_app.py
"""
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
sys.path.append(str(PROJECT_ROOT))
sys.path.append(str(APP_DIR))

import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

from models.gradcam import get_model, make_gradcam_heatmap, make_occlusion_map, LAST_INFO
from viz_utils import make_overlay

IMG_SIZE = 96
THRESHOLD = 0.226          # calibrated on validation set, see models/evaluate.py
BORDERLINE_MARGIN = 0.01   # scores within +/- this of the threshold are "borderline"
DISPLAY_SIZE = 384

# Sample images live inside the project so they work on any machine / host.
# Copy two images from data/elpv_raw/images/ into app/samples/ and rename them:
#   cell0001.png -> defective.png   |   cell0004.png -> functional.png
SAMPLE_DIR = APP_DIR / "samples"
DEFECTIVE_SAMPLE = SAMPLE_DIR / "defective.png"
FUNCTIONAL_SAMPLE = SAMPLE_DIR / "functional.png"

st.set_page_config(page_title="Solar Panel Defect Detector", page_icon="☀️", layout="centered")
st.title("☀️ Solar Panel Defect Detection")
st.caption("Upload an electroluminescence (EL) image of a solar cell to check for defects.")

with st.sidebar:
    st.header("About")
    st.write(
        "This model was trained on the public ELPV electroluminescence solar "
        "cell dataset (2,624 real images) using a CNN trained from scratch. "
        "It classifies cells as **functional** or **defective** and shows a "
        "Grad-CAM heatmap explaining which regions drove the decision."
    )
    st.metric("Test ROC-AUC", "0.743")
    st.metric("Calibrated decision threshold", f"{THRESHOLD}")
    st.caption(
        "The score is a model output tuned for defect recall, not a calibrated "
        "probability. Only its position relative to the threshold matters."
    )
    METHOD_OCC = "Occlusion sensitivity"
    METHOD_CAM = "Grad-CAM"
    method = st.radio(
        "Explanation method",
        [METHOD_OCC, METHOD_CAM],
        help=(
            "Occlusion greys out patches of the image and measures how the score "
            "changes, so it also catches defects that appear as dark regions. "
            "Grad-CAM uses the gradients of the last conv layer."
        ),
    )


@st.cache_resource
def load_model():
    return get_model()


def score_bar(score, threshold):
    """Bar where the decision threshold sits at the 50% mark."""
    pos = min(max(score / (2 * threshold), 0.0), 1.0) * 100
    fill = "#d9534f" if score >= threshold else "#3fb37f"
    st.markdown(
        f"""
        <div style="position:relative;height:14px;background:#262730;border-radius:7px;margin:8px 0 2px 0;">
          <div style="width:{pos:.1f}%;height:100%;background:{fill};border-radius:7px;"></div>
          <div style="position:absolute;left:50%;top:-4px;width:2px;height:22px;background:#fafafa;"></div>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:12px;color:#9a9a9a;">
          <span>0</span><span>threshold {threshold}</span><span>{2 * threshold:.3f}+</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


uploaded = st.file_uploader("Upload a cell image (PNG/JPG)", type=["png", "jpg", "jpeg"])

# Also offer a couple of built-in sample images so the demo works without an upload
st.write("Or try a sample from the test set:")
col1, col2 = st.columns(2)
sample_path = None
if col1.button("Sample: defective cell"):
    sample_path = DEFECTIVE_SAMPLE
if col2.button("Sample: functional cell"):
    sample_path = FUNCTIONAL_SAMPLE

# Get the raw image bytes directly: no temp file, no hardcoded paths.
image_bytes = None
if uploaded is not None:
    image_bytes = uploaded.getvalue()
elif sample_path is not None:
    if sample_path.exists():
        image_bytes = sample_path.read_bytes()
    else:
        st.error(f"Sample image not found: {sample_path}. Add it to the app/samples/ folder.")

if image_bytes:
    model = load_model()

    # decode_image handles both PNG and JPG uploads
    img = tf.io.decode_image(image_bytes, channels=1, expand_animations=False)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img_array = (img / 255.0).numpy()

    if method == METHOD_OCC:
        heatmap, prob = make_occlusion_map(img_array, model)
    else:
        heatmap, prob = make_gradcam_heatmap(img_array, model)
    prob = float(prob)
    original_img, overlay_img = make_overlay(img_array, heatmap, out_size=DISPLAY_SIZE)

    diff = prob - THRESHOLD
    if abs(diff) <= BORDERLINE_MARGIN:
        label = "🟡 Borderline"
        verdict = "borderline"
    elif diff > 0:
        label = "🔴 Defective"
        verdict = "defective"
    else:
        label = "🟢 Functional"
        verdict = "functional"

    c1, c2 = st.columns(2)
    with c1:
        st.image(original_img, caption="Original EL image", width="stretch")
    with c2:
        st.image(
            overlay_img,
            caption=f"{method}: regions with the most influence (relative)",
            width="stretch",
        )

    if LAST_INFO.get("abs_fallback"):
        st.caption(
            "Note: no region of this image pushes the score toward 'defective', so the "
            "heatmap shows the regions pushing it toward 'functional' (the evidence "
            "behind the healthy call) instead."
        )

    st.subheader(f"Prediction: {label}")
    st.write(f"Defect score: **{prob:.3f}** (decision threshold: {THRESHOLD})")
    score_bar(prob, THRESHOLD)

    if verdict == "defective":
        st.warning(
            "This cell shows patterns consistent with a defect (e.g. microcrack, "
            "finger interruption, or hotspot). The highlighted region above shows "
            "where the model focused its decision. Recommend manual inspector review."
        )
    elif verdict == "borderline":
        st.info(
            "The score is very close to the decision threshold, so the model is "
            "not confident either way. Treat this cell as uncertain and "
            "recommend manual inspector review."
        )
    else:
        st.success("No strong defect signature detected in this cell.")
else:
    st.info("Upload an image or click a sample button above to see a prediction.")