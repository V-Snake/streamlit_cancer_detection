import os
import uuid
from datetime import datetime

import numpy as np
import pandas as pd
import altair as alt
from PIL import Image
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess

try:
    from streamlit_drawable_canvas import st_canvas
    CANVAS_AVAILABLE = True
except Exception:
    CANVAS_AVAILABLE = False

APP_DIR = os.path.dirname(__file__)
EXPORTS_DIR = os.path.join(APP_DIR, "exports_streamlit")
MODELS = {
    "seg": os.path.join(EXPORTS_DIR, "segmentation_attention_unet.keras"),
    "cls": os.path.join(EXPORTS_DIR, "classification_image_only.keras"),
}
METADATA_PATH = os.path.join(EXPORTS_DIR, "metadata.json")
FEEDBACK_DIR = os.path.join(EXPORTS_DIR, "user_feedback")
os.makedirs(FEEDBACK_DIR, exist_ok=True)


@st.cache_resource
def load_models():
    seg = load_model(MODELS["seg"], compile=False)
    cls = load_model(MODELS["cls"], compile=False)
    return seg, cls


@st.cache_data
def load_metadata():
    import json
    if not os.path.exists(METADATA_PATH):
        return {}
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def preprocess_for_seg(img: Image.Image, size: int):
    img = img.convert("L")
    img = img.resize((size, size), Image.BILINEAR)
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=-1)
    arr = np.expand_dims(arr, axis=0)
    return arr


def preprocess_for_cls(img: Image.Image, size: int):
    img = img.convert("L")
    img = img.resize((size, size), Image.BILINEAR)
    arr = np.array(img).astype("float32") / 255.0
    arr = np.stack([arr, arr, arr], axis=-1)
    arr = arr * 255.0
    arr = eff_preprocess(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr


def overlay_mask_on_image(image: Image.Image, mask: np.ndarray, alpha=0.4):
    mask_img = Image.fromarray((mask * 255).astype("uint8")).convert("L")
    mask_resized = mask_img.resize(image.size, Image.NEAREST)
    mask_rgba = Image.new("RGBA", image.size)
    mask_rgba.paste((255, 0, 0, int(255 * alpha)), mask_resized)
    base = image.convert("RGBA")
    combined = Image.alpha_composite(base, mask_rgba)
    return combined


def build_canvas_background(image: Image.Image, mask: np.ndarray, size: int):
    base = image.resize((size, size)).convert("RGBA")
    mask_img = Image.fromarray((mask * 255).astype("uint8")).convert("L")
    mask_img = mask_img.resize((size, size), Image.NEAREST)
    overlay = Image.new("RGBA", (size, size))
    overlay.paste((255, 0, 0, 110), mask_img)
    return Image.alpha_composite(base, overlay).convert("RGB")


def clamp_rect(rect, canvas_size: int, side: float):
    left = float(rect.get("left", 0.0))
    top = float(rect.get("top", 0.0))
    left = max(0.0, min(left, canvas_size - side))
    top = max(0.0, min(top, canvas_size - side))
    rect["left"] = left
    rect["top"] = top
    rect["width"] = side
    rect["height"] = side
    return rect


def crop_square_from_canvas(img: Image.Image, canvas_rect, canvas_size: int):
    left = float(canvas_rect.get("left", 0.0))
    top = float(canvas_rect.get("top", 0.0))
    width = float(canvas_rect.get("width", 0.0))
    height = float(canvas_rect.get("height", 0.0))
    if width <= 1 or height <= 1:
        return img

    cx = left + width / 2.0
    cy = top + height / 2.0
    side = min(width, height)

    left = cx - side / 2.0
    top = cy - side / 2.0
    right = left + side
    bottom = top + side

    scale_x = img.width / float(canvas_size)
    scale_y = img.height / float(canvas_size)

    left_px = int(round(left * scale_x))
    top_px = int(round(top * scale_y))
    right_px = int(round(right * scale_x))
    bottom_px = int(round(bottom * scale_y))

    left_px = max(0, min(left_px, img.width - 1))
    top_px = max(0, min(top_px, img.height - 1))
    right_px = max(left_px + 1, min(right_px, img.width))
    bottom_px = max(top_px + 1, min(bottom_px, img.height))

    return img.crop((left_px, top_px, right_px, bottom_px))


def _safe_log_path(base_name: str, header):
    log_path = os.path.join(FEEDBACK_DIR, base_name)
    if not os.path.exists(log_path):
        return log_path

    try:
        with open(log_path, "r", encoding="utf-8") as f:
            first = f.readline().strip()
        if first == ",".join(header):
            return log_path
    except Exception:
        pass

    name, ext = os.path.splitext(base_name)
    return os.path.join(FEEDBACK_DIR, f"{name}_v2{ext}")


def save_feedback(
    original: Image.Image,
    pred_mask: np.ndarray,
    corrected_mask: np.ndarray,
    cls_pred_label: str,
    cls_conf: float,
    user_cls_label: str,
    user_cls_ok: str,
    user_seg_ok: str,
    used_canvas: bool,
):
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    uid = uuid.uuid4().hex[:8]
    base_name = f"feedback_{ts}_{uid}"
    orig_path = os.path.join(FEEDBACK_DIR, base_name + "_image.png")
    pred_mask_path = os.path.join(FEEDBACK_DIR, base_name + "_pred_mask.png")
    corr_mask_path = os.path.join(FEEDBACK_DIR, base_name + "_corr_mask.png")
    original.save(orig_path)
    Image.fromarray((pred_mask * 255).astype("uint8")).save(pred_mask_path)
    Image.fromarray((corrected_mask * 255).astype("uint8")).save(corr_mask_path)
    import csv
    header = [
        "timestamp",
        "uid",
        "original_image",
        "pred_mask",
        "corr_mask",
        "cls_pred_label",
        "cls_confidence",
        "user_cls_label",
        "user_cls_ok",
        "user_seg_ok",
        "used_canvas",
    ]
    log_path = _safe_log_path("feedback_log.csv", header)
    row = [
        ts,
        uid,
        orig_path,
        pred_mask_path,
        corr_mask_path,
        cls_pred_label,
        f"{cls_conf:.6f}",
        user_cls_label,
        user_cls_ok,
        user_seg_ok,
        str(bool(used_canvas)),
    ]
    write_header = not os.path.exists(log_path)
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        writer.writerow(row)
    return log_path


def main():
    st.set_page_config(page_title="Cancer Detection", layout="wide")
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&display=swap');
        :root {
            --bg: #0b0f14;
            --panel: #121824;
            --panel-2: #1a2232;
            --ink: #f2f6ff;
            --muted: #a9b3c4;
            --accent: #ff5f5f;
            --border: rgba(255,255,255,0.08);
        }
        html, body, [class*="css"] {
            font-family: "Space Grotesk", sans-serif;
            color: var(--ink);
        }
        .stApp {
            background:
                radial-gradient(1200px 800px at 5% -10%, #1a2b40 0%, #0b0f14 55%, #090c10 100%),
                radial-gradient(900px 600px at 95% 10%, #241b2f 0%, transparent 55%);
        }
        .hero {
            background: linear-gradient(135deg, rgba(255,95,95,0.12) 0%, rgba(123,223,242,0.08) 45%, rgba(255,209,102,0.08) 100%);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 18px 20px;
            margin-bottom: 18px;
            box-shadow: 0 12px 36px rgba(0,0,0,0.25);
        }
        .title {
            font-family: "Instrument Serif", serif;
            font-size: 42px;
            font-weight: 600;
            letter-spacing: 0.2px;
            margin-bottom: 6px;
        }
        .subtitle {
            color: var(--muted);
            font-size: 14px;
        }
        .pill {
            display: inline-block;
            background: rgba(255,95,95,0.15);
            color: var(--accent);
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            margin-bottom: 6px;
        }
        .section-title {
            font-size: 18px;
            font-weight: 600;
            margin: 4px 0 10px 0;
        }
        .thin {
            color: var(--muted);
            font-size: 13px;
        }
        .metric-chip {
            display: inline-flex;
            gap: 8px;
            align-items: center;
            background: rgba(255,255,255,0.06);
            border: 1px solid var(--border);
            border-radius: 999px;
            padding: 6px 10px;
            font-size: 12px;
            color: var(--muted);
            margin-right: 8px;
        }
        .topline {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            margin: 8px 0 18px 0;
        }
        .topline .metric-chip {
            background: rgba(255,255,255,0.08);
        }
        div[data-testid="stFileUploader"] {
            background: rgba(255,255,255,0.03);
            border: 1px dashed var(--border);
            border-radius: 12px;
            padding: 8px 10px;
        }
        div[data-testid="stFileUploader"] button {
            background: var(--panel-2);
            color: var(--ink);
            border: 1px solid var(--border);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
          <div class="title">BUSI Ultrasound Review</div>
          <div class="subtitle">Segmentation + classification with clinician feedback capture.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    meta = load_metadata()
    classes = meta.get("classes", ["benign", "malignant", "normal"])
    img_size_seg = int(meta.get("img_size_seg", 256))
    img_size_cls = int(meta.get("img_size_cls", 256))
    thr = float(meta.get("thr_pred_mask", 0.5))

    model_seg_name = os.path.basename(MODELS["seg"])
    model_cls_name = os.path.basename(MODELS["cls"])
    st.markdown(
        f"""
        <div class="topline">
          <span class="metric-chip">Seg model: {model_seg_name}</span>
          <span class="metric-chip">Cls model: {model_cls_name}</span>
          <span class="metric-chip">Seg size: {img_size_seg}x{img_size_seg}</span>
          <span class="metric-chip">Cls size: {img_size_cls}x{img_size_cls}</span>
          <span class="metric-chip">Feedback: exports_streamlit/user_feedback</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    canvas_size = 420
    if not os.path.exists(MODELS["seg"]) or not os.path.exists(MODELS["cls"]):
        st.error("Model files not found. Check `exports_streamlit/`.")
        return

    seg_model, cls_model = load_models()

    uploaded = st.file_uploader("Upload an image (jpg/png)", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload an image to run inference.")
        return

    image = Image.open(uploaded).convert("RGB")
    crop_image = image
    crop_enabled = st.checkbox("Crop image (square, optional)", value=False)
    if crop_enabled and CANVAS_AVAILABLE:
        st.markdown("**Crop tool**")
        st.caption("Use the slider to resize the square. Drag the square to reposition.")
        crop_side = st.slider("Crop size", 64, canvas_size, 256, 8)
        if st.button("Reset crop"):
            st.session_state.pop("crop_rect", None)
            st.session_state.pop("crop_drawing", None)
            st.experimental_rerun()

        if "crop_rect" not in st.session_state:
            st.session_state["crop_rect"] = {
                "type": "rect",
                "left": (canvas_size - crop_side) / 2.0,
                "top": (canvas_size - crop_side) / 2.0,
                "width": crop_side,
                "height": crop_side,
                "fill": "rgba(255,95,95,0.15)",
                "stroke": "#ff5f5f",
                "strokeWidth": 2,
                "strokeUniform": True,
            }
            st.session_state["crop_drawing"] = {"version": "4.4.0", "objects": [st.session_state["crop_rect"]]}

        crop_canvas = st_canvas(
            background_image=image.resize((canvas_size, canvas_size)).convert("RGB"),
            stroke_width=2,
            stroke_color="#ff5f5f",
            fill_color="rgba(0,0,0,0)",
            height=canvas_size,
            width=canvas_size,
            drawing_mode="transform",
            initial_drawing=st.session_state.get("crop_drawing"),
            display_toolbar=False,
            key="crop_canvas",
        )
        if crop_canvas.json_data and "objects" in crop_canvas.json_data:
            rects = [o for o in crop_canvas.json_data["objects"] if o.get("type") == "rect"]
            if rects:
                rect = rects[-1]
                rect["width"] = crop_side
                rect["height"] = crop_side
                rect = clamp_rect(rect, canvas_size, crop_side)
                stored = st.session_state.get("crop_rect")
                rect_sig = (rect.get("left"), rect.get("top"), rect.get("width"), rect.get("height"))
                stored_sig = None
                if stored is not None:
                    stored_sig = (
                        stored.get("left"),
                        stored.get("top"),
                        stored.get("width"),
                        stored.get("height"),
                    )
                if len(rects) > 1 or rect_sig != stored_sig:
                    st.session_state["crop_rect"] = rect
                    st.session_state["crop_drawing"] = {"version": "4.4.0", "objects": [rect]}
                    st.experimental_rerun()
                crop_image = crop_square_from_canvas(image, rect, canvas_size)
                st.image(crop_image, caption="Cropped image (used for inference)", width=canvas_size)
    elif crop_enabled and not CANVAS_AVAILABLE:
        st.info("Crop tool requires `streamlit-drawable-canvas`. Using full image.")

    seg_input = preprocess_for_seg(crop_image, img_size_seg)
    cls_input = preprocess_for_cls(crop_image, img_size_cls)

    with st.spinner("Running models..."):
        pred_mask = seg_model.predict(seg_input, verbose=0)[0, ..., 0]
        pred_mask_bin = (pred_mask >= thr).astype("uint8")
        cls_probs = cls_model.predict(cls_input, verbose=0)[0]
        cls_idx = int(np.argmax(cls_probs))
        cls_label = classes[cls_idx]
        cls_conf = float(cls_probs[cls_idx])

    left, right = st.columns([1.15, 1.0], gap="large")

    with left:
        st.markdown('<div class="section-title">Input image</div>', unsafe_allow_html=True)
        st.image(image, caption="Original", width=canvas_size)
        st.markdown('<div class="thin">Upload a BUSI ultrasound image (jpg/png).</div>', unsafe_allow_html=True)
        st.divider()

        st.markdown('<span class="pill">Segmentation</span>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Predicted mask</div>', unsafe_allow_html=True)
        mask_display = Image.fromarray((pred_mask_bin * 255).astype("uint8"))
        overlay = overlay_mask_on_image(crop_image.resize(mask_display.size), pred_mask_bin.astype("float32"))
        st.image(overlay, caption="Predicted mask overlay", width=canvas_size)
        st.markdown(
            f'<span class="metric-chip">Threshold {thr:.2f}</span>'
            f'<span class="metric-chip">Mask size {pred_mask_bin.mean()*100:.1f}%</span>',
            unsafe_allow_html=True,
        )
        if st.checkbox("Show probability map", value=False):
            prob_vis = Image.fromarray((pred_mask * 255).astype("uint8"))
            st.image(prob_vis, caption="Mask probability (grayscale)", width=canvas_size)
        st.divider()

    with right:
        st.markdown('<span class="pill">Classification</span>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Predicted class</div>', unsafe_allow_html=True)
        st.write(f"Prediction: **{cls_label}** | Confidence: **{cls_conf:.3f}**")
        df_probs = pd.DataFrame({"class": classes, "prob": [float(p) for p in cls_probs]})
        chart = (
            alt.Chart(df_probs)
            .mark_bar(color="#ff5f5f", cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
            .encode(
                x=alt.X("class:N", sort=classes, axis=alt.Axis(labelColor="#a9b3c4", title=None)),
                y=alt.Y("prob:Q", axis=alt.Axis(labelColor="#a9b3c4", title=None), scale=alt.Scale(domain=[0, 1])),
                tooltip=["class", alt.Tooltip("prob:Q", format=".3f")],
            )
            .properties(height=220)
        )
        st.altair_chart(chart, use_container_width=True)
        st.divider()

        st.markdown('<span class="pill">Feedback</span>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Clinician review</div>', unsafe_allow_html=True)
        seg_ok = st.radio("Is segmentation correct?", ("yes", "no"), horizontal=True)
        cls_ok = st.radio("Is classification correct?", ("yes", "no"), horizontal=True)
        corrected_class = None
        if cls_ok == "no":
            corrected_class = st.selectbox("Correct class", classes)

        corrected_mask = None
        used_canvas = False
        if CANVAS_AVAILABLE:
            st.markdown("**Draw a corrected mask (optional)**")
            st.caption("Opaque brush on the original image. Mask saved as binary.")
            stroke_width = 16
            start_from_pred = False
            bg = image.copy().convert("RGB")
            canvas_result = st_canvas(
                background_image=bg,
                stroke_width=stroke_width,
                stroke_color="#ff5f5f",
                height=canvas_size,
                width=canvas_size,
                drawing_mode="freedraw",
                key="canvas",
            )
            used_canvas = True
            if canvas_result.image_data is not None:
                canvas_arr = (canvas_result.image_data[..., 3] > 0).astype("uint8")
                if canvas_arr.max() > 0:
                    canvas_arr = Image.fromarray(canvas_arr * 255).resize(
                        mask_display.size, resample=Image.NEAREST
                    )
                    canvas_arr = (np.array(canvas_arr) > 0).astype("uint8")
                    corrected_mask = canvas_arr.astype("uint8")
        else:
            st.info("`streamlit-drawable-canvas` not available. You can upload a corrected mask.")
            up_mask = st.file_uploader("Upload corrected mask", type=["png", "jpg", "jpeg"], key="mask_upload")
            if up_mask is not None:
                m = Image.open(up_mask).convert("L").resize(mask_display.size)
                corrected_mask = (np.array(m) > 127).astype("uint8")

        if corrected_mask is None:
            corrected_mask = pred_mask_bin

        if st.button("Submit feedback"):
            user_cls_label = corrected_class if corrected_class is not None else cls_label
            if cls_ok == "no" and corrected_class is None:
                st.warning("Please select a corrected class.")
                return
            log_path = save_feedback(
                image.resize(mask_display.size),
                pred_mask_bin,
                corrected_mask,
                cls_label,
                cls_conf,
                user_cls_label,
                cls_ok,
                seg_ok,
                used_canvas,
            )
            st.success("Feedback saved.")
            st.write("Log:", log_path)



if __name__ == "__main__":
    main()
