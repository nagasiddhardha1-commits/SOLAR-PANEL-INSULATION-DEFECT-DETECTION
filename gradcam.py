"""
Visual explainability for the solar cell defect classifier.

Two explanation methods are provided:
  * make_occlusion_map   - grays out patches of the image and measures how the
                           defect score changes. Works for any model and finds
                           defects that show up as a *missing* signal (dark areas).
  * make_gradcam_heatmap - classic Grad-CAM on the last conv layer.

Both return (heatmap in [0, 1], defect_score) so they are interchangeable.
"""
from pathlib import Path, PurePosixPath

import numpy as np
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "solar_defect_model.keras"
RAW_IMAGE_DIR = PROJECT_ROOT / "data" / "elpv_raw" / "images"
IMG_SIZE = 96
LAST_CONV_LAYER = "last_conv"  # matches the name given in train_cnn.py
THRESHOLD = 0.226              # calibrated on the validation set

_model_cache = {}

# Filled in by the heatmap functions so the UI can be honest about what it shows.
# abs_fallback=True means no region pushed the score toward "defective", so the map
# shows the regions pushing it toward "functional" instead.
LAST_INFO = {"layer": None, "abs_fallback": False}


def get_model():
    if "model" not in _model_cache:
        _model_cache["model"] = tf.keras.models.load_model(str(MODEL_PATH))
    return _model_cache["model"]


def list_conv_layers(model):
    """Print every Conv2D layer with its output shape (handy for picking a layer)."""
    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.Conv2D):
            print(f"{layer.name:30s} {layer.output.shape}")


def _resolve_conv_layer(model, name):
    """Use the named layer if it exists, otherwise the last Conv2D in the model."""
    try:
        return model.get_layer(name)
    except ValueError:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                return layer
        raise ValueError("No Conv2D layer found in the model for Grad-CAM.")


def resolve_image_path(image_path):
    """
    Return a real path on this machine for an image path read from a CSV.
    The CSVs may contain paths from another computer (e.g. /home/claude/...),
    so if the path doesn't exist we look for the same file name in
    data/elpv_raw/images/.
    """
    p = Path(str(image_path))
    if p.exists():
        return p
    name = PurePosixPath(str(image_path).replace("\\", "/")).name
    candidate = RAW_IMAGE_DIR / name
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Image not found: {image_path} (also looked for {candidate})"
    )


def load_and_preprocess(image_path: str):
    img = tf.io.read_file(str(resolve_image_path(image_path)))
    img = tf.image.decode_image(img, channels=1, expand_animations=False)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img_array = (img / 255.0).numpy()
    return img_array


def make_gradcam_heatmap(img_array, model, last_conv_layer_name=LAST_CONV_LAYER):
    """
    Standard Grad-CAM: weight the last conv feature maps by the pooled gradient
    of the defect score, then keep only the positive evidence (ReLU).

    If the ReLU'd map is entirely zero (no evidence for "defective"), we show the
    magnitude instead, which is then the evidence for "functional", and set
    LAST_INFO["abs_fallback"] = True so the UI can say so.
    """
    conv_layer = _resolve_conv_layer(model, last_conv_layer_name)
    grad_model = tf.keras.models.Model(
        inputs=model.input,
        outputs=[conv_layer.output, model.output],
    )

    img_batch = np.expand_dims(img_array, axis=0)

    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(img_batch)
        loss = predictions[:, 0]  # sigmoid output (score for "defective")

    grads = tape.gradient(loss, conv_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_output = conv_output[0]
    heatmap = tf.squeeze(conv_output @ pooled_grads[..., tf.newaxis])

    relu_map = tf.nn.relu(heatmap)
    used_abs = float(tf.reduce_max(relu_map)) <= 1e-9
    heatmap = tf.abs(heatmap) if used_abs else relu_map
    heatmap = heatmap / (tf.math.reduce_max(heatmap) + 1e-9)

    LAST_INFO["layer"] = conv_layer.name
    LAST_INFO["abs_fallback"] = used_abs
    return heatmap.numpy(), float(predictions[0][0])


def make_occlusion_map(img_array, model, patch=16, stride=8):
    """
    Occlusion sensitivity: replace each patch with the image's mean gray level and
    see how much the defect score drops. A big drop means that patch was supporting
    the "defective" call. Scores are averaged where patches overlap.

    Returns (heatmap, score): heatmap is (IMG_SIZE, IMG_SIZE) scaled to [0, 1].
    """
    img = np.asarray(img_array, dtype=np.float32)
    if img.ndim == 2:
        img = img[..., None]
    h, w = img.shape[:2]
    fill = float(img.mean())

    base = float(model(img[None], training=False).numpy()[0][0])

    ys = list(range(0, h - patch + 1, stride))
    xs = list(range(0, w - patch + 1, stride))
    if ys[-1] != h - patch:
        ys.append(h - patch)
    if xs[-1] != w - patch:
        xs.append(w - patch)

    boxes = [(y, x) for y in ys for x in xs]
    batch = np.repeat(img[None], len(boxes), axis=0)
    for k, (y, x) in enumerate(boxes):
        batch[k, y:y + patch, x:x + patch, :] = fill

    scores = model(batch, training=False).numpy()[:, 0]
    delta = base - scores  # > 0: removing this patch lowers the defect score

    acc = np.zeros((h, w), dtype=np.float32)
    cnt = np.zeros((h, w), dtype=np.float32)
    for (y, x), d in zip(boxes, delta):
        acc[y:y + patch, x:x + patch] += d
        cnt[y:y + patch, x:x + patch] += 1
    delta_map = acc / np.maximum(cnt, 1)

    pos = np.clip(delta_map, 0, None)
    used_neg = float(pos.max()) <= 1e-9
    heat = np.clip(-delta_map, 0, None) if used_neg else pos
    heat = heat / (heat.max() + 1e-9)

    LAST_INFO["layer"] = None
    LAST_INFO["abs_fallback"] = used_neg
    return heat.astype(np.float32), base


def overlay_heatmap(img_array, heatmap, alpha=0.45):
    """Overlay the heatmap on the original grayscale image (used by explain_image)."""
    import matplotlib.cm as cm  # imported here so the web app doesn't need matplotlib

    img_gray = (img_array.squeeze() * 255).astype(np.uint8)
    img_rgb = np.stack([img_gray] * 3, axis=-1)

    heatmap_resized = tf.image.resize(heatmap[..., np.newaxis], (IMG_SIZE, IMG_SIZE)).numpy().squeeze()
    heatmap_colored = cm.jet(heatmap_resized)[:, :, :3] * 255
    overlay = (heatmap_colored * alpha + img_rgb * (1 - alpha)).astype(np.uint8)
    return Image.fromarray(overlay), Image.fromarray(img_gray)


def explain_image(image_path: str, save_path: str = None, method: str = "occlusion"):
    """
    Full pipeline: load image, predict, generate a heatmap overlay.
    method: "occlusion" (default) or "gradcam".
    """
    model = get_model()
    img_array = load_and_preprocess(image_path)
    if method == "gradcam":
        heatmap, prob = make_gradcam_heatmap(img_array, model)
    else:
        heatmap, prob = make_occlusion_map(img_array, model)
    overlay_img, original_img = overlay_heatmap(img_array, heatmap)

    label = "defective" if prob >= THRESHOLD else "functional"

    if save_path:
        overlay_img.save(save_path)

    return {
        "predicted_label": label,
        "defect_probability": round(prob, 3),
        "overlay_image": overlay_img,
        "original_image": original_img,
    }


if __name__ == "__main__":
    import pandas as pd

    test_df = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")

    # pick one defective and one functional example to demo
    defective_example = test_df[test_df["label"] == 1].iloc[0]
    functional_example = test_df[test_df["label"] == 0].iloc[0]

    for name, row in [("defective", defective_example), ("functional", functional_example)]:
        result = explain_image(
            row["image_path"],
            save_path=str(PROJECT_ROOT / "models" / f"gradcam_{name}_example.png"),
        )
        print(f"[{name} example] true_label={row['label']} -> "
              f"predicted={result['predicted_label']}, prob={result['defect_probability']}")