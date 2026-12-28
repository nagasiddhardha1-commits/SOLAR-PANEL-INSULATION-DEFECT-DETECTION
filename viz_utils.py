"""
Visualisation helpers for the Streamlit app (numpy + Pillow only).

Replaces the plain min-max Grad-CAM overlay. Min-max scaling on a coarse
heatmap tends to paint the whole cell red; here we keep only the strongest
regions, upsample smoothly, and blend with transparency proportional to
importance so weak regions stay clear.
"""
import numpy as np
from PIL import Image


def _jet(x):
    """Map values in [0, 1] to a jet-like RGB array (uint8)."""
    x = np.clip(x, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def prepare_heatmap(heatmap, out_size, low_pct=50, high_pct=99.5):
    """
    Turn a raw (low-res) Grad-CAM heatmap into a smooth, contrast-stretched
    map in [0, 1] of shape (out_size, out_size).

    Values below the `low_pct` percentile are dropped to 0, so only the
    relatively most important regions remain visible.
    """
    h = np.asarray(heatmap, dtype=np.float32)
    h = np.squeeze(h)
    if h.ndim == 3:            # e.g. (H, W, C) -> average channels
        h = h.mean(axis=-1)
    if h.ndim != 2:
        raise ValueError(f"Expected a 2D heatmap, got shape {h.shape}")

    h = h - h.min()
    lo, hi = np.percentile(h, low_pct), np.percentile(h, high_pct)
    h = np.clip((h - lo) / (hi - lo + 1e-8), 0.0, 1.0)

    im = Image.fromarray(h, mode="F").resize((out_size, out_size), Image.BICUBIC)
    return np.clip(np.asarray(im, dtype=np.float32), 0.0, 1.0)


def upscale_gray(img_array, out_size):
    """(H, W, 1) or (H, W) float image in [0, 1] -> uint8 RGB at out_size."""
    g = np.squeeze(np.asarray(img_array, dtype=np.float32))
    g = (np.clip(g, 0, 1) * 255).astype(np.uint8)
    im = Image.fromarray(g, mode="L").resize((out_size, out_size), Image.BICUBIC)
    return np.asarray(im.convert("RGB"))


def make_overlay(img_array, heatmap, out_size=384, max_alpha=0.65):
    """Return (original_rgb, overlay_rgb), both uint8 (out_size, out_size, 3)."""
    original = upscale_gray(img_array, out_size)
    h = prepare_heatmap(heatmap, out_size)
    color = _jet(h).astype(np.float32)
    alpha = (max_alpha * h)[..., None]       # weak regions stay transparent
    blended = (1 - alpha) * original.astype(np.float32) + alpha * color
    return original, np.clip(blended, 0, 255).astype(np.uint8)
