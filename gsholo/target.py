"""Image → far-field target; illumination; power normalization.

Preprocessing is grayscale only (decided by E1 and E6, see DESIGN.md):
luminance → percentile contrast stretch → auto-invert so the bright area is the
minority → embed in a dark border.
"""
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

P_LO, P_HI = 2, 98  # contrast-stretch percentiles


def _srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def luminance(img):
    """Linear-light luminance in [0,1]. Transparent areas are composited onto the
    background that contrasts with the visible content (white behind dark content,
    black behind light content), so neither a dark nor a light logo disappears."""
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
    rgba = np.asarray(img.convert("RGBA" if has_alpha else "RGB"), dtype=float) / 255
    lin = _srgb_to_linear(rgba[..., :3])
    Y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    if not has_alpha:
        return Y
    a = rgba[..., 3]
    content = (Y * a).sum() / a.sum() if a.sum() > 0 else 0.0
    return a * Y + (1 - a) * (1.0 if content < 0.5 else 0.0)


def stretch(Y):
    """Percentile contrast stretch to [0,1]. Sparse images (equal percentiles) fall back
    to the full range; a flat image returns zeros with a warning."""
    lo, hi = np.percentile(Y, [P_LO, P_HI])
    if hi - lo <= 1e-12:
        lo, hi = Y.min(), Y.max()
    if hi - lo <= 1e-12:
        warnings.warn("flat image (no contrast); returning zeros")
        return np.zeros_like(Y)
    return np.clip((Y - lo) / (hi - lo), 0.0, 1.0)


def preprocess(img):
    """Color image → grayscale target in [0,1] (1 = light), inverted if mostly bright."""
    Y = stretch(luminance(img))
    return 1.0 - Y if Y.mean() > 0.5 else Y


def signal_box(N, fill):
    """Boolean mask of the centered box of side round(fill·N)."""
    box = int(round(fill * N))
    s = (N - box) // 2
    m = np.zeros((N, N), dtype=bool)
    m[s:s + box, s:s + box] = True
    return m


def embed(x, N, fill):
    """Resize x (aspect preserved) into the centered fill-box of an N×N zero array."""
    box = int(round(fill * N))
    h, w = x.shape
    s = box / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    r = Image.fromarray(x.astype(np.float32)).resize((nw, nh), Image.Resampling.LANCZOS)
    r = np.clip(np.asarray(r, dtype=float), 0.0, 1.0)
    out = np.zeros((N, N))
    y0, x0 = (N - nh) // 2, (N - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


def load_target(src, N, fill):
    """Image (path or PIL.Image) → (N×N target intensity, signal box)."""
    img = src if isinstance(src, Image.Image) else Image.open(Path(src))
    return embed(preprocess(img), N, fill), signal_box(N, fill)


def place_offaxis(I, box, offset):
    """Shift target and box right by offset·N columns (amplitude masks: keeps the image
    clear of its 180° twin and the zero order)."""
    d = int(round(offset * I.shape[1]))
    return np.roll(I, d, axis=1), np.roll(box, d, axis=1)


def illumination(N, radius=None):
    """Mask-plane amplitude. radius=None: uniform. Otherwise a Gaussian beam with 1/e²
    intensity radius `radius` in pixels: A = exp(−r²/radius²)."""
    if radius is None:
        return np.ones((N, N))
    c = np.arange(N) - N // 2
    x, y = np.meshgrid(c, c)
    return np.exp(-(x**2 + y**2) / radius**2)
