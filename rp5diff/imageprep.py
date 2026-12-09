"""Photo -> ControlNet control image (edge sketch); numpy + pillow only, no OpenCV / torch.

    img  = load_square("photo.jpg", 512)          # EXIF-rotated, centre-cropped, resized
    edge = edge_map(img)                          # (H, W) uint8, white lines on black
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps


def load_square(path: str | Path, size: int = 512) -> Image.Image:
    """Open a photo, apply its EXIF rotation, centre-crop to a square and resize."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return im.crop((left, top, left + s, top + s)).resize((size, size), Image.LANCZOS)


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """a shifted by (dy, dx) with edge replication: out[y, x] = a[y + dy, x + dx]."""
    p = np.pad(a, 1, mode="edge")
    h, w = a.shape
    return p[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]


def _hysteresis(nms: np.ndarray, low: float, high: float) -> np.ndarray:
    """Grow strong edges (>= high) through connected weak edges (>= low)."""
    weak = nms >= low
    cur = nms >= high
    for _ in range(64):
        grown = cur.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    grown |= _shift(cur, dy, dx)
        grown &= weak
        if np.array_equal(grown, cur):
            break
        cur = grown
    return cur


def edge_map(img: Image.Image, blur: float = 2.0, low: float = 0.10, high: float = 0.25, thick: int = 3,
             density: float | None = 0.03) -> np.ndarray:
    """Canny-style edges: (H, W) uint8, 255 on edges, 0 elsewhere.

    blur: Gaussian radius (px) before the gradient; larger drops fine-texture edges.
    low, high: hysteresis thresholds as fractions of the 99.5th-percentile gradient magnitude.
    thick: line width in px (rounded up to odd); the sketch ControlNet was trained on thick strokes.
    density: max share of edge pixels before thickening; thresholds are raised until it fits, since too
        many lines confuse the model. None disables it.
    """
    g = np.asarray(img.convert("L").filter(ImageFilter.GaussianBlur(blur)), dtype=np.float32)
    # Sobel
    gx = (_shift(g, -1, 1) + 2 * _shift(g, 0, 1) + _shift(g, 1, 1)) - (_shift(g, -1, -1) + 2 * _shift(g, 0, -1) + _shift(g, 1, -1))
    gy = (_shift(g, 1, -1) + 2 * _shift(g, 1, 0) + _shift(g, 1, 1)) - (_shift(g, -1, -1) + 2 * _shift(g, -1, 0) + _shift(g, -1, 1))
    mag = np.hypot(gx, gy)
    ref = float(np.percentile(mag, 99.5)) + 1e-6
    mag = mag / ref

    # non-maximum suppression along the gradient (4 direction sectors)
    ang = (np.rad2deg(np.arctan2(gy, gx)) + 180.0) % 180.0
    sector = (np.floor((ang + 22.5) / 45.0).astype(np.int32)) % 4  # 0: E-W, 1: NE-SW, 2: N-S, 3: NW-SE
    offs = {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (1, -1)}
    keep = np.zeros(mag.shape, dtype=bool)
    for s, (dy, dx) in offs.items():
        m = sector == s
        keep |= m & (mag >= _shift(mag, dy, dx)) & (mag >= _shift(mag, -dy, -dx))
    nms = np.where(keep, mag, 0.0)

    cur = _hysteresis(nms, low, high)
    if density is not None:
        for _ in range(12):
            if cur.mean() <= density:
                break
            low, high = low * 1.3, high * 1.3
            cur = _hysteresis(nms, low, high)

    out = Image.fromarray((cur * 255).astype(np.uint8))
    if thick and thick > 1:
        out = out.filter(ImageFilter.MaxFilter(thick if thick % 2 == 1 else thick + 1))
    return np.asarray(out, dtype=np.uint8)
