"""Crops for training and overlapping tiles for inference, at native resolution.

Training:  random_crops(target, n=16, size=512)   -> list of (y, x) top-left corners, half of them centred on
           a positive pixel so the network sees enough membrane; the rest anywhere in the image.
Inference: grid = tile_grid(image.shape, size=512, overlap=64); predict each tile; stitch(preds, grid, shape)
           averages the overlaps with a weight that fades towards tile edges, so seams do not show.
"""
import numpy as np


def _clip_corner(y, x, shape, size):
    return int(min(max(y, 0), shape[0] - size)), int(min(max(x, 0), shape[1] - size))


def random_crops(target, n=16, size=512, positive_fraction=0.5, positive_value=1, rng=None):
    rng = np.random.default_rng(rng)
    h, w = target.shape
    if h < size or w < size:
        raise ValueError(f"image {target.shape} smaller than crop size {size}")
    pos = np.argwhere(target == positive_value)
    corners = []
    for _ in range(n):
        if len(pos) and rng.random() < positive_fraction:
            cy, cx = pos[rng.integers(len(pos))]
            y, x = cy - size // 2, cx - size // 2
        else:
            y, x = rng.integers(0, h - size + 1), rng.integers(0, w - size + 1)
        corners.append(_clip_corner(y, x, (h, w), size))
    return corners


def crop(a, corner, size):
    y, x = corner
    return a[y:y + size, x:x + size]


def tile_grid(shape, size=512, overlap=64):
    """Top-left corners of tiles that cover the whole image; the last row/column is shifted to the edge."""
    def starts(n):
        if n <= size:
            return [0]
        step = size - overlap
        s = list(range(0, n - size, step)) + [n - size]
        return sorted(set(s))
    return [(y, x) for y in starts(shape[0]) for x in starts(shape[1])]


def _weight(size, overlap):
    ramp = np.ones(size, np.float32)
    if overlap > 0:
        r = np.linspace(0.05, 1, overlap, dtype=np.float32)
        ramp[:overlap], ramp[-overlap:] = r, r[::-1]
    return np.outer(ramp, ramp)


def stitch(predictions, grid, shape, size=512, overlap=64):
    """Weighted average of tile predictions (list of size x size arrays) back onto the full image."""
    out = np.zeros(shape, np.float32)
    wsum = np.zeros(shape, np.float32)
    w = _weight(size, overlap)
    for p, (y, x) in zip(predictions, grid):
        hh, ww = min(size, shape[0] - y), min(size, shape[1] - x)
        out[y:y + hh, x:x + ww] += p[:hh, :ww] * w[:hh, :ww]
        wsum[y:y + hh, x:x + ww] += w[:hh, :ww]
    return out / np.maximum(wsum, 1e-6)
