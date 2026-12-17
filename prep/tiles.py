"""Crops for training and overlapping tiles for inference, at native resolution.

Training:  random_crops(target, n=16, size=512)   -> list of (y, x) top-left corners, half of them centred on
           a positive pixel so the network sees enough membrane; the rest centred on any labelled pixel
           (target 0 or 1), so crops never fall in regions that are entirely "ignore".
Inference: grid = tile_grid(image.shape, size=512, overlap=64); predict each tile; stitch(preds, grid, shape)
           averages the overlaps with a weight that fades towards tile edges, so seams do not show.
Augmentation: img, t = augment(crop(img, c, 512), crop(target, c, 512), rng) right after cropping, training only.
           One of the 8 flips/90-degree rotations, the same one for image and target. Pixels are only moved, never
           resampled or recompressed, so nm/px, grey values and the 0/1/255 target codes stay exact.
"""
import numpy as np


def _clip_corner(y, x, shape, size):
    return int(min(max(y, 0), shape[0] - size)), int(min(max(x, 0), shape[1] - size))


def random_crops(target, n=16, size=512, positive_fraction=0.5, ignore_value=255, rng=None):
    rng = np.random.default_rng(rng)
    h, w = target.shape
    if h < size or w < size:
        raise ValueError(f"image {target.shape} smaller than crop size {size}")
    pos = np.argwhere(target == 1)
    labelled = np.argwhere(target != ignore_value)
    if len(labelled) == 0:
        raise ValueError("target has no labelled pixels")
    corners = []
    for _ in range(n):
        pool = pos if len(pos) and rng.random() < positive_fraction else labelled
        cy, cx = pool[rng.integers(len(pool))]
        corners.append(_clip_corner(cy - size // 2, cx - size // 2, (h, w), size))
    return corners


def crop(a, corner, size):
    y, x = corner
    return a[y:y + size, x:x + size]


def dihedral(a, k):
    """The k-th of the 8 flips/rotations (k = 0..7) of the first two axes; k = 0 is the identity."""
    a = np.rot90(a, k % 4, axes=(0, 1))
    if k >= 4:
        a = a[:, ::-1]
    return np.ascontiguousarray(a)


def augment(*arrays, rng=None):
    """Apply one random flip/rotation to every array (image, target, extra masks): all get the same one.

    Use on square training crops only, never on evaluation or inference tiles. Returns a tuple in input order.
    """
    rng = np.random.default_rng(rng)
    k = int(rng.integers(8))
    return tuple(dihedral(a, k) for a in arrays)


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
