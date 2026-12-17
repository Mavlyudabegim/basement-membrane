"""Crops for training and overlapping tiles for inference, at native resolution.

Training:  random_crops(target, n=16, size=512)   -> list of (y, x) top-left corners, half of them centred on
           a positive pixel so the network sees enough membrane; the rest centred on any labelled pixel
           (target 0 or 1), so crops never fall in regions that are entirely "ignore".
Inference: grid = tile_grid(image.shape, size=512, overlap=64); predict each tile; stitch(preds, grid, shape)
           averages the overlaps with a weight that fades towards tile edges, so seams do not show.
Augmentation: img, t = augment(crop(img, c, 512), crop(target, c, 512), rng) right after cropping, training only.
           One of the 8 flips/90-degree rotations, the same one for image and target. Pixels are only moved, never
           resampled or recompressed, so nm/px, grey values and the 0/1/255 target codes stay exact.
Zoom (optional, training only): img, t, px_c = zoom_crop(img, target, c, 512, px, rng=rng, p=0.5) in place of the
           two crop() calls. With probability p it takes a bigger or smaller region (factor 0.7-3x, mostly zoom-out)
           around the same centre and resizes it to 512 px, so the network sees other zoom levels. It returns the new
           nm/px (px_c), which must go into the scale channel. This is the only resampling in prep/: evaluation,
           inference and all measurements stay at native resolution.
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


def random_scale(rng=None, p=0.5, scale_range=(0.7, 3.0)):
    """Zoom factor for one crop: 1.0 with probability 1 - p, else log-uniform in scale_range (as the U-Net's scale_aug).
    > 1 = zoom out (larger region shrunk to the tile, coarser nm/px), < 1 = zoom in."""
    rng = np.random.default_rng(rng)
    if p <= 0 or rng.random() >= p:
        return 1.0
    lo, hi = scale_range
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _resize_target(t, size, ignore_value=255):
    """Resize a 0/1/ignore target to size x size without losing thin positives.
    Shrinking: 1 where any source pixel under the output pixel is 1, 0 where at least half are 0, else ignore.
    Enlarging: nearest neighbour. The output only ever holds 0, 1 and ignore_value."""
    import cv2
    if t.shape[0] >= size:
        pos = cv2.resize((t == 1).astype(np.float32), (size, size), interpolation=cv2.INTER_AREA) > 0
        neg = cv2.resize((t == 0).astype(np.float32), (size, size), interpolation=cv2.INTER_AREA) >= 0.5
        out = np.full((size, size), ignore_value, t.dtype)
        out[neg] = 0
        out[pos] = 1
        return out
    return cv2.resize(t, (size, size), interpolation=cv2.INTER_NEAREST)


def zoom_crop(image, target, corner, size, px, rng=None, p=0.5, scale_range=(0.7, 3.0), scale=None, ignore_value=255):
    """Training crop with optional random zoom. Returns (image tile, target tile, nm/px of the tile).

    corner: top-left from random_crops (for a size x size crop); the zoomed region keeps the same centre.
    scale:  fixed factor (tests); default draws one with random_scale(rng, p, scale_range).
    Image: area averaging when shrinking, bilinear when enlarging. Target: see _resize_target.
    With scale 1 (p=0 or not drawn) this is exactly crop(image, corner, size), crop(target, corner, size), px.
    """
    import cv2
    s = random_scale(rng, p, scale_range) if scale is None else float(scale)
    h, w = target.shape
    n = int(round(size * s))
    n = max(8, min(n, h, w))                                   # region never larger than the image
    if n == size:
        return crop(image, corner, size), crop(target, corner, size), float(px)
    cy, cx = corner[0] + size // 2, corner[1] + size // 2
    y, x = _clip_corner(cy - n // 2, cx - n // 2, (h, w), n)
    reg = image[y:y + n, x:x + n]
    if reg.dtype == np.float16:
        reg = reg.astype(np.float32)
    interp = cv2.INTER_AREA if n > size else cv2.INTER_LINEAR
    img = cv2.resize(np.ascontiguousarray(reg), (size, size), interpolation=interp).astype(reg.dtype)
    t = _resize_target(np.ascontiguousarray(target[y:y + n, x:x + n]), size, ignore_value)
    return img, t, float(px) * n / size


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
