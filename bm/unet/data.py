"""Training data for the BM U-Net (model B): per-image normalised image and partial-label target maps.

Label categories (uint8 ``cat`` map, all distances in nm with the image's own pixel size):
  0 IGNORE  everything we cannot vouch for (unmarked tissue near the mask, mask pixels far from the stroke centreline, ...)
  1 POS     inside the mask and within POS_R_NM of the mask skeleton. Target: soft = exp(-d_skel^2 / 2 sigma^2)
            (centreline regression, brush edge not trusted) or hard = 1 within HARD_R_NM of the skeleton (rest ignored).
  2 RING    outside the mask, RING_GAP_NM < d_mask <= RING_OUT_NM and d_skel >= RING_MIN_SKEL_NM: the flanking membranes
            and adjacent cytoplasm. The gap + minimum distance from the centreline keep true BM under a too-narrow brush
            (image 17: 47 nm stroke on a ~90 nm band) out of the negatives.
  3 SAFE    SAM safe negatives (air/RBC/lumen eroded 100 nm, nucleus/compact body eroded 250 nm), but only farther than
            SAFE_MIN_NM from any mask pixel (image 28's context swallows 35 % of its BM; this removes the leak near marked BM).
  4 FAR     remaining pixels farther than FAR_MIN_NM from the mask (positive-unlabeled prior: most tissue is not BM;
            ~30 % of visible BM is unmarked, so this gets a small weight).
  5 MAN_NEG hand-painted sure-negative (manual tiles only; overrides everything but a manual BM centreline).
Targets for RING/SAFE/FAR/MAN_NEG are 0.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from .. import io as bio, sam as S, labels
from ..folds import TEM_ANN, FOLDS, full_name, group_of, fold_of     # noqa: F401  (re-exported)


def cache_dir():
    return bio.scratch_dir() / "unet" / "cache"


IGNORE, POS, RING, SAFE, FAR = 0, 1, 2, 3, 4
MAN_NEG = 5              # manual sure-negative (hand-painted notBM, data/manual_labels)
SIGMA_NM = 25.0          # soft centreline target width (FWHM ~59 nm, inside the 85-100 nm band)
POS_R_NM = 60.0
HARD_R_NM = 25.0
RING_GAP_NM, RING_OUT_NM, RING_MIN_SKEL_NM = 10.0, 200.0, 60.0
SAFE_MIN_NM = 500.0
FAR_MIN_NM = 500.0
PX_REF = 5.5             # scale channel = log2(px / PX_REF)

def normalise(img):
    """Robust per-image normalisation (0.5/99.5 percentiles -> about [-2, 2])."""
    lo, hi = np.percentile(img, [0.5, 99.5])
    x = (img.astype(np.float32) - lo) / max(hi - lo, 1.0)
    return ((x - 0.5) / 0.25).astype(np.float32)


def label_maps(mask, px, safe_neg=None):
    """-> soft target (float32), hard target (float32), cat (uint8), skeleton (bool)."""
    mask = np.ascontiguousarray(mask, bool)
    sk = skeletonize(mask)
    d_sk = ndi.distance_transform_edt(~sk) * px
    d_out = ndi.distance_transform_edt(~mask) * px
    cat = np.zeros(mask.shape, np.uint8)
    far = d_out > FAR_MIN_NM
    cat[far] = FAR
    if safe_neg is not None:
        cat[safe_neg & (d_out > SAFE_MIN_NM)] = SAFE
    ring = ~mask & (d_out > RING_GAP_NM) & (d_out <= RING_OUT_NM) & (d_sk >= RING_MIN_SKEL_NM)
    cat[ring] = RING
    pos = mask & (d_sk <= POS_R_NM)
    cat[pos] = POS
    soft = np.where(pos, np.exp(-d_sk ** 2 / (2 * SIGMA_NM ** 2)), 0).astype(np.float32)
    hard = (mask & (d_sk <= max(HARD_R_NM, 1.5 * px))).astype(np.float32)
    return soft, hard, cat, sk


def build(name, use_context_neg=True, force=False):
    """Per-image training arrays, cached in <scratch_dir>/unet/cache/<name>.npz (rebuilt if the SAM map changed)."""
    cache_dir().mkdir(parents=True, exist_ok=True)
    name = full_name(name)
    f = cache_dir() / f"{name}.npz"
    px = bio.pixel_size_nm(name)
    cm_ver = S.cm_version(name) if use_context_neg else "none"
    if f.exists() and not force:
        z = np.load(f)
        if str(z["cm_version"]) == cm_ver and "ctx" not in z.files:
            return {k: z[k] for k in z.files}
    img = bio.load_image(name); mask = bio.load_mask(name)
    safe = None
    if use_context_neg and S.load_cm(name, img.shape) is not None:
        safe = S.load_context(name, img.shape, px).safe_neg
    soft, hard, cat, sk = label_maps(mask, px, safe)
    hard_cat = cat.copy(); hard_cat[(cat == POS) & (hard == 0)] = IGNORE
    d = dict(img=normalise(img).astype(np.float16), soft=soft.astype(np.float16), hard=hard.astype(np.uint8), cat=cat,
             hard_cat=hard_cat, skel=sk, px=np.float32(px), cm_version=np.array(cm_ver))
    np.savez_compressed(f, **d)
    return d


# ---------------------------------------------------------------- hand-painted label tiles (data/manual_labels)


def load_tiles(split=None):
    return labels.tiles(split)


def tile_masks(tid):
    """-> (user skeleton, buffered notBM) bool tile-size arrays, from the hand-label npz (bm/labels.py)."""
    t = labels.load()[tid]
    return t["bm_skel"], t["notbm"]


def manual_tiles_for(heldout, include_test=False):
    """Manual tiles usable when `heldout` annotated images (e.g. ['05','11','17']) are held out: ann tiles of the trained images
    and train tiles whose image is NOT in the same overlap group as any held-out image. Test tiles never (unless include_test)."""
    bad = {group_of(h) for h in heldout}; out = []
    for k, v in load_tiles().items():
        t = v["image"][-2:]
        if v["split"] == "test" and not include_test: continue
        if v["split"] == "ann" and t in heldout: continue
        if v["split"] == "train" and group_of(t) in bad: continue
        out.append(k)
    return out


def user_pos(sk, px):
    """user skeleton -> (soft target, POS mask, hard mask) like label_maps does for the organizer mask."""
    if sk is None or not sk.any():
        z = np.zeros(sk.shape if sk is not None else (0, 0), bool)
        return z.astype(np.float32), z, z
    d = ndi.distance_transform_edt(~sk) * px
    pos = d <= POS_R_NM
    return np.where(pos, np.exp(-d ** 2 / (2 * SIGMA_NM ** 2)), 0).astype(np.float32), pos, d <= max(HARD_R_NM, 1.5 * px)


def merge_tile(d, info, tid):
    """Merge a tile's manual labels into the (copied) per-image arrays of its annotated image, inside the tile window only."""
    sk, nb = tile_masks(tid); px = float(d["px"]); y0, x0, n = info["y0"], info["x0"], info["size"]
    w = (slice(y0, y0 + n), slice(x0, x0 + n))
    soft, pos, hard = user_pos(sk, px)
    if nb is None: nb = np.zeros_like(pos)
    for k in ("soft", "hard", "cat", "hard_cat", "skel"):
        d[k] = d[k].copy()
    nb = nb & ~pos
    d["cat"][w][nb] = MAN_NEG; d["hard_cat"][w][nb] = MAN_NEG
    d["soft"][w][nb] = 0; d["hard"][w][nb] = 0
    d["soft"][w] = np.maximum(d["soft"][w], soft.astype(np.float16)); d["hard"][w] = np.maximum(d["hard"][w], hard.astype(np.uint8))
    d["cat"][w][pos] = POS
    hc = d["hard_cat"][w]; hc[pos & ~hard & (hc != POS)] = IGNORE; hc[hard] = POS
    d["skel"][w] |= sk
    return d


def build_with_manual(name, tile_ids, tiles=None):
    """Cached per-image arrays + the ann tiles (among tile_ids) lying in this image merged in (cache itself is untouched)."""
    d = dict(build(name)); tiles = tiles or load_tiles()
    for k in tile_ids:
        v = tiles[k]
        if v["split"] == "ann" and v["image"] == full_name(name):
            d = merge_tile(d, v, k)
    return d


def build_tile(tid):
    """A 'train' tile as a stand-alone 1024x1024 training image (normalised with the FULL image's percentiles)."""
    v = load_tiles()[tid]; name = v["image"]; px = float(v["pixel_nm"]); y0, x0, n = v["y0"], v["x0"], v["size"]
    img = bio.load_image(name); w = (slice(y0, y0 + n), slice(x0, x0 + n))
    sk, nb = tile_masks(tid); soft, pos, hard = user_pos(sk, px)
    cat = np.zeros(pos.shape, np.uint8); nb = nb & ~pos if nb is not None else np.zeros_like(pos)
    cat[nb] = MAN_NEG; cat[pos] = POS
    hc = cat.copy(); hc[pos & ~hard] = IGNORE
    out = dict(img=normalise(img)[w].astype(np.float16), soft=soft.astype(np.float16), hard=hard.astype(np.uint8), cat=cat, hard_cat=hc,
               skel=sk, px=np.float32(px))
    return out
