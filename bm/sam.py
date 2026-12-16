"""SAM context: class maps cm_NN.npy -> safe negatives (U-Net), air / RBC removal (forest), evaluation gate.

The maps are optional. Where they live: setting ``sam_context_dir`` (config.toml / env BM_SAM_CONTEXT_DIR). They are made by
``python scripts/make_sam_context.py``. If a map (or the folder) is missing, everything here degrades cleanly: no safe negatives,
no removal, gate = whole image, and ONE warning is logged per process.
"""
from dataclasses import dataclass
import numpy as np, cv2
from scipy import ndimage as ndi
from . import io as bio

AIR, RBC, NUC, LUM, BODY, COL, OTHER, SAFEBODY = 1, 2, 3, 5, 6, 7, 8, 9   # class codes written by make_sam_context.py
LOOSE_NM, T_STRICT_NM = 2000, 2500                                       # evaluation gate: near air or blood


@dataclass
class Context:
    cm: np.ndarray          # class map at image resolution (uint8)
    air: np.ndarray         # bool, air side
    blood: np.ndarray       # bool, RBC U lumen (blood side)
    tissue: np.ndarray      # bool, neither air nor blood
    safe_neg: np.ndarray    # bool, safe negatives (air/RBC/lumen eroded 100 nm, nucleus/compact body eroded 250 nm)
    px_nm: float
    available: bool = True  # False when no class map existed (everything is 'tissue')


def cm_path(name):
    return bio.sam_context_dir() / ("cm_%s.npy" % name[-2:])


def load_cm(name, shape):
    """Class map resized (nearest) to `shape`, or None (one warning) if there is none."""
    f = cm_path(name)
    if not f.exists():
        bio.warn_once("sam", f"SAM context maps not found in {f.parent} (cm_NN.npy): continuing WITHOUT SAM context "
                             "(U-Net: no safe negatives; forest: no air/RBC removal). See scripts/make_sam_context.py.")
        return None
    cm = np.load(f)
    if cm.shape != tuple(shape):
        cm = cv2.resize(cm, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return cm


def cm_version(name):
    """String that changes when the class map changes (cache key)."""
    import time
    f = cm_path(name)
    if not f.exists():
        return "none"
    sh = np.load(f, mmap_mode="r").shape
    return f"{sh[0]}x{sh[1]} {time.strftime('%m-%d %H:%M', time.localtime(f.stat().st_mtime))}"


def erode_nm(mask, nm, px):
    k = nm / px
    if k < 1 or not mask.any():
        return mask
    d = ndi.distance_transform_edt(np.pad(mask, 1, constant_values=1))[1:-1, 1:-1]   # image border is not an edge
    return d > k


def load_context(name, shape, px_nm):
    cm = load_cm(name, shape)
    if cm is None:
        z = np.zeros(shape, bool)
        return Context(np.zeros(shape, np.uint8), z, z.copy(), ~z, z.copy(), px_nm, available=False)
    air = cm == AIR
    blood = (cm == RBC) | (cm == LUM)
    safe = erode_nm(air, 100, px_nm) | erode_nm(cm == RBC, 100, px_nm) | erode_nm(cm == LUM, 100, px_nm)
    safe |= erode_nm(cm == NUC, 250, px_nm) | erode_nm(cm == SAFEBODY, 250, px_nm)
    return Context(cm, air, blood, ~(air | blood), safe, px_nm)


def removal_mask(ctx):
    """Forest inference-time removal: only eroded air (100 nm) and eroded RBC interiors (100 nm). All False without SAM context."""
    if not ctx.available:
        return np.zeros(ctx.cm.shape, bool)
    return erode_nm(ctx.air, 100, ctx.px_nm) | erode_nm(ctx.cm == RBC, 100, ctx.px_nm)


def _dist_nm(mask, px):
    return np.full(mask.shape, np.inf, np.float32) if not mask.any() else (ndi.distance_transform_edt(~mask) * px).astype(np.float32)


def eval_gate(ctx):
    """Loose air-blood corridor used by the centreline evaluation: tissue within 2 um of air or blood. Whole image without context."""
    if not ctx.air.any() and not ctx.blood.any():
        return ctx.tissue.copy()
    da, db = _dist_nm(ctx.air, ctx.px_nm), _dist_nm(ctx.blood, ctx.px_nm)
    strict = ctx.tissue & ((da + db) < T_STRICT_NM)
    return ctx.tissue & ((da < LOOSE_NM) | (db < LOOSE_NM)) | strict
