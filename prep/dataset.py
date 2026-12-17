"""Load one image with its labels and its pixel size. Native resolution only: no resizing, no CLAHE.

    from prep import dataset
    img, labels, px = dataset.load("Os80_IIb_17")                  # uint8 image, dict of label maps, nm per pixel
    img, labels, px = dataset.load("Os80_IIb_17", normalize=True)  # float32 image in [0, 1] (just /255)

`labels` holds bool maps on the cropped image grid (2048 x 2048 for TEM):
    organizer   the organizers' red paint (a band ~80-120 nm wide). Partial: ~70 % of visible BM is marked.
    bm_skel     teammate's BM centrelines (1 px), from the hand-labelled tiles
    notbm       teammate's "sure not BM", already 80 nm away from any BM centreline
    tile_area   where teammate tiles lie (inside a tile, unpainted still means "unknown")
Anything not marked is unknown, NOT "not BM".

Teammate labels: data/manual_labels/<tile_id>.npz, one per 1024 x 1024 tile, tracked in git
(format in data/manual_labels/README.md). Tile ids: <split>_<NN>_y<y0>_x<x0>, split = ann / train / test.
Tiles of split "test" are the blind test set: load(..., allow_test=False) refuses those images.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from common import TEM_CROP_ROWS, data_dir, mask_from_rgb, read_tif, tem_pixel_nm   # noqa: E402

SUBDIR = {"TEM": "TEM_TIF_files", "SBF": "SBFSEM TIF_Files"}
SBF_PIXEL_NM = 7.0
INVENTORY = ROOT / "scripts" / "expected_inventory.csv"
MANUAL_DIR = ROOT / "data" / "manual_labels"


def inventory():
    """One row per image: name, modality, orig_file, ann_file, pixel_nm, overlap_group, mask_px."""
    return pd.read_csv(INVENTORY, dtype={"overlap_group": str})


def names(modality="TEM"):
    inv = inventory()
    return list(inv.name[inv.modality == modality]) if modality else list(inv.name)


def _row(name):
    inv = inventory()
    hit = inv[inv.name == name]
    if hit.empty:
        raise KeyError(f"unknown image {name!r} (see scripts/expected_inventory.csv)")
    return hit.iloc[0]


def full_name(image):
    """'05', 5 or 'Os80_IIb_05' -> 'Os80_IIb_05'."""
    s = str(image)
    return s if s.startswith("Os80_IIb_") else f"Os80_IIb_{int(s):02d}"


def crop(modality, a):
    """TEM: keep rows 0-2047 (drop the black line and the data bar). SBF-SEM: nothing to crop."""
    return a[:TEM_CROP_ROWS] if modality == "TEM" else a


def image_shape(name):
    return (TEM_CROP_ROWS, 2048) if _row(name).modality == "TEM" else (4068, 4638)


# ---------- teammate tiles ----------

def read_tile(path):
    """One .npz tile -> dict with bm, bm_skel, notbm (bool 1024 x 1024), meta (dict), id, image."""
    with np.load(path) as z:
        t = {k: z[k].astype(bool) for k in ("bm", "bm_skel", "notbm")}
        t["meta"] = json.loads(str(z["meta"]))
    t["id"] = Path(path).stem
    t["image"] = full_name(t["meta"]["image"])
    return t


def all_tiles():
    return [read_tile(p) for p in sorted(MANUAL_DIR.glob("*.npz"))]


def tiles_for(name):
    return [t for t in all_tiles() if t["image"] == name]


def test_images():
    """Images that carry a blind-test tile: never train on them."""
    return sorted({t["image"] for t in all_tiles() if t["meta"]["split"] == "test"})


# ---------- loading ----------

def load_image(name, normalize=False, stretch=False):
    """Original grey image (never the annotated twin), data bar cropped.
    normalize=True -> float32 / 255. stretch=True -> float32, 1st-99th percentile mapped to [0, 1]."""
    r = _row(name)
    img = crop(r.modality, read_tif(data_dir() / SUBDIR[r.modality] / r.orig_file))
    if stretch:
        lo, hi = np.percentile(img, [1, 99])
        return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)
    if normalize:
        return img.astype(np.float32) / 255.0
    return img


def pixel_size_nm(name):
    """nm per pixel, read per image from the OME-XML (TEM varies 2.55-25.7 nm). SBF-SEM: 7 nm."""
    r = _row(name)
    return SBF_PIXEL_NM if r.modality == "SBF" else tem_pixel_nm(data_dir() / SUBDIR[r.modality] / r.orig_file)


def organizer_mask(name):
    """Organizers' red paint (R - max(G,B) > 30) as bool, or all False if the image has none."""
    r = _row(name)
    if not isinstance(r.ann_file, str):
        return np.zeros(image_shape(name), bool)
    return crop(r.modality, mask_from_rgb(read_tif(data_dir() / SUBDIR[r.modality] / r.ann_file)))


def load_labels(name, allow_test=False):
    """All labels of one image as full-size bool maps (see module docstring)."""
    shape = image_shape(name)
    labels = {"organizer": organizer_mask(name)}
    for k in ("bm_skel", "notbm", "tile_area"):
        labels[k] = np.zeros(shape, bool)
    for t in tiles_for(name):
        if t["meta"]["split"] == "test" and not allow_test:
            raise PermissionError(f"{name} has a blind-test tile ({t['id']}); use allow_test=True for evaluation only")
        y, x = int(t["meta"]["y0"]), int(t["meta"]["x0"])
        h, w = t["bm"].shape
        labels["bm_skel"][y:y + h, x:x + w] |= t["bm_skel"]
        labels["notbm"][y:y + h, x:x + w] |= t["notbm"]
        labels["tile_area"][y:y + h, x:x + w] = True
    labels["notbm"] &= ~labels["organizer"]          # organizer paint wins over a teammate "not BM"
    return labels


def has_labels(name):
    return isinstance(_row(name).ann_file, str) or bool(tiles_for(name))


def load(name, normalize=False, stretch=False, allow_test=False):
    """-> (image, labels, pixel_nm) for one image name such as 'Os80_IIb_17'."""
    return load_image(name, normalize, stretch), load_labels(name, allow_test), pixel_size_nm(name)
