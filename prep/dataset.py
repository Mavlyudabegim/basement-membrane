"""Load one image with its labels and its pixel size. Native resolution only: no resizing, no CLAHE.

    from prep import dataset
    img, mask, px = dataset.load("Os80_IIb_17")                    # uint8 image, uint8 mask, nm per pixel
    img, mask, px = dataset.load("Os80_IIb_17", normalize=True)    # float32 image in [0, 1] (just /255)

The mask combines every label we have for that image (uint8):
    1 = basement membrane (organizer red paint OR teammate red paint)
    0 = not marked. NOT the same as "not BM": the organizers only marked ~70 % of the BM they could see.

Teammate labels: red paint on a copy of the original image, saved as
    data/labels_manual/<name>_Basallamina.tif      (same name pattern as the organizers' files)
read with the organizers' rule R - max(G,B) > 30. The file may keep the data bar (2099 rows) or be cropped
to 2048 rows. Check new files with: python scripts/validate_labels.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from common import TEM_CROP_ROWS, data_dir, mask_from_rgb, read_tif, tem_pixel_nm   # noqa: E402

SUBDIR = {"TEM": "TEM_TIF_files", "SBF": "SBFSEM TIF_Files"}
SBF_PIXEL_NM = 7.0
INVENTORY = Path(__file__).resolve().parent.parent / "scripts" / "expected_inventory.csv"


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


def crop(modality, a):
    """TEM: keep rows 0-2047 (drop the black line and the data bar). SBF-SEM: nothing to crop."""
    return a[:TEM_CROP_ROWS] if modality == "TEM" else a


def manual_dir():
    return data_dir() / "labels_manual"


def manual_label_file(name):
    """Path of the teammate label for this image, or None."""
    p = manual_dir() / f"{name}_Basallamina.tif"
    return p if p.exists() else None


def read_red_paint(path, modality="TEM"):
    """Red-paint TIF -> bool mask on the cropped image grid (R - max(G,B) > 30)."""
    rgb = read_tif(path)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"{Path(path).name}: expected an RGB image with red paint, got shape {rgb.shape}")
    return crop(modality, mask_from_rgb(rgb[..., :3]))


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


def load_mask(name, shape=None):
    """Combined label map: 1 = BM (organizer OR teammate), 0 = not marked. All zero if nothing is labelled."""
    r = _row(name)
    parts = []
    if isinstance(r.ann_file, str):
        parts.append(read_red_paint(data_dir() / SUBDIR[r.modality] / r.ann_file, r.modality))
    if manual_label_file(name):
        parts.append(read_red_paint(manual_label_file(name), r.modality))
    if shape is None:
        shape = (TEM_CROP_ROWS, 2048) if r.modality == "TEM" else (4068, 4638)
    mask = np.zeros(shape, np.uint8)
    for p in parts:
        if p.shape != tuple(shape):
            raise ValueError(f"{name}: label of shape {p.shape} does not match image {tuple(shape)}")
        mask[p] = 1
    return mask


def has_labels(name):
    r = _row(name)
    return isinstance(r.ann_file, str) or manual_label_file(name) is not None


def load(name, normalize=False, stretch=False):
    """-> (image, mask, pixel_nm) for one image name such as 'Os80_IIb_17' or 'SBF_0031'."""
    img = load_image(name, normalize=normalize, stretch=stretch)
    return img, load_mask(name, img.shape), pixel_size_nm(name)
