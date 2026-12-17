"""Shared helpers for the scripts: settings and the minimal data rules. No absolute paths anywhere.

Settings lookup (first hit wins), per key:
  1. environment variable (BM_DATA_DIR, BM_SAM_CHECKPOINT, BM_OUT_DIR, BM_SCRATCH_DIR, BM_SAM_CONTEXT_DIR, BM_MANUAL_LABELS_DIR)
  2. config.local.toml in the repo root (git-ignored, your own machine)
  3. config.toml in the repo root (committed defaults)
Relative paths are resolved against the repo root.
"""
import logging, os, re, tomllib
from pathlib import Path

# The organizers' TIFs have a broken private tag (40100) and OME-XML that describes the cropped 2048x2048 image
# while the file stores 2099x2048 (with the data bar). tifffile reads the pixels correctly but logs two or three
# warnings per file. They are harmless, so hide them; we parse the pixel size from the OME-XML ourselves.
logging.getLogger("tifffile").setLevel(logging.CRITICAL)

ROOT = Path(__file__).resolve().parent.parent
_ENV = {"data_dir": "BM_DATA_DIR", "sam_checkpoint": "BM_SAM_CHECKPOINT", "out_dir": "BM_OUT_DIR",
        "scratch_dir": "BM_SCRATCH_DIR", "sam_context_dir": "BM_SAM_CONTEXT_DIR", "manual_labels_dir": "BM_MANUAL_LABELS_DIR"}

TEM_CROP_ROWS = 2048      # TEM originals are 2099x2048: rows 0-2047 image, then a black line and the data bar
MASK_THRESH = 30          # organizer mask = R - max(G,B) > 30 on the annotated RGB twin


def _load():
    cfg = {}
    for name in ("config.toml", "config.local.toml"):
        f = ROOT / name
        if f.exists():
            with open(f, "rb") as fh:
                cfg.update(tomllib.load(fh))
    return cfg


def cfg_path(key, default=None):
    v = os.environ.get(_ENV.get(key, ""), "") or _load().get(key) or default
    if v in (None, ""):
        return None
    p = Path(v).expanduser()
    return p if p.is_absolute() else ROOT / p


def data_dir():
    return cfg_path("data_dir", "data")


def tem_pixel_nm(tif_path):
    """Pixel size in nm from the OME-XML in the ORIGINAL TEM TIF (it varies per image, 2.55-25.7 nm)."""
    import tifffile
    with tifffile.TiffFile(tif_path, is_ome=False) as t:
        d = t.pages[0].tags["ImageDescription"].value
    return float(re.search(r'PhysicalSizeX="([0-9.eE+-]+)"', d).group(1))


def mask_from_rgb(rgb, thresh=MASK_THRESH):
    import numpy as np
    rgb = rgb.astype(np.int16)
    return (rgb[..., 0] - np.maximum(rgb[..., 1], rgb[..., 2])) > thresh


def out_dir():
    """Generated results (maps, small tables, trained models). Git-ignored."""
    return cfg_path("out_dir", "outputs")


def scratch_dir():
    """Big caches (training samples, per-image label arrays, intermediate maps). Defaults to <out_dir>/scratch."""
    return cfg_path("scratch_dir") or out_dir() / "scratch"


def sam_context_dir():
    """Folder with the SAM class maps cm_NN.npy (see scripts/make_sam_context.py). May not exist: then SAM context is skipped."""
    return cfg_path("sam_context_dir", "outputs/sam_context")


def manual_labels_dir():
    return cfg_path("manual_labels_dir", "data/manual_labels")


def read_tif(path):
    """Full stored array of a TIF (no OME series interpretation, which would fail on the data bar)."""
    import tifffile
    return tifffile.imread(path, is_ome=False)
