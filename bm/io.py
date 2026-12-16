"""Images, organizer masks, pixel sizes and overlap groups. Paths and data rules come from scripts/common.py.

Conventions
-----------
* Names: TEM -> ``Os80_IIb_05`` (46 images). Only TEM is used by the detectors (SBF-SEM is not covered).
* ``load_image`` returns the ORIGINAL (never the annotated twin) 2-D uint8 image, data bar cropped (rows 0-2047).
* Pixel size per image from the OME-XML of the original TIF (``common.tem_pixel_nm``).
* Organizer masks: ``<data_dir>/masks/<name>.png`` if ``check_data.py --masks`` wrote it, else computed from the annotated
  twin with the same rule (``common.mask_from_rgb``).
* Overlap groups come from ``scripts/expected_inventory.csv`` (column overlap_group).
"""
import sys, logging, functools
from dataclasses import dataclass
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import common                                             # noqa: E402
from common import TEM_CROP_ROWS                          # noqa: E402

logging.getLogger("tifffile").setLevel(logging.CRITICAL)  # silences the noisy tag warnings
import tifffile                                           # noqa: E402
from PIL import Image                                     # noqa: E402

TEM_SUBDIR = "TEM_TIF_files"
INVENTORY = ROOT / "scripts" / "expected_inventory.csv"
log = logging.getLogger("bm")
_WARNED = set()


def warn_once(key, msg):
    """Log a warning only the first time `key` is seen in this process."""
    if key not in _WARNED:
        _WARNED.add(key)
        log.warning(msg)


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


# ------------------------------------------------------------------ settings (thin wrappers over scripts/common.py)
data_dir, out_dir, scratch_dir = common.data_dir, common.out_dir, common.scratch_dir
sam_context_dir, manual_labels_dir = common.sam_context_dir, common.manual_labels_dir


# ------------------------------------------------------------------ samples
@dataclass
class Sample:
    name: str
    orig_path: Path
    ann_path: Path = None
    group: str = ""             # overlap group id from the inventory

    @property
    def has_mask(self):
        return self.ann_path is not None

    @property
    def pixel_nm(self):
        return pixel_size_nm(self.name)


@functools.lru_cache(maxsize=1)
def _inventory():
    inv = pd.read_csv(INVENTORY, dtype={"overlap_group": str})
    return inv[inv.modality == "TEM"].reset_index(drop=True)


def inventory():
    """TEM rows of scripts/expected_inventory.csv (name, orig_file, ann_file, pixel_nm, overlap_group, mask_px)."""
    return _inventory().copy()


def list_samples(annotated_only=False):
    d = data_dir() / TEM_SUBDIR
    out = [Sample(r.name, d / r.orig_file, d / r.ann_file if isinstance(r.ann_file, str) else None, str(r.overlap_group))
           for r in _inventory().itertuples()]
    return [s for s in out if s.has_mask] if annotated_only else out


def get_sample(name):
    for s in list_samples():
        if s.name == name:
            return s
    raise KeyError(name)


@functools.lru_cache(maxsize=None)
def pixel_size_nm(name):
    """Pixel size (nm) of a TEM image; it varies per image (2.55-25.7 nm)."""
    return common.tem_pixel_nm(get_sample(name).orig_path)


def load_image(name):
    """Original grey image (uint8, 2-D), data bar cropped."""
    a = tifffile.imread(get_sample(name).orig_path)
    assert a.ndim == 2 and a.dtype == np.uint8, (name, a.shape, a.dtype)
    return a[:TEM_CROP_ROWS]


def load_mask(name):
    """Organizer mask (bool, True = basal lamina) on the cropped grid; None if the image has no annotated twin."""
    s = get_sample(name)
    if not s.has_mask:
        return None
    f = data_dir() / "masks" / (name + ".png")
    if f.exists():
        return np.array(Image.open(f)) > 0
    return common.mask_from_rgb(tifffile.imread(s.ann_path)[:TEM_CROP_ROWS])
