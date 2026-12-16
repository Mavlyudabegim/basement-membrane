"""Hand-labelled BM tiles: ``<manual_labels_dir>/<tile_id>.npz`` (default data/manual_labels, see its README).

Keys: bm (painted stroke), bm_skel (1-px centreline: use for positives, strokes mark WHERE the BM runs, not its width),
notbm (sure not-BM minus an 80 nm buffer around the centreline: use for negatives), notbm_raw (as painted), meta (JSON string:
split ann|train|test, image, y0, x0, size, pixel_nm, buffer_nm, created). Unpainted = unknown (ignore). Never train on `test`.

    from bm import labels
    L = labels.load()            # {tile_id: dict(meta..., bm, bm_skel, notbm, notbm_raw)}
    labels.tiles("train")        # metadata only, filtered by split
"""
import json, functools
from pathlib import Path
import numpy as np
from . import io as bio

KINDS = ("bm", "bm_skel", "notbm", "notbm_raw")


def labels_dir():
    return bio.manual_labels_dir()


def signature(d=None):
    """Changes whenever a label file changes (for caches)."""
    fs = sorted(Path(d or labels_dir()).glob("*.npz"))
    return float(max(f.stat().st_mtime for f in fs)) + len(fs) if fs else 0.0


@functools.lru_cache(maxsize=2)
def _load(d, sig):
    out = {}
    for f in sorted(Path(d).glob("*.npz")):
        with np.load(f) as z:
            out[f.stem] = dict(json.loads(str(z["meta"])), **{k: z[k] for k in KINDS})
    return out


def load():
    """{tile_id: metadata + masks}. Cached; reloads when a file changes. Empty dict if there are no label files."""
    d = labels_dir()
    return _load(str(d), signature(d))


def tiles(split=None):
    """Metadata of the labelled tiles (no masks), optionally one split."""
    return {k: {kk: vv for kk, vv in v.items() if kk not in KINDS} for k, v in load().items()
            if split is None or v["split"] == split}
