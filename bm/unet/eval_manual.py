"""Evaluation on the hand-painted tiles: BM centreline (positives) vs buffered notBM (negatives), on held-out probability maps."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score
from . import data as Dt

DIL_NM, THR = 25.0, (0.5, 0.3)


def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def eval_tile(p, tid, info):
    """p: full-image probability map. Returns dict of metrics for one tile."""
    y0, x0, n, px = info["y0"], info["x0"], info["size"], info["pixel_nm"]
    p = p[y0:y0 + n, x0:x0 + n].astype(np.float32); sk, nb = Dt.tile_masks(tid)
    pd_ = ndi.maximum_filter(p, footprint=disk(max(int(round(DIL_NM / px)), 1)))
    pos, neg = pd_[sk], pd_[nb]; row = dict(tile=tid, n_bm=int(sk.sum()), n_notbm=int(nb.sum()))
    if len(pos) and len(neg):
        if len(neg) > 200_000: neg = neg[np.random.default_rng(0).choice(len(neg), 200_000, replace=False)]
        row["auc"] = roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
    else:
        row["auc"] = np.nan
    for t in THR:
        row[f"bm_recall@{t}"] = float((pd_[sk] > t).mean()) if sk.any() else np.nan
        row[f"notbm_fp@{t}"] = float((p[nb] > t).mean()) if nb.any() else np.nan
    return row


def evaluate(probs, split):
    probs = Path(probs); rows = []
    for tid, info in Dt.load_tiles(split).items():
        f = probs / f"{info['image']}.npy"
        if not f.exists():
            print(f"  skip {tid}: no map {f.name}"); continue
        rows.append(eval_tile(np.load(f), tid, info))
    df = pd.DataFrame(rows)
    if len(df):
        df = pd.concat([df, pd.DataFrame([dict(tile="MEAN", **df.drop(columns="tile").mean())])], ignore_index=True)
    return df
