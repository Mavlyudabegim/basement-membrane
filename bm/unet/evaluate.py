"""LOGO evaluation of probability maps with the pipeline's own centreline extraction and metrics.

For each annotated image: prob -> (x loose corridor gate, zero on SAM safe negatives, exactly as the pipeline's stage 3) ->
pipeline centreline at a threshold -> recall of the GT skeleton at 50/100 nm, precision at 50 nm (lower bound), predicted/GT
length ratio. Threshold for an image = argmax of mean F1 (recall@50 vs precision-LB; balanced, does not reward
over-detection like F2) over the images of the OTHER folds. Also the full-image BM-vs-ring AUC on the raw (ungated)
probability (ring = 20-80 nm outside the mask).
Without SAM context maps the gate is the whole image and no safe negatives are zeroed (one warning); numbers then differ from the
reported ones, which used the maps.
"""
import json
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score
from joblib import Parallel, delayed
from skimage.morphology import skeletonize
from .. import io as bio, sam as S, centreline as CL
from ..centreline import PARAMS
from . import data as Dt

TOL_NM = 50
GRID = np.round(np.r_[0.02, 0.05, np.arange(0.10, 0.91, 0.05)], 2)


def fold_of(t):
    return next(k for k, v in Dt.FOLDS.items() if t in v)


def eval_context(t, force=False):
    """gate (loose air-blood corridor) and safe negatives from the SAM class map, cached; (all True, all False) without SAM."""
    n = Dt.full_name(t)
    cache = bio.scratch_dir() / "unet" / "eval_ctx"; cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"{t}.npz"; ver = S.cm_version(n)
    if f.exists() and not force:
        z = np.load(f)
        if str(z["cm_version"]) == ver:
            return z["gate"], z["safe"]
    px = bio.pixel_size_nm(n)
    ctx = S.load_context(n, (2048, 2048), px); gate = S.eval_gate(ctx)
    np.savez_compressed(f, gate=gate, safe=ctx.safe_neg, cm_version=np.array(ver))
    return gate, ctx.safe_neg


def gt_metrics(cl, mask, px, tol=TOL_NM):
    """Recall of the GT skeleton / precision (lower bound, the GT is incomplete) of a predicted centreline at `tol` nm."""
    mask = np.array(mask, bool); gsk = skeletonize(mask); out = {}
    if cl.skeleton.any():
        d_pred = ndi.distance_transform_edt(~cl.skeleton) * px
        d_gt = ndi.distance_transform_edt(~mask) * px
        out["gt_recall_50nm"] = float((d_pred[gsk] <= tol).mean())
        out["gt_recall_100nm"] = float((d_pred[gsk] <= 2 * tol).mean())
        out["gt_precision_50nm_LB"] = float((d_gt[cl.skeleton] <= tol).mean())
    else:
        out["gt_recall_50nm"] = out["gt_recall_100nm"] = 0.0; out["gt_precision_50nm_LB"] = np.nan
    out["gt_skeleton_um"] = float(gsk.sum() * px * 1.1 / 1000)
    return out


def ring_auc(prob, mask, px):
    d_out = ndi.distance_transform_edt(~mask) * px
    ring = ~mask & (d_out > 20) & (d_out <= 80); far = d_out > 300
    a = lambda neg: float(roc_auc_score(np.r_[np.ones(mask.sum()), np.zeros(neg.sum())], np.r_[prob[mask], prob[neg]]))
    return a(ring), a(far)


def _one(prob, gate, safe, mask, px, thr):
    cl = CL.extract_centreline(prob, gate, safe, px, thr, **PARAMS)
    m = gt_metrics(cl, mask, px)
    p = m["gt_precision_50nm_LB"]; p = 0.0 if not np.isfinite(p) else p; r = m["gt_recall_50nm"]
    m["f1"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    m["pred_um"] = cl.total_length_nm / 1000; m["len_ratio"] = m["pred_um"] / m["gt_skeleton_um"]
    return m


def sweep(prob_dir, names=Dt.TEM_ANN, grid=GRID, n_jobs=8):
    """Threshold sweep for all annotated images -> DataFrame (one row per image x threshold) + ring AUC table."""
    from pathlib import Path
    prob_dir = Path(prob_dir); jobs, keys, aucs = [], [], []
    names = [t for t in names if (prob_dir / f"{Dt.full_name(t)}.npy").exists()]
    for t in names:
        n = Dt.full_name(t); px = bio.pixel_size_nm(n); mask = bio.load_mask(n)
        prob = np.load(prob_dir / f"{n}.npy").astype(np.float32)
        gate, safe = eval_context(t)
        ar, af = ring_auc(prob, mask, px)
        ag, _ = ring_auc(prob * gate * ~safe, mask, px)
        aucs.append(dict(img=t, ring_auc=ar, far_auc=af, ring_auc_gated=ag))
        pg = prob * gate * ~safe
        for thr in grid:
            jobs.append(delayed(_one)(pg, gate, safe, mask, px, thr)); keys.append((t, thr))
    res = Parallel(n_jobs=n_jobs, max_nbytes=None)(jobs)
    df = pd.DataFrame([dict(img=t, thr=thr, **m) for (t, thr), m in zip(keys, res)])
    df["fold"] = df.img.map(fold_of)
    return df, pd.DataFrame(aucs)


def pick_threshold(o, crit="f1", budget=2.0):
    """crit 'f1': argmax mean F1. crit 'budget': argmax mean recall@50 subject to pooled pred/GT length <= budget
    (pipeline-v2 objective; image 05 excluded from the objective as in v2)."""
    if crit.startswith("budget"):
        budget = float(crit[6:] or budget)
        o = o[o.img != "05"]
        g = o.groupby("thr").agg(r=("gt_recall_50nm", "mean"), p=("pred_um", "sum"), l=("gt_skeleton_um", "sum"))
        ok = g[g.p / g.l <= budget]
        return float((ok if len(ok) else g.loc[[(g.p / g.l).idxmin()]]).r.idxmax())
    return float(o.groupby("thr")[crit].mean().idxmax())


def choose(df, crit="f1"):
    """Per-image row at the threshold chosen on the other folds."""
    rows = []
    for t, g in df.groupby("img"):
        f = fold_of(t)
        o = df[df.fold != f]
        thr = pick_threshold(o if len(o) else df, crit)               # (own fold only for incomplete smoke runs)
        rows.append(g[np.isclose(g.thr, thr)].iloc[0])
    out = pd.DataFrame(rows).reset_index(drop=True)
    return out


def group_ci(tab, col="gt_recall_50nm", n_boot=4000, seed=0):
    """Length-weighted metric and 95 % bootstrap CI over the 5 overlap groups."""
    rng = np.random.default_rng(seed); groups = list(Dt.FOLDS)
    g = {k: tab[tab.fold == k] for k in groups}
    def lw(sel):
        d = pd.concat([g[k] for k in sel])
        with np.errstate(invalid="ignore", divide="ignore"):       # NaN when a fold is missing (partial smoke runs)
            return float((d[col] * d.gt_skeleton_um).sum() / d.gt_skeleton_um.sum())
    bs = [lw(rng.choice(groups, len(groups))) for _ in range(n_boot)]
    return lw(groups), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def mean_group_ci(tab, col="gt_recall_50nm", n_boot=4000, seed=0):
    """pipeline-v2 style: CI of the mean over groups (images of a group averaged first)."""
    rng = np.random.default_rng(seed); gm = tab.groupby("fold")[col].mean().values
    bs = [rng.choice(gm, len(gm)).mean() for _ in range(n_boot)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def summarise(prob_dir, label="", n_jobs=4, out_dir=None, df=None, auc=None):
    if df is None:
        df, auc = sweep(prob_dir, n_jobs=n_jobs)
    out = {}
    for crit in ("f1", "budget2", "budget1"):
        out[crit] = _summ(df, auc, label, crit, out_dir)
    return out["f1"][0], {**out["f1"][1], "budget2": out["budget2"][1], "budget1": out["budget1"][1]}


def _summ(df, auc, label, crit, out_dir):
    tab = choose(df, crit).merge(auc, on="img")
    cols = ["img", "fold", "thr", "ring_auc", "ring_auc_gated", "far_auc", "gt_recall_50nm", "gt_recall_100nm", "gt_precision_50nm_LB",
            "f1", "len_ratio", "pred_um", "gt_skeleton_um"]
    tab = tab[cols].sort_values("img").reset_index(drop=True)
    lw, lo, hi = group_ci(tab)
    lw100, lo100, hi100 = group_ci(tab, "gt_recall_100nm")
    s = dict(label=label, criterion=crit, mean_ring_auc=tab.ring_auc.mean(), mean_ring_auc_gated=tab.ring_auc_gated.mean(),
             mean_recall50=tab.gt_recall_50nm.mean(), mean_recall50_groupci=mean_group_ci(tab), lw_recall50=lw, lw_recall50_ci=(lo, hi), mean_recall100=tab.gt_recall_100nm.mean(),
             lw_recall100=lw100, lw_recall100_ci=(lo100, hi100), mean_prec_LB=tab.gt_precision_50nm_LB.mean(), mean_f1=tab.f1.mean(),
             median_len_ratio=tab.len_ratio.median(), total_len_ratio=tab.pred_um.sum() / tab.gt_skeleton_um.sum(),
             recall50_05=float(tab[tab.img == "05"].gt_recall_50nm.iloc[0]) if (tab.img == "05").any() else float("nan"),
             mean_recall50_excl05=tab[tab.img != "05"].gt_recall_50nm.mean())
    if out_dir is not None:
        from pathlib import Path
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "sweep.csv", index=False); tab.to_csv(out_dir / f"per_image_{crit}.csv", index=False)
        (out_dir / f"summary_{crit}.json").write_text(json.dumps(s, indent=1, default=float))
    return tab, s
