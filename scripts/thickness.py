"""BM thickness along the detected centrelines, measured on the image (never on the probability map).

Why not the map: the U-Nets learn a centreline of fixed width (B: soft line ~60 nm, D: 30 nm band), so the width of the
predicted line says nothing about the tissue.

Method, per image (any probability maps, e.g. the B + D average):
  1. centreline: bm.centreline.extract_centreline(map, threshold --thr) -> ordered segments (>= 400 nm).
  2. every --step-nm along each segment: the grey-value profile across the line (perpendicular to the local direction,
     -200..+200 nm in 2 nm steps, bilinear, on the raw image normalised to its 1st-99th percentile), averaged over
     +-50 nm along the line, then a running mean over --avg-nm of line (default 200 nm, following the curve), smoothed by 4 nm.
     Single short profiles are too noisy: a dark point can be found on both sides almost anywhere (the retracted attempt).
  3. the mean profile across the line is: dark membrane | lighter band (the BM, where the line sits) | dark membrane.
     centre c = brightest point within 30 nm of the line; dark minima = darkest points 15-150 nm left and right of c.
       outer width (b) = distance between the two minima (membrane centre to membrane centre)
       inner width (a) = distance between the half-depth crossings on the inner flanks (edge to edge of the band)
     valid only if both minima are real local minima at least --min-depth below the centre on both sides.
  4. checks (nulls), same function and validity rules:
       random   random tissue points with random direction, > 300 nm from any line, not in bright air/lumen
       other    light bands between two dark lines elsewhere (bright ridges of the image, Hessian at 20 nm),
                > 300 nm from any line and where the map is < 0.15
     A thickness is only BM-specific if the BM values differ from these in every image (earlier attempt: they did not).

    python scripts/thickness.py --maps outputs/thickness/maps_BD                       # all 46 TEM images
    python scripts/thickness.py --maps outputs/thickness/maps_BD --images 17 44 --figures

Outputs in --out (default <out_dir>/thickness/result): points.csv (every BM point), nulls.csv, per_image.csv, summary.md,
figures/<name>.png (line coloured by inner width) with --figures, and profiles.png (mean profiles per image).
Coarse images (>~8 nm/px) are measured too; there the two membranes are only a few px apart and most points fail the
validity rule: that is reported as a limitation, not hidden.
"""
import argparse, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np                                                    # noqa: E402
import pandas as pd                                                   # noqa: E402
from joblib import Parallel, delayed                                  # noqa: E402
from scipy import ndimage as ndi                                      # noqa: E402
from prep import dataset                                              # noqa: E402
from common import out_dir                                            # noqa: E402
from bm import centreline as CL                                       # noqa: E402

S = np.arange(-200, 200.1, 2.0)                                       # nm across the line
HALF_T, SMOOTH_NM, CENTRE_NM, MIN_NM, MAX_NM, FAR_NM = 50.0, 4.0, 30.0, 15.0, 150.0, 300.0


def norm(img):
    lo, hi = np.percentile(img, [1, 99])
    return (img.astype(np.float32) - lo) / max(hi - lo, 1e-6)


def profiles(a, px, yx, nrm, tng, half_t=HALF_T):
    """Mean profile across the line at points yx (N,2, row/col), normal and tangent unit vectors (N,2, row/col),
    averaged over +-half_t nm along the tangent."""
    if not len(yx):
        return np.zeros((0, len(S)), np.float32)
    T = np.arange(-half_t, half_t + 0.1, max(px, 2.0))
    out = []
    for i in range(0, len(yx), 2000):                                 # chunks keep memory small
        p, n, t = yx[i:i + 2000], nrm[i:i + 2000], tng[i:i + 2000]
        yy = p[:, 0, None, None] + (n[:, 0, None, None] * S[None, None, :] + t[:, 0, None, None] * T[None, :, None]) / px
        xx = p[:, 1, None, None] + (n[:, 1, None, None] * S[None, None, :] + t[:, 1, None, None] * T[None, :, None]) / px
        v = ndi.map_coordinates(a, [yy.ravel(), xx.ravel()], order=1, mode="nearest").reshape(yy.shape).mean(1)
        out.append(ndi.gaussian_filter1d(v, SMOOTH_NM / 2.0, axis=1))
    return np.concatenate(out).astype(np.float32)


def _cross(prof, i_from, i_to, level):
    """Position (nm) where prof crosses `level` walking from index i_from towards i_to (linear interpolation), or nan."""
    step = 1 if i_to > i_from else -1
    for i in range(i_from, i_to, step):
        a, b = prof[i], prof[i + step]
        if (a - level) * (b - level) <= 0 and a != b:
            return S[i] + (S[i + step] - S[i]) * (level - a) / (b - a)
    return np.nan


def measure(pr, min_depth):
    """Inner width, outer width, depth (both sides' minimum), valid flag for each profile row."""
    c0 = int(np.argmin(np.abs(S))); w = int(CENTRE_NM / 2); lo, hi = int(MIN_NM / 2), int(MAX_NM / 2)
    res = np.full((len(pr), 4), np.nan, np.float32)
    for k, p in enumerate(pr):
        c = c0 - w + int(np.argmax(p[c0 - w:c0 + w + 1]))
        L = slice(max(c - hi, 1), c - lo + 1); R = slice(c + lo, min(c + hi + 1, len(S) - 1))
        if L.stop - L.start < 3 or R.stop - R.start < 3:
            continue
        iL = L.start + int(np.argmin(p[L])); iR = R.start + int(np.argmin(p[R]))
        real = p[iL] < p[iL - 1] and p[iL] < p[iL + 1] and p[iR] < p[iR - 1] and p[iR] < p[iR + 1]
        dL, dR = p[c] - p[iL], p[c] - p[iR]
        outer = S[iR] - S[iL]
        xl = _cross(p, iL, c, (p[c] + p[iL]) / 2); xr = _cross(p, iR, c, (p[c] + p[iR]) / 2)
        res[k] = [xr - xl, outer, min(dL, dR), float(real and min(dL, dR) >= min_depth and np.isfinite(xl) and np.isfinite(xr))]
    return res


def line_points(cl, px, step_nm):
    P, N, T, seg = [], [], [], []
    for s in cl.segments:
        yx = s.xy[:, ::-1].astype(np.float64)                          # Segment.xy is (x, y)
        k = max(2, int(round(30 / px))); st = max(1, int(round(step_nm / px)))
        for i in range(k, len(yx) - k, st):
            t = yx[i + k] - yx[i - k]; t /= np.linalg.norm(t) + 1e-9
            P.append(yx[i]); T.append(t); N.append([-t[1], t[0]]); seg.append(s.id)
    return np.array(P).reshape(-1, 2), np.array(N).reshape(-1, 2), np.array(T).reshape(-1, 2), np.array(seg, int)


def null_points(a, px, sk, prob, rng, n=1500):
    d = ndi.distance_transform_edt(~sk) * px
    tissue = (ndi.gaussian_filter(a, 50 / px) < 0.8) & (d > FAR_NM)
    cand = np.argwhere(tissue)
    out = {}
    if len(cand):
        c = cand[rng.choice(len(cand), min(n, len(cand)), replace=False)].astype(np.float64)
        ang = rng.uniform(0, np.pi, len(c)); T = np.stack([np.sin(ang), np.cos(ang)], 1)
        out["random"] = (c, np.stack([-T[:, 1], T[:, 0]], 1), T)
    # light bands between dark lines elsewhere: bright ridges (most negative Hessian eigenvalue) of the smoothed image
    sg = max(20 / px, 1.0)
    hyy = ndi.gaussian_filter(a, sg, order=(2, 0)); hxx = ndi.gaussian_filter(a, sg, order=(0, 2)); hxy = ndi.gaussian_filter(a, sg, order=(1, 1))
    tmp = np.sqrt(((hyy - hxx) / 2) ** 2 + hxy ** 2); lam = (hyy + hxx) / 2 - tmp           # smaller eigenvalue (bright ridge < 0)
    ridge = (lam < np.percentile(lam, 5)) & tissue & (prob < 0.15)
    ridge &= lam == ndi.minimum_filter(lam, size=max(3, int(round(30 / px)) | 1))
    cand = np.argwhere(ridge)
    if len(cand):
        c = cand[rng.choice(len(cand), min(n, len(cand)), replace=False)]
        vy, vx = hxy[c[:, 0], c[:, 1]], (lam - hyy)[c[:, 0], c[:, 1]]                    # eigenvector of lam = across the ridge
        nv = np.stack([lam[c[:, 0], c[:, 1]] - hxx[c[:, 0], c[:, 1]], hxy[c[:, 0], c[:, 1]]], 1)
        nv /= np.linalg.norm(nv, axis=1, keepdims=True) + 1e-9
        out["other"] = (c.astype(np.float64), nv, np.stack([-nv[:, 1], nv[:, 0]], 1))
    return out


def one_image(name, maps, thr, step_nm, min_depth, keep_profiles, avg_nm):
    t0 = time.time(); rng = np.random.default_rng(0)
    img = dataset.load_image(name); px = dataset.pixel_size_nm(name); a = norm(img)
    prob = np.load(Path(maps) / f"{name}.npy").astype(np.float32)
    cl = CL.extract_centreline(prob, np.ones(prob.shape, bool), np.zeros(prob.shape, bool), px, thr, **CL.PARAMS)
    P, N, T, seg = line_points(cl, px, step_nm)
    pr = profiles(a, px, P, N, T)
    W = max(1, int(round(avg_nm / step_nm)))                       # running mean over W consecutive points of a segment
    if W > 1 and len(pr):                                          # (follows the curve; ~avg_nm + 100 nm of line per value)
        sm = np.empty_like(pr)
        for sid in np.unique(seg):
            ix = np.flatnonzero(seg == sid); sm[ix] = ndi.uniform_filter1d(pr[ix], W, axis=0, mode="nearest")
        pr = sm
    m = measure(pr, min_depth)
    pts = pd.DataFrame(dict(image=name, px_nm=px, segment=seg, row=P[:, 0] if len(P) else [], col=P[:, 1] if len(P) else [],
                            inner_nm=m[:, 0], outer_nm=m[:, 1], depth=m[:, 2], valid=m[:, 3] > 0))
    nl = []
    for kind, (c, n_, t_) in null_points(a, px, cl.skeleton, prob, rng).items():
        mm = measure(profiles(a, px, c, n_, t_, half_t=(avg_nm + 2 * HALF_T) / 2), min_depth)   # same line length, straight
        nl.append(pd.DataFrame(dict(image=name, px_nm=px, kind=kind, inner_nm=mm[:, 0], outer_nm=mm[:, 1], depth=mm[:, 2], valid=mm[:, 3] > 0)))
    mean_prof = pr.mean(0) if len(pr) else np.full(len(S), np.nan)
    return pts, (pd.concat(nl) if nl else pd.DataFrame()), dict(image=name, px=px, line_um=cl.total_length_nm / 1000,
                                                                seconds=time.time() - t0, mean_profile=mean_prof,
                                                                skeleton=cl.skeleton if keep_profiles else None)


def summarise(pts, nulls):
    rows = []
    for name, g in pts.groupby("image", sort=True):
        v = g[g.valid]; r = dict(image=name[-2:], px_nm=round(g.px_nm.iloc[0], 2), points=len(g), valid_pct=100 * len(v) / max(len(g), 1))
        for k in ("inner_nm", "outer_nm"):
            q = v[k].quantile([0.25, 0.5, 0.75]) if len(v) else pd.Series([np.nan] * 3, index=[0.25, 0.5, 0.75])
            r[f"{k[:-3]}_median"], r[f"{k[:-3]}_iqr"] = q[0.5], q[0.75] - q[0.25]
        for kind in ("random", "other"):
            h = nulls[(nulls.image == name) & (nulls.kind == kind)] if len(nulls) else pd.DataFrame()
            hv = h[h.valid] if len(h) else h
            r[f"{kind}_valid_pct"] = 100 * len(hv) / max(len(h), 1) if len(h) else np.nan
            r[f"{kind}_inner_median"] = hv.inner_nm.median() if len(hv) else np.nan
            r[f"{kind}_outer_median"] = hv.outer_nm.median() if len(hv) else np.nan
            if len(hv) >= 20 and len(v) >= 20:                     # bootstrap CI of the BM - null difference in medians
                rng = np.random.default_rng(0); bv, hn = v.inner_nm.values, hv.inner_nm.values
                diffs = [np.median(rng.choice(bv, len(bv))) - np.median(rng.choice(hn, len(hn))) for _ in range(500)]
                r[f"inner_minus_{kind}_ci"] = f"{np.percentile(diffs, 2.5):+.0f}..{np.percentile(diffs, 97.5):+.0f}"
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", required=True, help="folder of <name>.npy probability maps (e.g. the B + D average)")
    ap.add_argument("--thr", type=float, default=0.40, help="line threshold (0.40 = chosen on held-out data for the B + D average)")
    ap.add_argument("--images", nargs="*", default=None)
    ap.add_argument("--step-nm", type=float, default=20.0)
    ap.add_argument("--avg-nm", type=float, default=200.0, help="profiles averaged along this much line per value (nulls: same length, straight)")
    ap.add_argument("--min-depth", type=float, default=0.06, help="minimum dark-membrane depth below the centre (normalised grey)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = Path(a.out) if a.out else out_dir() / "thickness" / "result"; out.mkdir(parents=True, exist_ok=True)
    names = [dataset.full_name(i) for i in a.images] if a.images else dataset.names("TEM")
    res = Parallel(n_jobs=a.workers, backend="loky")(delayed(one_image)(n, a.maps, a.thr, a.step_nm, a.min_depth, a.figures, a.avg_nm) for n in names)
    pts = pd.concat([r[0] for r in res], ignore_index=True); nulls = pd.concat([r[1] for r in res if len(r[1])], ignore_index=True)
    pts.to_csv(out / "points.csv", index=False); nulls.to_csv(out / "nulls.csv", index=False)
    tab = summarise(pts, nulls); rs = sorted(res, key=lambda r: r[2]["image"])
    mp = np.array([measure(r[2]["mean_profile"][None], 0.0)[0] if np.isfinite(r[2]["mean_profile"]).all() else [np.nan] * 4 for r in rs])
    tab["meanprof_inner"], tab["meanprof_outer"] = mp[:, 0], mp[:, 1]           # widths of the image's mean profile (all points)
    tab["line_um"] = [round(r[2]["line_um"], 1) for r in rs]
    tab.to_csv(out / "per_image.csv", index=False)
    print(tab.round(1).to_string(index=False)); print("seconds per image", round(np.mean([r[2]["seconds"] for r in res]), 1))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    k = int(np.ceil(len(res) / 8)); fig, ax = plt.subplots(k, 8, figsize=(24, 3 * k), squeeze=False)
    for i, r in enumerate(sorted(res, key=lambda r: r[2]["image"])):
        A = ax[i // 8][i % 8]; A.plot(S, r[2]["mean_profile"]); A.axvline(0, c="k", lw=0.5)
        A.set_title(f"{r[2]['image'][-2:]}  {r[2]['px']:.1f} nm/px", fontsize=9); A.tick_params(labelsize=7)
    for j in range(len(res), k * 8):
        ax[j // 8][j % 8].axis("off")
    plt.tight_layout(); plt.savefig(out / "profiles.png", dpi=70); plt.close()
    if a.figures:
        (out / "figures").mkdir(exist_ok=True); cm = matplotlib.colormaps["viridis"]
        for r in res:
            name = r[2]["image"]; g = pts[(pts.image == name)]
            img = norm(dataset.load_image(name)); rgb = np.repeat((np.clip(img, 0, 1) * 255).astype(np.uint8)[..., None], 3, 2)
            sk = ndi.binary_dilation(r[2]["skeleton"], iterations=2); rgb[sk] = (230, 60, 60)          # red = line, not measurable
            for _, p in g[g.valid].iterrows():
                c = (np.array(cm(np.clip((p.inner_nm - 20) / 120, 0, 1))[:3]) * 255).astype(np.uint8)
                y, x = int(p.row), int(p.col); rr = max(3, int(round(10 / p.px_nm)))
                rgb[max(y - rr, 0):y + rr + 1, max(x - rr, 0):x + rr + 1] = c
            plt.imsave(out / "figures" / f"{name}.png", rgb)
    md = ["# BM thickness along the B + D centrelines", "", f"maps: `{a.maps}`, threshold {a.thr}, step {a.step_nm} nm, averaged over {a.avg_nm} nm of line, min depth {a.min_depth}", "",
          "inner = edge-to-edge width of the lighter band between the two dark membranes (half depth); outer = membrane centre to centre.",
          "random / other = the same measurement at random tissue points / at light bands between dark lines elsewhere (> 300 nm from any line).", "",
          "| " + " | ".join(tab.columns) + " |", "|" + "---|" * len(tab.columns)] + \
         ["| " + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in r) + " |" for r in tab.itertuples(index=False)]
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8"); print("->", out)


if __name__ == "__main__":
    main()
