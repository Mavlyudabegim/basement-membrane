"""Pixel features of the classical BM detector (random forest): core filters + dense HOG + perpendicular profile.

All scales are nm and converted with the per-image pixel size; no resampling of the image.
"""
import numpy as np
from scipy import ndimage as ndi

SIGMA_MIN_PX = 0.8
S_MEM, S_BM1, S_BM2, S_CTX = 8, 30, 50, 150
HOG_CFG = dict(cell=120, n=18, blk=3, sm=8, rel=1, rho=90)     # best config of the tuning search
PF_CFG = dict(sm=10, rho=80)

CORE_NAMES = ["g8", "g30", "g50", "g150", "dog_8_30", "c30", "c50", "std30", "std100", "coh50", "coh150", "energy50",
              "cos2t150", "sin2t150", "hmin8", "hmax8", "hmin30", "hmax30", "hmin50", "hmax50"]
HOG_NAMES = [f"hogd{i}" for i in range(HOG_CFG["n"])] + ["hogd_E"]
PF_NAMES = ["pf_spacing", "pf_asym_d", "pf_maxmin", "pf_minmin", "pf_sandwich", "pf_contrast", "pf_plat_std", "pf_asym_v",
            "pf_outer", "pf_c_minus", "pf_plat_w"] + [f"pf_S{k}" for k in range(2, 30, 3)] + [f"pf_A{k}" for k in (5, 11, 17, 23)]
ALL_NAMES = CORE_NAMES + HOG_NAMES + PF_NAMES


def _s(nm, px):
    return max(nm / px, SIGMA_MIN_PX)


def gf(a, nm, px, **k):
    return ndi.gaussian_filter(a, _s(nm, px), mode="reflect", **k)


def norm(img):
    lo, hi = np.percentile(img, [1, 99])
    return ((img.astype(np.float32) - lo) / (hi - lo)).astype(np.float32)


def core_maps(a, px):
    F = {}
    g = {s: gf(a, s, px) for s in (S_MEM, S_BM1, S_BM2, S_CTX)}
    F["g8"], F["g30"], F["g50"], F["g150"] = g[S_MEM], g[S_BM1], g[S_BM2], g[S_CTX]
    F["dog_8_30"] = g[S_MEM] - g[S_BM1]
    F["c30"] = g[S_BM1] - g[S_CTX]
    F["c50"] = g[S_BM2] - g[S_CTX]
    for s in (30, 100):
        m2 = gf(a * a, s, px); m1 = gf(a, s, px)
        F[f"std{s}"] = np.sqrt(np.maximum(m2 - m1 * m1, 0))
    gy = gf(a, S_MEM, px, order=(1, 0)); gx = gf(a, S_MEM, px, order=(0, 1))
    for rho in (50, 150):
        jxx, jyy, jxy = gf(gx * gx, rho, px), gf(gy * gy, rho, px), gf(gx * gy, rho, px)
        tr = jxx + jyy; d = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2)
        F[f"coh{rho}"] = d / (tr + 1e-6)
        if rho == 50:
            F["energy50"] = tr
        if rho == 150:
            th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
            F["cos2t150"], F["sin2t150"] = np.cos(2 * th), np.sin(2 * th)
    for s in (S_MEM, S_BM1, S_BM2):
        sp = _s(s, px)
        hyy = gf(a, s, px, order=(2, 0)) * sp ** 2; hxx = gf(a, s, px, order=(0, 2)) * sp ** 2; hxy = gf(a, s, px, order=(1, 1)) * sp ** 2
        t = 0.5 * (hxx + hyy); d = np.sqrt(0.25 * (hxx - hyy) ** 2 + hxy ** 2)
        F[f"hmin{s}"], F[f"hmax{s}"] = t - d, t + d
    return [F[n].astype(np.float32) for n in CORE_NAMES]


def dense_hog(a, px, cell, n, blk, sm, rel, rho=90):
    gy = gf(a, sm, px, order=(1, 0)); gx = gf(a, sm, px, order=(0, 1)); mag = np.hypot(gx, gy); ang = np.arctan2(gy, gx) % np.pi
    if rel:
        jxx, jyy, jxy = gf(gx * gx, rho, px), gf(gy * gy, rho, px), gf(gx * gy, rho, px)
        ang = (ang - 0.5 * np.arctan2(2 * jxy, jxx - jyy)) % np.pi
    p = ang / np.pi * n; b0 = np.floor(p).astype(np.int32); w = (p - b0).astype(np.float32); b0 %= n; b1 = (b0 + 1) % n
    c = max(int(round(cell / px)), 3)
    H = np.stack([ndi.uniform_filter(mag * (np.where(b0 == k, 1 - w, 0) + np.where(b1 == k, w, 0)), c, mode="reflect") for k in range(n)]).astype(np.float32)
    s = (H ** 2).sum(0); E = ndi.uniform_filter(s, c * blk, mode="reflect") if blk > 1 else s
    v = np.minimum(H / np.sqrt(E + 1e-3 * E.mean() + 1e-12), 0.2)
    E2 = (v ** 2).sum(0); E2 = ndi.uniform_filter(E2, c * blk, mode="reflect") if blk > 1 else E2
    v = v / np.sqrt(E2 + 1e-6)
    return [v[k] for k in range(n)] + [np.log(np.sqrt(s) + 1e-4)]


TT = np.arange(-150, 151, 5.0); CT = 30; DD = TT[CT + 1:]


def profile_feats(a, px, sm, rho, flat):
    Hh, Ww = a.shape; g = gf(a, sm, px); gy = gf(a, 8, px, order=(1, 0)); gx = gf(a, 8, px, order=(0, 1))
    jxx, jyy, jxy = gf(gx * gx, rho, px), gf(gy * gy, rho, px), gf(gx * gy, rho, px)
    th = (0.5 * np.arctan2(2 * jxy, jxx - jyy)).ravel()[flat]; r, c = flat // Ww, flat % Ww
    outs = []
    for i in range(0, len(flat), 100000):
        sl = slice(i, i + 100000); t = TT / px
        R = r[sl, None] + np.sin(th[sl])[:, None] * t[None]; C = c[sl, None] + np.cos(th[sl])[:, None] * t[None]
        P = ndi.map_coordinates(g, [R, C], order=1, mode="nearest")
        Rh = P[:, CT + 1:]; Lh = P[:, CT - 1::-1][:, :30]; win = (DD >= 15) & (DD <= 110)
        Lw = np.where(win, Lh, np.inf); Rw = np.where(win, Rh, np.inf)
        iL, iR = Lw.argmin(1), Rw.argmin(1); mL, mR = Lw.min(1), Rw.min(1); dL, dR = DD[iL], DD[iR]
        M = (TT[None] >= -(dL - 8)[:, None]) & (TT[None] <= (dR - 8)[:, None]); M[:, CT] = True; cnt = M.sum(1)
        pm = (P * M).sum(1) / cnt; ps = np.sqrt((((P - pm[:, None]) ** 2) * M).sum(1) / cnt); mean_m = 0.5 * (mL + mR); P0 = P[:, CT]
        outer = 0.5 * (Lh[:, DD >= 120].mean(1) + Rh[:, DD >= 120].mean(1))
        cols = [dL + dR, np.abs(dL - dR), np.maximum(mL, mR), np.minimum(mL, mR), pm - np.maximum(mL, mR), pm - mean_m, ps, np.abs(mL - mR), outer - pm, P0 - mean_m, cnt * 5.0]
        S = 0.5 * (Rh + Lh); cols += [S[:, k] - P0 for k in range(2, 30, 3)]; cols += [np.abs(Rh - Lh)[:, k] for k in (5, 11, 17, 23)]
        outs.append(np.stack(cols, 1).astype(np.float32))
    return np.vstack(outs)


def extract(img, px, flat):
    """Feature matrix (len(flat), len(ALL_NAMES)) at the flat pixel indices."""
    a = norm(img)
    cols = [m.ravel()[flat] for m in core_maps(a, px)]
    cols += [m.ravel()[flat] for m in dense_hog(a, px, **HOG_CFG)]
    X = np.hstack([np.stack(cols, 1), profile_feats(a, px, PF_CFG["sm"], PF_CFG["rho"], flat)])
    return X.astype(np.float32)
