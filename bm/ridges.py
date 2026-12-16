"""Scale-space Hessian ridges of a BM probability map and the auto-context (stage 2) features built from them.

Everything is defined in nm via the per-image pixel size; nothing is resampled. Smoothing / Hessians / NMS run on the GPU
with torch when CUDA is available (identical maths, scipy/CPU fallback in the same code).
"""
import numpy as np, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
from scipy import ndimage as ndi

SCALES_NM = (20, 40, 80)
VAL_SIGMA_NM = 10
SQ = np.ones((3, 3), bool)


try:
    import torch, torch.nn.functional as TF
    DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except Exception:      # CPU / scipy fallback
    torch = None


def _kern(s, order):
    r = int(4 * s + 0.5); x = np.arange(-r, r + 1, dtype=np.float64); g = np.exp(-0.5 * (x / s) ** 2); g /= g.sum()
    if order == 1:
        g = -x / s ** 2 * g
    elif order == 2:
        g = (x ** 2 / s ** 4 - 1 / s ** 2) * g
    return g


def _g(a, s, order=(0, 0), **k):
    """Gaussian smoothing / derivative (separable, reflect padding). torch (GPU when available) with identical maths; scipy fallback."""
    if torch is None or max(order) > 2:
        return ndi.gaussian_filter(a, s, order=order, mode="reflect")
    t = torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=DEV)[None, None]
    for ax, o in ((0, order[0]), (1, order[1])):
        kk = torch.as_tensor(_kern(s, o)[::-1].copy(), dtype=torch.float32, device=DEV); r = len(kk) // 2
        shp = (1, 1, -1, 1) if ax == 0 else (1, 1, 1, -1)
        pad = (0, 0, r, r) if ax == 0 else (r, r, 0, 0)
        mode = "reflect" if t.shape[2 + ax] > r else "replicate"
        t = TF.conv2d(TF.pad(t, pad, mode=mode), kk.view(shp))
    return t[0, 0].cpu().numpy()


def _mc(a, yy, xx):
    """bilinear sample a at (yy, xx) (border clamp) == ndi.map_coordinates(order=1, mode='nearest')."""
    if torch is None:
        return ndi.map_coordinates(a, [yy, xx], order=1, mode="nearest")
    H, W = a.shape
    A = torch.as_tensor(a, dtype=torch.float32, device=DEV)[None, None]
    gx = torch.as_tensor(xx, dtype=torch.float32, device=DEV) / (W - 1) * 2 - 1; gy = torch.as_tensor(yy, dtype=torch.float32, device=DEV) / (H - 1) * 2 - 1
    out = TF.grid_sample(A, torch.stack([gx, gy], -1)[None], mode="bilinear", padding_mode="border", align_corners=True)
    return out[0, 0].cpu().numpy()


def ridge_candidates(prob, px, scales_nm=SCALES_NM, val_nm=VAL_SIGMA_NM, rmin=0.004):
    """Scale-space ridge detector. Returns dict: val (lightly smoothed prob, used for thresholds), nms (bool 1-px-ish ridge candidates),
    strength (normalised -lambda_min*sigma^2 at the selected scale), scale index, normal angle."""
    prob = prob.astype(np.float32); val = _g(prob, max(val_nm / px, 1.0))
    R, NMS, TH = [], [], []
    yy, xx = np.mgrid[0:prob.shape[0], 0:prob.shape[1]].astype(np.float32)
    for sn in scales_nm:
        s = max(sn / px, 1.2)
        hxx = _g(prob, s, order=(0, 2)) * s * s; hyy = _g(prob, s, order=(2, 0)) * s * s; hxy = _g(prob, s, order=(1, 1)) * s * s
        t = 0.5 * (hxx + hyy); d = np.sqrt(0.25 * (hxx - hyy) ** 2 + hxy ** 2); lmin = t - d
        th = 0.5 * np.arctan2(2 * hxy, hxx - hyy) + np.pi / 2          # direction of the most negative curvature = ridge normal
        nx, ny = np.cos(th), np.sin(th); ps = _g(prob, s)
        a = _mc(ps, yy + ny, xx + nx); b = _mc(ps, yy - ny, xx - nx)
        R.append(np.maximum(-lmin, 0)); TH.append(th); NMS.append((ps >= a) & (ps >= b) & (-lmin > rmin))
    R = np.stack(R); sel = R.argmax(0)
    nms = np.zeros(prob.shape, bool); th = np.zeros(prob.shape, np.float32)
    for i in range(len(scales_nm)):
        nms |= NMS[i] & (sel == i); th = np.where(sel == i, TH[i], th)
    return dict(val=val, nms=nms, strength=R.max(0), scale=sel, theta=th)


# ------------------------------------------------------------------ autocontext features
RFEAT = ["p10", "p30", "p60", "p120", "R30", "R60", "coh_p", "E_p", "ridge_len", "d_ridge"]


def ridge_feature_maps(prob, px, hi=0.6, lo=0.3):
    """Stage-1 probability features for the autocontext stage 2, shape (len(RFEAT), H, W)."""
    prob = prob.astype(np.float32); out = []
    for nm in (10, 30, 60, 120):
        out.append(_g(prob, max(nm / px, 1.0)))
    for nm in (30, 60):
        s = max(nm / px, 1.2)
        hxx = _g(prob, s, order=(0, 2)) * s * s; hyy = _g(prob, s, order=(2, 0)) * s * s; hxy = _g(prob, s, order=(1, 1)) * s * s
        out.append(np.maximum(-(0.5 * (hxx + hyy) - np.sqrt(0.25 * (hxx - hyy) ** 2 + hxy ** 2)), 0))
    s = max(20 / px, 1.0); gy = _g(prob, s, order=(1, 0)); gx = _g(prob, s, order=(0, 1)); r = max(80 / px, 2.0)
    jxx, jyy, jxy = _g(gx * gx, r), _g(gy * gy, r), _g(gx * gy, r); tr = jxx + jyy
    out.append(np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (tr + 1e-6)); out.append(np.log(tr + 1e-6))
    cand = ridge_candidates(prob, px); low = cand["nms"] & (cand["val"] > 0.3)
    d = ndi.binary_dilation(low, structure=SQ); lab, n = ndi.label(d, structure=SQ)
    if n:
        seeds = np.unique(lab[low & (cand["val"] > hi)]); seeds = seeds[seeds > 0]
        size = ndi.sum(low, lab, index=np.arange(1, n + 1)) * px * 1.1
        good = np.zeros(n + 1, bool); good[seeds] = True; ln = np.zeros(n + 1, np.float32); ln[1:] = size
        ridge = low & good[lab]
        if ridge.any():
            dist, (iy, ix) = ndi.distance_transform_edt(~ridge, return_indices=True)
            dn = dist * px; nl = ln[lab[iy, ix]]
            out.append(np.where(dn < 100, nl, 0).astype(np.float32)); out.append(np.minimum(dn, 400).astype(np.float32))
        else:
            out.append(np.zeros_like(prob)); out.append(np.full_like(prob, 400))
    else:
        out.append(np.zeros_like(prob)); out.append(np.full_like(prob, 400))
    return np.stack(out).astype(np.float32)
