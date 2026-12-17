"""Basement-membrane thickness along the centrelines of quant.centreline (step 3 of quantification).

Measured on the IMAGE, never on the probability map: the U-Nets learn a centreline of fixed width, so the width of the
predicted band says nothing about the tissue.

Across the BM the image shows: dark line | lighter band (the BM, where the centreline sits) | dark line.
At points every step_nm along each segment:
  1. grey-value profile across the line, direction (-ty, tx), -200..+200 nm in 2 nm steps, bilinear, on the image
     normalised to its 1st-99th percentile; averaged over +-50 nm along the line;
  2. running mean of the profiles over avg_nm of the same segment (follows the curve; single profiles are too noisy);
  3. smoothed by 4 nm; centre = brightest point within 15 nm of the line; dark minima = darkest points 15-150 nm to
     each side;
  4. thickness = FWHM of the light band: on each side the edge is where the profile is half-way between the centre value
     and that side's minimum (each side its own half level); thickness = distance between the two edges.
     Also kept: outer_nm = minimum to minimum (centres of the dark lines).
  5. valid only if both minima are real local minima at least min_depth below the centre. Otherwise "not measurable".
Points within end_nm of a segment end (junction, free, edge or bridged end) are skipped: the direction and the along-line
average are not defined there. Bridges are gaps: nothing is measured on them.

Use:
    from quant.centreline import Params, extract
    from quant.thickness import TParams, measure_result
    res = extract(prob, px_nm, Params(thr=0.40))
    df = measure_result(image_u8, res, TParams())      # one row per measured point
"""
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

S = np.arange(-200, 200.1, 2.0)        # nm across the line (profile grid)


@dataclass
class TParams:
    step_nm: float = 20.0        # one measurement every step_nm along a segment
    avg_nm: float = 200.0        # profiles averaged over this much line (running mean within the segment)
    half_t_nm: float = 50.0      # each profile is itself averaged over +-half_t_nm along the tangent
    profile_smooth_nm: float = 4.0   # smoothing of the profile across the line
    centre_nm: float = 15.0      # the light-band centre is searched within +-centre_nm of the centreline
    min_nm: float = 15.0         # dark minima are searched from min_nm ...
    max_nm: float = 150.0        # ... to max_nm from the centre, on each side
    min_depth: float = 0.06      # both minima at least this far below the centre (normalised grey) to be valid
    end_nm: float = 30.0         # skip points this close to a segment end


def normalise(img):
    lo, hi = np.percentile(img, [1, 99])
    return (np.asarray(img, np.float32) - lo) / max(hi - lo, 1e-6)


def profiles(a, px, xy, tangent, tp: TParams):
    """Profiles across the line. a: normalised image; xy, tangent: (n, 2) as (x, y) in pixels. Returns (n, len(S))."""
    if not len(xy):
        return np.zeros((0, len(S)), np.float32)
    nx, ny = -tangent[:, 1], tangent[:, 0]                       # normal (x, y) = (-ty, tx)
    T = np.arange(-tp.half_t_nm, tp.half_t_nm + 0.1, max(px, 2.0))
    out = []
    for i in range(0, len(xy), 2000):
        x0, y0 = xy[i:i + 2000, 0, None, None], xy[i:i + 2000, 1, None, None]
        tx, ty = tangent[i:i + 2000, 0, None, None], tangent[i:i + 2000, 1, None, None]
        nxx, nyy = nx[i:i + 2000, None, None], ny[i:i + 2000, None, None]
        xx = x0 + (nxx * S[None, None, :] + tx * T[None, :, None]) / px
        yy = y0 + (nyy * S[None, None, :] + ty * T[None, :, None]) / px
        v = ndi.map_coordinates(a, [yy.ravel(), xx.ravel()], order=1, mode="nearest").reshape(yy.shape).mean(1)
        out.append(v)
    return np.concatenate(out).astype(np.float32)


def _cross(prof, i_from, i_to, level):
    """Position in nm where prof crosses level, walking from index i_from towards i_to (linear interpolation); nan if none."""
    step = 1 if i_to > i_from else -1
    for i in range(i_from, i_to, step):
        a, b = prof[i], prof[i + step]
        if (a - level) * (b - level) <= 0 and a != b:
            return S[i] + (S[i + step] - S[i]) * (level - a) / (b - a)
    return np.nan


def measure_profiles(pr, tp: TParams):
    """(n, 4): fwhm_nm, outer_nm, depth, valid (0/1) for each (already averaged) profile."""
    pr = ndi.gaussian_filter1d(pr, tp.profile_smooth_nm / 2.0, axis=1) if len(pr) else pr
    d = S[1] - S[0]
    c0 = int(np.argmin(np.abs(S))); w = int(tp.centre_nm / d); lo, hi = int(tp.min_nm / d), int(tp.max_nm / d)
    res = np.full((len(pr), 4), np.nan, np.float32)
    for k, p in enumerate(pr):
        c = c0 - w + int(np.argmax(p[c0 - w:c0 + w + 1]))
        L = slice(max(c - hi, 1), c - lo + 1); R = slice(c + lo, min(c + hi + 1, len(S) - 1))
        if L.stop - L.start < 3 or R.stop - R.start < 3:
            continue
        iL = L.start + int(np.argmin(p[L])); iR = R.start + int(np.argmin(p[R]))
        real = p[iL] < p[iL - 1] and p[iL] < p[iL + 1] and p[iR] < p[iR - 1] and p[iR] < p[iR + 1]
        depth = min(p[c] - p[iL], p[c] - p[iR])
        xl = _cross(p, iL, c, (p[c] + p[iL]) / 2); xr = _cross(p, iR, c, (p[c] + p[iR]) / 2)
        ok = real and depth >= tp.min_depth and np.isfinite(xl) and np.isfinite(xr)
        res[k] = [xr - xl, S[iR] - S[iL], depth, float(ok)]
    return res


def sample_points(seg, tp: TParams):
    """Indices into seg.xy every step_nm along the segment, end_nm away from its ends (rings: all the way round)."""
    arc = seg.arc_nm
    if arc is None or len(arc) < 3:
        return np.zeros(0, int)
    lo, hi = (0.0, arc[-1]) if seg.closed else (tp.end_nm, arc[-1] - tp.end_nm)
    if hi < lo:
        return np.zeros(0, int)
    want = np.arange(lo, hi + 1e-6, tp.step_nm)
    return np.unique(np.clip(np.searchsorted(arc, want), 0, len(arc) - 1))


def measure_result(img, res, tp: TParams = None):
    """Thickness at points along every segment of a quant.centreline Result. img: raw image (same grid as the map)."""
    tp = tp or TParams(); px = res.px_nm; a = normalise(img)
    rows = []
    W = max(1, int(round(tp.avg_nm / tp.step_nm)))
    for s in res.segments:
        ix = sample_points(s, tp)
        if not len(ix):
            continue
        pr = profiles(a, px, s.xy[ix], s.tangent[ix], tp)
        if W > 1:
            pr = ndi.uniform_filter1d(pr, W, axis=0, mode="wrap" if s.closed else "nearest")
        m = measure_profiles(pr, tp)
        rows.append(pd.DataFrame(dict(segment=s.id, chain=s.chain, arc_nm=s.arc_nm[ix], x=s.xy[ix, 0], y=s.xy[ix, 1],
                                      fwhm_nm=m[:, 0], outer_nm=m[:, 1], depth=m[:, 2], valid=m[:, 3] > 0)))
    cols = ["segment", "chain", "arc_nm", "x", "y", "fwhm_nm", "outer_nm", "depth", "valid"]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=cols)


def summarise(df, tp: TParams = None):
    """Per-image numbers: measured share and FWHM distribution of the valid points."""
    v = df[df.valid] if len(df) else df
    r = dict(points=len(df), measured_pct=100.0 * len(v) / max(len(df), 1),
             measured_length_um=len(v) * (tp or TParams()).step_nm / 1000.0 if len(df) else 0.0)
    q = v.fwhm_nm.quantile([0.1, 0.25, 0.5, 0.75, 0.9]) if len(v) else pd.Series(np.nan, index=[0.1, 0.25, 0.5, 0.75, 0.9])
    r.update(fwhm_median=q[0.5], fwhm_q25=q[0.25], fwhm_q75=q[0.75], fwhm_p10=q[0.1], fwhm_p90=q[0.9],
             outer_median=v.outer_nm.median() if len(v) else np.nan)
    return r


def params_dict(tp: TParams):
    return asdict(tp)
