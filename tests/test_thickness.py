"""Synthetic checks of quant/thickness.py.

Model of the BM in the images: two dark lines (the bounding cell membranes) with the lighter BM between them.
The measured thickness is the distance between the inner half-depth edges of the two dark lines (the FWHM of the light
gap between them), so it must grow with the spacing of the dark lines and not depend on direction or pixel size.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from quant.centreline import Params, extract
from quant.thickness import TParams, measure_result

SD = 12.0          # dark line sd in nm


def scene(px, gap_nm, H=600, W=600, angle=0.0, dark=0.35, noise=0.0, seed=0):
    yy, xx = np.mgrid[:H, :W].astype(float)
    c, s = np.cos(angle), np.sin(angle)
    d = (-(xx - W / 2) * s + (yy - H / 2) * c) * px                     # signed distance from the centreline, nm
    img = 0.6 - dark * (np.exp(-(d - gap_nm / 2) ** 2 / (2 * SD ** 2)) + np.exp(-(d + gap_nm / 2) ** 2 / (2 * SD ** 2)))
    img[:40, :40] = 0.0; img[-40:, -40:] = 1.0                           # some real contrast elsewhere (as in every TEM image)
    img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    prob = np.exp(-d ** 2 / (2 * 25.0 ** 2)).astype(np.float32)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8), prob


def measure(px, gap, **kw):
    img, prob = scene(px, gap, **kw)
    return measure_result(img, extract(prob, px, Params(thr=0.5)), TParams())


def expected(gap):
    """Inner half-depth edges of two Gaussian dark lines: gap - 2 * 1.177 * SD (approximately; the lines overlap a little)."""
    return gap - 2 * 1.177 * SD


def test_width_matches_dark_line_spacing():
    for px in (2.5, 3.4, 5.5):
        for gap in (100.0, 140.0):
            v = measure(px, gap); v = v[v.valid]
            assert len(v) > 10
            assert abs(v.fwhm_nm.median() - expected(gap)) < 10, (px, gap, v.fwhm_nm.median())
            assert abs(v.outer_nm.median() - gap) < 8, (px, gap, v.outer_nm.median())


def test_wider_measures_wider():
    a = measure(3.4, 100.0); b = measure(3.4, 160.0)
    assert b[b.valid].fwhm_nm.median() - a[a.valid].fwhm_nm.median() > 45


def test_orientation_does_not_matter():
    a = measure(3.4, 140.0); b = measure(3.4, 140.0, angle=np.deg2rad(35))
    assert abs(a[a.valid].fwhm_nm.median() - b[b.valid].fwhm_nm.median()) < 6


def test_noise_is_tolerated():
    v = measure(3.4, 140.0, noise=0.08); v = v[v.valid]
    assert abs(v.fwhm_nm.median() - expected(140.0)) < 12


def test_no_dark_lines_is_not_measurable():
    df = measure(3.4, 140.0, dark=0.0, noise=0.03)
    assert df.valid.mean() < 0.1, df.valid.mean()
