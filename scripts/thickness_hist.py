"""Histograms of the thickness per image from scripts/thickness.py output (points.csv, nulls.csv).

    python scripts/thickness_hist.py [--res outputs/thickness/result]

Writes <res>/hist/<name>.png (inner and outer width, BM points filled, other-membrane null as outline) and
<res>/hist_inner.png, <res>/hist_outer.png (all images in one grid). Only valid points; n = valid / all line points.
"""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np, pandas as pd, matplotlib                          # noqa: E402
matplotlib.use("Agg"); import matplotlib.pyplot as plt                # noqa: E402
from common import out_dir                                            # noqa: E402

BINS = {"inner_nm": np.arange(0, 262, 8), "outer_nm": np.arange(0, 402, 12)}
LABEL = {"inner_nm": "inner width (a): light band edge to edge, nm", "outer_nm": "outer width (b): membrane centre to centre, nm"}
BM, NULL = "#2a6fb0", "#d0702a"


def panel(ax, g, h, k, small=False):
    v = g[g.valid][k]; hv = h[h.valid][k] if len(h) else pd.Series(dtype=float)
    ax.hist(v, BINS[k], density=True, color=BM, alpha=0.85, label="BM line")
    if len(hv):
        ax.hist(hv, BINS[k], density=True, histtype="step", color=NULL, lw=1.4, label="other membranes")
    if len(v):
        ax.axvline(v.median(), color="k", lw=1)
    px = g.px_nm.iloc[0]; coarse = " (coarse)" if px > 8 else ""
    ax.set_title(f"{g.image.iloc[0][-2:]}  {px:.1f} nm/px{coarse}\nmedian {v.median():.0f} nm, n {len(v)}/{len(g)}" if len(v) else
                 f"{g.image.iloc[0][-2:]}  {px:.1f} nm/px{coarse}\nno valid points", fontsize=8 if small else 10,
                 color="#b03030" if coarse else "k")
    ax.set_yticks([]); ax.tick_params(labelsize=7 if small else 9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--res", default=None)
    a = ap.parse_args()
    res = Path(a.res) if a.res else out_dir() / "thickness" / "result"
    pts = pd.read_csv(res / "points.csv"); nul = pd.read_csv(res / "nulls.csv"); nul = nul[nul.kind == "other"]
    names = sorted(pts.image.unique()); (res / "hist").mkdir(exist_ok=True)
    for n in names:
        g, h = pts[pts.image == n], nul[nul.image == n]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        for A, k in zip(ax, BINS):
            panel(A, g, h, k); A.set_xlabel(LABEL[k], fontsize=9)
        ax[0].legend(fontsize=8, frameon=False); plt.tight_layout(); plt.savefig(res / "hist" / f"{n}.png", dpi=100); plt.close()
    for k in BINS:
        c = 8; r = int(np.ceil(len(names) / c)); fig, ax = plt.subplots(r, c, figsize=(22, 2.6 * r), squeeze=False, sharex=True)
        for i, n in enumerate(names):
            panel(ax[i // c][i % c], pts[pts.image == n], nul[nul.image == n], k, small=True)
        for j in range(len(names), r * c):
            ax[j // c][j % c].axis("off")
        ax[0][0].legend(fontsize=7, frameon=False); fig.supxlabel(LABEL[k] + "   (black line = median; blue = BM, orange outline = other membranes)", fontsize=11)
        plt.tight_layout(); plt.savefig(res / f"hist_{k[:-3]}.png", dpi=80); plt.close()
    print("->", res / "hist", "+ hist_inner.png, hist_outer.png")


if __name__ == "__main__":
    main()
