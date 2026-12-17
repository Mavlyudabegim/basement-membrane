"""Per-image thickness summary (FWHM of the BM band) from scripts/thickness.py output.

Thickness = inner width = FWHM of the lighter band the BM line sits on: on each side the edge is where the grey value is
half-way between the band's peak and that side's dark minimum (see thickness.py).

    python scripts/thickness_report.py --maps outputs/thickness/maps_BD [--res outputs/thickness/result] [--thr 0.40]

Writes to <res>/report/:
  <name>.png       left: image with the centreline coloured by FWHM (same colour scale for all images; thin grey-pink =
                   line found but not measurable); right: FWHM histogram with median and quartiles
  per_image.csv    image, px, line length, measured %, FWHM median / quartiles / p10 / p90, coarse flag
  summary.md       the table
"""
import argparse, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np, pandas as pd, matplotlib, matplotlib.patches          # noqa: E402
matplotlib.use("Agg"); import matplotlib.pyplot as plt                # noqa: E402
from scipy import ndimage as ndi                                      # noqa: E402
from joblib import Parallel, delayed                                  # noqa: E402
from prep import dataset                                              # noqa: E402
from common import out_dir                                            # noqa: E402
from bm import centreline as CL                                       # noqa: E402

VMIN, VMAX, COARSE = 40, 180, 8.0                                     # colour scale (nm), coarse limit (nm/px)
BINS = np.arange(0, 262, 8)
CMAP = matplotlib.colormaps["viridis"]


def norm(img):
    lo, hi = np.percentile(img, [1, 99]); return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)


def one(name, g, maps, thr, outp):
    px = float(g.px_nm.iloc[0]); img = dataset.load_image(name)
    prob = np.load(Path(maps) / f"{name}.npy").astype(np.float32)
    sk = CL.extract_centreline(prob, np.ones(prob.shape, bool), np.zeros(prob.shape, bool), px, thr, **CL.PARAMS).skeleton
    v = g[g.valid]
    # each line pixel takes the FWHM of the nearest measured point (within 30 nm along/near the line), else "not measurable"
    val = np.full(sk.shape, np.nan, np.float32); has = np.zeros(sk.shape, bool)
    r, c = np.clip(v.row.round().astype(int), 0, sk.shape[0] - 1), np.clip(v.col.round().astype(int), 0, sk.shape[1] - 1)
    val[r, c] = v.inner_nm.values; has[r, c] = True
    d, (iy, ix) = ndi.distance_transform_edt(~has, return_indices=True)
    meas = sk & (d * px <= 30); line_val = val[iy, ix]
    w = max(2, int(round(25 / px)))                                   # drawn line half-width ~25 nm, at least 2 px
    grow = lambda m, k: ndi.binary_dilation(m, iterations=k)
    rgb = np.repeat(norm(img)[..., None], 3, 2)
    rgb[grow(sk & ~meas, max(1, w // 2))] = (0.95, 0.55, 0.65)
    thick = grow(meas, w); _, (jy, jx) = ndi.distance_transform_edt(~meas, return_indices=True)
    col = CMAP(np.clip((line_val[jy, jx] - VMIN) / (VMAX - VMIN), 0, 1))[..., :3]
    rgb[thick] = col[thick]
    fig = plt.figure(figsize=(15, 7.2)); gs = fig.add_gridspec(1, 3, width_ratios=[7.2, 0.25, 5.5], wspace=0.5)
    ax = fig.add_subplot(gs[0]); ax.imshow(rgb, interpolation="lanczos"); ax.axis("off")
    ax.legend(handles=[matplotlib.patches.Patch(color=CMAP(0.5), label="line, coloured by thickness"),
                       matplotlib.patches.Patch(color=(0.95, 0.55, 0.65), label="line found, thickness not measurable")],
              loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=9, frameon=False)
    coarse = px > COARSE
    ax.set_title(f"{name}   {px:.2f} nm/px" + ("\nCOARSE: few points measurable, widths biased upwards" if coarse else ""),
                 fontsize=11, color="#b03030" if coarse else "k", loc="left")
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(VMIN, VMAX), CMAP), cax=fig.add_subplot(gs[1]))
    cb.set_label("BM thickness (FWHM), nm"); h = fig.add_subplot(gs[2])
    row = dict(image=name[-2:], px_nm=round(px, 2), line_um=round(g.attrs.get("line_um", np.nan), 1), points=len(g), measured_pct=round(100 * len(v) / max(len(g), 1), 1),
               coarse=coarse)
    if len(v):
        q = v.inner_nm.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
        row.update(fwhm_median=round(q[0.5], 1), fwhm_q25=round(q[0.25], 1), fwhm_q75=round(q[0.75], 1), fwhm_p10=round(q[0.1], 1), fwhm_p90=round(q[0.9], 1))
        h.hist(v.inner_nm, BINS, color=CMAP(0.35))
        for x, ls in ((q[0.5], "-"), (q[0.25], ":"), (q[0.75], ":")):
            h.axvline(x, color="k", ls=ls, lw=1.2)
        h.set_title(f"median {q[0.5]:.0f} nm,  quartiles {q[0.25]:.0f}-{q[0.75]:.0f} nm,  10-90 %: {q[0.1]:.0f}-{q[0.9]:.0f} nm\n"
               f"measured {len(v)} of {len(g)} points ({row['measured_pct']:.0f} %); points every 20 nm, each averages 200 nm of line",
               fontsize=9, loc="left")
    h.set_xlabel("BM thickness (FWHM), nm"); h.set_ylabel("points"); h.set_xlim(0, 260)
    plt.savefig(outp / f"{name}.png", dpi=110, bbox_inches="tight"); plt.close(fig)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maps", required=True); ap.add_argument("--res", default=None); ap.add_argument("--thr", type=float, default=0.40)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    res = Path(a.res) if a.res else out_dir() / "thickness" / "result"; outp = res / "report"; outp.mkdir(exist_ok=True)
    pts = pd.read_csv(res / "points.csv"); old = pd.read_csv(res / "per_image.csv")
    L = {f"{int(i):02d}": l for i, l in zip(old.image, old.line_um)}
    jobs = []
    for n, g in pts.groupby("image", sort=True):
        g = g.copy(); g.attrs["line_um"] = L.get(n[-2:], np.nan); jobs.append((n, g))
    rows = Parallel(n_jobs=a.workers, backend="loky")(delayed(one)(n, g, a.maps, a.thr, outp) for n, g in jobs)
    tab = pd.DataFrame(rows); tab.to_csv(outp / "per_image.csv", index=False)
    fine = tab[~tab.coarse]
    md = ["# BM thickness (FWHM) per image", "",
          f"B + D average maps, line threshold {a.thr}. FWHM of the lighter band the line sits on, measured on the image every 20 nm along the line,",
          "each value averaged over 200 nm of line. Points without a clear dark line on both sides are 'not measurable'.", "",
          f"Images at <= {COARSE:.0f} nm/px: {len(fine)}, median of image medians {fine.fwhm_median.median():.0f} nm (range {fine.fwhm_median.min():.0f}-{fine.fwhm_median.max():.0f}), "
          f"{fine.measured_pct.median():.0f} % of line points measurable.",
          f"Coarse images (> {COARSE:.0f} nm/px, limitation): {', '.join(tab[tab.coarse].image)}; {tab[tab.coarse].measured_pct.median():.0f} % measurable, widths biased upwards.", "",
          "Not validated against human measurements; the width does not separate BM from other light bands between two dark lines elsewhere in the images.", "",
          "| " + " | ".join(tab.columns) + " |", "|" + "---|" * len(tab.columns)] + \
         ["| " + " | ".join(str(x) for x in r) + " |" for r in tab.itertuples(index=False)]
    (outp / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:9])); print("->", outp)


if __name__ == "__main__":
    main()
