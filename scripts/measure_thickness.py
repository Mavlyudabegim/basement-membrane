"""Probability maps -> centrelines (quant.centreline, step 1+2) -> BM thickness along them (quant.thickness, step 3).

    python scripts/measure_thickness.py --probs outputs/thickness/maps_BD --thr 0.40
    python scripts/measure_thickness.py --probs outputs/thickness/maps_BD --thr 0.40 --images 26 44

Takes the same centreline options as scripts/extract_centrelines.py (--thr, --thr-csv, --max-gap-nm, ...) plus the
thickness options (--step-nm, --avg-nm, --min-depth, ...). Thickness = FWHM of the lighter band the centreline sits on,
measured on the raw image (see quant/thickness.py). Bridged gaps get no thickness.

Output (default outputs/thickness_results/<run name>/):
    summary.csv          one row per image: centreline numbers (length, segments, gaps, bridges) + thickness
                         (measured %, FWHM median, quartiles, 10/90 %), coarse flag (> 8 nm/px)
    segments.csv         one row per segment: length, end types, measured %, FWHM median
    points/<name>.csv    every measured point: x, y, arc_nm, fwhm_nm, outer_nm, depth, valid
    report/<name>.png    left: image, centreline coloured by FWHM (pink = not measurable, magenta = bridged gap,
                         red ring = open end); right: FWHM histogram
    overlays/<name>.png  the left image alone, full resolution (2048 x 2048), same colours, nothing else
    params.json          the settings used
"""
import argparse, json, sys, time
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np, pandas as pd                                        # noqa: E402
import matplotlib                                                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patches as mpatches         # noqa: E402
from joblib import Parallel, delayed                                    # noqa: E402
from scipy import ndimage as ndi                                        # noqa: E402
from prep import dataset                                                # noqa: E402
from quant.centreline import Params, extract, params_dict               # noqa: E402
from quant.thickness import TParams, measure_result, summarise, normalise, params_dict as tparams_dict  # noqa: E402
import extract_centrelines as EC                                        # noqa: E402

VMIN, VMAX, COARSE = 40, 180, 8.0
CMAP = matplotlib.colormaps["viridis"]
C_NOT, C_BRIDGE, C_OPEN = (0.95, 0.55, 0.65), (1.0, 0.0, 1.0), (1.0, 0.16, 0.16)
BINS = np.arange(0, 262, 8)


def get_args(argv=None):
    d = TParams()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, add_help=True)
    ap.add_argument("--probs", required=True); ap.add_argument("--images", nargs="*"); ap.add_argument("--out")
    ap.add_argument("--thr", type=float, default=Params().thr); ap.add_argument("--thr-csv")
    ap.add_argument("--workers", type=int, default=8)
    for k in ("smooth_nm", "spur_nm", "min_len_nm", "edge_nm", "max_gap_nm", "max_angle_deg", "dir_nm",
              "support_frac", "hole_nm", "path_smooth_nm"):
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=getattr(Params(), k), help="centreline, see extract_centrelines.py")
    for f in fields(TParams):
        ap.add_argument("--" + f.name.replace("_", "-"), dest="t_" + f.name, type=float, default=getattr(d, f.name), help="thickness")
    return ap.parse_args(argv)


def colour_line(rgb, res, pts, px):
    """Paint each segment pixel with the FWHM of the nearest measured point on the same segment (within 30 nm of arc)."""
    w = max(2, int(round(25 / px)))
    val = np.full(rgb.shape[:2], np.nan, np.float32); line = np.zeros(rgb.shape[:2], bool)
    for s in res.segments:
        line[s.pix[:, 1], s.pix[:, 0]] = True
        g = pts[(pts.segment == s.id) & pts.valid]
        if not len(g):
            continue
        a = g.arc_nm.values; j = np.clip(np.searchsorted(a, s.arc_nm), 0, len(a) - 1)
        j0 = np.clip(j - 1, 0, len(a) - 1); j = np.where(np.abs(a[j0] - s.arc_nm) < np.abs(a[j] - s.arc_nm), j0, j)
        ok = np.abs(a[j] - s.arc_nm) <= 30
        val[s.pix[ok, 1], s.pix[ok, 0]] = g.fwhm_nm.values[j[ok]]
    meas = np.isfinite(val)
    rgb[ndi.binary_dilation(line & ~meas, iterations=max(1, w // 2))] = C_NOT
    if res.bridge_mask.any():
        rgb[ndi.binary_dilation(res.bridge_mask, iterations=max(1, w // 2))] = C_BRIDGE
    if meas.any():
        _, (iy, ix) = ndi.distance_transform_edt(~meas, return_indices=True)
        thick = ndi.binary_dilation(meas, iterations=w)
        col = CMAP(np.clip((val[iy, ix] - VMIN) / (VMAX - VMIN), 0, 1))[..., :3]
        rgb[thick] = col[thick]
    return rgb


def save_overlay(rgb, res, path):
    """The coloured-line image alone, full resolution (no axes, legend or histogram); red rings = open ends."""
    from PIL import Image, ImageDraw
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8)); dr = ImageDraw.Draw(im)
    r = max(12, int(60 / res.px_nm)); w = max(2, round(max(rgb.shape[:2]) / 700))
    for x, y in res.open_ends_after:
        dr.ellipse([x - r, y - r, x + r, y + r], outline=tuple(int(255 * c) for c in C_OPEN), width=w)
    im.save(path)


def report(name, img, res, pts, summ, path, overlay_path=None):
    px = res.px_nm; rgb = colour_line(np.repeat(np.clip(normalise(img), 0, 1)[..., None], 3, 2), res, pts, px)
    if overlay_path is not None:
        save_overlay(rgb, res, overlay_path)
    fig = plt.figure(figsize=(15, 7.2)); gs = fig.add_gridspec(1, 3, width_ratios=[7.2, 0.25, 5.5], wspace=0.5)
    ax = fig.add_subplot(gs[0]); ax.imshow(rgb, interpolation="lanczos"); ax.axis("off")
    r = max(12, int(60 / px))
    for x, y in res.open_ends_after:
        ax.add_patch(mpatches.Circle((x, y), r, fill=False, ec=C_OPEN, lw=1.2))
    coarse = px > COARSE
    ax.set_title(f"{name}   {px:.2f} nm/px" + ("\nCOARSE: few points measurable, widths biased upwards" if coarse else ""),
                 fontsize=11, color="#b03030" if coarse else "k", loc="left")
    ax.legend(handles=[mpatches.Patch(color=CMAP(0.5), label="thickness (colour)"), mpatches.Patch(color=C_NOT, label="not measurable"),
                       mpatches.Patch(color=C_BRIDGE, label="bridged gap"), mpatches.Patch(fc="none", ec=C_OPEN, label="open end (break)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, fontsize=9, frameon=False)
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(VMIN, VMAX), CMAP), cax=fig.add_subplot(gs[1]))
    cb.set_label("BM thickness (FWHM), nm"); h = fig.add_subplot(gs[2]); v = pts[pts.valid]
    if len(v):
        h.hist(v.fwhm_nm, BINS, color=CMAP(0.35))
        for x, ls in ((summ["fwhm_median"], "-"), (summ["fwhm_q25"], ":"), (summ["fwhm_q75"], ":")):
            h.axvline(x, color="k", ls=ls, lw=1.2)
        h.set_title(f"median {summ['fwhm_median']:.0f} nm,  quartiles {summ['fwhm_q25']:.0f}-{summ['fwhm_q75']:.0f} nm,  "
                    f"10-90 %: {summ['fwhm_p10']:.0f}-{summ['fwhm_p90']:.0f} nm\nmeasured {len(v)} of {len(pts)} points "
                    f"({summ['measured_pct']:.0f} %); points every 20 nm, each averages 200 nm of line", fontsize=9, loc="left")
    h.set_xlabel("BM thickness (FWHM), nm"); h.set_ylabel("points"); h.set_xlim(0, 260)
    plt.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def one(f, a, thr_of, base, tp, out):
    name, t0 = f.stem, time.time()
    px, _ = EC.pixel_nm(name); prob = EC.load_prob(f, name); img = dataset.load_image(name)
    if img.shape != prob.shape:
        raise ValueError(f"{name}: image {img.shape} and map {prob.shape} differ")
    res = extract(prob, px, Params(**{**base, "thr": thr_of.get(name, a.thr)}))
    pts = measure_result(img, res, tp); pts.insert(0, "image", name)
    pts.round(dict(x=2, y=2, arc_nm=1, fwhm_nm=1, outer_nm=1, depth=3)).to_csv(out / "points" / f"{name}.csv", index=False)
    cs = res.summary(); ts = summarise(pts, tp)
    row = dict(image=name, coarse=px > COARSE, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in cs.items()},
               **{k: round(float(v), 1) for k, v in ts.items()})
    segs = []
    for s in res.segments:
        g = pts[pts.segment == s.id]; v = g[g.valid]
        segs.append(dict(image=name, segment=s.id, chain=s.chain, length_nm=round(s.length_nm, 1), start_type=s.start_type,
                         end_type=s.end_type, points=len(g), measured_pct=round(100 * len(v) / max(len(g), 1), 1),
                         fwhm_median=round(v.fwhm_nm.median(), 1) if len(v) else np.nan))
    report(name, img, res, pts, ts, out / "report" / f"{name}.png", out / "overlays" / f"{name}.png")
    print(f"{name}: {px:.2f} nm/px, {cs['total_length_um']:.1f} um, {cs['n_bridges']} bridges, measured {ts['measured_pct']:.0f} %, "
          f"FWHM median {ts['fwhm_median']:.0f} nm ({time.time() - t0:.1f}s)", flush=True)
    return row, segs


def main(argv=None):
    a = get_args(argv); probs = Path(a.probs)
    out = Path(a.out) if a.out else ROOT / "outputs" / "thickness_results" / EC.run_name(probs)
    for d in ("points", "report", "overlays"):
        (out / d).mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in probs.iterdir() if f.suffix.lower() in EC.PROB_EXT and f.stem.startswith("Os80_IIb_"))
    if a.images:
        want = {dataset.full_name(i) for i in a.images}; files = [f for f in files if f.stem in want]
    if not files:
        sys.exit(f"no probability maps in {probs}")
    thr_of = EC.thresholds(a)
    base = {k: getattr(a, k) for k in params_dict(Params()) if hasattr(a, k) and k != "thr"}
    tp = TParams(**{f.name: getattr(a, "t_" + f.name) for f in fields(TParams)})
    res = Parallel(n_jobs=min(a.workers, len(files)), backend="loky")(delayed(one)(f, a, thr_of, base, tp, out) for f in files)
    summ = pd.DataFrame([r[0] for r in res]); summ.to_csv(out / "summary.csv", index=False)
    pd.DataFrame([s for r in res for s in r[1]]).to_csv(out / "segments.csv", index=False)
    (out / "params.json").write_text(json.dumps(dict(probs=str(probs), thr_csv=a.thr_csv, thr_default=a.thr, centreline=base,
                                                     thickness=tparams_dict(tp)), indent=1))
    fine = summ[~summ.coarse]
    if len(fine):
        print(f"images <= {COARSE:.0f} nm/px: {len(fine)}, median of image FWHM medians {fine.fwhm_median.median():.0f} nm "
              f"(range {fine.fwhm_median.min():.0f}-{fine.fwhm_median.max():.0f}), measured {fine.measured_pct.median():.0f} %")
    print("wrote", out)


if __name__ == "__main__":
    main()
