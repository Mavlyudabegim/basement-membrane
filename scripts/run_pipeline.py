"""Whole pipeline in one command: image(s) -> U-Nets B and D -> average -> centrelines -> thickness -> summary + histograms.

    python scripts/run_pipeline.py path/to/new_image.tif                  # any TEM image file (TIF/PNG/JPG)
    python scripts/run_pipeline.py a.tif b.tif --out outputs/run_today    # several images, one run folder
    python scripts/run_pipeline.py 23 26                                  # images of the dataset by number (data_dir)
    python scripts/run_pipeline.py image.png --px-nm 5.5                  # no OME-XML in the file: give the pixel size

Nothing is new in the method: this script only chains the existing steps, with their defaults.
  1. model B  bm.unet.infer.UNetDetector on <models>/unet/models_manual   (as `train_unet.py predict`)
  2. model D  bm.unet.model.UNet on <models>/unet_prep_zoom/models          (as `train_unet_prep.py logo` / `predict`)
  3. average  (B + D) / 2 of the float16 maps                              (the submitted map, maps_BD)
  4. lines    quant.centreline.extract at --thr 0.40 (chosen on held-out folds for the average, docs/THICKNESS.md)
  5. width    quant.thickness.measure_result, report figure of scripts/measure_thickness.py

Weights: Release models-v1, unpacked into out_dir (docs/MODELS.md), or --models DIR. A GPU is used if there is one.

Input image: 2-D greyscale at native resolution, nothing is resized. TEM TIFs of this microscope (2099 x 2048) lose the
data bar (rows 2048+), as everywhere in the repo. Pixel size: OME-XML of the TIF (PhysicalSizeX), else --px-nm.
Dataset images (by number) get held-out maps where a model trained on them: B's LOGO model for its 9 annotated images (as
`train_unet.py predict`), D's LOGO model for the labelled images of folds G1-G5 (as `train_unet_prep.py logo`). Everything
else, and every new image file, gets the all-data models (final.pt). This reproduces outputs/thickness/maps_BD.

Output (default outputs/pipeline/<first image name>/):
    summary.md           per-image table (length, gaps, thickness) + pooled numbers and the limits to quote with them
    summary.csv          same table as measure_thickness.py writes (one row per image)
    histogram.png        FWHM histogram pooled over all images (images coarser than 8 nm/px left out, listed in the title)
    report/<name>.png    per image: centreline coloured by thickness + that image's FWHM histogram
    segments.csv, points/<name>.csv, params.json     as measure_thickness.py
    maps/B, maps/D, maps/BD/<name>.npy               the probability maps (float16)
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np, pandas as pd                                        # noqa: E402
import torch                                                            # noqa: E402
import common                                                           # noqa: E402
from prep import dataset, splits, tiles                                # noqa: E402
from bm.unet import infer as I                                          # noqa: E402
from bm.unet.model import UNet                                          # noqa: E402
from quant.centreline import Params, extract, params_dict               # noqa: E402
from quant.thickness import TParams, measure_result, summarise, params_dict as tparams_dict  # noqa: E402
import measure_thickness as MT                                          # noqa: E402

THR = 0.40                      # threshold for the B + D average (docs/THICKNESS.md)
D_SIZE, D_OVERLAP, PX_REF = 512, 64, 5.5   # as scripts/train_unet_prep.py


def get_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="image files, or dataset image numbers / names (23, Os80_IIb_23)")
    ap.add_argument("--px-nm", type=float, help="pixel size in nm for image files that carry none (PNG, JPG, TIF without OME-XML); "
                                                   "dataset images and OME TIFs always use their own")
    ap.add_argument("--models", help="folder holding unet/models_manual/ and unet_prep_zoom/models/ (default out_dir)")
    ap.add_argument("--out", help="run folder (default outputs/pipeline/<first image name>)")
    ap.add_argument("--thr", type=float, default=THR, help="probability threshold for the centrelines (default %(default)s)")
    ap.add_argument("--cpu", action="store_true", help="do not use the GPU")
    return ap.parse_args(argv)


# ------------------------------------------------------------------ input

def load_input(item, px_override):
    """-> (name, uint8 image, px_nm, dataset name or None)."""
    p = Path(item)
    if not p.exists():                                   # a dataset image: same loaders as the rest of the repo
        name = dataset.full_name(item if not item.isdigit() else "%02d" % int(item))
        return name, dataset.load_image(name), dataset.pixel_size_nm(name), name
    if p.suffix.lower() in (".tif", ".tiff"):
        a = common.read_tif(p)
    else:
        from PIL import Image
        a = np.asarray(Image.open(p))
    a = np.squeeze(a)
    if a.ndim == 3:                                      # RGB(A) export of a grey image: mean of R, G, B, same bit depth
        a = np.round(a[..., :3].astype(np.float64).mean(-1)).astype(a.dtype)
    if a.ndim != 2:
        sys.exit(f"{p}: expected a 2-D grey image, got shape {a.shape}")
    if a.shape == (2099, 2048):                          # TEM TIF with the data bar, as in data_dir
        a = a[:common.TEM_CROP_ROWS]
    if a.dtype != np.uint8:                              # both models were trained on 8-bit images
        lo, hi = float(a.min()), float(a.max())
        print(f"  {p.name}: {a.dtype} scaled linearly {lo:g}-{hi:g} -> 0-255")
        a = np.round((a.astype(np.float64) - lo) * 255.0 / max(hi - lo, 1e-9)).astype(np.uint8)
    try:                                                 # the file's own pixel size wins; --px-nm only fills in
        px = common.tem_pixel_nm(p)
        if px_override is not None and abs(px_override - px) > 1e-6:
            print(f"  {p.name}: using the file's pixel size {px:g} nm, not --px-nm {px_override:g}")
    except Exception:
        if px_override is None:
            sys.exit(f"{p}: no pixel size in the file (OME-XML PhysicalSizeX). Give it with --px-nm.")
        px = px_override
    return p.stem, a, float(px), None


# ------------------------------------------------------------------ models

class DModels:
    """Model D like train_unet_prep.py: the LOGO model of a labelled image's fold (held-out map), else final.pt."""

    def __init__(self, folder, dev):
        self.dir, self.dev, self._c = folder, dev, {}
        sp = splits.make_splits()
        self.fold = {r.name: r.fold for r in sp.itertuples() if r.labeled and r.fold.startswith("G")}

    def get(self, ds_name):
        key = f"logo_{self.fold[ds_name]}" if ds_name in self.fold else "final"
        if not (self.dir / f"{key}.pt").exists():
            key = "final"
        if key not in self._c:
            ck = torch.load(self.dir / f"{key}.pt", map_location=self.dev, weights_only=False)
            m = UNet(in_ch=ck["state"]["down.0.c1.weight"].shape[1]).to(self.dev); m.load_state_dict(ck["state"]); m.eval()
            self._c[key] = m
        return self._c[key], "unet_prep_" + key


def load_models(models, dev):
    b_dir = models / "unet" / "models_manual"; d_dir = models / "unet_prep_zoom" / "models"
    missing = [str(f) for f in (b_dir / "final.pt", d_dir / "final.pt") if not f.exists()]
    if missing:
        sys.exit("model weights not found: " + ", ".join(missing) + "\nDownload models-v1.zip from the Release and unpack it "
                 "into out_dir (docs/MODELS.md), or point --models at the folder that holds unet/ and unet_prep_zoom/.")
    return I.UNetDetector(b_dir, loo=True), DModels(d_dir, dev)


def predict_b(det_b, img, px, ds_name):
    return det_b.predict_bm_prob(img, px, name=ds_name).astype(np.float16), det_b.last_model


@torch.no_grad()
def predict_d(model, img, px, dev):
    """Exactly train_unet_prep.predict: /255, 512-px tiles with 64 overlap, scale channel log2(px / 5.5), bf16 on the GPU."""
    x = img.astype(np.float32) / 255.0
    scale = model.down[0].c1.weight.shape[1] == 2
    def chans(t):
        t = np.asarray(t, np.float32)[None]
        return np.concatenate([t, np.full_like(t, np.log2(px / PX_REF))]) if scale else t
    grid = tiles.tile_grid(x.shape, size=D_SIZE, overlap=D_OVERLAP); preds = []
    for k in range(0, len(grid), 8):
        xb = torch.from_numpy(np.stack([chans(tiles.crop(x, c, D_SIZE)) for c in grid[k:k + 8]])).to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            preds += list(torch.sigmoid(model(xb).float())[:, 0].cpu().numpy())
    return tiles.stitch(preds, grid, x.shape, size=D_SIZE, overlap=D_OVERLAP).astype(np.float16)


# ------------------------------------------------------------------ thickness (as measure_thickness.one, image given directly)

def thickness(name, img, px, prob, thr, tp, out):
    res = extract(prob.astype(np.float32), px, Params(thr=thr))
    pts = measure_result(img, res, tp); pts.insert(0, "image", name)
    pts.round(dict(x=2, y=2, arc_nm=1, fwhm_nm=1, outer_nm=1, depth=3)).to_csv(out / "points" / f"{name}.csv", index=False)
    cs = res.summary(); ts = summarise(pts, tp)
    row = dict(image=name, coarse=px > MT.COARSE, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in cs.items()},
               **{k: round(float(v), 1) for k, v in ts.items()})
    segs = []
    for s in res.segments:
        g = pts[pts.segment == s.id]; v = g[g.valid]
        segs.append(dict(image=name, segment=s.id, chain=s.chain, length_nm=round(s.length_nm, 1), start_type=s.start_type,
                         end_type=s.end_type, points=len(g), measured_pct=round(100 * len(v) / max(len(g), 1), 1),
                         fwhm_median=round(v.fwhm_nm.median(), 1) if len(v) else np.nan))
    MT.report(name, img, res, pts, ts, out / "report" / f"{name}.png")
    return row, segs, pts


# ------------------------------------------------------------------ run summary

def pooled_histogram(all_pts, summ, path):
    import matplotlib.pyplot as plt
    fine = set(summ.loc[~summ.coarse, "image"]); coarse = sorted(set(summ.image) - fine)
    v = pd.concat(all_pts)
    v = v[v.valid & v.image.isin(fine)].fwhm_nm
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    if len(v):
        ax.hist(v, MT.BINS, color=MT.CMAP(0.35))
        q10, q25, med, q75, q90 = np.percentile(v, [10, 25, 50, 75, 90])
        for x, ls in ((med, "-"), (q25, ":"), (q75, ":")):
            ax.axvline(x, color="k", ls=ls, lw=1.2)
        t = (f"BM thickness (FWHM), {len(fine)} image(s), {len(v)} measured points\n"
             f"median {med:.0f} nm, quartiles {q25:.0f}-{q75:.0f} nm, 10-90 %: {q10:.0f}-{q90:.0f} nm")
    else:
        t = "no measurable points in images at <= 8 nm/px"
    if coarse:
        t += f"\nleft out (> {MT.COARSE:.0f} nm/px): {', '.join(coarse)}"
    ax.set_title(t, fontsize=9, loc="left"); ax.set_xlabel("BM thickness (FWHM), nm"); ax.set_ylabel("points"); ax.set_xlim(0, 260)
    plt.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)
    return v


def summary_md(summ, pooled, info, a, path):
    cols = [("image", "image"), ("px_nm", "nm/px"), ("model_B", "model B"), ("model_D", "model D"), ("total_length_um", "line length (um)"),
            ("n_segments", "segments"), ("n_bridges", "bridged gaps"), ("measured_pct", "measured %"),
            ("fwhm_median", "FWHM median (nm)"), ("fwhm_q25", "q25"), ("fwhm_q75", "q75"), ("outer_median", "outer median (nm)")]
    s = summ.merge(pd.DataFrame(info).drop(columns="px_nm"), on="image")      # px_nm is already in summ
    lines = ["# BM pipeline run", "",
             f"Maps: average of U-Nets B and D; centrelines at threshold {a.thr}; thickness = FWHM every 20 nm along the lines, "
             "each point averaging 200 nm of line. Method and limits: docs/THICKNESS.md, docs/CENTRELINE.md.", "",
             "| " + " | ".join(h for _, h in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in s.iterrows():
        cells = []
        for k, _ in cols:
            v = r[k]
            if k == "px_nm":
                cells.append(f"{v:.2f}" + (" (coarse)" if r["coarse"] else ""))
            else:
                cells.append(f"{v:.1f}" if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    if len(pooled):
        q25, med, q75 = np.percentile(pooled, [25, 50, 75])
        lines += ["", f"**Pooled over images at <= {MT.COARSE:.0f} nm/px:** median FWHM {med:.0f} nm "
                      f"(quartiles {q25:.0f}-{q75:.0f} nm, {len(pooled)} points). Histogram: `histogram.png`; per image: `report/`."]
    lines += ["", "**Limits (quote them with the numbers):** not validated against human measurements; the same measurement on other "
                  "light bands between two dark lines gives similar values (not BM-specific); images coarser than 8 nm/px measure few "
                  "points and come out wider; about 10 neighbouring points make one independent measurement. "
                  "Dataset images a model was trained on use its held-out (LOGO) model, see the model columns; "
                  "final = all-data model (new images, and images no model trained on)."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    a = get_args(argv)
    if a.cpu:
        torch.cuda.is_available = lambda: False
    dev = I.device()
    inputs = [load_input(i, a.px_nm) for i in a.images]
    out = Path(a.out) if a.out else ROOT / "outputs" / "pipeline" / inputs[0][0]
    for d in ("points", "report", "maps/B", "maps/D", "maps/BD"):
        (out / d).mkdir(parents=True, exist_ok=True)
    det_b, models_d = load_models(Path(a.models) if a.models else common.out_dir(), dev)
    tp = TParams(); rows, segs, all_pts, info = [], [], [], []
    for name, img, px, ds in inputs:
        t0 = time.time()
        model_d, used_d = models_d.get(ds)
        pb, used_b = predict_b(det_b, img, px, ds); pd_ = predict_d(model_d, img, px, dev)
        bd = ((pb.astype(np.float32) + pd_.astype(np.float32)) / 2).astype(np.float16)
        for k, m in (("B", pb), ("D", pd_), ("BD", bd)):
            np.save(out / "maps" / k / f"{name}.npy", m)
        row, sg, pts = thickness(name, img, px, bd, a.thr, tp, out)
        rows.append(row); segs += sg; all_pts.append(pts); info.append(dict(image=name, px_nm=px, model_B=used_b, model_D=used_d))
        print(f"{name}: {img.shape[1]}x{img.shape[0]} px, {px:.2f} nm/px, B={used_b}, D={used_d}, {row['total_length_um']:.1f} um of line, "
              f"measured {row['measured_pct']:.0f} %, FWHM median {row['fwhm_median']:.0f} nm ({time.time() - t0:.1f}s)", flush=True)
    summ = pd.DataFrame(rows); summ.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(segs).to_csv(out / "segments.csv", index=False)
    pooled = pooled_histogram(all_pts, summ, out / "histogram.png")
    summary_md(summ, pooled, info, a, out / "summary.md")
    (out / "params.json").write_text(json.dumps(dict(inputs=[dict(i) for i in info], device=str(dev), thr=a.thr,
                                                     centreline=params_dict(Params(thr=a.thr)), thickness=tparams_dict(tp)), indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
