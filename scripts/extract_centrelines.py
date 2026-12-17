"""Probability maps -> membrane centrelines with lengths, gaps and overlays (step 1+2 of quantification).

    python scripts/extract_centrelines.py --probs outputs/unet/runs/soft_scale_aug/probs
    python scripts/extract_centrelines.py --probs outputs/unet/runs/soft_scale_aug/probs --images 05 17 --thr 0.45
    python scripts/extract_centrelines.py --probs outputs/unet/runs/soft_scale_aug/probs \
        --thr-csv outputs/unet/runs/soft_scale_aug/eval/per_image_f1.csv      # each image's fold-chosen threshold

Input: a folder of probability maps named by image (Os80_IIb_05.npy, ...), one per image, on the cropped 2048 x 2048 TEM
grid. .npy/.npz (values 0-1) and 8/16-bit .png/.tif (scaled to 0-1) all work. Pixel size comes from each image's own TIF (falls back to the inventory if the TIF is
not there). Nothing is resized.

Output (default outputs/centreline/<run name>/):
    summary.csv          one row per image: length in um, segments, continuity, gaps per 10 um before/after bridging
    segments.csv         one row per centreline segment
    bridges.csv          one row per bridged gap (where, how long, angles, probability support)
    points/<name>.csv    every centreline point: x, y, direction (tx, ty), distance along the segment. Input for thickness.
    overlays/<name>.png  yellow = centreline, magenta = bridged gap, red ring = open end (a break that stays)
    params.json          the settings used
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from prep import dataset                                   # noqa: E402
from quant.centreline import Params, extract, params_dict  # noqa: E402

COL_LINE, COL_BRIDGE, COL_OPEN = (255, 215, 0), (255, 0, 255), (255, 40, 40)


def get_args(argv=None):
    d = Params()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probs", required=True, help="folder with probability maps named by image (Os80_IIb_05.npy, ...)")
    ap.add_argument("--images", nargs="*", help="only these images (05, 17 or Os80_IIb_05 ...); default all maps")
    ap.add_argument("--out", help="output folder (default outputs/centreline/<run name>)")
    ap.add_argument("--thr", type=float, default=d.thr, help="probability threshold for all images (default %(default)s)")
    ap.add_argument("--thr-csv", help="CSV with columns img, thr (e.g. eval/per_image_f1.csv): per-image threshold; "
                                      "images not in it use --thr")
    ap.add_argument("--no-overlay", action="store_true", help="skip the PNG overlays (faster)")
    for k in ("smooth_nm", "spur_nm", "min_len_nm", "edge_nm", "max_gap_nm", "max_angle_deg", "dir_nm",
              "support_frac", "hole_nm", "path_smooth_nm"):
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=getattr(d, k), help=f"default {getattr(d, k)}")
    return ap.parse_args(argv)


def run_name(probs):
    probs = Path(probs).resolve()
    return probs.parent.name if probs.name == "probs" else probs.name


def thresholds(a):
    if not a.thr_csv:
        return {}
    t = pd.read_csv(a.thr_csv, dtype={"img": str})
    return {dataset.full_name(i): float(v) for i, v in zip(t.img, t.thr)}


def pixel_nm(name):
    try:
        return dataset.pixel_size_nm(name), "tif"
    except Exception:                      # TIF not on this machine: use the inventory copy of the same number
        inv = dataset.inventory()
        return float(inv.loc[inv.name == name, "pixel_nm"].iloc[0]), "inventory"


PROB_EXT = (".npy", ".npz", ".png", ".tif", ".tiff")


def read_map(path):
    """A probability map from .npy, .npz (key 'prob' or the first array), or an 8/16-bit image (scaled to 0-1)."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".npy":
        a = np.load(path)
    elif ext == ".npz":
        with np.load(path) as z:
            a = z["prob"] if "prob" in z.files else z[z.files[0]]
    elif ext in (".tif", ".tiff"):
        import tifffile
        a = tifffile.imread(path)
    else:
        a = np.asarray(Image.open(path))
    a = np.squeeze(a)
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    if a.dtype == np.uint16:
        return a.astype(np.float32) / 65535.0
    return a.astype(np.float32)


def load_prob(path, name):
    prob = read_map(path)
    if prob.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D map, got shape {prob.shape}")
    rows = dataset.image_shape(name)[0]
    if prob.shape[0] > rows:               # uncropped map: drop the data bar rows like the image loader does
        prob = prob[:rows]
    return prob


def display_image(name, shape, prob):
    """Raw image, contrast-stretched for display only; the probability map if the image is not available."""
    try:
        img = dataset.load_image(name)
        if img.shape != shape:
            raise ValueError(f"{name}: image {img.shape} and probability map {shape} differ")
        lo, hi = np.percentile(img, [1, 99])
        return np.clip((img.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8), "image"
    except FileNotFoundError:
        return (np.clip(prob, 0, 1) * 255).astype(np.uint8), "probability map (image not found)"


def overlay(grey, res, title):
    H, W = grey.shape
    rgb = np.repeat(grey[..., None], 3, axis=2)
    w = max(1, round(max(H, W) / 1400))                  # line half-width in pixels, only for visibility
    line = ndi.binary_dilation(res.skeleton, iterations=w)
    rgb[line] = COL_LINE
    if res.bridge_mask.any():
        rgb[ndi.binary_dilation(res.bridge_mask, iterations=w + 1)] = COL_BRIDGE
    im = Image.fromarray(rgb)
    dr = ImageDraw.Draw(im)
    r = max(12, 6 * w)
    for x, y in res.open_ends_after:
        dr.ellipse([x - r, y - r, x + r, y + r], outline=COL_OPEN, width=max(2, w))
    try:
        font = ImageFont.load_default(size=max(14, H // 70))
    except TypeError:
        font = ImageFont.load_default()
    s = res.summary()
    lines = [title,
             f"yellow: centreline {s['total_length_um']:.1f} um, {s['n_segments']} segments",
             f"magenta: {s['n_bridges']} bridged gaps ({s['bridged_length_um'] * 1000:.0f} nm)",
             f"red rings: {s['open_ends_after']} open ends; gaps/10um {s['gaps_per_10um_before']:.1f} -> {s['gaps_per_10um_after']:.1f}"]
    pad = 6
    box = [dr.textbbox((0, 0), t, font=font) for t in lines]
    lh = max(b[3] - b[1] for b in box) + 4
    bw = max(b[2] - b[0] for b in box) + 2 * pad
    dr.rectangle([0, 0, bw, lh * len(lines) + 2 * pad], fill=(0, 0, 0))
    for i, t in enumerate(lines):
        dr.text((pad, pad + i * lh), t, fill=(255, 255, 255), font=font)
    return im


def segment_rows(name, res):
    rows, pts = [], []
    for s in res.segments:
        d = np.hypot(*(s.xy[-1] - s.xy[0])) * res.px_nm
        rows.append(dict(image=name, segment=s.id, piece=s.piece, chain=s.chain, length_nm=round(s.length_nm, 1),
                         n_points=len(s.xy), closed=s.closed, start_type=s.start_type, end_type=s.end_type,
                         start_x=int(s.pix[0, 0]), start_y=int(s.pix[0, 1]), end_x=int(s.pix[-1, 0]), end_y=int(s.pix[-1, 1]),
                         straightness=round(d / s.length_nm, 3) if s.length_nm > 0 and not s.closed else np.nan,
                         mean_prob=round(s.mean_prob, 3)))
        pts.append(pd.DataFrame(dict(segment=s.id, chain=s.chain, i=np.arange(len(s.xy)),
                                     x=s.xy[:, 0].round(2), y=s.xy[:, 1].round(2),
                                     tx=s.tangent[:, 0].round(4), ty=s.tangent[:, 1].round(4),
                                     arc_nm=s.arc_nm.round(1), px=s.pix[:, 0], py=s.pix[:, 1])))
    pts = pd.concat(pts, ignore_index=True) if pts else pd.DataFrame(
        columns=["segment", "chain", "i", "x", "y", "tx", "ty", "arc_nm", "px", "py"])
    return rows, pts


def main(argv=None):
    a = get_args(argv)
    probs = Path(a.probs)
    if not probs.is_dir():
        sys.exit(f"no such folder: {probs}")
    out = Path(a.out) if a.out else ROOT / "outputs" / "centreline" / run_name(probs)
    (out / "points").mkdir(parents=True, exist_ok=True)
    if not a.no_overlay:
        (out / "overlays").mkdir(exist_ok=True)
    files = sorted(f for f in probs.iterdir() if f.suffix.lower() in PROB_EXT and f.stem.startswith("Os80_IIb_"))
    if a.images:
        want = {dataset.full_name(i) for i in a.images}
        files = [f for f in files if f.stem in want]
        missing = want - {f.stem for f in files}
        if missing:
            print("no probability map for:", ", ".join(sorted(missing)))
    if not files:
        sys.exit(f"no probability maps named Os80_IIb_<NN>.npy/.npz/.png/.tif in {probs}")
    thr_of = thresholds(a)
    base = {k: getattr(a, k) for k in params_dict(Params()) if hasattr(a, k)}

    summ, segs, brs = [], [], []
    for f in files:
        name, t0 = f.stem, time.time()
        px, px_src = pixel_nm(name)
        prob = load_prob(f, name)
        p = Params(**{**base, "thr": thr_of.get(name, a.thr)})
        res = extract(prob, px, p)
        s = res.summary()
        summ.append(dict(image=name, px_source=px_src, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()}))
        rows, pts = segment_rows(name, res)
        segs += rows
        pts.to_csv(out / "points" / f"{name}.csv", index=False)
        brs += [dict(image=name, ax=b.a[0], ay=b.a[1], bx=b.b[0], by=b.b[1], length_nm=round(b.length_nm, 1),
                     angle_a=round(b.angle_a, 1), angle_b=round(b.angle_b, 1), support=round(b.support, 3))
                for b in res.bridges]
        if not a.no_overlay:
            grey, src = display_image(name, prob.shape, prob)
            title = f"{name}  {px:.2f} nm/px  thr {p.thr:.2f}" + ("" if src == "image" else f"  [{src}]")
            overlay(grey, res, title).save(out / "overlays" / f"{name}.png")
        print(f"{name}: {px:.2f} nm/px, {s['total_length_um']:.1f} um, {s['n_segments']} segments, "
              f"{s['n_bridges']} bridges, gaps/10um {s['gaps_per_10um_before']:.2f} -> {s['gaps_per_10um_after']:.2f} "
              f"({time.time() - t0:.1f}s)", flush=True)

    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False)
    pd.DataFrame(segs).to_csv(out / "segments.csv", index=False)
    pd.DataFrame(brs, columns=["image", "ax", "ay", "bx", "by", "length_nm", "angle_a", "angle_b", "support"]).to_csv(
        out / "bridges.csv", index=False)
    (out / "params.json").write_text(json.dumps(dict(probs=str(probs), thr_csv=a.thr_csv, **base, thr_default=a.thr), indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
