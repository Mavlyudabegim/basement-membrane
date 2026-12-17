"""SAM context maps: automatic SAM masks (ViT-B) -> class map cm_NN.npy (uint8, 2048 x 2048, codes in bm/sam.py).

Only needed to RETRAIN U-Net model B as it was trained (its SAM safe negatives). Not needed for predictions with the released
weights, for model D, the centrelines or thickness.

    python scripts/make_sam_context.py 26 44          # selected images
    python scripts/make_sam_context.py --all          # all 46 TEM images (about 1 min each on a GPU, ~45 s extra on a CPU)
    python scripts/make_sam_context.py 26 --overlay   # also write cm_26_overlay.png for a visual check

Needs `segment-anything` and the ViT-B weights (setting sam_checkpoint, env BM_SAM_CHECKPOINT). Output goes to the setting
sam_context_dir (default outputs/sam_context). Optional input of model B: U-Net safe negatives.

Method (ported unchanged from the project's SAM stage):
  1. SAM automatic masks, coarse pass: whole image area-downscaled to 1024 px, plus native-resolution 3 x 3 tiles of 1024 px (50 % overlap);
     points_per_side 32 (24 in tiles), pred_iou_thresh 0.75, stability 0.80, min region 0.05 um^2 (0.02 in tiles).
  2. Merge: masks painted smallest first (tile versions before coarse duplicates), larger masks keep only the unclaimed remainder.
  3. Region features on the 1024 grid (area um^2, mean/sd grey, texture std at 30 / 150 nm, solidity, structure-tensor coherence), then
     hand-tuned rules -> air (bright, smooth), RBC (dark, uniform, compact), nucleus (high sd, chromatin texture), lumen (grey granular),
     collagen (high orientation coherence), compact cell body ("body_safe"), other. Large bright smooth regions are never lumen/body.
  4. Nucleus mask is closed (9 x 9) and hole-filled.
The thresholds were set by eye on ~40 regions of 6 images (23 05 26 39 44 18): they are tuned, not validated, and they were checked
against the BM masks only for leakage (<1 % of BM pixels inside the eroded safe negatives on 05 26 39 44). Treat SAM as optional context.
"""
import sys, os, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, cv2
from scipy import ndimage as ndi
from bm import io as bio, sam as S
import common

AIR, RBC, NUC, LUM, BODY, COL_, OTHER, SAFEBODY = S.AIR, S.RBC, S.NUC, S.LUM, S.BODY, S.COL, S.OTHER, S.SAFEBODY
COLORS = {AIR: (60, 170, 255), RBC: (255, 40, 40), NUC: (60, 220, 60), LUM: (200, 80, 255), BODY: (255, 150, 0), COL_: (255, 150, 0), SAFEBODY: (255, 150, 0)}


# ------------------------------------------------------------------ region features and rules
def features(lab, g, pxs):
    S_ = g.shape; gf = g.astype(np.float32)
    s30 = max(30 / pxs, 1.0); s150 = 150 / pxs
    t30 = gf - cv2.GaussianBlur(gf, (0, 0), s30); t150 = gf - cv2.GaussianBlur(gf, (0, 0), s150)
    rows = {}
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        m = lab[sl] == i; v = gf[sl][m]
        a = m.sum() * pxs ** 2 / 1e6
        cnt, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.contourArea(cv2.convexHull(max(cnt, key=cv2.contourArea))) if cnt else 1
        border = (sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == S_[0] or sl[1].stop == S_[1])
        rows[i] = dict(id=i, area=a, mean=v.mean(), sd=v.std(), tex30=t30[sl][m].std(), tex150=t150[sl][m].std(),
                       sol=m.sum() / max(hull, 1), border=border)
    return rows


def coherence(g, pxs):
    gf = g.astype(np.float32); s = max(15 / pxs, 0.8)
    gx = cv2.Sobel(cv2.GaussianBlur(gf, (0, 0), s), cv2.CV_32F, 1, 0); gy = cv2.Sobel(cv2.GaussianBlur(gf, (0, 0), s), cv2.CV_32F, 0, 1)
    so = max(150 / pxs, 2)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), so); jyy = cv2.GaussianBlur(gy * gy, (0, 0), so); jxy = cv2.GaussianBlur(gx * gy, (0, 0), so)
    return np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)


def classify(lab, g, pxs, F, coh):
    cls = {}
    for i, r in F.items():
        a, m, sd, t30, t150, sol = r["area"], r["mean"], r["sd"], r["tex30"], r["tex150"], r["sol"]
        c = 0
        if a < 0.25: c = 0
        elif m > 170 and t30 < 8.5 and t150 < 11.5 and a > 1.0: c = AIR
        elif m < 100 and sd < 26 and t150 < 17 and a > 0.8 and sol > 0.75: c = RBC
        elif sd >= 30 and sol >= 0.75 and a >= 0.8 and t150 >= 20: c = NUC
        elif 9.5 <= t30 <= 15 and m >= 160 and sd <= 20 and t150 < 22 and a >= 0.8 and sol > 0.5: c = LUM
        elif a >= 0.8:
            c = COL_ if (coh[lab == i].mean() > 0.41 and t30 < 12 and sd < 28) else (SAFEBODY if (sol >= 0.8 and a >= 2.0) else BODY)
        # guard: large / border-touching bright smooth regions are never lumen or cell body
        if c in (LUM, BODY, SAFEBODY, COL_) and m > 165 and sd < 22 and t150 < 16 and (a > 12 or (r["border"] and a > 5)):
            c = (AIR if (r["border"] and a > 12) else 0)
        cls[i] = c
    return cls


# ------------------------------------------------------------------ SAM masks
_sam = {}


def get_sam(dev):
    if "m" not in _sam:
        from segment_anything import sam_model_registry
        ck = common.cfg_path("sam_checkpoint")
        if ck is None or not ck.exists():
            sys.exit(f"SAM weights not found ({ck}). Set sam_checkpoint in config.local.toml or BM_SAM_CHECKPOINT (ViT-B, sam_vit_b_01ec64.pth).")
        _sam["m"] = sam_model_registry["vit_b"](checkpoint=str(ck)).eval().to(dev)
    return _sam["m"]


def amg(rgb, pxs, dev, minum2=0.05, pps=32, iou=0.75, stab=0.80):
    from segment_anything import SamAutomaticMaskGenerator
    g = SamAutomaticMaskGenerator(get_sam(dev), points_per_side=pps, pred_iou_thresh=iou, stability_score_thresh=stab,
                                  min_mask_region_area=int(minum2 * 1e6 / pxs ** 2), crop_n_layers=0, points_per_batch=256 if dev == "cuda" else 64)
    return g.generate(rgb)


def to_obj(seg, off, score):
    ys, xs = np.nonzero(seg)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    return dict(y0=y0 + off[0], x0=x0 + off[1], m=seg[y0:y1, x0:x1], score=score, area=int(len(ys)))


def gen_full(im, px, dev, tile=1024, stride=512, minum2=0.05, minum2_tile=0.02):
    """Coarse pass (whole image @1024) + native-resolution tiles (1024 px, 50 % overlap)."""
    H = im.shape[0]; objs = []
    f = 1024 / H; small = cv2.resize(im, (1024, 1024), interpolation=cv2.INTER_AREA)
    for m in amg(np.stack([small] * 3, -1), px / f, dev, minum2):
        up = cv2.GaussianBlur(cv2.resize(m["segmentation"].astype(np.float32), (H, H), interpolation=cv2.INTER_LINEAR), (0, 0), 1.5) > 0.5
        o = to_obj(up, (0, 0), m["predicted_iou"] * m["stability_score"])
        if o: o["src"] = "c"; objs.append(o)
    starts = sorted(set(list(range(0, H - tile + 1, stride)) + [H - tile]))
    for y in starts:
        for x in starts:
            for m in amg(np.stack([im[y:y + tile, x:x + tile]] * 3, -1), px, dev, minum2_tile, pps=24):
                seg = m["segmentation"]
                cut = (y > 0 and seg[:2].any()) or (y + tile < H and seg[-2:].any()) or (x > 0 and seg[:, :2].any()) or (x + tile < H and seg[:, -2:].any())
                if cut:                                           # drop masks cut by an interior tile border
                    continue
                o = to_obj(seg, (y, x), m["predicted_iou"] * m["stability_score"])
                if o: o["src"] = "t"; objs.append(o)
    return objs


def merge_full(objs, px, H=2048, min_um2=0.03):
    """Paint smallest first (tile versions before coarse duplicates); larger masks keep only the unclaimed remainder."""
    objs = sorted(objs, key=lambda o: (o["area"], 0 if o["src"] == "t" else 1))
    lab = np.zeros((H, H), np.int32); minpix = min_um2 * 1e6 / px ** 2; k = 0
    for o in objs:
        h, w = o["m"].shape; sub = lab[o["y0"]:o["y0"] + h, o["x0"]:o["x0"] + w]; rem = o["m"] & (sub == 0)
        if rem.sum() < minpix: continue
        if o["src"] == "c" and rem.sum() < 0.15 * o["m"].sum(): continue
        rem = cv2.morphologyEx(rem.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
        cc, nc = ndi.label(rem)
        if nc == 0: continue
        for i, sz in enumerate(ndi.sum(rem, cc, range(1, nc + 1)), 1):
            if sz >= minpix:
                k += 1; sub[cc == i] = k
    return lab


def class_map(lab, im, px):
    """Features on the 1024 working grid (the noise level the rules were tuned at); classes mapped back to full-resolution labels."""
    H = lab.shape[0]; f = 1024 / H
    g = cv2.resize(im, (1024, 1024), interpolation=cv2.INTER_AREA); pxs = px / f
    l1 = lab[::2, ::2] if H == 2048 else cv2.resize(lab.astype(np.float32), (1024, 1024), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    cls = classify(l1, g, pxs, features(l1, g, pxs), coherence(g, pxs))
    lut = np.zeros(lab.max() + 1, np.uint8)
    for i, c in cls.items(): lut[i] = c
    cm = lut[lab]
    nuc = cm == NUC
    if nuc.any():
        nuc = ndi.binary_fill_holes(cv2.morphologyEx(nuc.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool))
        cm[nuc & (cm != RBC) & (cm != AIR)] = NUC
    return cm


def overlay(g, cm):
    rgb = np.stack([g] * 3, -1).astype(np.float32)
    for c, col in COLORS.items():
        mm = cm == c; rgb[mm] = 0.7 * rgb[mm] + 0.3 * np.array(col)
        e = mm & ~cv2.erode(mm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool); rgb[e] = col
    return rgb.clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="image numbers, e.g. 26 44")
    ap.add_argument("--all", action="store_true"); ap.add_argument("--overlay", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        torch.set_num_threads(os.cpu_count())
    names = [s.name for s in bio.list_samples()] if a.all else ["Os80_IIb_%02d" % int(i) for i in a.images]
    out = bio.sam_context_dir(); out.mkdir(parents=True, exist_ok=True)
    for name in names:
        f = out / f"cm_{name[-2:]}.npy"
        if f.exists() and not a.force:
            print(name, "exists, skipped"); continue
        t0 = time.time(); im = bio.load_image(name); px = bio.pixel_size_nm(name)
        lab = merge_full(gen_full(im, px, dev), px, im.shape[0]); cm = class_map(lab, im, px)
        np.save(str(f) + ".tmp.npy", cm); os.replace(str(f) + ".tmp.npy", f)
        if a.overlay:
            from PIL import Image
            Image.fromarray(overlay(cv2.resize(im, (1024, 1024), interpolation=cv2.INTER_AREA), cv2.resize(cm, (1024, 1024), interpolation=cv2.INTER_NEAREST))).save(out / f"cm_{name[-2:]}_overlay.png")
        print(name, f"{time.time() - t0:.0f}s", {k: round(100 * float((cm == c).mean()), 1) for k, c in (("air", AIR), ("rbc", RBC), ("nucleus", NUC), ("lumen", LUM))}, flush=True)


if __name__ == "__main__":
    main()
