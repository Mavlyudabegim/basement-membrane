"""Check a downloaded data folder against the known-good facts in scripts/expected_inventory.csv.

    python scripts/check_data.py                       # fast checks, PASS/FAIL per item, exit code 1 on failure
    python scripts/check_data.py --masks               # also write organizer masks -> data/masks/<name>.png (0/255)
    python scripts/check_data.py --overlays            # also native-resolution overlays -> outputs/check_data/

What it checks (no resampling anywhere):
  * all 46 TEM originals, 9 annotated twins (28 is spelled _Basallmina), 7 SBF-SEM slices + annotated 0031
  * raw shape/dtype: TEM 2099x2048 uint8 (use rows 0-2047), SBF 4068x4638 uint8
  * TEM pixel size per image from the OME-XML equals the expected value (it varies 2.55-25.7 nm/px)
  * annotated TIF aligns with the original (mean |diff| outside the red brush < 3 grey levels)
  * organizer mask (R - max(G,B) > 30) has the expected pixel count
  * every TEM image has an overlap group (split train/test by group: same fields at several zooms)
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd                       # noqa: E402
import tifffile                                        # noqa: E402
from PIL import Image                                  # noqa: E402
from scipy import ndimage as ndi                       # noqa: E402
from common import ROOT, TEM_CROP_ROWS, data_dir, tem_pixel_nm, mask_from_rgb   # noqa: E402

SUBDIR = {"TEM": "TEM_TIF_files", "SBF": "SBFSEM TIF_Files"}
RAW_SHAPE = {"TEM": (2099, 2048), "SBF": (4068, 4638)}
results = []


def check(item, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {item:38s} {detail}")


def crop(modality, a):
    return a[:TEM_CROP_ROWS] if modality == "TEM" else a


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", action="store_true", help="write organizer masks to <data_dir>/masks/")
    ap.add_argument("--overlays", action="store_true", help="write overlays to outputs/check_data/")
    a = ap.parse_args()
    data = data_dir()
    print(f"data folder: {data}")
    exp = pd.read_csv(Path(__file__).with_name("expected_inventory.csv"), dtype={"overlap_group": str})
    exp["has_mask"] = exp["ann_file"].notna()

    present = {r.name: (data / SUBDIR[r.modality] / r.orig_file).exists() for r in exp.itertuples()}
    for mod, label in (("TEM", "TEM originals found"), ("SBF", "SBF-SEM slices found")):
        names = exp.name[exp.modality == mod]
        n = sum(present[x] for x in names)
        miss = [x for x in names if not present[x]]
        check(label, not miss, f"{n}/{len(names)}" + (f" missing e.g. {miss[:3]}" if miss else ""))
    ann = exp[exp.has_mask]
    miss = [r.ann_file for r in ann.itertuples() if not (data / SUBDIR[r.modality] / r.ann_file).exists()]
    check("annotated twins found", not miss, f"{len(ann) - len(miss)}/{len(ann)}" + (f" missing {miss}" if miss else ""))
    tem = exp[exp.modality == "TEM"]
    check("overlap group for every TEM image", tem.overlap_group.notna().all(), f"{tem.overlap_group.nunique()} groups")

    bad_shape, bad_px, bad_mask, bad_align = [], [], [], []
    for r in exp.itertuples():
        if not present[r.name]:
            continue
        f = data / SUBDIR[r.modality] / r.orig_file
        img = tifffile.imread(f)
        if img.shape != RAW_SHAPE[r.modality] or img.dtype != np.uint8:
            bad_shape.append(f"{r.name}{img.shape}{img.dtype}")
            continue
        if r.modality == "TEM":
            px = tem_pixel_nm(f)
            if abs(px - r.pixel_nm) > 1e-3:
                bad_px.append(f"{r.name}:{px:.4f}!={r.pixel_nm}")
        if not r.has_mask or not (data / SUBDIR[r.modality] / r.ann_file).exists():
            continue
        img = crop(r.modality, img)
        rgb = crop(r.modality, tifffile.imread(data / SUBDIR[r.modality] / r.ann_file))
        m = mask_from_rgb(rgb)
        if int(m.sum()) != int(r.mask_px):
            bad_mask.append(f"{r.name}:{int(m.sum())}!={int(r.mask_px)}")
        if r.modality == "TEM":   # the SBF twin was re-saved by Photoshop (different tone curve), skip it
            outside = ~ndi.binary_dilation(m, iterations=5)
            d = np.abs(rgb[..., 1].astype(np.int16) - img)[outside].mean()
            if d > 3:
                bad_align.append(f"{r.name}:{d:.1f}")
        if a.masks:
            (data / "masks").mkdir(exist_ok=True)
            Image.fromarray((m * 255).astype(np.uint8)).save(data / "masks" / f"{r.name}.png")
        if a.overlays:
            out = ROOT / "outputs" / "check_data"
            out.mkdir(parents=True, exist_ok=True)
            ov = np.repeat(img[..., None], 3, axis=2)
            ov[m] = (0.45 * ov[m] + 0.55 * np.array([255, 0, 0])).astype(np.uint8)
            Image.fromarray(ov).save(out / f"{r.name}.png")
    check("raw shape and dtype", not bad_shape, " ".join(bad_shape[:5]))
    check("TEM pixel size per image (OME-XML)", not bad_px, " ".join(bad_px[:5]))
    check("organizer mask pixel counts", not bad_mask, " ".join(bad_mask[:5]))
    check("annotated TIF aligned with original", not bad_align, " ".join(bad_align[:5]))
    if a.masks:
        print(f"masks -> {data / 'masks'}")
    if a.overlays:
        print(f"overlays -> {ROOT / 'outputs' / 'check_data'}")

    n_fail = results.count(False)
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
