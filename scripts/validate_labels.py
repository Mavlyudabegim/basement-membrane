"""Check teammates' label files in data/labels_manual/ before anyone trains on them.

    python scripts/validate_labels.py            # PASS / WARN / FAIL per file, exit code 1 if anything FAILs
    python scripts/validate_labels.py --overlays # also outputs/labels_check/<name>.png
                                                 #   (red = organizer marks, green = teammate marks)

Expected: <name>_Basallamina.tif = an RGB copy of the ORIGINAL image <name> with red paint on the BM,
same size (2099 x 2048, or cropped to 2048 x 2048), not resized, not saved as JPEG.
"""
import argparse, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np                                    # noqa: E402
from PIL import Image                                 # noqa: E402
from scipy import ndimage as ndi                      # noqa: E402
from skimage.morphology import skeletonize            # noqa: E402
from prep import dataset, splits                      # noqa: E402

TEM_SHAPES = {(2099, 2048), (2048, 2048)}


def validate(path):
    """-> (status, message, name or None). status is PASS, WARN or FAIL."""
    m = re.fullmatch(r"(.+)_Basallamina\.tif", path.name, flags=re.IGNORECASE)
    if not m:
        return "FAIL", "name must be <image>_Basallamina.tif, e.g. Os80_IIb_20_Basallamina.tif", None
    name = m.group(1)
    if name not in dataset.names(None):
        return "FAIL", f"{name!r} is not an image name of the challenge", None
    rgb = dataset.read_tif(path)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        return "FAIL", f"not an RGB image (shape {rgb.shape}); paint in colour, save as RGB TIF", name
    if name.startswith("Os80") and rgb.shape[:2] not in TEM_SHAPES:
        return "FAIL", f"size {rgb.shape[1]}x{rgb.shape[0]} px; must stay 2048 wide and 2099 or 2048 high (no resizing)", name
    paint = dataset.read_red_paint(path, "TEM" if name.startswith("Os80") else "SBF")
    img = dataset.load_image(name)
    if paint.shape != img.shape:
        return "FAIL", f"cropped size {paint.shape} != image {img.shape}", name
    if not paint.any():
        return "FAIL", "no red paint found (rule R - max(G,B) > 30): use pure red at full opacity", name
    outside = ~ndi.binary_dilation(paint, iterations=5)
    diff = np.abs(dataset.crop("TEM" if name.startswith("Os80") else "SBF", rgb[..., 1]).astype(np.int16) - img)[outside].mean()
    if diff > 3:
        return "FAIL", f"does not match the original {name} (mean grey difference {diff:.1f}): wrong image, shifted or JPEG?", name
    px = dataset.pixel_size_nm(name)
    centre = skeletonize(paint)
    width = 2 * ndi.distance_transform_edt(paint)[centre] * px
    msg = (f"centreline {centre.sum() * px / 1000:.1f} um, paint width median {np.median(width):.0f} nm, "
           f"{paint.mean():.2%} of image")
    status = "PASS"
    if paint.mean() > 0.05:
        status, msg = "WARN", msg + "; a lot of paint: only paint along membranes, no filled areas"
    fold = splits.GROUP_TO_FOLD.get(str(dataset._row(name).overlap_group), "blind")
    if fold == "blind":
        msg += "; blind-test group: use it for the final check, not for training"
    return status, msg, name


def overlay(name):
    img, _, _ = dataset.load(name)
    rgb = np.repeat(img[..., None], 3, axis=2).astype(np.float32)
    r = dataset._row(name)
    layers = []
    if isinstance(r.ann_file, str):
        layers.append((dataset.read_red_paint(dataset.data_dir() / dataset.SUBDIR[r.modality] / r.ann_file, r.modality), (255, 0, 0)))
    layers.append((dataset.read_red_paint(dataset.manual_label_file(name), r.modality), (0, 255, 0)))
    for m, col in layers:
        rgb[m] = 0.45 * rgb[m] + 0.55 * np.array(col)
    out = ROOT / "outputs" / "labels_check"
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb.astype(np.uint8)).save(out / f"{name}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overlays", action="store_true")
    a = ap.parse_args()
    d = dataset.manual_dir()
    files = sorted(p for p in d.glob("*") if p.is_file() and not p.name.startswith(".")) if d.exists() else []
    print(f"label folder: {d}  ({len(files)} files)")
    n_fail = 0
    for p in files:
        try:
            status, msg, name = validate(p)
        except Exception as e:   # unreadable file
            status, msg, name = "FAIL", f"cannot read: {e}", None
        print(f"{status:4s}  {p.name:34s} {msg}")
        n_fail += status == "FAIL"
        if a.overlays and status != "FAIL":
            overlay(name)
    if a.overlays:
        print(f"overlays -> {ROOT / 'outputs' / 'labels_check'}")
    print(f"\n{len(files) - n_fail}/{len(files)} files usable")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
