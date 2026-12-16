"""Check the teammate's hand-labelled tiles in data/manual_labels/*.npz before anyone trains on them.
Works without the images; --overlays also needs the data.

    python scripts/validate_labels.py             # PASS / WARN / FAIL per tile, exit code 1 if anything FAILs
    python scripts/validate_labels.py --overlays  # also outputs/labels_check/<tile>.png
                                                  #   (red = organizer paint, green = bm_skel, blue = notbm)
Checks per tile:
  * file name <split>_<NN>_y<y0>_x<x0>.npz matches meta (split, image, y0, x0) and the image exists
  * keys bm, bm_skel, notbm, notbm_raw, meta present; masks are bool and size x size; tile lies inside the image
  * meta pixel_nm equals the image's pixel size (catches labels made on the wrong image or zoom)
  * no pixel is both BM and not-BM; bm_skel lies on bm; notbm keeps >= buffer_nm away from bm_skel
  * split "test" only on images of groups without organizer labels (19-23, 27, 29-31), otherwise WARN
"""
import argparse, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np                                    # noqa: E402
from PIL import Image                                 # noqa: E402
from scipy import ndimage as ndi                      # noqa: E402
from prep import dataset, splits                      # noqa: E402

KEYS = ("bm", "bm_skel", "notbm", "notbm_raw", "meta")
ID = re.compile(r"(ann|train|test)_(\d\d)_y(\d+)_x(\d+)")


def validate(path):
    """-> (status, message). status is PASS, WARN or FAIL."""
    m = ID.fullmatch(path.stem)
    if not m:
        return "FAIL", "name must be <split>_<NN>_y<y0>_x<x0>.npz, e.g. ann_05_y768_x896.npz"
    split, nn, y0, x0 = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
    with np.load(path) as z:
        missing = [k for k in KEYS if k not in z.files]
        if missing:
            return "FAIL", f"missing keys {missing}"
        arrays = {k: z[k] for k in KEYS[:4]}
    t = dataset.read_tile(path)
    meta = t["meta"]
    name = dataset.full_name(nn)
    problems = []
    if meta.get("split") != split:
        problems.append(f"meta split {meta.get('split')!r} != {split!r}")
    if t["image"] != name:
        problems.append(f"meta image {meta.get('image')!r} != {nn}")
    if (int(meta.get("y0", -1)), int(meta.get("x0", -1))) != (y0, x0):
        problems.append(f"meta y0/x0 {meta.get('y0')}/{meta.get('x0')} != {y0}/{x0}")
    if name not in dataset.names("TEM"):
        return "FAIL", f"image {name} does not exist"
    size = int(meta.get("size", 1024))
    for k, a in arrays.items():
        if a.dtype != bool:
            problems.append(f"{k} is {a.dtype}, not bool")
        if a.shape != (size, size):
            problems.append(f"{k} shape {a.shape} != ({size}, {size})")
    H, W = dataset.image_shape(name)
    if y0 + size > H or x0 + size > W:
        problems.append(f"tile reaches past the image ({H} x {W})")
    expected_px = float(dataset._row(name).pixel_nm)
    if abs(float(meta.get("pixel_nm", 0)) - expected_px) > 1e-3:
        problems.append(f"meta pixel_nm {meta.get('pixel_nm')} != image {expected_px}")
    if problems:
        return "FAIL", "; ".join(problems)

    bm, sk, nb = t["bm"], t["bm_skel"], t["notbm"]
    if (bm & nb).any():
        return "FAIL", f"{int((bm & nb).sum())} px are both BM and not-BM"
    status, notes = "PASS", []
    if (sk & ~bm).any():
        status, notes = "WARN", notes + [f"{int((sk & ~bm).sum())} bm_skel px outside bm"]
    buffer_nm = float(meta.get("buffer_nm", 80))
    if sk.any() and nb.any():
        d = ndi.distance_transform_edt(~sk)[nb].min() * expected_px
        if d < buffer_nm - expected_px:
            status, notes = "WARN", notes + [f"notbm comes {d:.0f} nm close to a centreline (buffer {buffer_nm:.0f})"]
    if not sk.any() and not nb.any():
        status, notes = "WARN", notes + ["tile is empty (nothing painted yet?)"]
    fold = splits.GROUP_TO_FOLD.get(str(dataset._row(name).overlap_group), "blind")
    if split == "test" and fold != "blind":
        status, notes = "WARN", notes + [f"test tile in fold {fold}: its whole group must then stay out of training"]
    if split != "test" and fold == "blind":
        notes.append("non-test tile in a blind group")
    summary = f"BM {sk.sum() * expected_px / 1000:.1f} um, notBM {nb.mean():.0%} of tile"
    return status, "; ".join([summary] + notes)


def overlay(path):
    t = dataset.read_tile(path)
    y, x, s = int(t["meta"]["y0"]), int(t["meta"]["x0"]), t["bm"].shape[0]
    img = dataset.load_image(t["image"])[y:y + s, x:x + s]
    org = dataset.organizer_mask(t["image"])[y:y + s, x:x + s]
    rgb = np.repeat(img[..., None], 3, axis=2).astype(np.float32)
    for m, col in ((t["notbm"], (0, 90, 255)), (org, (255, 0, 0)), (ndi.binary_dilation(t["bm_skel"], iterations=2), (0, 255, 0))):
        rgb[m] = 0.5 * rgb[m] + 0.5 * np.array(col)
    out = ROOT / "outputs" / "labels_check"
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb.astype(np.uint8)).save(out / f"{t['id']}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overlays", action="store_true")
    a = ap.parse_args()
    files = sorted(dataset.MANUAL_DIR.glob("*.npz"))
    print(f"label folder: {dataset.MANUAL_DIR}  ({len(files)} tiles)")
    n_fail = 0
    for p in files:
        try:
            status, msg = validate(p)
        except Exception as e:   # unreadable file
            status, msg = "FAIL", f"cannot read: {e}"
        print(f"{status:4s}  {p.stem:22s} {msg}")
        n_fail += status == "FAIL"
        if a.overlays and status != "FAIL":
            overlay(p)
    if a.overlays:
        print(f"overlays -> {ROOT / 'outputs' / 'labels_check'}")
    print(f"\n{len(files) - n_fail}/{len(files)} tiles usable")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
