"""Zip the trained models from outputs/ for a GitHub Release (models are never committed).

    python scripts/package_models.py                      # -> outputs/release/models-v1.zip
    python scripts/package_models.py --tag models-v2 --out some/folder

Included (if present):
  unet/models_manual/     final.pt, logo_G1..G5.pt, variant.txt, train_final.log   (model B, scripts/train_unet.py --variant manual)
  unet/models/            same for a --variant soft_scale_aug run
  unet_prep_zoom/models/  final.pt, logo_G1..G5.pt                                  (model D, scripts/train_unet_prep.py)
Unpack with:  python scripts/package_models.py --unpack models-v1.zip   (restores the paths under out_dir).
"""
import argparse, sys, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bm import io as bio

PATTERNS = ["unet/models/*", "unet/models_manual/*", "unet_prep_zoom/models/*"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="models-v1", help="release tag = name of the zip")
    ap.add_argument("--out", default=None, help="folder for the zip (default <out_dir>/release)")
    ap.add_argument("--unpack", default=None, help="zip to extract into out_dir")
    a = ap.parse_args()
    root = bio.out_dir()
    if a.unpack:
        with zipfile.ZipFile(a.unpack) as z:
            z.extractall(root)
            print(f"extracted {len(z.namelist())} files to {root}")
        return
    files = sorted({f for p in PATTERNS for f in root.glob(p) if f.is_file()})
    if not files:
        sys.exit(f"no trained models under {root} (train with scripts/train_unet.py final / scripts/train_unet_prep.py final)")
    out = Path(a.out) if a.out else root / "release"; out.mkdir(parents=True, exist_ok=True)
    zf = out / f"{a.tag}.zip"
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(root).as_posix()); print("  +", f.relative_to(root).as_posix(), f"{f.stat().st_size / 2**20:.1f} MB")
    print(f"{zf}  ({zf.stat().st_size / 2**20:.1f} MB, {len(files)} files)")


if __name__ == "__main__":
    main()
