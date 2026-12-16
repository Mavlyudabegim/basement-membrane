"""Show what the training sampler feeds the network: 8 random 512-px crops (half centred on BM, the rest on labelled pixels) per image,
with the target drawn on top -> outputs/tiles/<name>.png (a 4 x 2 grid, native resolution, no resizing).

    python scripts/preview_tiles.py Os80_IIb_17 Os80_IIb_44
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np                                    # noqa: E402
from PIL import Image                                 # noqa: E402
from prep import dataset, targets, tiles              # noqa: E402

SIZE = 512

if __name__ == "__main__":
    blind = set(dataset.test_images())
    names = sys.argv[1:] or [n for n in dataset.names("TEM") if dataset.has_labels(n) and n not in blind][:2]
    out = ROOT / "outputs" / "tiles"
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        img, labels, px = dataset.load(n)
        t = targets.make_target(labels, px)
        corners = tiles.random_crops(t, n=8, size=SIZE, rng=0)
        pics = [targets.overlay(tiles.crop(img, c, SIZE), tiles.crop(t, c, SIZE)) for c in corners]
        sheet = np.concatenate([np.concatenate(pics[:4], axis=1), np.concatenate(pics[4:], axis=1)], axis=0)
        Image.fromarray(sheet).save(out / f"{n}.png")
        print(f"{n}: crops of {SIZE} px = {SIZE * px / 1000:.2f} um at {px:.2f} nm/px -> {out / (n + '.png')}")
