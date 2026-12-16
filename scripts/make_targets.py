"""Training targets for every labelled image -> data/targets/<name>.png (values 1 / 0 / 255),
overlays -> outputs/targets/<name>.png (green = BM centreline, magenta = negative ring, grey = ignored).

    python scripts/make_targets.py                 # all labelled TEM images
    python scripts/make_targets.py Os80_IIb_17     # just these
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np                                    # noqa: E402
from PIL import Image                                 # noqa: E402
from prep import dataset, targets                     # noqa: E402

if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in dataset.names("TEM") if dataset.has_labels(n)]
    out_t, out_o = dataset.data_dir() / "targets", ROOT / "outputs" / "targets"
    out_t.mkdir(parents=True, exist_ok=True); out_o.mkdir(parents=True, exist_ok=True)
    for n in names:
        img, mask, px = dataset.load(n)
        t = targets.make_target(mask, px)
        Image.fromarray(t).save(out_t / f"{n}.png")
        Image.fromarray(targets.overlay(img, t)).save(out_o / f"{n}.png")
        print(f"{n}  {px:6.2f} nm/px  positive {np.mean(t == 1):.2%}  negative {np.mean(t == 0):.2%}  "
              f"ignored {np.mean(t == 255):.1%}")
    print(f"targets -> {out_t}\noverlays -> {out_o}")
