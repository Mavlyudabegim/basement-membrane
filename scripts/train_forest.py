"""Random forest + auto-context BM detector (forest_ac). Thin wrapper around bm/forest.py; see docs/UNET_FOREST.md.

  python scripts/train_forest.py samples  --variant organizer|manual    # build and cache the training samples (+ report)
  python scripts/train_forest.py stage1   --variant organizer           # LOGO + nested out-of-fold stage-1 models and maps
  python scripts/train_forest.py stage2   --variant organizer           # auto-context stage 2 -> held-out maps (out_dir/forest/<variant>/heldout)
  python scripts/train_forest.py final    --variant organizer           # all-data stage-1/2 models -> out_dir/forest/<variant>/models
  python scripts/train_forest.py predict  --variant organizer --all     # maps for the 37 non-annotated images (or --images 23 26)
  python scripts/train_forest.py evaluate --variant organizer           # metrics of the held-out maps (or --probs <any folder>)
  python scripts/train_forest.py all      --variant manual              # samples, stage1, stage2, final, evaluate
Options: --folds G5 (subset), --n-estimators N, --stride-nm 12 (fast coarse grid, default 0 = every pixel), --n-jobs N.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bm import forest

if __name__ == "__main__":
    forest.main()
