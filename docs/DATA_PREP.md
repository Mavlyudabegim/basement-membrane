# Data preparation plan

Owner: data preparation (role 2). Labelling is role 1, augmentation role 3.

## On main now
- `scripts/download_data.py`: NOMAD download, resumable, size-checked.
- `scripts/check_data.py`: one command after download; checks files, shapes, pixel sizes, mask counts and
  alignment, writes the organizer masks (`data/masks/`) and overlays.
- `config.toml` / `config.local.toml`: each person's data path without editing code.

## Next
1. Run the setup on the real data on your PC and fix anything that fails before teammates pull.
2. `splits.csv` on main: image, overlap_group, fold, role (train / val / blind test), so every branch uses the
   same folds. The groups with no organizer labels ({19-23}, {27}, {29-31}; labelling test tiles on 20, 22, 27, 30) are the blind test set.
3. Labelling inputs for teammate 1: share the Krita tiles (`.ora`) as a GitHub Release asset; after each session
   import the labels, paste them back onto the full image grid and check the overlays.
4. Get manual labels into the training loader (with the model owner). Tiles on unannotated images share overlap
   groups with annotated ones (e.g. image 08 with 05/11/17), so drop same-group labels in held-out folds.
5. SAM context maps: the U-Net uses SAM "safe negatives" if they exist and silently skips them if not.
   Regenerate and share them, or record that the team trains without them.
6. Augmentation with role 3: zoom changes the effective pixel size, so the scale input must follow it;
   intensity, flips and rotations are free.
