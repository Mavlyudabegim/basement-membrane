# data-prep branch: how to run it

Everything works at native resolution with sizes in nm. Run from the repo root, in the `basement-gpu` env.

```bash
python -m pytest -q                              # 9 tests on synthetic data, ~10 s
python scripts/validate_labels.py --overlays     # check teammates' red-paint files (outputs/labels_check/)
python scripts/make_splits.py                    # splits.csv (commit it)
python scripts/make_targets.py                   # data/targets/*.png + overlays in outputs/targets/
python scripts/preview_tiles.py Os80_IIb_17      # what the training sampler sees (outputs/tiles/)
```

## Labels from teammates

Open the ORIGINAL `Os80_IIb_NN.TIF` in an image editor, paint the BM in pure red (full opacity), and save as an RGB
TIF called `Os80_IIb_NN_Basallamina.tif` in `data/labels_manual/`. Do not resize, crop sideways or save as JPEG.
Paint along the membrane only, no filled areas. Run `validate_labels.py` after each batch.

## In code

```python
from prep import dataset, targets, tiles, splits
img, mask, px = dataset.load("Os80_IIb_17", normalize=True)  # float32 [0,1], mask 1 = BM (organizer + teammate), nm/px
t = targets.make_target(mask, px)                              # 1 = BM centreline ~30 nm, 0 = ring 10-200 nm, 255 = ignore
corners = tiles.random_crops(t, n=16, size=512)                # training crops, half centred on BM
grid = tiles.tile_grid(img.shape, size=512, overlap=64)        # inference tiles; tiles.stitch(...) puts them back
train, test = splits.train_eval_names(splits.make_splits(), "G1")   # or read splits.csv
```

## Rules built in

- Folds are whole overlap groups: G1 {01-18}, G2 {32-39}, G3 {40-46}, G4 {24-26}, G5 {28}. Groups {19-23}, {27} and
  {29-31} have no organizer labels and are "blind": a final check only, never training.
- Unmarked pixels are ignored, never used as "not BM". The negatives are only the ring next to a marked BM.
- The loss must skip pixels with target 255.
