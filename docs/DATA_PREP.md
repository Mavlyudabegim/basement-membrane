# data-prep branch: how to run it

Everything works at native resolution with sizes in nm. Run from the repo root, in the `basement-gpu` env.

```bash
python -m pytest -q                              # 20 tests on synthetic data, ~10 s
python scripts/validate_labels.py --overlays     # check the hand-labelled tiles (outputs/labels_check/)
python scripts/make_splits.py                    # splits.csv (commit it)
python scripts/make_targets.py                   # data/targets/*.png + overlays in outputs/targets/
python scripts/preview_tiles.py Os80_IIb_17      # what the training sampler sees (outputs/tiles/)
```

## Labels from the teammate

Hand-labelled tiles in `data/manual_labels/<tile_id>.npz` (tracked in git; format in that folder's README).
Each tile is 1024 x 1024 px at a known position (`meta` y0, x0) in the cropped image. `prep.dataset` pastes them
onto the full image: `bm_skel` becomes positives, `notbm` (already 80 nm from any BM) becomes negatives, the rest
of the tile stays "unknown". Tiles of split `test` (images 20, 22, 27, 30) are refused unless `allow_test=True`.
Run `validate_labels.py` after every new batch of tiles.

## In code

```python
from prep import dataset, targets, tiles, splits
img, labels, px = dataset.load("Os80_IIb_17", normalize=True)  # float32 [0,1]; labels = dict of bool maps; nm/px
t = targets.make_target(labels, px)     # 1 = BM centreline ~30 nm; 0 = ring 10-80 nm (sides only) + teammate notbm; 255 = ignore
corners = tiles.random_crops(t, n=16, size=512)                # half centred on BM, the rest on labelled pixels
x, y = tiles.augment(tiles.crop(img, corners[0], 512), tiles.crop(t, corners[0], 512))  # training only: random flip/rot90
xi, yi, px_c = tiles.zoom_crop(img, t, corners[0], 512, px, p=0.5)   # training only: + random zoom 0.7-3x, new nm/px
x, y = tiles.augment(xi, yi)                                          # then flip/rot90 as usual; feed px_c to the scale channel
grid = tiles.tile_grid(img.shape, size=512, overlap=64)        # inference tiles; tiles.stitch(...) puts them back
train, test = splits.train_eval_names(splits.make_splits(), "G1")   # or read splits.csv
```

## Rules built in

- Folds are whole overlap groups: G1 {01-18}, G2 {32-39}, G3 {40-46}, G4 {24-26}, G5 {28}. Groups {19-23}, {27} and
  {29-31} have no organizer labels and are "blind": a final check only, never training.
- Images with a blind-test tile (20, 22, 27, 30) never train, in any fold.
- Unmarked pixels are ignored, never used as "not BM". Negatives are the ring next to an organizer-marked BM and
  the teammate's notbm. The ring is 10-80 nm (make_target(..., ring_out_nm=...)) and never caps stroke ends.
  Where the teammate and the organizers marked the same membrane, only the teammate's line is used.
- The loss must skip pixels with target 255.
- Augmentation happens on the fly, per training crop, after `tiles.crop`: one of the 8 flips/90-degree rotations,
  the same for image and target. No augmented copies on disk, no JPG, never on eval/inference tiles.
- Optional zoom (`tiles.zoom_crop`, off unless p > 0): the only resampling in the pipeline, and training only. It returns
  the tile's new nm/px, which must go into the scale channel. Thin positives are kept when shrinking. Predictions,
  evaluation and every thickness or length measurement stay at native resolution.
