# Centrelines ("lining"): probability map -> membrane lines in nm

Step 1+2 of quantification. Turns each U-Net probability map into 1-pixel membrane centrelines, measures them in nm,
bridges only short convincing gaps, and counts breaks before and after bridging so real breaks stay visible.
Thickness (step 3) will be measured along these lines later.

## Run

From the repo root, after the U-Net has written its maps. `--probs` is the folder of maps of the model you use
(one file per image, named like `Os80_IIb_05.npy`; `.npz`, `.png` and `.tif` work too). The examples below use PR #3's
folder; for another training run, point `--probs` at the folder where that run saves its maps.

```bash
python -m pytest -q tests/test_centreline.py           # 12 tests on synthetic lines, a few seconds
python scripts/extract_centrelines.py --probs outputs/unet/runs/soft_scale_aug/probs
python scripts/extract_centrelines.py --probs outputs/unet/runs/soft_scale_aug/probs --images 05 17      # just two images
python scripts/extract_centrelines.py --probs outputs/unet/runs/soft_scale_aug/probs \
    --thr-csv outputs/unet/runs/soft_scale_aug/eval/per_image_f1.csv   # each image's fold-chosen threshold
```

It runs on CPU, a few seconds per image, one image at a time. Every setting can be changed on the command line
(`--max-gap-nm 150`, `--spur-nm 40`, ...; `--help` lists them).

## What it does

| step | what                                                                                                                                                                                                  | default                    |
| ---- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------- |
| 1    | smooth the map a little, keep pixels above the threshold                                                                                                                                              | `thr` 0.5, smoothing 15 nm |
| 2    | thin the band to a 1-pixel centreline                                                                                                                                                                 |                            |
| 3    | cut side twigs (spurs) shorter than                                                                                                                                                                   | 50 nm                      |
| 4    | bridge a gap only if: ends closer than 200 nm, each end points at the other within 30 degrees, and the median raw probability on the straight line between them is at least half the threshold (0.25) |                            |
| 5    | split into segments at junctions; drop chains shorter than                                                                                                                                            | 300 nm                     |

All sizes are in nm and converted per image with that image's own pixel size (2.5-26 nm/px). Nothing is resized.

## Output (`outputs/centreline/<variant>/`)

- `summary.csv`: one row per image.
  - `total_length_um`: detected membrane length (bridges NOT included); `bridged_length_um` separately.
  - `n_segments`, `n_pieces_before` (connected lines before bridging), `n_chains_after` (after bridging), `n_bridges`.
  - `continuity_before/after`: longest line / total length (1 = one unbroken line).
  - `gaps_before/after` and `gaps_per_10um_before/after`: a gap is a loose end inside the image; two loose ends = one gap.
    Ends at the image border (within 50 nm) are counted as `edge_ends`, not gaps, because the membrane just leaves the field.
- `segments.csv`: one row per segment: length in nm, which piece/chain it belongs to, what each end is
  (`free` = real break, `bridged`, `edge`, `junction`, `ring`), straightness, mean probability.
- `bridges.csv`: every bridged gap with its length, angles and probability support, so each bridge can be checked.
- `points/<image>.csv`: every centreline point: `x, y` (smoothed, sub-pixel), `tx, ty` (unit direction along the line),
  `arc_nm` (distance along the segment), `px, py` (the pixel). The thickness step measures across the line at each
  point, in the direction (-ty, tx).
- `overlays/<image>.png`: the raw image with yellow centrelines, magenta bridges, red rings at breaks that stay.
  If the TIF is not on the machine, the probability map is used as background.
- `params.json`: settings used.

## Known limits

- Without the SAM gate used by `bm/unet/evaluate.py` (PR #3), lines are taken from the whole map, so numbers can
  differ a little from the U-Net evaluation tables.
- A skeleton stops about half a membrane width short of a free end, so each free end loses roughly 20-50 nm.
- Pixels at junctions belong to no segment (they are counted in the total length).
- Bridges are straight lines; gaps are only bridged where the U-Net still sees some membrane.

Code: `quant/centreline.py` (no file reading or writing, easy to reuse), `scripts/extract_centrelines.py` (files),
`tests/test_centreline.py`.
