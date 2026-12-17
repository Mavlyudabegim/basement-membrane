# Thickness: centrelines -> BM thickness in nm (step 3)

Builds on the centrelines of `quant/centreline.py` (step 1+2, see `docs/CENTRELINE.md`): the same lines, gaps and bridges,
plus a thickness measured on the image at points along every segment.

## Run

```bash
python -m pytest -q tests/test_thickness.py                 # 5 synthetic tests, a few seconds
python scripts/measure_thickness.py --probs outputs/thickness/maps_BD --thr 0.40              # all images, ~30 s on 8 cores
python scripts/measure_thickness.py --probs outputs/thickness/maps_BD --thr 0.40 --images 26 44
```

`--probs` is any folder of probability maps (as for `extract_centrelines.py`, which takes the same centreline options).
We use the average of model B (hand labels) and model D (team pipeline + zoom). The threshold 0.40 is the one chosen on
held-out folds for that average.

## What is measured

Across the BM the image shows a dark line, the lighter BM band and another dark line (the two bounding cell membranes).
Every 20 nm along each segment:

1. a grey-value profile across the line (-200..+200 nm, perpendicular to the line direction from `quant.centreline`),
   on the raw image, averaged over 100 nm along the line, then over 200 nm of the same segment (running mean);
2. **thickness = FWHM**: the distance between the two points where the profile is half-way between the light centre
   and the dark minimum on each side, i.e. between the inner half-depth edges of the two dark lines;
   `outer_nm` = dark-line centre to centre is kept as well;
3. a point is "not measurable" unless both dark lines are clear local minima, at least 0.06 (normalised grey) below the
   centre.

Points within 30 nm of a segment end are skipped; bridged gaps get no thickness.

## Output (`outputs/thickness_results/<run>/`)

- `summary.csv`: per image, the centreline numbers from `quant.centreline` (length, segments, bridges, gaps) plus
  `measured_pct`, `fwhm_median`, `fwhm_q25/q75`, `fwhm_p10/p90`, `outer_median`, `coarse` (> 8 nm/px).
- `segments.csv`: per segment, length, end types, measured %, FWHM median.
- `points/<image>.csv`: every measured point (x, y, arc_nm, fwhm_nm, outer_nm, depth, valid).
- `overlays/<image>.png`: the coloured-line image alone at full resolution (no legend, colour bar or histogram).
- `report/<image>.png`: the image with the centreline coloured by FWHM (pink = not measurable, magenta = bridged gap,
  red ring = open end), and the FWHM histogram.

## Limits (state them with the numbers)

- **Not validated against human measurements.**
- **Not BM-specific:** the same measurement on other light bands between two dark lines elsewhere in the images gives
  similar values (BM narrower in 15 images, wider in 12, no difference in 12, of 39).
- **Coarse images** (01 05 10 32 33 40 41, 12-26 nm/px): only ~30 % of points are measurable and widths come out larger.
  This is the resolution limit, reported, not hidden.
- Neighbouring points share data (each averages 200 nm of line, points are 20 nm apart): about 10 points make one
  independent measurement.
- 39 images at <= 8 nm/px: median of the image medians 99 nm (range 78-126 nm), 57 % of line points measurable.
