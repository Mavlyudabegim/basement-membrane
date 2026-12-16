# Hand-labelled BM masks (23 tiles, 1024 x 1024 px, native resolution)

Ground truth made by hand for this project. Tracked in git as the one exception to "never commit data" (see the
main README): masks only, no image data. The images come from NOMAD (`scripts/download_data.py`).

One `<tile_id>.npz` per tile, painted by hand in Krita (BM / clearly-not-BM; unpainted = unknown, ignore in training).
Tile ids: `<split>_<image>_y<y0>_x<x0>`, e.g. `ann_05_y768_x896` = image Os80_IIb_05, rows 768-1791, cols 896-1919.

Keys (masks are bool, 1024 x 1024, tile coordinates):
- `bm`         painted BM stroke (marks where the BM runs, not its width)
- `bm_skel`    1-px centreline of the stroke; use this for positives
- `notbm`      sure not-BM, minus an 80 nm buffer around the BM centreline; use this for negatives
- `notbm_raw`  not-BM as painted
- `meta`       JSON string: split, image, y0, x0, size, pixel_nm, buffer_nm, created

Coordinates refer to the TEM image with the data bar cropped (rows 0-2047 of the 2099 x 2048 TIF).

Splits:
- `ann` (9): inside the organizer-annotated images 05 11 17 26 28 38 39 44 46
- `train` (10): in unannotated images 08 14 18 24 25 35 37 42 43 45
- `test` (4): in 20 22 27 30, a blind test set; never train on these

Overlap groups (same tissue at different zooms): 01-18, 19-23, 24-26, 27, 28, 29-31, 32-39, 40-46. When holding out
images for validation, also leave out tiles from the same group.

```python
import json, numpy as np
z = np.load("data/manual_labels/ann_05_y768_x896.npz")
meta = json.loads(str(z["meta"])); bm_skel, notbm = z["bm_skel"], z["notbm"]
```
