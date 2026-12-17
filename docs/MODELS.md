# Trained models (weights)

Weights are never committed. They are in the GitHub Release
[`models-v1`](https://github.com/Mavlyudabegim/basement-membrane/releases/tag/models-v1) as one zip
(`models-v1.zip`, 408 MB, sha256 `f48bb29bbad401e5064e3227d8a26b4a30a7525021a158ff52b0dad52dd65f5a`).

## Use

```bash
# download models-v1.zip from the release page, then unpack into your out_dir (default: outputs/)
python -c "import zipfile; zipfile.ZipFile('models-v1.zip').extractall('outputs')"

# B: maps for all 46 TEM images (held-out LOGO model for the 9 annotated images, final.pt for the rest)
python scripts/train_unet.py predict --all --models outputs/unet/models_manual --out outputs/unet/predict_B

# D: maps for any TEM image with final.pt -> outputs/unet_prep_zoom/predict/
python scripts/train_unet_prep.py predict                 # all 46, or --images 23 26

# Forest (branch forest-autocontext, PR #4): stage 1 + stage 2 all-data models -> outputs/forest_prep/predict/
python scripts/train_forest_prep.py predict               # all 46, or --images 23 26
```

The paths inside the zip are where the scripts look, so no flags are needed beyond the ones above.
All maps are float16 BM-centreline probabilities at native resolution (2048 × 2048).

## Contents

| Model | Files | Trained on | Code |
|---|---|---|---|
| **B · best to date**: U-Net with hand labels | `unet/models_manual/final.pt`, `logo_G1..G5.pt`, `variant.txt`, `train_final.log` | 9 organizer-annotated images + hand-labelled ann/train tiles; LOGO models leave out one overlap group each | `scripts/train_unet.py --variant manual` (`bm/unet/`) |
| **D · new U-Net**: team pipeline + zoom | `unet_prep_zoom/models/final.pt`, `logo_G1..G5.pt` | all labelled images of `splits.csv` except blind-test images; LOGO as above | `scripts/train_unet_prep.py` (prep/, zoom p 0.5, scale channel) |
| **Forest + auto-context**: team pipeline | `forest_prep/models/s1_all.joblib`, `s2_all.joblib` | same images as D; stage 2 on held-out stage-1 maps | `scripts/train_forest_prep.py` (PR #4) |

Blind-test tiles (images 20, 22, 27, 30) were never used for training by any model.
The forest's per-fold models (2 GB) are not in the zip; `train_forest_prep.py logo` rebuilds them in about 35 min.

## Held-out results (17 Dec 2026)

Same scoring for all: mean over the 9 organizer-annotated images, each predicted by a model that never saw its overlap group,
50 nm tolerance, no SAM masking. The line threshold of an image is the one with the best mean F1 on the images of the other folds. Hand tiles: the 9 ann tiles. Blind test: the 4 test tiles, final models, at p 0.5.

| Model | F1 | Recall | Precision (LB) | Ring AUC | Image 05 recall | Hand tiles AUC · false pos. | Blind test AUC · recall · false pos. |
|---|---|---|---|---|---|---|---|
| B | 0.76 | 0.78 | 0.77 | 0.91 | 0.29 | 0.987 · 0.2 % | 0.980 · 0.66 · 0.1 % |
| D | 0.67 | 0.72 | 0.66 | 0.86 | 0.49 | 0.983 · 0.6 % | 0.986 · 0.72 · 0.2 % |
| Forest | 0.53 | 0.53 | 0.63 | 0.78 | 0.01 | 0.958 · 5.4 % | 0.968 · 0.80 · 3.4 % |

One seed per model; a second seed of an earlier U-Net moved F1 by about 0.01 and recall by about 0.03.
Averaging the maps of B and D gave F1 0.75, recall 0.82 and image-05 recall 0.58 (not packaged; average the two `predict` outputs).

## Sizes and checksums (sha256, first 16 hex digits)

| File | Size | sha256 |
|---|---|---|
| `unet/models_manual/final.pt` | 31.0 MB | `3ae19c9915fbf774` |
| `unet/models_manual/logo_G1.pt` | 31.0 MB | `085eb75aeda64f87` |
| `unet/models_manual/logo_G2.pt` | 31.0 MB | `4d3e0a545dffd211` |
| `unet/models_manual/logo_G3.pt` | 31.0 MB | `b80cb9b5ae974642` |
| `unet/models_manual/logo_G4.pt` | 31.0 MB | `d6932014b689ef5a` |
| `unet/models_manual/logo_G5.pt` | 31.0 MB | `b761fe145dfa2ccd` |
| `unet_prep_zoom/models/final.pt` | 31.0 MB | `c4e28aafc95264d8` |
| `unet_prep_zoom/models/logo_G1.pt` | 31.0 MB | `d9db7c89160f8b81` |
| `unet_prep_zoom/models/logo_G2.pt` | 31.0 MB | `2e538213d28e998d` |
| `unet_prep_zoom/models/logo_G3.pt` | 31.0 MB | `c091a6ec0d9dec95` |
| `unet_prep_zoom/models/logo_G4.pt` | 31.0 MB | `9be70f7bba6b42b0` |
| `unet_prep_zoom/models/logo_G5.pt` | 31.0 MB | `243343444febd3f2` |
| `forest_prep/models/s1_all.joblib` | 143.8 MB | `71c6e6df191ab645` |
| `forest_prep/models/s2_all.joblib` | 118.4 MB | `73d2e84b5b3707bf` |
