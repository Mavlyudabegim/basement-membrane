# Basement membrane segmentation in lung TEM (challenge 1.11)

ML in Microscopy Hackathon 2026, challenge by Charité. We find basement membranes in TEM images of human lung
alveolar septa, then subdivide and measure them in nm. The organizers' text is in [docs/CHALLENGE.md](docs/CHALLENGE.md).

This `main` branch holds the shared setup: environment, settings, data download and data checks. The analysis code
lives on its own branch.

## Setup

```bash
git clone <this repo> && cd basement-membrane
conda env create -f environment.yml && conda activate basement-gpu
python scripts/download_data.py               # ~400 MB of TIFs from NOMAD into ./data (public, CC BY 4.0)
python scripts/check_data.py --masks          # all checks should PASS; organizer masks -> data/masks/
```

Options: `download_data.py --nxs` also fetches the NeXus files (~340 MB); `check_data.py --overlays` writes
native-resolution overlays to `outputs/check_data/`.

**Data somewhere else?** Copy `config.local.toml.example` to `config.local.toml` (git-ignored) and set
`data_dir`, or set the environment variable `BM_DATA_DIR`. No absolute paths in committed files.

## Layout

| Path | What |
|---|---|
| `environment.yml`, `requirements.txt` | Python 3.12 environment (CPU torch by default; see the comment for CUDA). |
| `config.toml` | Shared defaults (`data_dir`, `out_dir`, `scratch_dir`, `sam_context_dir`, `manual_labels_dir`, `sam_checkpoint`). Your overrides: `config.local.toml`. |
| `scripts/download_data.py` | Downloads from NOMAD, resumable, checks file sizes. |
| `scripts/check_data.py` | Checks the data against `scripts/expected_inventory.csv`; writes masks and overlays. |
| `scripts/common.py` | Settings lookup and the data rules (crop, mask threshold, pixel size from OME-XML). |
| `scripts/expected_inventory.csv` | Per image: files, pixel size (nm), overlap group, organizer mask pixel count. |
| `bm/` | Detector package: `io`, `folds`, `labels`, `sam` (shared); `unet/` (U-Net); `forest`, `features`, `ridges` (forest + auto-context); `centreline` (evaluation). |
| `scripts/train_unet.py` | U-Net CLI: `logo`, `final`, `predict`, `evaluate`, `eval-manual`, `predict-tiles`. |
| `scripts/train_forest.py` | Forest + auto-context CLI: `samples`, `stage1`, `stage2`, `final`, `predict`, `evaluate`, `all`. |
| `scripts/make_sam_context.py` | Optional SAM class maps (air, red cells, nuclei...) used as negatives / removal by both detectors. |
| `scripts/package_models.py` | Zips trained models from `outputs/` for a GitHub Release (models are never committed). |
| `docs/` | Challenge text, the data-prep plan, [UNET_FOREST.md](docs/UNET_FOREST.md) (what the two detectors do, how to run, results), [MODELS.md](docs/MODELS.md) (trained weights: download, use, scores). |
| `data/` | The NOMAD data (git-ignored, only its README is tracked) and `data/manual_labels/` (hand-labelled ground-truth masks, tracked). |
| `outputs/` | Generated maps, tables, models (git-ignored). |

## Data facts (verified)

- 46 TEM originals `Os80_IIb_NN.TIF` (2099x2048): use rows 0-2047; the rest is a data bar.
- 9 annotated twins `*_Basallamina.tif` (28 is spelled `_Basallmina`): mask = `R - max(G,B) > 30`. Train on
  the clean original, never on the annotated twin.
- Pixel size varies per image, 2.55-25.7 nm/px (OME-XML), not the README's 15.61 nm.
- The same fields appear at several zooms: split train/test by `overlap_group`, never by single image.
- SBF-SEM: 7 slices (4068x4638, 7 nm/px), only 0031 annotated.

## Team rules

Native resolution only, no resampling; every filter size in nm per image; split by overlap group; report against
partial labels with that caveat; no patient or disease claims (one specimen); run heavy jobs one at a time.

## Detectors

Two per-pixel BM probability detectors at native resolution, both trained on the partial organizer masks (optionally plus the hand labels) and
evaluated leave-one-overlap-group-out: a U-Net (`scripts/train_unet.py`) and a random forest with auto-context (`scripts/train_forest.py`).
What they do, how to run them, runtimes and results with their caveats: [docs/UNET_FOREST.md](docs/UNET_FOREST.md). Trained weights (Release `models-v1`): [docs/MODELS.md](docs/MODELS.md).

```bash
python scripts/train_forest.py all --variant organizer     # CPU, about 30 min; held-out maps in outputs/forest/organizer/heldout
python scripts/train_unet.py logo --variant soft_scale_aug # GPU, about 40 min; held-out maps in outputs/unet/runs/soft_scale_aug/probs
```

## Workflow

`main` stays small and runnable. Work on branches, open a PR, merge when `python scripts/check_data.py` passes.
Never commit data, models or large images. One exception: the hand-labelled ground-truth masks in
`data/manual_labels/` (small npz, masks only, no image data).
