# Basement membrane segmentation in lung TEM (challenge 1.11)

ML in Microscopy Hackathon 2026, challenge by Charité. We find basement membranes in TEM images of human lung
alveolar septa, then subdivide and measure them in nm. The organizers' text is in [docs/CHALLENGE.md](docs/CHALLENGE.md).

`main` holds the current pipeline only (see [Pipeline](#pipeline)); approaches we explored and dropped are named in
[docs/UNET.md](docs/UNET.md) and live in the closed PRs and old branches.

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
| `config.toml` | Shared defaults (`data_dir`, `out_dir`, `scratch_dir`, `manual_labels_dir`; `sam_context_dir`, `sam_checkpoint` only to retrain model B). Your overrides: `config.local.toml`. |
| `scripts/download_data.py` | Downloads from NOMAD, resumable, checks file sizes. |
| `scripts/check_data.py` | Checks the data against `scripts/expected_inventory.csv`; writes masks and overlays. |
| `scripts/common.py` | Settings lookup and the data rules (crop, mask threshold, pixel size from OME-XML). |
| `scripts/expected_inventory.csv` | Per image: files, pixel size (nm), overlap group, organizer mask pixel count. |
| `prep/`, `splits.csv` | Team data pipeline: loading, overlap-group splits, training targets, crops and augmentation. Tools: `scripts/make_splits.py`, `make_targets.py`, `preview_tiles.py`, `validate_labels.py`. |
| `scripts/train_unet_prep.py` | U-Net **D** on `prep/`: `logo`, `final`, `predict`, `figures`. |
| `bm/`, `scripts/train_unet.py` | U-Net **B** (original project code): `logo`, `final`, `predict`, `evaluate`, `eval-manual`, `predict-tiles`. Also the evaluation used by both. |
| `scripts/make_sam_context.py` | SAM class maps, only to retrain B the way it was trained (its safe negatives). Not needed to predict. |
| `quant/`, `scripts/extract_centrelines.py` | Probability maps -> membrane centrelines, lengths, gaps. |
| `scripts/package_models.py` | Zips trained models from `outputs/` for a GitHub Release (models are never committed). |
| `tests/` | `python -m pytest -q` (prep and centrelines, synthetic data). |
| `docs/` | Challenge text, [DATA_PREP.md](docs/DATA_PREP.md), [UNET.md](docs/UNET.md) (model B), [MODELS.md](docs/MODELS.md) (weights, scores of B, D and their average), [CENTRELINE.md](docs/CENTRELINE.md). |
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

## Pipeline

1. **Data** (`prep/`): native-resolution images, overlap-group splits, targets from organizer masks + hand labels.
2. **Detection**: two U-Nets with the same architecture, **B** (`scripts/train_unet.py --variant manual`) and **D**
   (`scripts/train_unet_prep.py`). The submitted map is their pixel-wise average. Weights: Release `models-v1`, see [docs/MODELS.md](docs/MODELS.md).
3. **Centrelines** (`scripts/extract_centrelines.py`): lines, lengths, bridged gaps, see [docs/CENTRELINE.md](docs/CENTRELINE.md).
4. **Thickness** (`scripts/measure_thickness.py`): FWHM along the centrelines, see [docs/THICKNESS.md](docs/THICKNESS.md).

**All in one command** (`scripts/run_pipeline.py`): image in, summary with thickness and histograms out. Needs only the
released weights (download `models-v1.zip`, unpack into `outputs/`, see [docs/MODELS.md](docs/MODELS.md)); a GPU is used if present, ~4 s per image.

```bash
python scripts/run_pipeline.py path/to/image.tif                 # any TEM image; pixel size from the TIF's OME-XML
python scripts/run_pipeline.py image.png --px-nm 3.377           # file without a pixel size: give it in nm
python scripts/run_pipeline.py 23 26 --out outputs/pipeline/demo # dataset images by number
```

Output in `outputs/pipeline/<name>/`: `summary.md` (table + pooled thickness + limits), `histogram.png` (pooled FWHM),
`report/<image>.png` (centreline coloured by thickness + that image's histogram), `summary.csv`, `segments.csv`, `points/`,
and the maps (`maps/B`, `maps/D`, `maps/BD`). It chains the steps above unchanged: on the 46 dataset images its maps equal
`maps_BD` bit for bit, and its tables equal `measure_thickness.py --thr 0.40` on them.

## Workflow

`main` stays small and runnable. Work on branches, open a PR, merge when `python scripts/check_data.py` passes.
Never commit data, models or large images. One exception: the hand-labelled ground-truth masks in
`data/manual_labels/` (small npz, masks only, no image data).
