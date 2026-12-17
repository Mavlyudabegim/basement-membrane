# Basement membrane segmentation in lung TEM (challenge 1.11)

ML in Microscopy Hackathon 2026, challenge 1.11 by Charité. We find basement membranes (BM) in TEM images of human
lung alveolar septa, trace them as centrelines, and measure their length, gaps and thickness in nm.
The organizers' text is in [docs/CHALLENGE.md](docs/CHALLENGE.md).

**Team:** Yan Fett, Mavlyudabegim Mekhrilloeva, Sujan Darai 

[Report](https://docs.google.com/document/d/1gzAy2O3RhQe6YdWjdJLloUYRcOW5J4Ef/edit)
[Video](https://www.youtube.com/watch?v=mEPGa_3QtC8)

## Results at a glance

Model names: **HAP** (Heavily Augmented Pipeline) is called model B, and **SAP** (Slightly Augmented Pipeline) model D, in docs/ and in output folder names such as `predict_B` and `maps_BD`.

Held-out scores: each of the 9 organizer-annotated images is predicted by a model that never saw its overlap group,
50 nm tolerance. Full table and method in [docs/MODELS.md](docs/MODELS.md).

| Detector | F1 | Recall | Precision (LB) | Image 05 recall |
|---|---|---|---|---|
| **HAP**, Heavily Augmented Pipeline (hand labels) | 0.76 | 0.78 | 0.77 | 0.29 |
| **SAP**, Slightly Augmented Pipeline (team pipeline + zoom) | 0.67 | 0.72 | 0.66 | 0.49 |
| **Average of HAP and SAP (submitted)** | 0.75 | 0.82 | n/a | 0.58 |

Thickness (FWHM across the BM, [docs/THICKNESS.md](docs/THICKNESS.md)): on the 39 images at ≤ 8 nm/px, median of the
image medians **99 nm** (range 78-126 nm), 57 % of line points measurable. Read the limits below before quoting it.

## Setup

```bash
git clone https://github.com/Mavlyudabegim/basement-membrane && cd basement-membrane
conda env create -f environment.yml && conda activate basement-gpu
python scripts/download_data.py               # ~400 MB of TIFs from NOMAD into ./data (public, CC BY 4.0)
python scripts/check_data.py --masks          # all checks should PASS; organizer masks -> data/masks/
python -m pytest -q                           # prep, centreline and thickness tests on synthetic data
```

Options: `download_data.py --nxs` also fetches the NeXus files (~340 MB); `check_data.py --overlays` writes
native-resolution overlays to `outputs/check_data/`.

**Data somewhere else?** Copy `config.local.toml.example` to `config.local.toml` (git-ignored) and set
`data_dir`, or set the environment variable `BM_DATA_DIR`. No absolute paths in committed files.

## Quick start: from released weights to numbers

No training needed. Download `models-v1.zip` from the
[`models-v1` release](https://github.com/Mavlyudabegim/basement-membrane/releases/tag/models-v1) into the repo root.

```bash
# 1. unpack the weights into outputs/
python -c "import zipfile; zipfile.ZipFile('models-v1.zip').extractall('outputs')"

# 2. probability maps from both U-Nets (all 46 TEM images)
python scripts/train_unet.py predict --all --models outputs/unet/models_manual --out outputs/unet/predict_B
python scripts/train_unet_prep.py predict     # -> outputs/unet_prep_zoom/predict/

# 3. average HAP and SAP pixel by pixel
python - <<'PY'
from pathlib import Path
import numpy as np
b, d, o = Path("outputs/unet/predict_B"), Path("outputs/unet_prep_zoom/predict"), Path("outputs/thickness/maps_BD")
o.mkdir(parents=True, exist_ok=True)
for f in sorted(b.glob("*.npy")):
    if (d / f.name).exists():
        np.save(o / f.name, ((np.load(f).astype(np.float32) + np.load(d / f.name)) / 2).astype(np.float16))
PY

# 4. centrelines, lengths, gaps, then thickness (threshold 0.40 was chosen on held-out folds for the average)
python scripts/extract_centrelines.py --probs outputs/thickness/maps_BD --thr 0.40
python scripts/measure_thickness.py   --probs outputs/thickness/maps_BD --thr 0.40
```

Results land in `outputs/` (per-image CSVs and overlay PNGs). Retraining is described in
[docs/UNET.md](docs/UNET.md) (HAP) and at the top of `scripts/train_unet_prep.py` (SAP).

## Pipeline

1. **Data** (`prep/`, `splits.csv`): native-resolution images, overlap-group splits (folds G1-G5, blind images
   20, 22, 27, 30), training targets from organizer masks plus hand labels. [docs/DATA_PREP.md](docs/DATA_PREP.md)
2. **Detection**: two U-Nets with the same architecture, **HAP** (`scripts/train_unet.py --variant manual`) and
   **SAP** (`scripts/train_unet_prep.py`). The submitted map is their pixel-wise average. [docs/MODELS.md](docs/MODELS.md)
3. **Centrelines** (`quant/centreline.py`, `scripts/extract_centrelines.py`): lines, lengths, bridged gaps.
   [docs/CENTRELINE.md](docs/CENTRELINE.md)
4. **Thickness** (`quant/thickness.py`, `scripts/measure_thickness.py`): FWHM of the grey-value profile across the
   line every 20 nm. [docs/THICKNESS.md](docs/THICKNESS.md)

## Layout

| Path | What |
|---|---|
| `environment.yml`, `requirements.txt` | Python 3.12 environment (CPU torch by default; see the comment for CUDA). |
| `config.toml` | Shared defaults (`data_dir`, `out_dir`, `scratch_dir`, `manual_labels_dir`; `sam_context_dir`, `sam_checkpoint` only to retrain HAP). Your overrides: `config.local.toml`. |
| `scripts/download_data.py`, `scripts/check_data.py` | Download from NOMAD (resumable, size-checked); check data against `scripts/expected_inventory.csv`, write masks and overlays. |
| `scripts/common.py` | Settings lookup and the data rules (crop, mask threshold, pixel size from OME-XML). |
| `prep/`, `splits.csv` | Team data pipeline: loading, overlap-group splits, targets, crops, augmentation. Tools: `scripts/make_splits.py`, `make_targets.py`, `preview_tiles.py`, `validate_labels.py`. |
| `scripts/train_unet_prep.py` | U-Net **SAP** on `prep/`: `logo`, `final`, `predict`, `figures`. |
| `bm/`, `scripts/train_unet.py` | U-Net **HAP**: `logo`, `final`, `predict`, `evaluate`, `eval-manual`, `predict-tiles`. Also the evaluation used for both. |
| `scripts/make_sam_context.py` | SAM class maps, only to retrain HAP exactly as it was trained. Not needed to predict. |
| `quant/`, `scripts/extract_centrelines.py`, `scripts/measure_thickness.py` | Probability maps -> centrelines, lengths, gaps, thickness. |
| `scripts/package_models.py` | Zips trained models from `outputs/` for a GitHub Release (models are never committed). |
| `tests/` | `python -m pytest -q` (prep, centreline, thickness; synthetic data). |
| `docs/` | Challenge text and one page per step (see links above). |
| `data/` | NOMAD data (git-ignored, only its README is tracked) and `data/manual_labels/` (hand-labelled masks, tracked). |
| `outputs/` | Generated maps, tables, models (git-ignored). |

## Data facts (verified)

- 46 TEM originals `Os80_IIb_NN.TIF` (2099x2048): use rows 0-2047; the rest is a data bar.
- 9 annotated twins `*_Basallamina.tif` (28 is spelled `_Basallmina`): mask = `R - max(G,B) > 30`. Train on
  the clean original, never on the annotated twin.
- Pixel size varies per image, 2.55-25.7 nm/px (OME-XML), not the README's 15.61 nm.
- The same fields appear at several zooms: split train/test by overlap group, never by single image.
- SBF-SEM: 7 slices (4068x4638, 7 nm/px), only 0031 annotated. Our U-Nets are trained on TEM and do not work on SBF-SEM.

## Limits

- Organizer labels are partial, so precision is a lower bound (LB).
- One training seed per model; a second seed moved F1 by about 0.01 and recall by about 0.03.
- Thickness is **not validated** against human measurements and is **not BM-specific**: other light bands between two
  dark lines give similar values. Coarse images (12-26 nm/px) are mostly not measurable.
- Not done yet: subdividing the BM by type (air-side, blood-side, fused) and by layer.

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

Code: MIT, see [LICENSE](LICENSE). Data: Charité challenge dataset on NOMAD, CC BY 4.0.
