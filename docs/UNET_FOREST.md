# BM detectors: U-Net and random forest + auto-context

Two ways to get a per-pixel "this is basement membrane" probability map at native resolution (no resampling, every size in nm
with the per-image pixel size). Both are trained only on the partial organizer masks (optionally plus our hand-labelled tiles) and both
are evaluated leave-one-overlap-group-out (LOGO). Code: `bm/` (package), `scripts/train_unet.py`, `scripts/train_forest.py`.

| | U-Net | Forest + auto-context ("forest_ac") |
|---|---|---|
| Idea | small residual CNN sees the whole neighbourhood (about 1-3 um), learns a ridge along the BM centreline | per-pixel features of nm-scaled filters, two random forests, the second sees the ridge structure of the first one's map |
| Code | `bm/unet/`, `scripts/train_unet.py` | `bm/forest.py`, `bm/features.py`, `bm/ridges.py`, `scripts/train_forest.py` |
| Hardware | GPU for training (about 10 GB at batch 8); inference on any CPU | CPU only (16 threads); ridge step uses the GPU if there is one |
| Output | float16 `<name>.npy`, 2048 x 2048, values 0-1 | same |

What is **not** in this branch: line extraction from the maps (ridges, gap links), thickness, typing. See "Not claimed" below.

## 1. Shared inputs and rules

- Images: the 46 TEM originals, rows 0-2047 (`bm/io.py`, uses `scripts/common.py` for data dir, crop, mask rule, pixel size).
  Pixel size comes from the OME-XML of each TIF (2.55-25.7 nm/px). Never the annotated twin.
- Organizer masks: `data/masks/<name>.png` (written by `check_data.py --masks`) or computed from the annotated twin (`R - max(G,B) > 30`).
  They mark about 70 % of the visible BM, with a marker of fixed pixel width: they say WHERE the BM runs, not how thick it is.
- Hand labels (optional, `data/manual_labels/<tile>.npz`, `bm/labels.py`): 1024 x 1024 tiles, `bm_skel` = centreline of the strokes (positives),
  `notbm` = sure not-BM minus an 80 nm buffer (negatives), unpainted = unknown. Splits: `ann` (inside organizer images), `train` (other images),
  `test` (blind: 20 22 27 30, never trained on, asserted in code).
- Folds: LOGO over the 9 annotated images by overlap group (`bm/folds.py`, groups read from `scripts/expected_inventory.csv`):
  G1 = 05 11 17, G2 = 38 39, G3 = 44 46, G4 = 26, G5 = 28. An unannotated image that shares a group with a fold goes with that fold when
  hand tiles are used (G1: 08 14 18, G2: 35 37, G3: 42 43 45, G4: 24 25), so a held-out group never leaks through a tile.
- SAM context (optional, `bm/sam.py`): class maps `cm_NN.npy` (air, red blood cells, lumen, nucleus, compact cell body, collagen) in the folder
  `sam_context_dir` (default `outputs/sam_context`). Make them with `python scripts/make_sam_context.py --all` (needs the SAM ViT-B weights from
  `config.toml: sam_checkpoint`; roughly 1 min per image on a GPU). If a map is missing the code logs ONE warning and goes on:
  the U-Net trains without SAM safe negatives, the forest does not remove air / red blood cells, the evaluation gate is the whole image.
  SAM only ever enters as negatives or removal, never as a positive. The rules in `make_sam_context.py` were tuned by eye on 6 images.

## 2. U-Net

**Model.** Residual U-Net trained from scratch (5 levels, GroupNorm, SiLU, 7.8 M parameters, `bm/unet/model.py`). Input channels: the image (per-image
robust normalisation, 0.5/99.5 percentiles) and a constant scale channel `log2(px_nm / 5.5)` so the network knows the pixel size. Patches 512 x 512 at native
resolution, 3000 iterations x batch 8, AdamW 2e-3 one-cycle, bf16. Training images sit on the GPU. Inference: tiles of 1024 with 128 overlap and a Hann
window, native resolution; the LOGO model that never saw the image's group is used for annotated images, `final.pt` for all others.

**Labels and loss (partial labels, per-pixel BCE, every term is a mean over its own pixels).** Because the masks are positive-only and incomplete we
only train on pixels we can vouch for; everything else is ignored.
- POS: mask pixels within 60 nm of the mask skeleton, soft target `exp(-d^2 / 2*25^2)` (a ridge along the centreline, brush edge not trusted).
- RING (weight 1): outside the mask, 10-200 nm from it and at least 60 nm from its centreline: the flanking membranes and nearby cytoplasm.
- SAFE (weight 0.5): SAM safe negatives (air / RBC / lumen eroded 100 nm, nucleus / compact body eroded 250 nm), only farther than 500 nm from the mask,
  and not within 200 nm of a confident held-out forest probability (the "veto"). Needs the SAM maps; without them this term is empty.
- FAR (weight 0.1): everything else farther than 500 nm from the mask (weak prior "most tissue is not BM"; low weight because about 30 % of visible BM is unmarked).
- MAN (weight 1, variant `manual` only): hand-painted sure-not-BM. Hand centrelines replace the organizer target inside their tile; `train` tiles are extra
  1024 images drawn with total probability 0.3.
- Augmentation: flips and 90-degree rotations, gamma / contrast / brightness, blur, noise, and (variant `soft_scale_aug`) a random zoom of 0.7-3x with the scale
  channel set to the effective pixel size. This is training only; inference is always native.

**Variants** (`--variant`): `soft_scale_aug` = the main model; `manual` = `soft_scale_aug` + hand labels; `soft_scale` = without zoom augmentation;
`enc_imagenet`, `enc_cem500k`, `enc_cem15m` = the same with a pretrained ResNet50 encoder (weights must be in `~/.cache/em_encoders`:
torchvision `resnet50-0676ba61.pth`, CEM500K MoCoV2 and CEM1.5M SwAV checkpoints from Zenodo; they did not help, see results).

**Evaluation** (`bm/unet/evaluate.py`, command `evaluate`): on held-out maps only. (a) Ring AUC: mask pixels vs pixels 20-80 nm outside the mask, full image, raw map.
(b) Centreline: smooth, threshold, close, skeletonize, prune (`bm/centreline.py`); recall of the organizer skeleton within 50 / 100 nm, precision = share of the prediction
within 50 nm of the mask (a lower bound, the mask is incomplete), predicted / GT length. The threshold of each image is chosen on the other folds only, by
F1, or by "max recall with pooled length <= 2x (budget2) or 1x (budget1)". Length-weighted recall with a 95 % bootstrap CI over the 5 groups.
(c) `eval-manual`: on the hand tiles, AUC of the BM centreline (dilated 25 nm) against the buffered not-BM, recall at p > 0.5 / 0.3, false-positive rate on not-BM.

## 3. Forest + auto-context

**Features** (`bm/features.py`, 64 per pixel, scales in nm, per-image 1/99 percentile normalisation): Gaussian smoothing at 8 / 30 / 50 / 150 nm, difference of
Gaussians, local std, structure-tensor coherence / energy / orientation, Hessian eigenvalues at 8 / 30 / 50 nm, dense oriented-gradient histograms (cells of 120 nm,
18 orientations, relative to the local orientation) and a perpendicular profile (grey-dark-grey spacing, asymmetry, contrast, sampled every 5 nm out to 150 nm).

**Samples** (`bm/forest.py`): per annotated image all mask pixels as positives (at most 8000), negatives = 4000 from the ring (20-80 nm outside the mask) and
4000 far (more than 300 nm from the mask). Fixed seed (`default_rng(1)` per image). Variant `manual` adds, per hand tile, up to 4000 skeleton pixels (positives)
and 4000 not-BM pixels (half within 400 nm of the skeleton, half uniform); inside `ann` tiles the organizer samples that contradict the hand labels are dropped
(ring / far within 25 nm of a hand centreline, organizer positives on hand not-BM).

**Stage 1**: RandomForest, 200 trees, `min_samples_leaf` 30, class-balanced. Prediction at every pixel (or on a coarse grid with `--stride-nm`, then interpolated);
only eroded SAM air and RBC interiors are set to 0.
**Stage 2 (auto-context)**: a second forest on the same features plus 10 features of the stage-1 probability map (smoothed probability at 10-120 nm, ridge
strength at 30 / 60 nm, coherence, energy, length and distance of the nearest strong ridge). To avoid over-confident in-sample maps, the training images' stage-1 maps
are NESTED out-of-fold: for outer held-out fold F and an image of fold G, the map comes from a model trained without F and without G. A held-out image is fed its own
LOGO stage-1 map. That is 5 LOGO + 20 nested stage-1 models + 5 stage-2 models. The all-data models (`final`) train stage 2 on the LOGO maps of all 9 images.

## 4. How to run

Setup: see the README (`conda env create -f environment.yml`, GPU torch build, `download_data.py`, `check_data.py --masks`). Settings (`config.toml`, override in
`config.local.toml` or env vars): `out_dir` (`outputs`), `scratch_dir` (big caches; put it on a local disk), `sam_context_dir`, `manual_labels_dir`.
Hand labels come from the branch / PR with `data/manual_labels/*.npz`. Heavy jobs one at a time.

```bash
# optional SAM context (U-Net safe negatives, forest air/RBC removal)
python scripts/make_sam_context.py --all

# forest (organizer labels only; use --variant manual for + hand labels)
python scripts/train_forest.py all     --variant organizer       # samples, stage 1, stage 2 (held-out maps), all-data models, evaluation
python scripts/train_forest.py predict --variant organizer --all # maps of the 37 other images -> outputs/forest/organizer/predict
python scripts/train_forest.py evaluate --probs <folder of maps> # any folder of <name>.npy

# U-Net (run the forest `stage1` first if you want the full SAM veto; otherwise the veto is skipped with a warning)
python scripts/train_unet.py logo  --variant soft_scale_aug      # 5 LOGO models, held-out maps, evaluation -> outputs/unet/runs/<variant>
python scripts/train_unet.py final --variant soft_scale_aug      # all-data model -> outputs/unet/models (+ copies the LOGO models)
python scripts/train_unet.py predict --all                       # all 46 TEM images -> outputs/unet/probs (LOGO model for annotated images)
python scripts/train_unet.py logo  --variant manual              # same with hand labels (final -> outputs/unet/models_manual)
python scripts/train_unet.py eval-manual --probs <dir> --split ann|test --out <csv>
python scripts/train_unet.py predict-tiles --models outputs/unet/models --out <dir>   # maps of the 4 blind-test images
```
Useful flags: U-Net `--folds G5`, `--set iters=60 batch=4`, `--cpu`, `--tta`, `--seed N`, `--root DIR`; forest `--folds G5`, `--n-estimators 10`, `--stride-nm 12`
(coarse grid for quick tests; the default `0` = every pixel), `--n-jobs`.

**Expected runtimes on our machine** (RTX 5080, 16 CPU threads). U-Net: about 460 s per fold (3000 it, 8-10 GB GPU) so LOGO about 40 min and `final` about 8 min;
inference 0.6 s per image on the GPU, about 10 s on the CPU. Forest (variant `manual`, every pixel, 200 trees): samples about 3 min, 20 stage-1 models 7.5 min,
stage-1 maps 11 min, stage 2 about 7 min, all-data models 1.3 min, then about 30 s per new image; whole `all` run about 35 min. The organizer-only variant skips the tile steps.

## 5. Models (not in git)

Models are never committed. `python scripts/package_models.py` zips the trained models from `outputs/` (U-Net `final.pt`, `logo_G1..G5.pt`, forest `stage1_all` / `stage2_all`)
into `outputs/release/models-v1.zip` for a GitHub Release. To use them: download `models-v1.zip` from the repository's Release with tag `models-v1`
(placeholder, not published yet) and run `python scripts/package_models.py --unpack models-v1.zip`; then `train_unet.py predict --all` and
`train_forest.py predict --all` work without training. The forest's per-fold models are not shipped (they are in `scratch_dir` and take about 8 min to retrain).

## 6. Results (as measured in the original project; held-out, LOGO by overlap group)

**Caveats that apply to every number.** (1) The organizer masks are partial (about 70 % of visible BM marked), so recall is against an incomplete truth and "precision" is only a
lower bound: unmarked real BM counts as a false positive. (2) 9 images in 5 groups from one specimen: confidence intervals are wide, seed-to-seed variation of the U-Net is about +-0.02.
(3) Variant selection (zoom augmentation) was made on the same folds, so the final U-Net numbers are slightly optimistic. (4) Thresholds are chosen on the other folds only. (5) The hand-label numbers use
labels from one annotator and are a different (denser, more reliable) kind of ground truth than the organizer masks. (6) Image 05 (15.6 nm/px) is the only coarse image and the weakest.

**Organizer masks, centreline evaluation (`evaluate`), 9 images** (mean over images; F1 threshold picked on the other folds):

| method | ring AUC | recall@50 nm | precision@50 nm (lower bound) | pred / GT length | recall@50 at length budget <= 2 (pooled length) |
|---|---|---|---|---|---|
| forest, stage 1 only | 0.740 | 0.474 | 0.57 | 1.06 | 0.423 (1.33) |
| forest_ac (stage 2), organizer labels | 0.786 | 0.560 | 0.578 | 1.10 | 0.608 (1.85) |
| forest_ac, + hand labels (`manual`) | 0.785 | 0.535 | 0.602 | 1.21 | 0.605 (2.41) |
| U-Net `soft_scale` (no zoom aug) | 0.862 | 0.592 | - | 0.61 | 0.708 (1.54) |
| **U-Net `soft_scale_aug` (main)** | **0.904** | **0.647** | **0.81** | 0.63 | **0.790** (2.34) |
| U-Net `soft_scale_aug`, seed 1 | 0.905 | 0.684 | - | 0.71 | 0.799 (2.09) |

- The zoom augmentation matters for image 05 (15.6 nm/px): ring AUC 0.55 to 0.76, recall@50 0.08 to 0.51 at the budget point.
- The forest's auto-context stage raises ring AUC from 0.740 to 0.786 on every fold. On the organizer masks the hand labels do not change the forest overall (differences of 0.02-0.03 are within noise).
- Image 05: the forest finds almost nothing (recall@50 0.04-0.06); the U-Net 0.51 at the budget point.
- Per image the U-Net's ring AUC is higher than the stage-1 forest's on all 9 images. 38 and 39 show 3-8x the annotated length for every method: unmarked BM-like structures or confusion with collagen / cell borders.
- Pretrained ResNet50 encoders (ImageNet, CEM500K, CEM1.5M) were screened on folds G1 and G2 only (5 images, one seed): ring AUC 0.885 / 0.878 / 0.887 vs 0.886 from scratch, i.e. no measurable gain; not adopted.
- The U-Net does not transfer to SBF-SEM (ring AUC 0.53) and is not meant for it.

**Hand-labelled tiles (`eval-manual`)**, held-out maps, mean over tiles (AUC of BM centreline vs sure not-BM; recall of BM centreline at p > 0.5; false-positive rate on not-BM at p > 0.5):

| split | method | AUC | BM recall @0.5 | not-BM FP @0.5 |
|---|---|---|---|---|
| `ann` (9 tiles in organizer images) | forest_ac, organizer labels | 0.949 | 0.812 | 0.077 |
| `ann` | forest_ac, + hand labels | 0.960 | 0.824 | 0.053 |
| `ann` | U-Net `soft_scale_aug` | 0.981 | 0.752 | 0.005 |
| `test` (4 blind tiles) | forest_ac, organizer labels | 0.959 | 0.779 | 0.028 |
| `test` | forest_ac, + hand labels | 0.965 | 0.812 | 0.036 |
| `test` | U-Net `soft_scale_aug` | 0.974 | 0.667 | 0.002 |

The U-Net separates better (AUC) and fires far less on not-BM, but its probabilities are calibrated to a soft target (peaks about 0.6-0.95), so a fixed 0.5 cut-off misses more BM than the forest's.
Always re-calibrate thresholds per source; never reuse thresholds between the two methods.

### U-Net with hand labels (`--variant manual`)

Same as `soft_scale_aug` plus the hand tiles (BM positives, sure not-BM as an extra negative term; tiles of the held-out overlap group
excluded per fold; test tiles never). One seed; compared with two seeds of `soft_scale_aug`.

| | ring AUC | recall@50 nm | precision@50 (LB) | F1 | image 05 recall@50 |
|---|---|---|---|---|---|
| `soft_scale_aug`, seed 0 | 0.904 | 0.647 | 0.814 | 0.675 | 0.00 |
| `soft_scale_aug`, seed 1 | 0.905 | 0.684 | 0.724 | 0.676 | 0.02 |
| **`manual`** | **0.911** | **0.722** | 0.788 | **0.735** | **0.25** |

| hand-label split | method | AUC | BM recall @0.5 | not-BM FP @0.5 |
|---|---|---|---|---|
| `ann` | `soft_scale_aug` seed 0 / seed 1 | 0.981 / 0.980 | 0.752 / 0.768 | 0.005 / 0.006 |
| `ann` | `manual` | 0.987 | 0.771 | 0.002 |
| `test` (4 blind tiles) | `soft_scale_aug` | 0.974 | 0.667 | 0.002 |
| `test` | `manual` | 0.980 | 0.658 | 0.001 |

The gain (F1 +0.06, larger than the seed-to-seed difference of 0.001) comes mostly from image 05 (F1 0.00 to 0.37) and from 17 and 46;
without 05 the mean F1 goes from about 0.76 to 0.78, and image 28 gets slightly worse (0.70 to 0.66). False positives on sure not-BM halve.
Modest, but consistent. Source: `work/labels_manual/eval/*.csv` and `work/unet/runs/manual/eval/` of the original project.

### Not claimed

- **Thickness numbers were retracted.** A thickness measured with the same function at random tissue points (random orientation) gave 150-162 nm, the same range as at BM ridges (141-174 nm),
  and against ridges of other membranes the sign of the difference changed between images. The measurement is not BM-specific, so no thickness is reported here and none is computed by this code.
- Gap-link "continuity" percentages (89-100 %) were an artefact. Typing into alveolar / capillary BM was weak and unvalidated.
- No patient or disease statements (one specimen).

## 7. Differences from the original project code

- **Forest training samples are regenerated from the images** (`organizer_samples`) instead of read from a private feature cache. Same rule and seed; checked against the old cache for
  all 9 images: identical pixel indices (8000 / 4000 / 4000 per image) and bit-identical features. The hand-tile sampling is unchanged.
- Settings come from `config.toml`; outputs go to `out_dir`, big caches to `scratch_dir`. SBF-SEM, the v1/v2 pipeline (corridor thickness, typing, gaps, ridges, links),
  the XGBoost GPU detector, the old RF baseline command and the experiment-only scripts (figures, tables) are not ported.
- U-Net SAM veto: the original used held-out maps of an older RF baseline; here it uses the forest's held-out stage-1 maps (`scratch_dir/forest/organizer/p1`) if they exist.
- The evaluation gate and the safe negatives use the SAM maps you have. The reported numbers used full-resolution maps for 05 11 17 26 28 and older 1024-px maps for 38 39 44 46;
  regenerating the maps (`make_sam_context.py`) or having none changes the SAFE term slightly, so retrained models are close to but not identical to the shipped ones.
- The all-data checkpoint loaded by this code reproduces the original probability maps to bf16 noise (max abs difference 0.003-0.004).

## Sources

U-Net numbers: `work/unet/REPORT.md` (sections 2.1-2.3, 7) of the original project; encoders: `work/unet_encoders/REPORT.md`; forest stage 1 / stage 2 and the nested protocol:
`work/pipeline_v2/REPORT.md`; forest with hand labels, the organizer / hand-tile tables and the U-Net hand-tile rows: `work/forest_manual/RESULTS.md`; thickness retraction: `work/pipeline_v2/REPORT.md`
(null test) and `HANDOFF.md` section 5; runtimes: `work/unet/REPORT.md`, `work/unet_encoders/REPORT.md` (RTX 5080) and `work/forest_manual/run_all.log`.
