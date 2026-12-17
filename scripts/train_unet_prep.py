"""U-Net trained on the team's data pipeline (prep/) as it is: nothing on the data side is done here.

    prep.splits.train_eval_names   folds G1-G5 by overlap group, blind-test images never train
    prep.dataset.load              grey image (normalize=True, /255) + labels + nm/px, native resolution
    prep.targets.make_target       1 = BM centreline ~30 nm, 0 = ring + hand-painted notBM, 255 = ignore
    prep.tiles.random_crops, crop  512-px training crops, half centred on BM
    prep.tiles.zoom_crop           random zoom 0.7-3x with probability --zoom-p (default 0.5); returns the crop's new nm/px
    prep.tiles.augment             one of the 8 flips/rot90 per crop
    prep.tiles.tile_grid, stitch   inference tiles and blending

New here: the training loop (masked BCE, pixels with target 255 skipped) and the network (bm.unet.model.UNet).
Input: 2 channels, the image and a constant scale channel log2(nm/px / 5.5) (the zoomed crop's nm/px in training, the
image's own at inference), as docs/DATA_PREP.md asks. --zoom-p 0 gives the image-only run without zoom (1 channel).

    python scripts/train_unet_prep.py logo            # 5 leave-one-group-out models + held-out maps + evaluation
    python scripts/train_unet_prep.py logo --folds G5 --iters 200   # quick check
    python scripts/train_unet_prep.py final           # model on all trainable images -> maps of the blind-test images
    python scripts/train_unet_prep.py predict [--images 23 26]   # final.pt -> <out>/predict/<name>.npy for any TEM image
    python scripts/train_unet_prep.py figures [--compare DIR]   # PNGs of every map in probs/ (full resolution)

Outputs in <out_dir>/unet_prep_zoom (unet_prep with --zoom-p 0): models/, probs/<name>.npy (float16), eval/, log.txt, figures/.
figures/: gray/ (p*255), magma/ (colour map), overlay/ (image + magma where p>0.3, organizer outline cyan,
hand-painted BM green, notBM blue), compare/ (image | --compare map | this map).
"""
import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np                                                    # noqa: E402
import torch                                                          # noqa: E402
import torch.nn.functional as F                                       # noqa: E402
from prep import dataset, splits, targets, tiles                      # noqa: E402
from common import out_dir                                            # noqa: E402
from bm.unet.model import UNet                                        # noqa: E402

FOLDS = ["G1", "G2", "G3", "G4", "G5"]
SIZE, OVERLAP = 512, 64

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cmd", choices=["logo", "final", "predict", "figures"])
ap.add_argument("--folds", nargs="*", default=FOLDS)
ap.add_argument("--iters", type=int, default=3000)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--zoom-p", type=float, default=0.5, help="probability of a random zoom per crop (0 = off, image-only input)")
ap.add_argument("--out", default=None)
ap.add_argument("--images", nargs="*", default=None, help="predict: image names or numbers (default: all 46 TEM images)")
ap.add_argument("--model", default=None, help="predict: checkpoint (default <out>/models/final.pt)")
ap.add_argument("--compare", default=None, help="figures: folder of other <name>.npy maps for a side-by-side")
a = ap.parse_args()

OUT = Path(a.out) if a.out else out_dir() / ("unet_prep_zoom" if a.zoom_p > 0 else "unet_prep")
SCALE = a.zoom_p > 0          # scale channel only together with zoom (with 4 fixed pixel sizes alone it would be a shortcut)
PX_REF = 5.5
for d in ("models", "probs", "eval"):
    (OUT / d).mkdir(parents=True, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def log(*s):
    msg = " ".join(str(x) for x in s); print(msg, flush=True)
    with open(OUT / "log.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def channels(x, px):
    """(C, H, W) network input: the image, plus the scale channel log2(px / 5.5) when SCALE."""
    x = np.asarray(x, np.float32)[None]
    return np.concatenate([x, np.full_like(x, np.log2(px / PX_REF))]) if SCALE else x


def load_train(names):
    data = []
    for n in names:
        img, labels, px = dataset.load(n, normalize=True)
        t = targets.make_target(labels, px)
        if not (t != targets.IGNORE).any():
            log(f"  skip {n}: no labelled pixels"); continue
        data.append((n, img, t, px))
        log(f"  {n}  {px:5.2f} nm/px  pos {np.mean(t == 1):.3%}  neg {np.mean(t == 0):.2%}")
    return data


def train(names, out_path):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    data = load_train(names)
    per_img = int(np.ceil(a.iters * a.batch / len(data))) + a.batch
    corners = [tiles.random_crops(t, n=per_img, size=SIZE, rng=rng) for _, _, t, _ in data]   # prep's sampler, drawn up front
    used = [0] * len(data)
    model = UNet(in_ch=2 if SCALE else 1).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters, pct_start=0.1)
    amp = DEV.type == "cuda"; t0 = time.time(); run = None
    for it in range(a.iters):
        xs, ys = [], []
        for _ in range(a.batch):
            i = int(rng.integers(len(data))); _, img, t, px = data[i]
            c = corners[i][used[i] % per_img]; used[i] += 1
            xi, yi, px_c = tiles.zoom_crop(img, t, c, SIZE, px, rng=rng, p=a.zoom_p)
            x, y = tiles.augment(xi, yi, rng=rng)
            xs.append(channels(x, px_c)); ys.append(y)
        x = torch.from_numpy(np.stack(xs)).to(DEV)
        y = torch.from_numpy(np.stack(ys)[:, None]).to(DEV)
        m = y != targets.IGNORE
        with torch.autocast(device_type=DEV.type, dtype=torch.bfloat16, enabled=amp):
            logit = model(x)
        loss = F.binary_cross_entropy_with_logits(logit.float()[m], (y[m] == 1).float())   # 255 skipped
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        v = float(loss.detach()); run = v if run is None else 0.98 * run + 0.02 * v
        if it == 0 or (it + 1) % 250 == 0:
            log(f"  it {it + 1}/{a.iters} loss {run:.4f}  ({time.time() - t0:.0f}s)")
    torch.save({"state": model.state_dict(), "train": names, "args": vars(a)}, out_path)
    return model


@torch.no_grad()
def predict(model, name, out=None):
    model.eval()
    img = dataset.load_image(name, normalize=True); px = dataset.pixel_size_nm(name)
    grid = tiles.tile_grid(img.shape, size=SIZE, overlap=OVERLAP); preds = []
    for k in range(0, len(grid), 8):
        x = torch.from_numpy(np.stack([channels(tiles.crop(img, c, SIZE), px) for c in grid[k:k + 8]])).to(DEV)
        with torch.autocast(device_type=DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            preds += list(torch.sigmoid(model(x).float())[:, 0].cpu().numpy())
    p = tiles.stitch(preds, grid, img.shape, size=SIZE, overlap=OVERLAP)
    np.save((out or OUT / "probs") / f"{name}.npy", p.astype(np.float16))
    model.train()


def evaluate():
    from bm.unet import evaluate as E, eval_manual as EM
    tab, s = E.summarise(OUT / "probs", "unet_prep", n_jobs=4, out_dir=OUT / "eval")
    log("== organizer masks (held-out)"); log(tab.round(3).to_string()); log(json.dumps(s, default=float))
    for split in ("ann", "train", "test"):
        df = EM.evaluate(OUT / "probs", split)
        if len(df):
            df.to_csv(OUT / "eval" / f"manual_{split}.csv", index=False)
            log(f"== hand-labelled tiles, {split}"); log(df.round(3).to_string(index=False))


def figures():
    import matplotlib
    from PIL import Image
    from scipy import ndimage as ndi
    cm = matplotlib.colormaps["magma"]; F = OUT / "figures"
    for d in ("gray", "magma", "overlay", "compare"):
        (F / d).mkdir(parents=True, exist_ok=True)
    def magma(p):
        return (cm(p)[..., :3] * 255).round().astype(np.uint8)
    for f in sorted((OUT / "probs").glob("*.npy")):
        n = f.stem; p = np.clip(np.load(f).astype(np.float32), 0, 1)
        Image.fromarray(np.round(p * 255).astype(np.uint8)).save(F / "gray" / f"{n}.png")
        mg = magma(p); Image.fromarray(mg).save(F / "magma" / f"{n}.png")
        g = dataset.load_image(n, stretch=True); g3 = np.repeat((g * 255).round().astype(np.uint8)[..., None], 3, 2)
        _, labels, _ = dataset.load(n, allow_test=True)
        ov = g3.astype(np.float32); al = (p > 0.3)[..., None] * np.clip(p, 0, 1)[..., None]
        ov = ov * (1 - 0.7 * al) + mg * 0.7 * al
        ov[labels["notbm"]] = 0.75 * ov[labels["notbm"]] + 0.25 * np.array([60, 120, 255])
        org = labels["organizer"]; edge = org & ~ndi.binary_erosion(org, iterations=2)
        ov[edge] = (0, 255, 255)
        ov[ndi.binary_dilation(labels["bm_skel"])] = (0, 255, 0)
        Image.fromarray(ov.astype(np.uint8)).save(F / "overlay" / f"{n}.png")
        panels = [g3]
        if a.compare and (Path(a.compare) / f"{n}.npy").exists():
            panels.append(magma(np.clip(np.load(Path(a.compare) / f"{n}.npy").astype(np.float32), 0, 1)))
        panels.append(mg); sep = np.full((g3.shape[0], 6, 3), 255, np.uint8)
        Image.fromarray(np.hstack(sum([[q, sep] for q in panels], [])[:-1])).save(F / "compare" / f"{n}.png")
        log(f"  figure {n}")


if a.cmd == "figures":
    figures(); sys.exit()
if a.cmd == "predict":
    ck = torch.load(a.model or OUT / "models" / "final.pt", map_location=DEV, weights_only=False)
    n_in = ck["state"]["down.0.c1.weight"].shape[1]
    assert (n_in == 2) == SCALE, f"checkpoint has {n_in} input channel(s): use --zoom-p {'0.5' if n_in == 2 else '0'}"
    model = UNet(in_ch=n_in).to(DEV); model.load_state_dict(ck["state"])
    out = OUT / "predict"; out.mkdir(parents=True, exist_ok=True)
    for n in (a.images or dataset.names("TEM")):
        n = dataset.full_name(n); t0 = time.time(); predict(model, n, out); log(f"  predict {n} ({time.time() - t0:.1f}s)")
    sys.exit()
sp = splits.make_splits()
log(f"== {a.cmd} {json.dumps(vars(a))} device {DEV}")
if a.cmd == "logo":
    for f in a.folds:
        tr, ev = splits.train_eval_names(sp, f)
        log(f"fold {f}: train {len(tr)} {' '.join(n[-2:] for n in tr)} | held out {' '.join(n[-2:] for n in ev)}")
        model = train(tr, OUT / "models" / f"logo_{f}.pt")
        for n in ev:
            predict(model, n)
        del model; torch.cuda.empty_cache()
else:
    tr = sp[sp.labeled & (sp.modality == "TEM") & ~sp.fold.isin(["blind", "sbf"]) & ~sp.blind_test_tile].name.tolist()
    log(f"final: train {len(tr)} {' '.join(n[-2:] for n in tr)}")
    model = train(tr, OUT / "models" / "final.pt")
    for n in dataset.test_images():
        predict(model, n)
evaluate()
