"""CLI of the U-Net BM detector (docs/UNET_FOREST.md). All outputs go to <out_dir>/unet (default outputs/unet).

  python scripts/train_unet.py logo --variant soft_scale_aug       # 5 leave-one-group-out models + held-out maps + evaluation
  python scripts/train_unet.py logo --variant manual               # same, plus the hand-labelled tiles (data/manual_labels)
  python scripts/train_unet.py final --variant soft_scale_aug      # model on all 9 annotated images -> models/final.pt (+ copies LOGO models)
  python scripts/train_unet.py predict --all                       # probability maps (float16 npy) for all 46 TEM images -> probs/
  python scripts/train_unet.py predict --images 23 26              # selected images (LOGO model for annotated images, final.pt otherwise)
  python scripts/train_unet.py evaluate --probs <dir>              # centreline evaluation of any folder of <name>.npy maps (organizer masks)
  python scripts/train_unet.py eval-manual --probs <dir> --split ann|test|train --out <csv>   # metrics on the hand-labelled tiles
  python scripts/train_unet.py predict-tiles --models <dir> --out <dir>   # <dir>/final.pt -> maps of the 4 blind-test images
  python scripts/train_unet.py build                               # only build the per-image label caches
Options: --cpu (force CPU), --tta (4-view test-time augmentation), --set key=value (override config), --seed N,
--root DIR (parent of runs/, default <out_dir>/unet), --models DIR (default <root>/models, models_manual for manual).
"""
import argparse, sys, json, shutil, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

VARIANTS = {
    # name: config overrides of bm.unet.train.DEFAULT
    "soft_scale": dict(),                                            # soft centreline target + scale channel, no zoom augmentation
    "soft_scale_aug": dict(scale_aug=0.5),                           # MAIN MODEL: + training-only random zoom 0.7-3x (inference stays native)
    "manual": dict(scale_aug=0.5, manual=True),                      # soft_scale_aug + hand-painted tiles (data/manual_labels)
    # same as soft_scale_aug but with a pretrained ResNet50 encoder (weights in ~/.cache/em_encoders, see docs/UNET_FOREST.md)
    "enc_imagenet": dict(scale_aug=0.5, encoder="imagenet"),
    "enc_cem500k": dict(scale_aug=0.5, encoder="cem500k"),
    "enc_cem15m": dict(scale_aug=0.5, encoder="cem15m"),
}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cmd", choices=["logo", "final", "predict", "evaluate", "build", "eval-manual", "predict-tiles"])
ap.add_argument("--variant", default="soft_scale_aug", choices=list(VARIANTS))
ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. iters=60 batch=4")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--folds", nargs="*", default=None, help="subset of G1..G5")
ap.add_argument("--probs", default=None)
ap.add_argument("--models", default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--split", default="ann", choices=["ann", "train", "test"])
ap.add_argument("--all", action="store_true")
ap.add_argument("--images", nargs="*", default=None)
ap.add_argument("--cpu", action="store_true"); ap.add_argument("--tta", action="store_true")
ap.add_argument("--root", default=None)
ap.add_argument("--n-jobs", type=int, default=8)
a = ap.parse_args()

import torch
if a.cpu:
    torch.cuda.is_available = lambda: False
from bm import io as bio
from bm.unet import data as Dt, train as T, infer as I, evaluate as E, eval_manual as EM

bio.setup_logging()
UNET = Path(a.root) if a.root else bio.out_dir() / "unet"


def cfg_from_args():
    cfg = dict(VARIANTS[a.variant]); cfg["seed"] = a.seed
    for kv in a.set:
        k, v = kv.split("="); cfg[k] = json.loads(v)
    return cfg


def run_dir():
    return UNET / "runs" / (a.variant + ("" if a.seed == 0 else f"_s{a.seed}") + ("_" + "_".join(a.set) if a.set else ""))


def log_to(f):
    def log(msg):
        print(msg, flush=True)
        with open(f, "a") as h: h.write(msg + "\n")
    return log


if a.cmd == "build":
    for t in Dt.TEM_ANN:
        Dt.build(t, force=True); print("built", t, flush=True)

elif a.cmd == "logo":
    cfg = cfg_from_args(); rd = run_dir(); (rd / "probs").mkdir(parents=True, exist_ok=True)
    log = log_to(rd / "train.log"); log(f"== {a.variant} cfg {json.dumps({**T.DEFAULT, **cfg})} device {T.device()}")
    for f in (a.folds or list(Dt.FOLDS)):
        test = Dt.FOLDS[f]; tr = [t for t in Dt.TEM_ANN if t not in test]
        t0 = time.time()
        if (rd / f"logo_{f}.pt").exists():                       # resume: reuse a finished fold model
            if all((rd / "probs" / f"{Dt.full_name(t)}.npy").exists() for t in test):
                log(f"fold {f}: model + held-out maps exist, skipped"); continue
            m, _ = I.load_model(rd / f"logo_{f}.pt"); log(f"fold {f}: loaded existing model")
        else:
            log(f"fold {f}: train {tr} test {test}")
            m = T.train(tr, cfg, rd / f"logo_{f}.pt", log=log)
        m.eval()
        for t in test:
            n = Dt.full_name(t)
            p = I.predict(m, {**T.DEFAULT, **cfg}, bio.load_image(n), bio.pixel_size_nm(n), name=n, tta=a.tta)
            np.save(rd / "probs" / f"{n}.npy", p.astype(np.float16))
        log(f"fold {f} done {time.time() - t0:.0f}s")
    tab, s = E.summarise(rd / "probs", a.variant, n_jobs=a.n_jobs, out_dir=rd / "eval")
    log(tab.round(3).to_string()); log(json.dumps(s, default=float))

elif a.cmd == "final":
    cfg = cfg_from_args(); md = Path(a.models) if a.models else UNET / ("models_manual" if cfg.get("manual") else "models"); md.mkdir(parents=True, exist_ok=True)
    log = log_to(md / "train_final.log"); log(f"== final {a.variant} cfg {json.dumps({**T.DEFAULT, **cfg})}")
    T.train(Dt.TEM_ANN, cfg, md / "final.pt", log=log)
    rd = run_dir()                                                   # copy the matching LOGO models for held-out use
    for f in Dt.FOLDS:
        if (rd / f"logo_{f}.pt").exists():
            shutil.copy(rd / f"logo_{f}.pt", md / f"logo_{f}.pt")
    (md / "variant.txt").write_text(a.variant + "\n")

elif a.cmd == "predict":
    md = Path(a.models) if a.models else UNET / "models"; out = Path(a.out) if a.out else UNET / "probs"; out.mkdir(parents=True, exist_ok=True)
    det = I.UNetDetector(md, loo=True, tta=a.tta)
    names = [Dt.full_name(i if not i.isdigit() else "%02d" % int(i)) for i in a.images] if a.images else []
    if a.all:
        names += [s.name for s in bio.list_samples()]
    for n in names:
        t0 = time.time(); img = bio.load_image(n)
        p = det.predict_bm_prob(img, bio.pixel_size_nm(n), name=n)
        np.save(out / f"{n}.npy", p.astype(np.float16)); print(n, det.last_model, img.shape, f"{time.time() - t0:.1f}s", flush=True)

elif a.cmd == "evaluate":
    p = Path(a.probs); tab, s = E.summarise(p, p.name, n_jobs=a.n_jobs, out_dir=Path(a.out) if a.out else p.parent / "eval")
    print(tab.round(3).to_string()); print(json.dumps(s, default=float))

elif a.cmd == "eval-manual":
    df = EM.evaluate(a.probs, a.split)
    if len(df):
        print(df.round(3).to_string(index=False))
        if a.out: Path(a.out).parent.mkdir(parents=True, exist_ok=True); df.to_csv(a.out, index=False)

elif a.cmd == "predict-tiles":
    md = Path(a.models) if a.models else UNET / "models"; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    m, cfg = I.load_model(md / "final.pt")
    for n in sorted({v["image"] for v in Dt.load_tiles("test").values()}):
        t0 = time.time(); img = bio.load_image(n)
        np.save(out / f"{n}.npy", I.predict(m, cfg, img, bio.pixel_size_nm(n), name=n).astype(np.float16)); print(n, img.shape, f"{time.time() - t0:.1f}s", flush=True)
