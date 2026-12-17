"""Random forest + auto-context on the team's data pipeline (prep/): the data side is all prep, only the forest is new here.

    prep.splits.train_eval_names   folds G1-G5 by overlap group, blind-test images never train
    prep.dataset.load              grey image + labels + nm/px, native resolution
    prep.targets.make_target       1 = BM centreline ~30 nm, 0 = ring + hand-painted notBM, 255 = ignore

Forest (same method as bm/forest.py, docs/UNET_FOREST.md):
  * samples per image: up to POS_N pixels with target 1, NEG_N pixels with target 0 (half within NEAR_NM of a positive, so the
    hard negatives next to the membrane are well represented, half anywhere). Target 255 is never sampled.
  * per-pixel features: bm/features.py (filters, dense HOG, perpendicular profile; every scale in nm of the image's own pixel size)
  * stage 1: RandomForest (200 trees, min_samples_leaf 30, class_weight balanced)
  * stage 2 (auto-context): a second forest on the same features + ridge features of the stage-1 map (bm/ridges.py). Its training
    images get NESTED out-of-fold stage-1 maps (model trained without the held-out fold AND without the image's own fold).
  * no SAM masking at inference.

    python scripts/train_forest_prep.py logo                    # held-out stage-2 maps of every labelled image + evaluation
    python scripts/train_forest_prep.py logo --folds G5 --stride-nm 30 --n-estimators 20   # quick check
    python scripts/train_forest_prep.py final                   # all-data models -> maps of the blind-test images + evaluation
    python scripts/train_forest_prep.py predict [--images 23 26]   # all-data models -> <out>/predict/<name>.npy for any TEM image
    python scripts/train_forest_prep.py evaluate                # only the evaluation of what is in probs/

Outputs in <out_dir>/forest_prep: probs/<name>.npy (float16), models/, eval/, log.txt; caches in <out_dir>/forest_prep/scratch.
Runs on CPU: forests are fitted with --n-jobs cores (default all but 8, so a U-Net can train on the GPU at the same time);
feature extraction is single-threaded, so images are processed --workers at a time (default 8, a few GB of RAM each).
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import joblib                                                         # noqa: E402
from joblib import Parallel, delayed                                  # noqa: E402
import numpy as np                                                    # noqa: E402
from scipy import ndimage as ndi                                      # noqa: E402
from sklearn.ensemble import RandomForestClassifier                   # noqa: E402
from prep import dataset, splits, targets                             # noqa: E402
from common import out_dir                                            # noqa: E402
from bm import features as F, ridges as RG                            # noqa: E402

FOLDS = ["G1", "G2", "G3", "G4", "G5"]
POS_N, NEG_N, NEAR_NM = 8000, 8000, 400.0
VER = 1                                                               # bump to invalidate the sample cache

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cmd", choices=["logo", "final", "predict", "evaluate"])
ap.add_argument("--images", nargs="*", default=None, help="predict: image names or numbers (default: all 46 TEM images)")
ap.add_argument("--folds", nargs="*", default=FOLDS)
ap.add_argument("--n-estimators", type=int, default=200)
ap.add_argument("--stride-nm", type=float, default=0.0, help="predict on a grid this coarse and interpolate (0 = every pixel)")
ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 8) - 8))
ap.add_argument("--workers", type=int, default=8, help="images processed in parallel (feature extraction + prediction)")
ap.add_argument("--out", default=None)
a = ap.parse_args()

OUT = Path(a.out) if a.out else out_dir() / "forest_prep"
SCR = OUT / "scratch"
for d in ("probs", "models", "eval", "scratch/samples", "scratch/p1"):
    (OUT / d).mkdir(parents=True, exist_ok=True)


def log(*s):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in s); print(msg, flush=True)
    with open(OUT / "log.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


SP = splits.make_splits()
LAB = SP[SP.labeled & (SP.modality == "TEM") & ~SP.blind_test_tile & SP.fold.isin(FOLDS)]
FOLD_OF = dict(zip(LAB.name, LAB.fold))                               # every image the forest may train on -> its fold


def names_without(excl):
    return [n for n, f in FOLD_OF.items() if f not in excl]


def key(excl):
    return "all" if not excl else "-".join(sorted(excl))


# ------------------------------------------------------------------ samples
def samples(name):
    """Features, flat indices and labels of the sampled pixels of one image (cached; rebuilt if prep's target changes)."""
    img, labels, px = dataset.load(name)
    t = targets.make_target(labels, px); sig = hashlib.md5(t.tobytes()).hexdigest()
    f = SCR / "samples" / f"{name}.npz"
    if f.exists():
        z = np.load(f)
        if str(z["sig"]) == sig and int(z["ver"]) == VER:
            return dict(X=z["X"], idx=z["idx"], y=z["y"], px=px)
    rng = np.random.default_rng(0)
    pos = np.flatnonzero(t.ravel() == targets.POS)
    pos = rng.choice(pos, POS_N, replace=False) if len(pos) > POS_N else pos
    negm = t == targets.NEG
    near = negm & (ndi.distance_transform_edt(t != targets.POS) * px <= NEAR_NM) if len(pos) else np.zeros_like(negm)
    pool_near, pool_all = np.flatnonzero(near.ravel()), np.flatnonzero(negm.ravel())
    nn = rng.choice(pool_near, min(NEG_N // 2, len(pool_near)), replace=False)
    rest = np.setdiff1d(pool_all, nn); nf = rng.choice(rest, min(NEG_N - len(nn), len(rest)), replace=False)
    idx = np.concatenate([pos, nn, nf]).astype(np.int64); y = np.r_[np.ones(len(pos)), np.zeros(len(nn) + len(nf))].astype(np.uint8)
    t0 = time.time(); X = F.extract(img, px, idx)
    np.savez(f, X=X, idx=idx, y=y, sig=sig, ver=VER)
    log(f"  samples {name}: {px:5.2f} nm/px  pos {len(pos)}  neg near {len(nn)} anywhere {len(nf)}  ({time.time() - t0:.0f}s)")
    return dict(X=X, idx=idx, y=y, px=px)


# ------------------------------------------------------------------ forests
def fit(X, y):
    return RandomForestClassifier(n_estimators=a.n_estimators, min_samples_leaf=30, max_features="sqrt", n_jobs=a.n_jobs,
                                  class_weight="balanced", random_state=0).fit(X, y)


def stage1(excl, S):
    f = OUT / "models" / f"s1_{key(excl)}.joblib"
    if f.exists():
        return joblib.load(f)
    ns = names_without(excl); t0 = time.time()
    m = fit(np.vstack([S[n]["X"] for n in ns]), np.concatenate([S[n]["y"] for n in ns]))
    joblib.dump(m, f); log(f"  stage 1 without {sorted(excl) or 'nothing'}: {len(ns)} images ({time.time() - t0:.0f}s)")
    return m


def ridge_rows(p1, px):
    return RG.ridge_feature_maps(p1.astype(np.float32), px).reshape(len(RG.RFEAT), -1).T


def stage2(name_fold, S, map_of):
    """Stage-2 forest on the images name_fold (name -> fold); map_of(name, fold) -> that image's out-of-fold stage-1 map file."""
    Xs, ys = [], []
    for n, G in name_fold.items():
        R = ridge_rows(np.load(map_of(n, G)), S[n]["px"])
        Xs.append(np.hstack([S[n]["X"], R[S[n]["idx"]]])); ys.append(S[n]["y"])
    m = fit(np.vstack(Xs), np.concatenate(ys))
    log("  ridge-feature importance", dict(zip(RG.RFEAT, m.feature_importances_[-len(RG.RFEAT):].round(3).tolist())))
    return m


# ------------------------------------------------------------------ dense prediction
def grid(shape, px):
    H, W = shape; k = max(1, int(round(a.stride_nm / px))) if a.stride_nm > 0 else 1
    ys, xs = np.mgrid[0:H:k, 0:W:k]
    return k, ys.shape, (ys * W + xs).ravel().astype(np.int64)


def to_full(vals, k, gshape, shape):
    small = vals.reshape(gshape).astype(np.float32)
    if k == 1:
        return small
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return ndi.map_coordinates(small, [yy / k, xx / k], order=1, mode="nearest").astype(np.float32)


def proba(m, X, n_jobs=None):
    m.n_jobs = n_jobs or a.n_jobs
    return np.concatenate([m.predict_proba(X[i:i + 400000])[:, 1] for i in range(0, len(X), 400000)])


def dense(name):
    img = dataset.load_image(name); px = dataset.pixel_size_nm(name)
    k, gshape, flat = grid(img.shape, px); t0 = time.time(); X = F.extract(img, px, flat)
    return img.shape, px, k, gshape, flat, X, time.time() - t0


def p1file(k, name):
    return SCR / "p1" / f"{k}__{name}.npy"


def stage2_map(m2, shape, px, k, gshape, flat, X, p1, n_jobs=None):
    R = ridge_rows(p1, px)[flat]
    return to_full(proba(m2, np.hstack([X, R]), n_jobs), k, gshape, shape)


INNER = max(1, a.n_jobs // max(1, a.workers))                       # cores per worker for predict_proba


def job_stage1(n, todo):
    """One image: features once, then the maps of every stage-1 model in todo (keys)."""
    shape, px, k, gshape, flat, X, te = dense(n); t0 = time.time()
    for kk in todo:
        m = joblib.load(OUT / "models" / f"s1_{kk}.joblib")
        np.save(p1file(kk, n), to_full(proba(m, X, INNER), k, gshape, shape).astype(np.float16))
    log(f"  stage-1 maps {n}: {len(todo)} models, features {te:.0f}s, predict {time.time() - t0:.0f}s")


def job_stage2(n, m2file, p1f, outf):
    """One image: features, stage-2 map from a given stage-1 map file (or from stage1_all when p1f is a model file)."""
    shape, px, k, gshape, flat, X, te = dense(n); m2 = joblib.load(m2file)
    if str(p1f).endswith(".joblib"):
        p1 = to_full(proba(joblib.load(p1f), X, INNER), k, gshape, shape)
    else:
        p1 = np.load(p1f)
    np.save(outf, stage2_map(m2, shape, px, k, gshape, flat, X, p1, INNER).astype(np.float16))
    log(f"  map {n} (features {te:.0f}s)")


def parallel(jobs):
    Parallel(n_jobs=a.workers, backend="loky")(jobs)


# ------------------------------------------------------------------ evaluation (same code as the U-Net)
def evaluate():
    from bm.unet import evaluate as E, eval_manual as EM
    tab, s = E.summarise(OUT / "probs", "forest_prep", n_jobs=4, out_dir=OUT / "eval")
    log("== organizer masks (held-out)"); log("\n" + tab.round(3).to_string()); log(json.dumps(s, default=float))
    for split in ("ann", "train", "test"):
        df = EM.evaluate(OUT / "probs", split)
        if len(df):
            df.to_csv(OUT / "eval" / f"manual_{split}.csv", index=False)
            log(f"== hand-labelled tiles, {split}\n" + df.round(3).to_string(index=False))


log(f"== {a.cmd} {json.dumps(vars(a))}")
if a.cmd == "predict":
    for f in ("s1_all", "s2_all"):
        assert (OUT / "models" / f"{f}.joblib").exists(), f"no {f}.joblib in {OUT / 'models'}: run `final` or unpack the models-v1 release"
    (OUT / "predict").mkdir(exist_ok=True)
    parallel(delayed(job_stage2)(n, OUT / "models" / "s2_all.joblib", OUT / "models" / "s1_all.joblib", OUT / "predict" / f"{n}.npy")
             for n in [dataset.full_name(i) for i in (a.images or dataset.names("TEM"))])
    sys.exit()
if a.cmd == "logo":
    log(f"images per fold: " + "  ".join(f"{G}: {' '.join(n[-2:] for n, f in FOLD_OF.items() if f == G)}" for G in FOLDS))
    S = dict(zip(FOLD_OF, Parallel(n_jobs=a.workers, backend="loky")(delayed(samples)(n) for n in FOLD_OF)))
    # stage-1 models: LOGO (without fold G) and nested (without the held-out fold and one more), each trained once
    needed = {}                                                       # image -> stage-1 model keys whose maps it needs
    for n, G in FOLD_OF.items():
        ks = [frozenset({G})] if G in a.folds else []
        ks += [frozenset({Fo, G}) for Fo in a.folds if Fo != G]
        needed[n] = ks
    models = {e: None for ks in needed.values() for e in ks}
    for e in models:
        models[e] = stage1(set(e), S)
    del models
    jobs = [(n, [key(e) for e in ks if not p1file(key(e), n).exists()]) for n, ks in needed.items()]
    parallel(delayed(job_stage1)(n, todo) for n, todo in jobs if todo)   # stage-1 maps, images in parallel
    for Fo in a.folds:                                                # stage 2 per fold
        tr = {n: G for n, G in FOLD_OF.items() if G != Fo}
        log(f"fold {Fo}: stage 2 on {len(tr)} images, held out {' '.join(n[-2:] for n, G in FOLD_OF.items() if G == Fo)}")
        m2 = stage2(tr, S, lambda n, G, Fo=Fo: p1file(key({Fo, G}), n))
        joblib.dump(m2, OUT / "models" / f"s2_{Fo}.joblib"); del m2
    parallel(delayed(job_stage2)(n, OUT / "models" / f"s2_{G}.joblib", p1file(key({G}), n), OUT / "probs" / f"{n}.npy")
             for n, G in FOLD_OF.items() if G in a.folds)
elif a.cmd == "final":
    for n, G in FOLD_OF.items():
        assert p1file(key({G}), n).exists(), "run `logo` over all folds first (stage 2 trains on the held-out stage-1 maps)"
    S = dict(zip(FOLD_OF, Parallel(n_jobs=a.workers, backend="loky")(delayed(samples)(n) for n in FOLD_OF)))
    stage1(set(), S)
    m2 = stage2(FOLD_OF, S, lambda n, G: p1file(key({G}), n)); joblib.dump(m2, OUT / "models" / "s2_all.joblib"); del m2
    parallel(delayed(job_stage2)(n, OUT / "models" / "s2_all.joblib", OUT / "models" / "s1_all.joblib", OUT / "probs" / f"{n}.npy")
             for n in dataset.test_images())
evaluate()
