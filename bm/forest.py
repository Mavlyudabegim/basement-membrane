"""Random forest + auto-context BM detector ("forest_ac"), organizer-only or organizer + hand-labelled tiles. CLI: scripts/train_forest.py

Method (details in docs/UNET_FOREST.md)
  * per-pixel features (bm/features.py, all scales in nm per image, no resampling): core filters, dense HOG, perpendicular profile
  * stage 1: RandomForest (200 trees, min_samples_leaf 30, balanced) on organizer samples: positives = mask pixels (<= 8000 per image),
    negatives = ring (20-80 nm outside the mask, 4000) + far (> 300 nm from the mask, 4000)
  * stage 2 (auto-context): a second forest on the same features + ridge features of the stage-1 probability map
    (bm/ridges.py ridge_feature_maps). Training images use NESTED out-of-fold stage-1 maps (from a model that saw neither the
    held-out fold nor the image's own fold), so stage 2 never sees over-confident in-sample maps.
  * only eroded SAM air / RBC interiors are removed at inference (no SAM maps: nothing removed, one warning)
  * folds = leave-one-overlap-group-out over the 9 annotated images (bm/folds.py)
Variants
  organizer  organizer masks only
  manual     + hand-labelled tiles (data/manual_labels): per tile positives = skeleton px (<= 4000), negatives = notbm px (4000, half
             within 400 nm of the skeleton, half uniform). `ann` tiles go with their image's fold, `train` tiles with the fold of
             their overlap group (08 14 18 -> G1, 35 37 -> G2, 42 43 45 -> G3, 24 25 -> G4), `test` tiles are never used (asserted).
             For `ann` tiles the organizer samples inside the window are cleaned (ring/far within 25 nm of the hand skeleton dropped,
             organizer positives on hand notbm dropped).
Layout: scratch_dir/forest/<variant>/{models,p1}, scratch_dir/forest/samples; out_dir/forest/<variant>/{heldout,predict,models,eval}.
"""
import os, sys, json, time, argparse, functools, numpy as np, pandas as pd, joblib
from pathlib import Path
from scipy import ndimage as ndi
from sklearn.ensemble import RandomForestClassifier
from . import io as bio, labels, features as F, ridges as RG, sam as S
from .folds import TEM_ANN as TEM, FOLDS, TEST_IMAGES, full_name as full, fold_of, group_fold

ORG_POS, ORG_RING, ORG_FAR = 8000, 4000, 4000       # organizer samples per image (positives, ring, far)
RING_NM, FAR_NM = (20.0, 80.0), 300.0               # ring = 20-80 nm outside the mask; far = more than 300 nm from the mask
POS_CAP, NEG_N, NEAR_NM, DROP_NM = 4000, 4000, 400.0, 25.0   # hand-label tiles
SAMPLE_VER = 2
VARIANTS = ("organizer", "manual")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- sampling (organizer masks)
def organizer_regions(mask, px):
    d_out = ndi.distance_transform_edt(~mask) * px
    return dict(pos=mask, ring=(~mask) & (d_out > RING_NM[0]) & (d_out <= RING_NM[1]), far=d_out > FAR_NM)


def organizer_pixels(mask, px):
    """Flat pixel indices of the training samples of one annotated image. Same rule and seed as the original feature cache:
    default_rng(1), draws in the order pos (8000), ring (8000, only the first 4000 are used), far (4000). -> dict pos/ring/far."""
    reg = organizer_regions(mask, px); rng = np.random.default_rng(1)
    pick = lambda k, n: (lambda i: rng.choice(i, min(n, len(i)), replace=False))(np.flatnonzero(reg[k].ravel()))
    idx = {"pos": pick("pos", ORG_POS), "ring": pick("ring", 8000), "far": pick("far", ORG_FAR)}
    idx["ring"] = idx["ring"][:ORG_RING]
    return idx


def organizer_samples(t, force=False):
    """Features of the organizer samples of annotated image t: dict(X=[pos, ring, far], idx=[...], y=[1,0,0], kind=[...]). Cached."""
    f = bio.scratch_dir() / "forest" / "samples" / f"org_{t}.npz"
    if f.exists() and not force:
        z = np.load(f)
        if int(z["ver"]) == SAMPLE_VER:
            return dict(X=[z["Xpos"], z["Xring"], z["Xfar"]], idx=[z["ipos"], z["iring"], z["ifar"]], y=[1, 0, 0], kind=["pos", "ring", "far"])
    name = full(t); px = bio.pixel_size_nm(name); img = bio.load_image(name)
    idx = organizer_pixels(bio.load_mask(name), px)
    allidx = np.concatenate([idx["pos"], idx["ring"], idx["far"]]).astype(np.int64)
    X = F.extract(img, px, allidx); a, b = len(idx["pos"]), len(idx["pos"]) + len(idx["ring"])
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, Xpos=X[:a], Xring=X[a:b], Xfar=X[b:], ipos=allidx[:a], iring=allidx[a:b], ifar=allidx[b:], ver=SAMPLE_VER)
    return organizer_samples(t)


# ---------------------------------------------------------------- the detector
class Forest:
    def __init__(self, variant="organizer", n_jobs=12, n_estimators=200, stride_nm=0.0, tiles=None):
        assert variant in VARIANTS, variant
        self.variant, self.n_jobs, self.n_est, self.stride_nm = variant, n_jobs, n_estimators, stride_nm
        self.scratch = bio.scratch_dir() / "forest" / variant
        self.out = bio.out_dir() / "forest" / variant
        self.samples = bio.scratch_dir() / "forest" / "samples"
        self._tiles = tiles

    # ------------------------------------------------ folds / tiles
    @functools.cached_property
    def tiles_meta(self):
        """{tile_id: dict(split, image, t, fold, y0, x0, size, pixel_nm)} of the hand tiles used (ann + train; test tiles are NOT returned)."""
        if self.variant == "organizer":
            return {}
        out = {}
        for tid, m in labels.tiles().items():
            if m["split"] == "test":
                continue
            t = m["image"][-2:]
            fo = fold_of(m["image"]) if m["split"] == "ann" else group_fold(t)
            assert fo is not None, f"tile {tid}: image {t} is in no fold's overlap group"
            out[tid] = dict(m, t=t, fold=fo)
        if not out:
            raise SystemExit(f"variant 'manual' needs hand-label npz files in {bio.manual_labels_dir()}")
        return out

    def model_keys(self, excl):
        """Sample keys (organizer images '05' and tile ids) of every image / tile whose fold is NOT in excl. Asserts: no test tile."""
        imgs = [t for t in TEM if fold_of(t) not in excl]
        tl = [tid for tid, m in self.tiles_meta.items() if m["fold"] not in excl]
        for tid in tl:
            assert labels.load()[tid]["split"] != "test" and not tid.startswith("test_"), tid
        return imgs + tl

    def describe(self, key, excl):
        ks = self.model_keys(excl)
        return dict(model=key, excluded_folds=sorted(excl), images=[k for k in ks if k in TEM], tiles=[k for k in ks if k not in TEM])

    # ------------------------------------------------ hand-tile samples
    def tile_samples(self, tid, force=False):
        """Features of the sampled pixels of one hand tile (cached; keyed by the label files' signature)."""
        f = self.samples / "tiles" / f"{tid}.npz"; mt = labels.signature()
        if f.exists() and not force:
            z = np.load(f)
            if float(z["mtime"]) == mt and int(z["ver"]) == SAMPLE_VER:
                return z
        f.parent.mkdir(parents=True, exist_ok=True)
        m = labels.load()[tid]; name = m["image"]; px = bio.pixel_size_nm(name); img = bio.load_image(name); H, W = img.shape
        y0, x0, n = m["y0"], m["x0"], m["size"]; assert y0 + n <= H and x0 + n <= W and m["split"] != "test"
        rng = np.random.default_rng(0)
        sk, nb = m["bm_skel"], m["notbm"]
        pos = np.flatnonzero(sk.ravel()); pos = np.sort(rng.choice(pos, POS_CAP, replace=False)) if len(pos) > POS_CAP else pos
        d = ndi.distance_transform_edt(~sk) * px
        nbf = nb.ravel(); near_pool = np.flatnonzero(nbf & (d.ravel() <= NEAR_NM)); all_pool = np.flatnonzero(nbf)
        h = NEG_N // 2
        near = near_pool if len(near_pool) <= h else rng.choice(near_pool, h, replace=False)
        rest = np.setdiff1d(all_pool, near)
        nfar = min(NEG_N - len(near), len(rest)); far = rng.choice(rest, nfar, replace=False)
        neg = np.concatenate([near, far]); is_near = np.r_[np.ones(len(near), bool), np.zeros(len(far), bool)]
        to_img = lambda loc: ((loc // n) + y0) * W + (loc % n) + x0
        fp, fn = to_img(pos).astype(np.int64), to_img(neg).astype(np.int64)
        t0 = time.time(); X = F.extract(img, px, np.concatenate([fp, fn]))
        np.savez(f, Xpos=X[:len(fp)], flat_pos=fp, Xneg=X[len(fp):], flat_neg=fn, is_near=is_near, shape=np.array([H, W]), mtime=mt, ver=SAMPLE_VER,
                 counts=np.array([int(sk.sum()), len(pos), len(near_pool), len(near), len(far), len(all_pool)]), extract_s=time.time() - t0)
        return np.load(f)

    def samples_report(self):
        rows = []
        for tid, m in self.tiles_meta.items():
            c = self.tile_samples(tid)["counts"]
            rows.append(dict(tile=tid, split=m["split"], fold=m["fold"], skel_px=c[0], pos=c[1], near_pool=c[2], neg_near=c[3], neg_far=c[4], notbm_px=c[5]))
        return pd.DataFrame(rows)

    def build_res(self):
        """res (organizer samples, cleaned inside ann tiles, + hand-tile samples), info, drop report.
        idx convention = coordinate system of the stage-1 map used for the ridge extras: image-flat for organizer images AND ann tiles,
        window-local flat for train tiles."""
        res = {t: organizer_samples(t) for t in TEM}; info, drops = {}, []
        for t in TEM:
            info[t] = dict(map_id=t, fold=fold_of(t), px=bio.pixel_size_nm(full(t)), t=t, src="img")
        for tid, m in self.tiles_meta.items():
            z = self.tile_samples(tid); H, W = [int(v) for v in z["shape"]]; t = m["t"]; y0, x0, n = m["y0"], m["x0"], m["size"]; L = labels.load()[tid]
            if m["split"] == "ann":
                r = res[t]; sk, nb = L["bm_skel"], L["notbm"]; px = m["pixel_nm"]
                d = ndi.distance_transform_edt(~sk) * px; row = dict(tile=tid, image=t)
                r["X"], r["idx"] = list(r["X"]), list(r["idx"])
                for j, kd in enumerate(r["kind"]):
                    idx = r["idx"][j]; rr, cc = idx // W - y0, idx % W - x0; inw = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)
                    rc, cc2 = np.clip(rr, 0, n - 1), np.clip(cc, 0, n - 1)
                    drop = inw & ((d[rc, cc2] <= DROP_NM) if kd != "pos" else nb[rc, cc2])
                    row[f"in_window_{kd}"] = int(inw.sum()); row[f"dropped_{kd}"] = int(drop.sum())
                    keep = ~drop; r["X"][j], r["idx"][j] = r["X"][j][keep], r["idx"][j][keep]
                drops.append(row); idx_pos, idx_neg = z["flat_pos"], z["flat_neg"]
                info[tid] = dict(map_id=t, fold=m["fold"], px=m["pixel_nm"], t=t, src="ann_tile")
            else:
                loc = lambda fl: (fl // W - y0) * n + (fl % W - x0)
                idx_pos, idx_neg = loc(z["flat_pos"]), loc(z["flat_neg"])
                info[tid] = dict(map_id=tid, fold=m["fold"], px=m["pixel_nm"], t=t, src="train_tile")
            res[tid] = dict(X=[z["Xpos"], z["Xneg"]], idx=[idx_pos, idx_neg], y=[1, 0], kind=["man_pos", "man_neg"])
        return res, info, pd.DataFrame(drops)

    @staticmethod
    def stack(res, keys, extra=None):
        X, y, kind, nm_, idx = [], [], [], [], []
        for k in keys:
            r = res[k]
            for A, i, l, kd in zip(r["X"], r["idx"], r["y"], r["kind"]):
                X.append(A if extra is None else np.hstack([A, extra[k][i]])); y += [l] * len(A); kind += [kd] * len(A); nm_ += [k] * len(A); idx.append(i)
        return np.vstack(X), np.array(y), np.array(kind), np.array(nm_), np.concatenate(idx)

    # ------------------------------------------------ grid / prediction helpers
    def grid(self, shape, px, keep):
        H, W = shape; k = max(1, int(round(self.stride_nm / px)))
        gd = ndi.binary_dilation(keep, iterations=k) if k > 1 else keep
        ys, xs = np.mgrid[0:H:k, 0:W:k]; sel = gd[ys, xs]
        return k, ys.shape, sel, (ys[sel] * W + xs[sel]).astype(np.int64)

    @staticmethod
    def to_full(vals, k, gshape, sel, shape):
        small = np.zeros(gshape, np.float32); small[sel] = vals
        if k == 1:
            return small
        H, W = shape; yy, xx = np.mgrid[0:H, 0:W]
        return ndi.map_coordinates(small, [yy / k, xx / k], order=1, mode="nearest").astype(np.float32)

    @staticmethod
    def predict_chunks(model, X):
        return np.concatenate([model.predict_proba(X[i:i + 400000])[:, 1] for i in range(0, len(X), 400000)])

    def fit_rf(self, X, y, n_estimators=None):
        return RandomForestClassifier(n_estimators=n_estimators or self.n_est, max_depth=None, min_samples_leaf=30, max_features="sqrt",
                                      n_jobs=self.n_jobs, class_weight="balanced", random_state=0).fit(X, y)

    def removal(self, name, shape, px):
        return S.removal_mask(S.load_context(name, shape, px))

    # ------------------------------------------------ models
    def mpath(self, key):
        if key in ("stage1_all", "stage2_all"):
            return self.out / "models" / f"{key}.joblib"
        return self.scratch / "models" / f"{key}.joblib"

    def train_model(self, res, key, excl, extra=None):
        f = self.mpath(key)
        if f.exists():
            return joblib.load(f)
        ks = self.model_keys(excl); d = self.describe(key, excl); t = time.time()
        X, y, kind, *_ = self.stack(res, ks, extra); m = self.fit_rf(X, y); f.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(m, f, compress=3 if key.endswith("_all") else 0)
        d.update(n_rows=int(len(y)), n_pos=int(y.sum()), kinds={k: int((kind == k).sum()) for k in np.unique(kind)}, seconds=round(time.time() - t, 1), n_estimators=m.n_estimators)
        log("trained", key, "rows", len(y), "images", d["images"], "tiles", len(d["tiles"]), f"{d['seconds']}s")
        f.with_suffix(".json").write_text(json.dumps(d, indent=1)); return m

    # ------------------------------------------------ stage 1
    def p1file(self, key, mid):
        return self.scratch / "p1" / f"p1_{key}_{mid}.npy"

    def load_p1(self, key, mid):
        return np.load(self.p1file(key, mid)).astype(np.float32)

    @staticmethod
    def stage1_keys(G, folds):
        return (["LOGO_" + G] if G in folds else []) + [f"IN_{Fo}_{G}" for Fo in folds if Fo != G]

    def stage1_models(self, res, folds):
        for Fo in folds:
            self.train_model(res, f"LOGO_{Fo}", {Fo})
            for G in FOLDS:
                if G != Fo:
                    self.train_model(res, f"IN_{Fo}_{G}", {Fo, G})

    def stage1_maps_for(self, mid, keys, t, window=None):
        """Stage-1 maps of image/tile `mid` for model keys (features computed once). window=(y0,x0,n) -> only that window (train tiles)."""
        name = full(t); px = bio.pixel_size_nm(name); img = bio.load_image(name); H, W = img.shape
        rem = self.removal(name, img.shape, px)
        if window is None:
            k, gshape, sel, flat = self.grid(img.shape, px, ~rem); shape = img.shape; flat_img = flat
        else:
            y0, x0, n = window; rem = rem[y0:y0 + n, x0:x0 + n]; shape = (n, n)
            k, gshape, sel, flat = self.grid(shape, px, ~rem); flat_img = (flat // n + y0) * W + (flat % n + x0)
        t0 = time.time(); X = F.extract(img, px, flat_img); t_ext = time.time() - t0; t0 = time.time(); out = {}
        for key in keys:
            m = joblib.load(self.mpath(key)); m.n_jobs = self.n_jobs
            out[key] = (self.to_full(self.predict_chunks(m, X), k, gshape, sel, shape) * ~rem).astype(np.float32)
        return out, rem, t_ext, time.time() - t0

    def stage1_images(self, folds):
        jobs = [(t, None) for t in TEM] + [(tid, m) for tid, m in self.tiles_meta.items() if m["split"] == "train"]; t00 = time.time()
        for mid, m in jobs:
            t = mid if m is None else m["t"]; G = fold_of(mid) if m is None else m["fold"]
            keys = self.stage1_keys(G, folds)
            if not keys or all(self.p1file(k, mid).exists() for k in keys):
                continue
            win = None if m is None else (m["y0"], m["x0"], m["size"])
            maps, rem, te, tp = self.stage1_maps_for(mid, keys, t, win); self.p1file(keys[0], mid).parent.mkdir(parents=True, exist_ok=True)
            for k, v in maps.items():
                np.save(self.p1file(k, mid), v.astype(np.float16))
            np.save(self.scratch / "p1" / f"rem_{mid}.npy", rem)
            log(f"stage1 {mid} fold {G} keys {len(keys)} extract {te:.1f}s predict {tp:.1f}s; elapsed {time.time() - t00:.0f}s")

    def cmd_stage1(self, folds):
        res, info, _ = self.build_res(); t = time.time(); self.stage1_models(res, folds); log(f"stage-1 models {time.time() - t:.0f}s")
        t = time.time(); self.stage1_images(folds); log(f"stage-1 maps {time.time() - t:.0f}s")

    # ------------------------------------------------ stage 2 (auto-context)
    def build_extra(self, ks, info, map_key):
        """extras[key] = ridge features (N, nfeat) of the stage-1 map named map_key(fold) of the key's image / tile window."""
        cache, ex = {}, {}
        for k in ks:
            i = info[k]; ck = (i["map_id"], map_key(i["fold"]))
            if ck not in cache:
                cache[ck] = RG.ridge_feature_maps(self.load_p1(ck[1], ck[0]), i["px"]).reshape(len(RG.RFEAT), -1).T
            ex[k] = cache[ck]
        return ex

    def p2_from_p1(self, img, px, rem, m1, m2, p1=None):
        k, gshape, sel, flat = self.grid(img.shape, px, ~rem); X = F.extract(img, px, flat)
        if p1 is None:
            p1 = self.to_full(self.predict_chunks(m1, X), k, gshape, sel, img.shape) * ~rem
        Xg = np.hstack([X, RG.ridge_feature_maps(p1.astype(np.float32), px).reshape(len(RG.RFEAT), -1).T[flat]])
        return self.to_full(self.predict_chunks(m2, Xg), k, gshape, sel, img.shape) * ~rem

    def cmd_stage2(self, folds):
        res, info, _ = self.build_res(); (self.out / "heldout").mkdir(parents=True, exist_ok=True); t00 = time.time()
        for Fo in folds:
            todo = [t for t in FOLDS[Fo] if not (self.out / "heldout" / f"{full(t)}.npy").exists()]
            if not todo:
                continue
            for k in self.model_keys({Fo}):                       # stage-2 needs the nested maps of stage 1
                assert self.p1file(f"IN_{Fo}_{info[k]['fold']}", info[k]["map_id"]).exists(), f"run `stage1` first (missing map for {k})"
            ks = self.model_keys({Fo}); t = time.time(); ex = self.build_extra(ks, info, lambda G, Fo=Fo: f"IN_{Fo}_{G}"); log(f"stage2 fold {Fo}: ridge extras {time.time() - t:.0f}s")
            m = self.train_model(res, f"S2_{Fo}", {Fo}, ex); m.n_jobs = self.n_jobs; del ex
            log("fold", Fo, "ridge-feature importance", dict(zip(RG.RFEAT, m.feature_importances_[-len(RG.RFEAT):].round(3).tolist())))
            for t in todo:
                name = full(t); px = bio.pixel_size_nm(name); img = bio.load_image(name)
                rem = self.removal(name, img.shape, px); t0 = time.time()
                p2 = self.p2_from_p1(img, px, rem, None, m, p1=self.load_p1("LOGO_" + Fo, t) * ~rem)
                np.save(self.out / "heldout" / f"{name}.npy", p2.astype(np.float16)); log(f"heldout {name} {time.time() - t0:.0f}s (total {time.time() - t00:.0f}s)")

    # ------------------------------------------------ all-data models and prediction of any image
    def cmd_final(self):
        res, info, _ = self.build_res(); t = time.time()
        for G in FOLDS:
            for mid in [t_ for t_ in TEM if fold_of(t_) == G]:
                assert self.p1file("LOGO_" + G, mid).exists(), "run `stage1` with all folds first"
        self.train_model(res, "stage1_all", set())
        ks = self.model_keys(set()); ex = self.build_extra(ks, info, lambda G: "LOGO_" + G)
        self.train_model(res, "stage2_all", set(), ex); log(f"final models {time.time() - t:.0f}s")

    def cmd_predict(self, images, out=None, models=None):
        """Maps for any images with the all-data models (stage1_all -> ridge features -> stage2_all). NOTE: annotated images (and the
        images of train tiles in the manual variant) are partly in-sample; use `heldout/` for the annotated ones."""
        md = Path(models) if models else self.out / "models"
        m1 = joblib.load(md / "stage1_all.joblib"); m2 = joblib.load(md / "stage2_all.joblib"); m1.n_jobs = m2.n_jobs = self.n_jobs
        out = Path(out) if out else self.out / "predict"; out.mkdir(parents=True, exist_ok=True)
        for t in images:
            name = full(t); f = out / f"{name}.npy"
            if f.exists():
                continue
            t0 = time.time(); px = bio.pixel_size_nm(name); img = bio.load_image(name); rem = self.removal(name, img.shape, px)
            np.save(f, self.p2_from_p1(img, px, rem, m1, m2).astype(np.float16)); log(f"predict {name} {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- evaluation (any folder of <name>.npy maps)
def _md(df, floatfmt=3):
    cols = list(df.columns); f = lambda v: f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)])


def evaluate(probs, out, label=None, splits=("ann", "test")):
    """Hand-label tile metrics (per split, where maps exist) + organizer-mask centreline evaluation of a folder of maps.
    Organizer-mask numbers are only meaningful for HELD-OUT maps of the 9 annotated images (the `heldout` folder)."""
    from .unet import eval_manual as EM, evaluate as UE
    probs, out = Path(probs), Path(out); out.mkdir(parents=True, exist_ok=True); label = label or probs.parent.name
    md = [f"# {label}: evaluation of {probs.name}", ""]
    if labels.load():
        for split in splits:
            df = EM.evaluate(probs, split)
            if not len(df):
                continue
            df.to_csv(out / f"manual_{split}_tiles.csv", index=False); print(df.round(3).to_string(index=False), flush=True)
            md += [f"## Hand-label tiles, split={split}", "", _md(df), ""]
    if any((probs / f"{full(t)}.npy").exists() for t in TEM):
        tab, s = UE.summarise(probs, label, out_dir=out / "organizer")
        rows = [{k: (str(tuple(round(float(x), 3) for x in v)) if isinstance(v, tuple) else v) for k, v in sc.items()}
                for sc in ({k: v for k, v in s.items() if k not in ("budget2", "budget1")}, s["budget2"], s["budget1"])]
        sm = pd.DataFrame(rows); sm.to_csv(out / "organizer_summary.csv", index=False); tab.to_csv(out / "organizer_per_image_f1.csv", index=False)
        md += ["## Organizer-mask evaluation (partial labels, LOGO), summary", "", _md(sm), "", "## per image (criterion f1)", "", _md(tab), ""]
    (out / "RESULTS.md").write_text("\n".join(md), encoding="utf-8"); log("wrote", out / "RESULTS.md")


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["samples", "stage1", "stage2", "final", "predict", "evaluate", "all"],
                    help="samples: build/cache training samples; stage1: LOGO + nested models and maps; stage2: auto-context models and "
                         "held-out maps; final: all-data models; predict: maps for any images; evaluate: metrics for a folder of maps; "
                         "all: samples, stage1, stage2, final, evaluate")
    ap.add_argument("--variant", default="organizer", choices=VARIANTS)
    ap.add_argument("--folds", nargs="*", default=list(FOLDS), help="subset of G1..G5 (stage1/stage2)")
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--stride-nm", type=float, default=0.0, help="prediction grid in nm (0 = every pixel, the default; 12 = fast, interpolated)")
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--images", nargs="*", default=None, help="predict: image numbers, e.g. 23 26")
    ap.add_argument("--all", action="store_true", help="predict: every TEM image that is not one of the 9 annotated images")
    ap.add_argument("--models", default=None, help="predict: folder with stage1_all.joblib and stage2_all.joblib (default out_dir/forest/<variant>/models)")
    ap.add_argument("--probs", default=None, help="evaluate: folder of <name>.npy maps (default out_dir/forest/<variant>/heldout)")
    ap.add_argument("--out", default=None, help="predict / evaluate output folder")
    a = ap.parse_args(argv)
    bio.setup_logging()
    for f in a.folds:
        assert f in FOLDS, f
    fo = Forest(a.variant, a.n_jobs, a.n_estimators, a.stride_nm); t0 = time.time(); c = a.cmd
    if c in ("samples", "all"):
        rep = fo.samples_report(); res, info, dr = fo.build_res(); (fo.out / "eval").mkdir(parents=True, exist_ok=True)
        rep.to_csv(fo.out / "eval" / "samples_tiles.csv", index=False); dr.to_csv(fo.out / "eval" / "samples_organizer_dropped.csv", index=False)
        print(rep.to_string()); print(dr.to_string())
        print("organizer samples per image:", {t: [len(i) for i in res[t]["idx"]] for t in TEM}); log(f"samples {time.time() - t0:.0f}s")
    if c in ("stage1", "all"):
        fo.cmd_stage1(a.folds)
    if c in ("stage2", "all"):
        fo.cmd_stage2(a.folds)
    if c == "final" or (c == "all" and set(a.folds) == set(FOLDS)):    # all-data models need the stage-1 maps of every fold
        fo.cmd_final()
    if c == "predict":
        imgs = [i if not i.isdigit() else "%02d" % int(i) for i in (a.images or [])]
        if a.all:
            imgs += [s.name[-2:] for s in bio.list_samples() if s.name[-2:] not in TEM]
        assert imgs, "predict needs --images or --all"
        fo.cmd_predict(imgs, a.out, a.models)
    if c in ("evaluate", "all"):
        probs = Path(a.probs) if a.probs else fo.out / "heldout"
        evaluate(probs, Path(a.out) if (a.out and c == "evaluate") else fo.out / "eval", label=f"forest_ac_{a.variant}")
    log(f"{c} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
