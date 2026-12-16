"""Training loop: native-resolution patches, GPU augmentation, partial-label loss.

Config keys (defaults in DEFAULT):
  target     'soft' (centreline-distance regression target) | 'hard' (eroded stroke core = 1)
  scale_ch   add a constant input channel log2(px_nm / 5.5) (explicit scale awareness without resampling)
  ctx        add the 7 SAM context channels
  scale_aug  probability of a random zoom (training only; inference is always at native resolution)
  w_ring, w_safe, w_far : weights of the negative terms (each term is a mean over its pixels)
  w_skel     weight of the skeleton-recall term 1 - sum(p*skel)/sum(skel)
  manual     use the hand-painted tiles (data/manual_labels): ann tiles merged into their image, train tiles as extra 1024 images
             sampled with total probability man_tiles_frac; MAN_NEG term weight w_man
"""
import time, json, math
import numpy as np, torch, torch.nn.functional as F
from . import data as Dt
from .model import UNet

DEFAULT = dict(target="soft", scale_ch=True, ctx=False, scale_aug=0.0, scale_range=(0.7, 3.0), w_ring=1.0, w_safe=0.5,
               w_far=0.1, w_skel=0.0, iters=3000, batch=8, patch=512, lr=2e-3, base=32, depth=5, seed=0, pos_frac=0.6,
               encoder="scratch", enc_lr_mult=0.1,
               manual=False, w_man=1.0, man_tiles_frac=0.3)   # encoder: scratch | imagenet | cem500k | cem15m (ResNet50 U-Net, bm/unet/model_resnet.py)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def in_channels(cfg):
    return 1 + int(cfg["scale_ch"]) + (Dt.N_CTX if cfg["ctx"] else 0)


def make_model(cfg, pretrained=True):
    enc = cfg.get("encoder", "scratch")              # old checkpoints have no 'encoder' key -> from-scratch UNet
    if enc == "scratch":
        return UNet(in_channels(cfg), cfg["base"], cfg["depth"])
    from .model_resnet import ResUNet50
    return ResUNet50(in_channels(cfg), encoder=enc if pretrained else None)


def param_groups(model, cfg):
    """From-scratch: one group. ResNet encoder: trunk at enc_lr_mult x base lr, decoder / full-res block / head at base lr."""
    if cfg.get("encoder", "scratch") == "scratch":
        return [dict(params=list(model.parameters()), lr=cfg["lr"])]
    enc = list(model.encoder_modules().parameters()); ids = {id(p) for p in enc}
    rest = [p for p in model.parameters() if id(p) not in ids]
    return [dict(params=enc, lr=cfg["lr"] * cfg["enc_lr_mult"]), dict(params=rest, lr=cfg["lr"])]


class Sampler:
    """Draws crops from the images, which are held as tensors on the training device (GPU-resident: no CPU data loading,
    so training speed does not depend on CPU load). Positive-centred with prob pos_frac."""
    KEYS = ("img", "soft", "hard", "cat", "hard_cat", "skel", "ctx")

    def __init__(self, names, cfg, rng, dev=torch.device("cpu"), tiles=()):
        """tiles: allowed manual tile ids (only used when cfg['manual'])."""
        self.cfg = cfg; self.rng = rng; man = bool(cfg.get("manual")) and len(tiles) > 0
        T = Dt.load_tiles() if man else {}
        raw = [Dt.build_with_manual(n, tiles, T) if man else Dt.build(n) for n in names]
        tt = [Dt.build_tile(k, cfg["ctx"]) for k in tiles if man and T[k]["split"] == "train"]
        n_img = len(raw); raw = raw + tt
        self.pos_idx = [np.flatnonzero(d["cat"].ravel() == Dt.POS) for d in raw]
        self.d = [dict({k: torch.from_numpy(np.ascontiguousarray(d[k])).to(dev) for k in self.KEYS
                        if k != "ctx" or cfg["ctx"]}, px=float(d["px"])) for d in raw]
        # sample images proportional to sqrt(#positive pixels) so one big mask does not dominate
        w = np.sqrt([len(p) for p in self.pos_idx]).astype(float)
        if tt:                                                 # train tiles share man_tiles_frac, annotated images the rest
            f = cfg["man_tiles_frac"]; w[:n_img] *= (1 - f) / w[:n_img].sum(); w[n_img:] *= f / w[n_img:].sum()
        self.p_img = w / w.sum()

    def crop(self, size):
        cfg, rng = self.cfg, self.rng
        i = rng.choice(len(self.d), p=self.p_img); d = self.d[i]; H, W = d["img"].shape
        size = min(size, H, W)
        if rng.random() < cfg["pos_frac"]:
            k = self.pos_idx[i][rng.integers(len(self.pos_idx[i]))]; cy, cx = divmod(k, W)
            cy += rng.integers(-size // 3, size // 3 + 1); cx += rng.integers(-size // 3, size // 3 + 1)
        else:
            cy, cx = rng.integers(H), rng.integers(W)
        y0 = int(np.clip(cy - size // 2, 0, H - size)); x0 = int(np.clip(cx - size // 2, 0, W - size))
        sl = (slice(y0, y0 + size), slice(x0, x0 + size))
        tkey, ckey = ("soft", "cat") if cfg["target"] == "soft" else ("hard", "hard_cat")
        out = dict(img=d["img"][sl].float(), tgt=d[tkey][sl].float(), cat=d[ckey][sl].float(),
                   skel=d["skel"][sl].float(), px=d["px"])
        if cfg["ctx"]:
            out["ctx"] = d["ctx"][:, sl[0], sl[1]].float()
        return out


def batch_tensors(sampler, cfg, dev, rng):
    P = cfg["patch"]; xs, ts, cs, ss = [], [], [], []
    for _ in range(cfg["batch"]):
        s = 1.0
        if cfg["scale_aug"] > 0 and rng.random() < cfg["scale_aug"]:
            lo, hi = cfg["scale_range"]; s = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        c = sampler.crop(int(round(P * s)))
        img, tgt, cat, sk = (c[k][None, None] for k in ("img", "tgt", "cat", "skel"))
        ctx = c["ctx"][None] if cfg["ctx"] else None
        eff = c["px"] * img.shape[-1] / P                      # effective pixel size after resizing to P
        if img.shape[-1] != P:
            img = F.interpolate(img, size=(P, P), mode="area" if img.shape[-1] > P else "bilinear")
            tgt = F.interpolate(tgt, size=(P, P), mode="bilinear")
            cat = F.interpolate(cat, size=(P, P), mode="nearest")
            sk = (F.adaptive_max_pool2d(sk, (P, P)) if sk.shape[-1] > P else F.interpolate(sk, size=(P, P), mode="nearest"))
            if ctx is not None:
                ctx = F.interpolate(ctx, size=(P, P), mode="bilinear")
        chans = [img]
        if cfg["scale_ch"]:
            chans.append(torch.full_like(img, math.log2(eff / Dt.PX_REF)))
        if ctx is not None:
            chans.append(ctx)
        xs.append(torch.cat(chans, 1)); ts.append(tgt); cs.append(cat); ss.append(sk)
    x, t, c, s = (torch.cat(v).to(dev, non_blocking=True) for v in (xs, ts, cs, ss))
    return augment(x, t, c, s, rng)


def augment(x, t, c, s, rng):
    """Flips / 90-degree rotations (all maps), intensity aug on channel 0 only: contrast, brightness, gamma, blur, noise."""
    k = int(rng.integers(4)); fl = rng.random() < 0.5
    def geo(a):
        a = torch.rot90(a, k, (2, 3))
        return torch.flip(a, (3,)) if fl else a
    x, t, c, s = geo(x), geo(t), geo(c), geo(s)
    B = x.shape[0]; dev = x.device
    im = x[:, :1]
    # gamma on the [0,1] scale, then contrast/brightness
    g = torch.exp(torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.4, 0.4))
    u = ((im * 0.25 + 0.5).clamp(0, 1)) ** g
    im = (u - 0.5) / 0.25
    im = im * torch.empty(B, 1, 1, 1, device=dev).uniform_(0.7, 1.3) + torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.3, 0.3)
    if rng.random() < 0.3:                        # mild blur, sigma 0.5-1.2 px
        sig = float(rng.uniform(0.5, 1.2)); r = 3; xx = torch.arange(-r, r + 1, device=dev, dtype=im.dtype)
        kk = torch.exp(-xx ** 2 / (2 * sig ** 2)); kk = kk / kk.sum()
        im = F.conv2d(F.pad(im, (r, r, 0, 0), mode="reflect"), kk.view(1, 1, 1, -1))
        im = F.conv2d(F.pad(im, (0, 0, r, r), mode="reflect"), kk.view(1, 1, -1, 1))
    if rng.random() < 0.5:
        im = im + torch.randn_like(im) * float(rng.uniform(0.02, 0.15))
    x = torch.cat([im, x[:, 1:]], 1)
    return x, t, c, s


def loss_fn(logit, t, c, s, cfg):
    bce = F.binary_cross_entropy_with_logits(logit.float(), t, reduction="none")
    terms = {}
    def mean_on(code):
        m = c == code; n = m.sum()
        return (bce * m).sum() / n if n > 0 else bce.sum() * 0
    terms["pos"] = mean_on(Dt.POS)
    terms["ring"] = cfg["w_ring"] * mean_on(Dt.RING)
    terms["safe"] = cfg["w_safe"] * mean_on(Dt.SAFE)
    terms["far"] = cfg["w_far"] * mean_on(Dt.FAR)
    if cfg.get("manual"):
        terms["man"] = cfg["w_man"] * mean_on(Dt.MAN_NEG)
    if cfg["w_skel"] > 0:
        p = torch.sigmoid(logit.float()); n = s.sum()
        terms["skel"] = cfg["w_skel"] * ((1 - (p * s).sum() / n) if n > 0 else p.sum() * 0)
    return sum(terms.values()), terms


def train(train_names, cfg, out_path, log=print, tiles=None):
    cfg = {**DEFAULT, **cfg}
    dev = device(); torch.manual_seed(cfg["seed"]); rng = np.random.default_rng(cfg["seed"])
    if cfg["manual"] and tiles is None:                  # leakage rule: no tile from the overlap group of a held-out image
        tiles = Dt.manual_tiles_for([t for t in Dt.TEM_ANN if t not in train_names])
    if cfg["manual"]:
        log(f"  manual tiles ({len(tiles)}): {' '.join(tiles)}")
    sampler = Sampler([Dt.full_name(n) for n in train_names], cfg, rng, dev, tiles or ())
    model = make_model(cfg).to(dev)
    if getattr(model, "report", None):
        log("  pretrained encoder: " + json.dumps(model.report))
    groups = param_groups(model, cfg)
    opt = torch.optim.AdamW(groups, lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=cfg["iters"], pct_start=0.1)
    use_amp = dev.type == "cuda"
    t0 = time.time(); run = {}
    for it in range(cfg["iters"]):
        x, t, c, s = batch_tensors(sampler, cfg, dev, rng)
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
            logit = model(x)
        loss, terms = loss_fn(logit, t, c, s, cfg)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        for k, v in terms.items():
            v = float(v.detach()); run[k] = 0.98 * run.get(k, v) + 0.02 * v
        if (it + 1) % 250 == 0 or it == 0:
            log(f"  it {it + 1}/{cfg['iters']} " + " ".join(f"{k} {v:.4f}" for k, v in run.items()) + f"  ({time.time() - t0:.0f}s)")
    log(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB" if dev.type == "cuda" else "")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "cfg": cfg, "train": list(train_names)}, out_path)
    return model
