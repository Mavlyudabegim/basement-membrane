"""Full-resolution tiled inference (cuda if available, else cpu) + a BMDetector for the pipeline."""
import math
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from .. import io as bio
from . import data as Dt
from .train import make_model, device


def models_dir():
    return bio.out_dir() / "unet" / "models"


def load_model(path, dev=None):
    dev = dev or device()
    ck = torch.load(path, map_location=dev, weights_only=False)
    m = make_model(ck["cfg"], pretrained=False).to(dev).eval(); m.load_state_dict(ck["state"])
    return m, ck["cfg"]


def _window(n):
    w = np.hanning(n + 2)[1:-1]; w = np.maximum(w, 1e-3)
    return np.outer(w, w).astype(np.float32)


@torch.no_grad()
def predict(model, cfg, img_u8, px, name=None, tile=1024, overlap=128, tta=False, dev=None):
    """img_u8: raw uint8 image (native resolution). Returns float32 HxW probability."""
    dev = dev or next(model.parameters()).device
    x = Dt.normalise(img_u8); H, W = x.shape
    chans = [x[None]]
    if cfg["scale_ch"]:
        chans.append(np.full((1, H, W), math.log2(px / Dt.PX_REF), np.float32))
    if cfg["ctx"]:
        chans.append(Dt.context_channels(name, (H, W), px).astype(np.float32))
    X = np.concatenate(chans, 0)
    mult = model.multiple
    tile = min(tile, int(math.ceil(max(H, W) / mult) * mult))
    step = tile - overlap
    ys = list(range(0, max(H - tile, 0) + 1, step)); xs = list(range(0, max(W - tile, 0) + 1, step))
    if ys[-1] + tile < H: ys.append(H - tile)
    if xs[-1] + tile < W: xs.append(W - tile)
    acc = np.zeros((H, W), np.float32); wsum = np.zeros((H, W), np.float32)
    use_amp = dev.type == "cuda"
    for y0 in ys:
        for x0 in xs:
            y0c, x0c = max(y0, 0), max(x0, 0)
            patch = X[:, y0c:y0c + tile, x0c:x0c + tile]
            h, w = patch.shape[1:]
            ph, pw = (-h) % mult, (-w) % mult
            t = torch.from_numpy(patch)[None].to(dev)
            if ph or pw:
                t = F.pad(t, (0, pw, 0, ph), mode="reflect")
            views = [(False, 0), (True, 0), (False, 1), (True, 1)] if tta else [(False, 0)]
            out = 0
            for fl, k in views:
                v = torch.rot90(t, k, (2, 3)); v = torch.flip(v, (3,)) if fl else v
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_amp):
                    o = model(v).float()
                o = torch.flip(o, (3,)) if fl else o
                out = out + torch.sigmoid(torch.rot90(o, -k, (2, 3)))
            p = (out / len(views))[0, 0, :h, :w].cpu().numpy()
            wn = _window(tile)[:h, :w]
            acc[y0c:y0c + h, x0c:x0c + w] += p * wn; wsum[y0c:y0c + h, x0c:x0c + w] += wn
    return acc / np.maximum(wsum, 1e-6)


class UNetDetector:
    """Predicts an image with the right model. For annotated TEM images it uses the leave-one-group-out model that never saw the
    image's group (if present), otherwise the all-data model (final.pt)."""

    def __init__(self, model_dir=None, loo=True, tta=False):
        self.dir = Path(model_dir) if model_dir else models_dir(); self.loo = loo; self.tta = tta; self._c = {}

    def _get(self, name):
        key = "final"
        t = name[-2:] if name and name.startswith("Os80") else None
        if self.loo and t:
            f = Dt.fold_of(t)
            if f and (self.dir / f"logo_{f}.pt").exists():
                key = f"logo_{f}"
        if key not in self._c:
            self._c[key] = load_model(self.dir / f"{key}.pt")
        return self._c[key], key

    def predict_bm_prob(self, image, px_nm, name=None):
        (m, cfg), key = self._get(name); self.last_model = "unet_" + key
        return predict(m, cfg, image, px_nm, name=name, tta=self.tta)
