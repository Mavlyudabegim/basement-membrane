"""ResNet50-encoder U-Net (torchvision ResNet50 trunk + our GroupNorm decoder blocks + a full-resolution conv skip).

Encoder weights: 'imagenet' (torchvision V1), 'cem500k' (MoCoV2), 'cem15m' (SwAV), or None (random init).
conv1 is widened to `in_ch` channels: channel 0 = image (pretrained filters; ImageNet RGB filters are summed), the other
channels (scale channel log2(px/5.5)) are zero-initialised, so at step 0 the encoder is exactly the pretrained one.
The model input stays our z-scored image (x01 = z*0.25+0.5); the conversion to each checkpoint's own normalisation happens
inside forward() and only for the encoder's image channel. The full-resolution skip sees the raw z input.
"""
import math
from pathlib import Path
import torch, torch.nn as nn, torchvision
from .model import Block

CACHE = Path.home() / ".cache" / "em_encoders"
WEIGHTS = {
    "imagenet": ("resnet50-0676ba61.pth", (0.449, 0.226)),                         # mean/std of torchvision's RGB stats, averaged
    "cem500k": ("cem500k_mocov2_resnet50_200ep.pth.tar", None),                     # norms are read from the checkpoint
    "cem15m": ("cem1.5m_swav_resnet50_200ep_balanced.pth.tar", None),
}
_REMAP = (("conv1.", "stem.0."), ("bn1.", "stem.1."), ("layer1.", "l1."), ("layer2.", "l2."), ("layer3.", "l3."), ("layer4.", "l4."))


def read_checkpoint(kind):
    """-> (state_dict with torchvision key names, (mean, std)). Trusted pickles from Zenodo/PyTorch, hence weights_only=False."""
    fn, norms = WEIGHTS[kind]
    ck = torch.load(CACHE / fn, map_location="cpu", weights_only=False)
    if kind == "imagenet":
        return ck, norms
    return ck["state_dict"], tuple(float(v) for v in ck["norms"])


class ResUNet50(nn.Module):
    multiple = 32

    def __init__(self, in_ch=2, out_ch=1, full_ch=32, encoder=None):
        super().__init__()
        r = torchvision.models.resnet50(weights=None)
        conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        self.stem = nn.Sequential(conv1, r.bn1, r.relu)                              # /2, 64 ch
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4../32: 256, 512, 1024, 2048
        self.full = Block(in_ch, full_ch)                                            # /1, not pretrained
        ch = [full_ch, 64, 256, 512, 1024, 2048]; dec = [32, 64, 128, 256, 512]
        self.up = nn.ModuleList(); self.dec = nn.ModuleList(); c = ch[-1]
        for i in range(4, -1, -1):
            self.up.append(nn.ConvTranspose2d(c, dec[i], 2, stride=2)); self.dec.append(Block(dec[i] + ch[i], dec[i])); c = dec[i]
        self.head = nn.Conv2d(c, out_ch, 1)
        mean, std = (0.5, 0.25)                                                      # identity: encoder sees z-scored input
        self.encoder_kind = encoder
        self.report = None
        if encoder:
            self.report = self.load_pretrained(encoder)
            mean, std = self.report["norms"]
        self.register_buffer("enc_mean", torch.tensor(float(mean))); self.register_buffer("enc_std", torch.tensor(float(std)))

    def encoder_modules(self):
        return nn.ModuleDict(dict(stem=self.stem, l1=self.l1, l2=self.l2, l3=self.l3, l4=self.l4))

    def load_pretrained(self, kind):
        sd, norms = read_checkpoint(kind)
        sd = dict(sd)
        fc = [k for k in sd if k.startswith("fc.")]
        for k in fc:
            del sd[k]
        w = sd["conv1.weight"]; n_in = w.shape[1]
        if n_in == 3:
            w = w.sum(1, keepdim=True)
        assert w.shape[1] == 1, w.shape
        new = torch.zeros(64, self.stem[0].in_channels, 7, 7); new[:, :1] = w; sd["conv1.weight"] = new
        sd2 = {}
        for k, v in sd.items():
            hit = [n + k[len(p):] for p, n in _REMAP if k.startswith(p)]
            assert len(hit) == 1, f"unmapped key {k}"
            sd2[hit[0]] = v
        enc = self.encoder_modules()
        res = enc.load_state_dict(sd2, strict=True)            # raises on any missing/unexpected key or shape mismatch
        return dict(kind=kind, norms=norms, n_keys=len(sd2), dropped=fc, conv1_in=n_in, missing=list(res.missing_keys),
                    unexpected=list(res.unexpected_keys))

    def forward(self, x):
        s0 = self.full(x)
        e = torch.cat([(x[:, :1] * 0.25 + 0.5 - self.enc_mean) / self.enc_std, x[:, 1:]], 1)
        s1 = self.stem(e); s2 = self.l1(self.pool(s1)); s3 = self.l2(s2); s4 = self.l3(s3); s5 = self.l4(s4)
        y = s5
        for up, dec, skip in zip(self.up, self.dec, [s4, s3, s2, s1, s0]):
            y = dec(torch.cat([up(y), skip], 1))
        return self.head(y)
