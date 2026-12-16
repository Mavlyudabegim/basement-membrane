"""Compact residual U-Net (GroupNorm, batch-size independent; fully convolutional so it runs on any image size)."""
import torch, torch.nn as nn, torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False); self.n1 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False); self.n2 = nn.GroupNorm(8, cout)
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.silu(h + self.skip(x))


class UNet(nn.Module):
    """depth=5 levels -> downsampling 16x; receptive field ~ 300 px (1 um at 3.4 nm/px, 4.7 um at 15.6 nm/px)."""
    def __init__(self, in_ch=1, base=32, depth=5, out_ch=1):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth)]
        self.down = nn.ModuleList(); c = in_ch
        for co in ch:
            self.down.append(Block(c, co)); c = co
        self.up = nn.ModuleList(); self.upconv = nn.ModuleList()
        for co in reversed(ch[:-1]):
            self.upconv.append(nn.ConvTranspose2d(c, co, 2, stride=2)); self.up.append(Block(2 * co, co)); c = co
        self.head = nn.Conv2d(c, out_ch, 1)
        self.multiple = 2 ** (depth - 1)

    def forward(self, x):
        skips = []
        for i, b in enumerate(self.down):
            x = b(x)
            if i < len(self.down) - 1:
                skips.append(x); x = F.max_pool2d(x, 2)
        for uc, b in zip(self.upconv, self.up):
            x = uc(x); x = b(torch.cat([x, skips.pop()], 1))
        return self.head(x)
