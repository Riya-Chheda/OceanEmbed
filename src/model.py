import torch, torch.nn as nn, torch.nn.functional as F


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(),
        nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())


class OceanEmbed(nn.Module):
    """Encoder -> embedding z (latent channels per grid cell) -> decoder -> temperature anomaly at each depth."""

    def __init__(self, in_ch=7, n_depths=15, base=32, latent=128):
        super().__init__()
        self.e1 = block(in_ch, base)
        self.e2 = block(base, base * 2)
        self.e3 = block(base * 2, base * 4)
        self.emb = block(base * 4, latent)                # the embedding
        self.d3 = block(latent + base * 4, base * 4)
        self.d2 = block(base * 4 + base * 2, base * 2)
        self.d1 = block(base * 2 + base, base)
        self.head = nn.Conv2d(base, n_depths, 1)

    @staticmethod
    def up(x):
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, x):
        H, W = x.shape[-2:]
        x = F.pad(x, (0, (-W) % 8, 0, (-H) % 8))          # make size divisible by 8
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        z = self.emb(F.max_pool2d(c, 2))                  # embedding
        d = self.d3(torch.cat([self.up(z), c], 1))
        d = self.d2(torch.cat([self.up(d), b], 1))
        d = self.d1(torch.cat([self.up(d), a], 1))
        out = self.head(d)[..., :H, :W]
        return out, z