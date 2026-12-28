"""One encoder, several ways to use the direction of the sun.

Fields have shape (batch, layer, azimuth, radius) with azimuth 0 at true north.
Every model maps (field, sun azimuth in degrees) to a logit. `profile` returns the logit
for all 36 assumed sun azimuths, rotated so that index 0 is the true direction.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .geometry import AZIMUTHS, RADII


def take(per_azimuth, degrees):
    """Linear interpolation of (batch, azimuth, channel) at a bearing."""
    pos = (degrees / 360 * AZIMUTHS) % AZIMUTHS
    low = pos.floor().long() % AZIMUTHS
    w = (pos - pos.floor())[:, None]
    rows = torch.arange(len(pos), device=pos.device)
    return per_azimuth[rows, low] * (1 - w) + per_azimuth[rows, (low + 1) % AZIMUTHS] * w


def turn(x, bins):
    """Rotate each field clockwise by its own number of azimuth bins."""
    index = (torch.arange(AZIMUTHS, device=x.device)[None] - bins[:, None]) % AZIMUTHS
    return x[torch.arange(len(x), device=x.device)[:, None], :, index].permute(0, 2, 1, 3)


class Encoder(nn.Module):
    """Azimuth-circular convolutions, so rotating the field only shifts the output."""

    def __init__(self, width=48, out=64):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(3, width, (3, 3), padding=(0, 1)),
                                    nn.Conv2d(width, width, (3, 3), stride=(1, 2), padding=(0, 1)),
                                    nn.Conv2d(width, width, (3, 3), stride=(1, 2), padding=(0, 1))])
        self.norms = nn.ModuleList([nn.GroupNorm(6, width) for _ in range(3)])
        self.mix = nn.Linear(width * RADII // 4, out)

    def forward(self, x):
        for conv, norm in zip(self.convs, self.norms):
            x = F.gelu(norm(conv(F.pad(x, (0, 0, 1, 1), mode="circular"))))
        return F.gelu(self.mix(x.permute(0, 2, 1, 3).flatten(2)))


def head(inputs, width=64):
    return nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Dropout(0.2), nn.Linear(width, 1))


class Base(nn.Module):
    def profile(self, x, az):
        """Placebo directions: turn the weather under a fixed sun."""
        return torch.stack([self(turn(x, torch.full((len(x),), -k, device=x.device)), az)
                            for k in range(AZIMUTHS)], 1)


class Local(Base):
    def __init__(self):
        super().__init__()
        self.head = head(6)

    def forward(self, x, az):
        return self.head(x[..., :2].mean(2).flatten(1))[:, 0]


def mirror(x, dim):
    """Reflect azimuths about north. Bearing a moves to -a."""
    return x.index_select(dim, -torch.arange(AZIMUTHS, device=x.device) % AZIMUTHS)


class Orbit(Base):
    def __init__(self, mirrored=False):
        super().__init__()
        self.encoder, self.head, self.mirrored = Encoder(), head(128), mirrored

    def forward(self, x, az):
        if self.mirrored:
            return (self.score(x) + self.score(mirror(x, 2))) / 2
        return self.score(x)

    def score(self, x):
        z = self.encoder(x)
        return self.head(torch.cat([z.mean(1), z.amax(1)], 1))[:, 0]


class North(Base):
    def __init__(self):
        super().__init__()
        self.encoder, self.head = Encoder(), head(12 * 64 + 4)

    def forward(self, x, az):
        z = self.encoder(x).unflatten(1, (12, 3)).mean(2).flatten(1)
        a = torch.deg2rad(az)[:, None]
        return self.head(torch.cat([z, a.sin(), a.cos(), (2 * a).sin(), (2 * a).cos()], 1))[:, 0]


class Sun(Base):
    """Equivariant read-out. With `centred`, subtract the mean over all directions.

    With `mirrored`, average with the reflected scene: a light path has no handedness, weather does.
    """

    def __init__(self, centred=False, mirrored=False):
        super().__init__()
        self.encoder, self.centred, self.mirrored = Encoder(), centred, mirrored
        self.direct = head(64 + 128)
        self.orbit = head(128) if centred else None

    def curve(self, x):
        if self.mirrored:
            return (self.one_curve(x) + mirror(self.one_curve(mirror(x, 2)), 1)) / 2
        return self.one_curve(x)

    def one_curve(self, x):
        z = self.encoder(x)
        pooled = torch.cat([z.mean(1), z.amax(1)], 1)
        g = self.direct(torch.cat([z, pooled[:, None].expand(-1, AZIMUTHS, -1)], 2))
        if self.centred:
            g = g - g.mean(1, keepdim=True) + self.orbit(pooled)[:, None]
        return g

    def forward(self, x, az):
        return take(self.curve(x), az)[:, 0]

    def profile(self, x, az):
        g = self.curve(x)
        return torch.stack([take(g, az + 360 / AZIMUTHS * k)[:, 0] for k in range(AZIMUTHS)], 1)


class Ray(Base):
    """Cloud cover of each layer where the slant path to a 4 degree sun crosses its height."""

    def __init__(self):
        super().__init__()
        self.height = nn.Parameter(torch.tensor([1.5, 4.5, 9.0]).log())
        self.width = nn.Parameter(torch.tensor([12.0, 24.0, 40.0]).log())
        self.weight = nn.Parameter(torch.ones(3))
        self.bias = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, az):
        km = (torch.arange(RADII, device=x.device) + 0.5) * 8
        centre = self.height.exp()[:, None] / math.tan(math.radians(4))
        w = torch.softmax(-0.5 * ((km - centre) / self.width.exp()[:, None]) ** 2, 1)
        cover = (x * w[None, :, None]).sum(-1).transpose(1, 2)
        return self.bias - (take(cover, az) * F.softplus(self.weight) * 3).sum(1)


MODELS = {
    "local": Local, "orbit": Orbit, "ray": Ray, "north": North, "north_dro": North,
    "north_aug": North, "sun": Sun, "sun_pc": Sun, "ocn_nopc": lambda: Sun(True),
    "ocn": lambda: Sun(True), "orbit_m": lambda: Orbit(True), "sun_m": lambda: Sun(False, True),
    "ocn_m": lambda: Sun(True, True),
}
PLACEBO = {"sun_pc", "ocn", "ocn_m"}


def placebo_loss(curve, az, y):
    """Negative log of p(y | true direction) over its mean across all directions."""
    sign = (2 * y - 1)[:, None]
    logp = F.logsigmoid(curve[..., 0] * sign)
    return (torch.logsumexp(logp, 1) - math.log(AZIMUTHS) - F.logsigmoid(take(curve, az)[:, 0] * sign[:, 0])).mean()
