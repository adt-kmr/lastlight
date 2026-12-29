"""Larger and pretrained backbones on the swap. See PROTOCOL_ARCHITECTURES.md.

`table` joins all years, `tune` picks learning rates on 2023, `final` fits and stores 2025
predictions. Nothing here prints a 2025 metric. That is left to arch_evaluate.py.
"""

import argparse
import json
import time

import numpy as np
import timm
import torch
from torch import nn
from torch.nn import functional as F

from .data import build
from .fetch import OUT
from .geometry import AZIMUTHS, DX, HALF, RADII, STATIONS, destination, project
from .models import head

YEARS, TEST = (2021, 2022, 2023, 2025), 2025
FRAMES = ("north", "map", "sun")
PRETRAINED = {"resnet18": "resnet18.a1_in1k", "convnext_tiny": "convnext_tiny.in12k_ft_in1k",
              "dinov2_small": "vit_small_patch14_dinov2.lvd142m"}
BACKBONES = ("resnet18", "resnet18_scratch", "convnext_tiny", "dinov2_small", "polar_vit")
RATES = {b: (3e-4, 1e-3) if b in ("resnet18_scratch", "polar_vit") else (2e-5, 1e-4) for b in BACKBONES}
SIZE, REACH = 126, 192.0
OFFSETS = np.arange(0, 360, 30)
RUNS = OUT / "arch"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def affine(station):
    """Station position in its patch, and the matrix from (east, north) km to (row, column) cells."""
    _, lat, lon, _ = STATIONS[station]
    row, col = (float(v) for v in project(lat, lon))
    b = np.arange(0, 360, 15.0)
    i, j = project(*destination(lat, lon, b, 100.0))
    east, north = 100 * np.sin(np.radians(b)), 100 * np.cos(np.radians(b))
    m = np.linalg.lstsq(np.stack([east, north], 1), np.stack([i - row, j - col], 1), rcond=None)[0].T
    centre = np.array([row - round(row) + HALF, col - round(col) + HALF])
    return centre.astype("f4"), m.astype("f4")


def pixels():
    v = (torch.arange(SIZE, device=DEVICE) + 0.5) / SIZE * 2 - 1
    up, right = torch.meshgrid(-v * REACH, v * REACH, indexing="ij")
    return right, up


def render(patch, centre, matrix, top):
    """Image with bearing `top` (degrees, one per row) at the top edge, masked to a disc."""
    right, up = pixels()
    a = torch.deg2rad(top)[:, None, None]
    east = right * a.cos() + up * a.sin()
    north = -right * a.sin() + up * a.cos()
    rc = torch.einsum("bij,bjhw->bihw", matrix, torch.stack([east, north], 1)) + centre[:, :, None, None]
    grid = torch.stack([rc[:, 1], rc[:, 0]], -1) / HALF - 1
    image = F.grid_sample(patch.float() / 100, grid, align_corners=True, padding_mode="border")
    return image * (right**2 + up**2 <= REACH**2)


def sun_map(az, polar):
    """Cosine of the angle between each location's bearing and the sun, in a north-up frame."""
    if polar:
        b = torch.arange(AZIMUTHS, device=az.device) * 2 * np.pi / AZIMUTHS
        return torch.cos(b[None] - torch.deg2rad(az)[:, None])[:, None, :, None].expand(-1, 1, -1, RADII)
    right, up = pixels()
    return torch.cos(torch.atan2(right, up)[None] - torch.deg2rad(az)[:, None, None])[:, None] * (right**2 + up**2 <= REACH**2)


def spin(x, degrees):
    """Polar field with the given bearing moved to index 0, by linear interpolation."""
    pos = torch.arange(AZIMUTHS, device=x.device)[None] + degrees[:, None] / 360 * AZIMUTHS
    low, w = pos.floor().long() % AZIMUTHS, (pos - pos.floor())[:, None, :, None]
    rows = torch.arange(len(x), device=x.device)[:, None]
    get = lambda k: x[rows, :, k % AZIMUTHS].permute(0, 2, 1, 3)
    return get(low) * (1 - w) + get(low + 1) * w


class PolarViT(nn.Module):
    num_features = 192

    def __init__(self, channels):
        super().__init__()
        self.patch = nn.Conv2d(channels, 192, (3, 4), stride=(3, 4))
        self.position = nn.Parameter(torch.randn(1, 72, 192) * 0.02)
        layer = nn.TransformerEncoderLayer(192, 6, 768, 0.1, "gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, 6, nn.LayerNorm(192), enable_nested_tensor=False)

    def forward(self, x):
        return self.blocks(self.patch(x).flatten(2).transpose(1, 2) + self.position).mean(1)


class Net(nn.Module):
    def __init__(self, backbone, frame):
        super().__init__()
        self.frame, self.polar = frame, backbone == "polar_vit"
        channels = 4 if frame == "map" else 3
        if self.polar:
            self.body = PolarViT(channels)
        else:
            name = PRETRAINED.get(backbone, "resnet18.a1_in1k")
            extra = {"img_size": SIZE} if "dinov2" in name else {}
            self.body = timm.create_model(name, pretrained=backbone in PRETRAINED, num_classes=0, in_chans=channels, **extra)
        self.head = head(self.body.num_features + (0 if frame == "sun" else 4), 128)

    def forward(self, batch, offset=0.0):
        """`offset` assumes the sun is this many degrees clockwise of its true direction."""
        az = batch["az"]
        top = (az if self.frame == "sun" else torch.zeros_like(az)) + offset
        x = spin(batch["x"], top) if self.polar else render(batch["patch"], batch["centre"], batch["matrix"], top)
        x = (x - 0.2) / 0.3
        if self.frame == "map":
            x = torch.cat([x, sun_map(az, self.polar).to(x)], 1)
        z = self.body(x)
        if self.frame != "sun":
            a = torch.deg2rad(az)[:, None]
            z = torch.cat([z, a.sin(), a.cos(), (2 * a).sin(), (2 * a).cos()], 1)
        return self.head(z)[:, 0]


class Data:
    """All fields in GPU memory. Test labels are not loaded."""

    def __init__(self, images, test):
        d = np.load(OUT / "table_arch.npz")
        keep = np.ones(len(d["year"]), bool) if test else d["year"] != TEST
        self.meta = {k: d[k][keep] for k in ("year", "event", "station", "index", "az")}
        t = lambda v: torch.as_tensor(v, device=DEVICE)
        y = np.where(self.meta["year"] == TEST, np.nan, d["y"][keep])
        self.y, self.az = t(y.astype("f4")), t(self.meta["az"].astype("f4"))
        self.x = t(d["x"][keep])
        geo = [affine(s) for s in STATIONS]
        self.centre, self.matrix = (t(np.stack([g[i] for g in geo])[self.meta["station"]]) for i in (0, 1))
        self.patch = None
        if images:
            parts = np.empty((keep.sum(), 3, 2 * HALF + 1, 2 * HALF + 1), "u1")
            for s, name in enumerate(STATIONS):
                for year in np.unique(self.meta["year"]):
                    m = (self.meta["station"] == s) & (self.meta["year"] == year)
                    parts[m] = np.load(OUT / "clouds" / f"{name}-{year}.npz")["patch"][self.meta["index"][m]]
            self.patch = t(parts)

    def batch(self, rows):
        k = torch.as_tensor(rows, device=DEVICE)
        out = {n: getattr(self, n)[k] for n in ("x", "az", "centre", "matrix")}
        return out | ({"patch": self.patch[k]} if self.patch is not None else {})


def predict(net, data, rows, offset=0.0):
    net.eval()
    with torch.no_grad(), torch.autocast(DEVICE, torch.bfloat16):
        return torch.cat([net(data.batch(r), offset).float() for r in np.array_split(rows, max(1, len(rows) // 256))])


def fit(backbone, frame, event, seed, rate, data, epochs=15, patience=4, batch=64):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = data.meta
    train = np.flatnonzero((m["event"] == event) & (m["year"] <= 2022))
    valid = np.flatnonzero((m["event"] == event) & (m["year"] == 2023))
    net = Net(backbone, frame).to(DEVICE)
    optim = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.05)
    steps = len(train) // batch
    ramp = lambda i: min(1, (i + 1) / steps) * 0.5 * (1 + np.cos(np.pi * min(1, i / (steps * epochs))))
    plan = torch.optim.lr_scheduler.LambdaLR(optim, ramp)
    best, state, wait = np.inf, None, 0
    for _ in range(epochs):
        net.train()
        for rows in rng.permutation(train)[: steps * batch].reshape(steps, batch):
            with torch.autocast(DEVICE, torch.bfloat16):
                logits = net(data.batch(rows))
            loss = F.binary_cross_entropy_with_logits(logits.float(), data.y[torch.as_tensor(rows, device=DEVICE)])
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optim.step()
            plan.step()
        value = F.binary_cross_entropy_with_logits(predict(net, data, valid), data.y[torch.as_tensor(valid, device=DEVICE)]).item()
        if value < best - 1e-4:
            best, wait, state = value, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait == patience:
                break
    net.load_state_dict(state)
    return net, best


def tune(backbones):
    for b in backbones:
        path = RUNS / f"rates-{b}.json"
        if path.exists():
            continue
        data, out = Data(b != "polar_vit", False), {}
        for frame in FRAMES:
            start = time.time()
            out[frame] = {str(r): round(fit(b, frame, 1, 0, r, data)[1], 4) for r in RATES[b]}
            print(b, frame, out[frame], f"{time.time() - start:.0f}s", flush=True)
        path.write_text(json.dumps(out))


def final(backbones, seeds):
    for b in backbones:
        rates = json.loads((RUNS / f"rates-{b}.json").read_text())
        data = Data(b != "polar_vit", True)
        rows = np.flatnonzero(data.meta["year"] == TEST)
        for seed in range(seeds):
            for frame in FRAMES:
                for event in (1, 0):
                    path = RUNS / f"{b}-{frame}-{event}-{seed}.npz"
                    if path.exists():
                        continue
                    start = time.time()
                    rate = float(min(rates[frame], key=rates[frame].get))
                    net, best = fit(b, frame, event, seed, rate, data)
                    curve = torch.stack([predict(net, data, rows, float(o)) for o in OFFSETS], 1).cpu().numpy()
                    temp = path.with_suffix(".tmp.npz")
                    np.savez(temp, curve=curve, valid=best)
                    temp.replace(path)
                    print(path.name, f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("table", "tune", "final"))
    p.add_argument("--backbones", nargs="+", default=list(BACKBONES), choices=BACKBONES)
    p.add_argument("--seeds", type=int, default=3)
    a = p.parse_args()
    RUNS.mkdir(exist_ok=True)
    if a.step == "table":
        ready = all((OUT / k / f"{s}-{TEST}.npz").exists() for k in ("radiation", "clouds") for s in STATIONS)
        table, summary = build(YEARS if ready else YEARS[:-1])
        np.savez(OUT / "table_arch.npz", **table)
        print("with 2025" if ready else "development only", {k: v for k, v in summary.items() if k != "train_rates"})
    elif a.step == "tune":
        tune(a.backbones)
    else:
        final(a.backbones, a.seeds)
