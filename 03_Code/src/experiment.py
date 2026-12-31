"""Training data, controlled views and small-image contrastive encoder."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet18
from sklearn.model_selection import train_test_split
from palette import fit_levels, codes, recover

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "04_Results"


def prepare(cfg, final=False):
    archive = torch.load(ROOT / "colored_mnist_data.pt", weights_only=True, map_location="cpu")
    train = archive["train"]
    y = train["labels"].numpy()
    fit, dev = train_test_split(np.arange(len(y)), test_size=cfg["dev_size"],
                                random_state=cfg["split_seed"], stratify=y)
    probe, _ = train_test_split(fit, train_size=cfg["probe_size"],
                                random_state=cfg["split_seed"], stratify=y[fit])
    path = RESULTS / "summaries" / f"split_probe{cfg['probe_size']}.npz"
    if not path.exists():
        np.savez(path, fit=fit, dev=dev, probe=probe)
    with np.load(path) as saved:
        for k, idx in zip(("fit", "dev", "probe"), (fit, dev, probe)):
            np.testing.assert_array_equal(saved[k], idx)

    peaks = (train["images"].numpy().max((2, 3)) + 1) / 2
    bounds, cuts = fit_levels(peaks[fit])
    palette = np.unique(codes(peaks[fit], bounds, cuts), axis=0)

    def decode(item):
        x = item["images"].numpy()
        colors = codes((x.max((2, 3)) + 1) / 2, bounds, cuts)
        match = (colors[:, None] == palette).all(2)
        if not match.any(1).all():
            raise ValueError("Unknown palette entry")
        strokes = np.empty((len(x), 32, 32), dtype=np.uint8)
        for i in range(0, len(x), 512):
            sl = slice(i, i+512)
            strokes[sl], error = recover((x[sl]+1)/2, colors[sl])
            if error.max() > 1e-6:
                raise ValueError("Invalid stroke reconstruction")
        return (torch.from_numpy(strokes).cuda(), torch.from_numpy(match.argmax(1)).cuda(),
                item["labels"].cuda())

    data = dict(train=decode(train), palette=torch.from_numpy(palette).cuda(),
                fit=torch.tensor(fit, device="cuda"), dev=torch.tensor(dev, device="cuda"),
                probe=torch.tensor(probe, device="cuda"))
    if final:
        data.update(held=decode(archive["val"]), gray=archive["test"]["images"].cuda())
    return data


def encoder():
    net = resnet18(weights=None)
    net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    net.maxpool = nn.Identity()
    net.fc = nn.Identity()
    return net


def model(supervised=False):
    head = nn.Linear(512, 10) if supervised else nn.Sequential(
        nn.Linear(512, 512, bias=False), nn.BatchNorm1d(512), nn.ReLU(),
        nn.Linear(512, 128))
    return nn.Sequential(encoder(), head).to(device="cuda", memory_format=torch.channels_last)


def views(data, ids, strategy):
    strokes, colors, _ = data["train"]
    n = len(ids)
    # Inverse sampling transform. Same random draws across paired strategies.
    r = torch.rand(6, n, device="cuda")
    angle = (r[0] - .5) * (24 * torch.pi / 180)
    scale = .85 + .30*r[1]
    c, s = angle.cos()*scale, angle.sin()*scale
    theta = torch.stack([c, -s, .375*(r[2]-.5), s, c, .375*(r[3]-.5)], 1).view(n, 2, 3)
    a = strokes[ids, None].float()/255
    grid = F.affine_grid(theta, a.shape, align_corners=False)
    a = F.grid_sample(a, grid, align_corners=False)
    p = data["palette"]
    if strategy == "invariant":
        rgb = p[(r[4]*len(p)).long()]
        rgb = torch.where(r[5, :, None] < .2, .5, rgb)
    else:
        rgb = p[colors[ids]]
    return (2*a*rgb[:, :, None, None]-1).contiguous(memory_format=torch.channels_last)


def nt_xent(z, tau):
    z = F.normalize(z.float(), dim=1)
    logits = (z @ z.T) / tau
    logits.fill_diagonal_(-torch.inf)
    n = len(z)
    return F.cross_entropy(logits, (torch.arange(n, device=z.device) + n//2) % n)


def step(net, opt, scaler, data, ids, strategy, tau):
    supervised = strategy == "supervised"
    x = views(data, ids if supervised else ids.repeat(2), strategy)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.float16):
        out = net(x)
    loss = (F.cross_entropy(out.float(), data["train"][2][ids]) if supervised
            else nt_xent(out, tau))
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    return loss.detach()

