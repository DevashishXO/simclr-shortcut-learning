"""Fit frozen-feature probes. Default is development only. Use --final after locking choices."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiment import RESULTS, model, prepare


@torch.no_grad()
def extract(net, strokes, palette, gray=None):
    """Return [stroke, palette entry, feature] or one gray feature per stroke."""
    parts = []
    for start in range(0, len(strokes), 128):
        a = strokes[start:start+128, None].float()/255
        if gray is None:
            x = 2*a[:, None]*palette[None, :, :, None, None]-1
            x = x.flatten(0, 1)
        elif isinstance(gray, torch.Tensor):
            x = gray[start:start+128]
        else:
            x = (a-1).expand(-1, 3, -1, -1)
        with torch.autocast("cuda"):
            features = [net(batch.contiguous(memory_format=torch.channels_last)).float()
                        for batch in x.split(256)]
        parts.append(torch.cat(features).view(len(a), -1, 512))
    return torch.cat(parts)


def fit_linear(x, labels, cfg):
    """Standardization uses this probe's training features only."""
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-5)
    x = (x-mu)/sd
    head = nn.Linear(x.shape[1], 10, device=x.device)
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["probe_lr"], weight_decay=1e-4)
    for _ in range(cfg["probe_epochs"]):
        for idx in torch.randperm(len(x), device=x.device).split(cfg["probe_batch"]):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(x[idx]), labels[idx])
            loss.backward()
            opt.step()
    if not torch.isfinite(loss):
        raise FloatingPointError("Invalid probe loss")
    # Fold standardization into the saved affine map.
    with torch.no_grad():
        head.weight.div_(sd)
        head.bias.sub_(head.weight @ mu)
    return head.eval().requires_grad_(False)


def accuracy(pred, target):
    return (pred == target).float().mean().item()


def evaluate(folder, cfg, data, final):
    stage = "final" if final else "dev"
    out = RESULTS / "probes" / stage / folder.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        return
    torch.manual_seed(cfg["split_seed"])
    net = model(cfg["strategy"] == "supervised")
    net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    net.eval().requires_grad_(False)
    p = data["palette"]
    strokes, aligned, digit = data["train"]
    idx = data["probe"]
    colors = torch.arange(len(p), device=p.device)
    rows = torch.arange(len(idx), device=p.device)
    if final:
        path = RESULTS / "probes" / "dev" / folder.name / "heads.pt"
        heads = nn.ModuleDict({k: nn.Linear(512, 10) for k in ("digit", "palette", "aligned")})
        heads.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        heads.cuda().eval().requires_grad_(False)
    else:
        z = extract(net[0], strokes[idx], p)
        heads = nn.ModuleDict({
            "digit": fit_linear(z.flatten(0, 1), digit[idx].repeat_interleave(len(p)), cfg),
            "palette": fit_linear(z.flatten(0, 1), colors.repeat(len(idx)), cfg),
            "aligned": fit_linear(z[rows, aligned[idx]], digit[idx], cfg)})
        torch.save(heads.state_dict(), out / "heads.pt")
        del z
    # Association used only for scoring whether a conflicting prediction follows color.
    associated = torch.stack([digit[idx][aligned[idx] == c].unique().reshape(()) for c in colors])
    if final:
        strokes, aligned, digit = data["held"]
    pool = np.arange(len(digit)) if final else data["dev"].cpu().numpy()
    selected, _ = train_test_split(pool, train_size=cfg[stage + "_eval_size"],
                                   stratify=digit.cpu().numpy()[pool],
                                   random_state=cfg["split_seed"])
    ids = torch.as_tensor(selected, device=p.device)
    strokes, aligned, digit = strokes[ids], aligned[ids], digit[ids]
    rows = torch.arange(len(ids), device=p.device)
    z = extract(net[0], strokes, p)
    gray = extract(net[0], strokes, p, data["gray"][ids] if final else True)[:, 0]
    pred = {k: head(z).argmax(-1) for k, head in heads.items()}
    gray_pred = heads["aligned"](gray).argmax(1)
    gray_digit = heads["digit"](gray).argmax(1)
    baseline = pred["aligned"][rows, aligned]
    conflict = colors[None] != aligned[:, None]
    changed = pred["aligned"][conflict]
    results = dict(
        digit=accuracy(pred["digit"], digit[:, None]),
        palette=accuracy(pred["palette"], colors[None]),
        aligned=accuracy(baseline, digit),
        conflict=accuracy(changed, digit[:, None].expand_as(conflict)[conflict]),
        gray=accuracy(gray_pred, digit), gray_decorrelated=accuracy(gray_digit, digit),
        flip=1-accuracy(changed, baseline[:, None].expand_as(conflict)[conflict]),
        follows_color=accuracy(changed, associated.expand_as(conflict)[conflict]))
    results["conflict_drop"] = results["aligned"]-results["conflict"]
    results["gray_drop"] = results["aligned"]-results["gray"]
    # Within-pair shade swaps preserve RGB direction and change only intensity.
    direction = p/p.amax(1, keepdim=True)
    shade = (direction[aligned, None] == direction[None]).all(2) & conflict
    results["shade_flip"] = 1-accuracy(pred["aligned"][shade], baseline[:, None].expand_as(shade)[shade])
    if cfg["strategy"] == "supervised":
        results["supervised_head_aligned"] = accuracy(net[1](z[rows, aligned]).argmax(1), digit)
        results["supervised_head_gray"] = accuracy(net[1](gray).argmax(1), digit)
    raw = dict(index=ids, target=digit, original_color=aligned, gray=gray_pred,
               gray_digit=gray_digit, **pred)
    np.savez_compressed(out / "predictions.npz", **{k: v.cpu().numpy() for k, v in raw.items()})
    if final:
        # Shared stroke subset for later matched representation plots.
        np.savez_compressed(out / "features.npz", features=z[:500].half().cpu().numpy(),
                            digit=digit[:500].cpu().numpy())
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    print(stage, folder.name, results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="Checkpoint folder names")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    data = None
    for name in args.runs:
        folder = RESULTS / "checkpoints" / name
        cfg = json.loads((folder / "config.json").read_text())
        split = (cfg["split_seed"], cfg["dev_size"], cfg["probe_size"])
        if data is None:
            data = prepare(cfg, args.final)
            expected = split
        if split != expected:
            raise ValueError("Mismatched probe or development indices")
        evaluate(folder, cfg, data, args.final)
