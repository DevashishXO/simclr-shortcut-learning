"""One sequential queue. Re-run with the same config to resume at an epoch boundary."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
from datetime import datetime
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiment import ROOT, RESULTS, prepare, model, step


def log(folder, *, display=None, **event):
    event["time"] = datetime.now().astimezone().isoformat()
    if display:
        print(event["time"][11:19], display, flush=True)
    else:
        print(folder.name, event, flush=True)
    with (folder / "history.jsonl").open("a") as f:
        print(json.dumps(event), file=f)


def save(obj, path):
    temp = path.with_suffix(".partial")
    torch.save(obj, temp)
    temp.replace(path)


def pilot_state(run, settings, steps):
    """Check the full epoch-one state against the model scored on development."""
    base = RESULTS / "checkpoints"
    pilot = base / f"e1_{run}"
    source = pilot if (pilot / "resume.pt").exists() else base / run
    old = json.loads((source / "config.json").read_text())
    for key in ("seed", "split_seed", "dev_size", "strategy", "tau", "batch", "lr", "weight_decay"):
        if old[key] != settings[key]:
            raise ValueError(f"{run}: incompatible {key}")
    state = torch.load(source / "resume.pt", map_location="cpu", weights_only=True)
    if state["epoch"] != 1 or state["optimizer"]["param_groups"][0]["lr"] != settings["lr"]:
        raise ValueError(f"{run}: expected end of epoch-one warmup")
    history = [json.loads(line) for line in (pilot / "history.jsonl").read_text().splitlines()]
    last = next(row for row in history if row.get("epoch") == 1 and row.get("step") == steps)
    if int(next(iter(state["optimizer"]["state"].values()))["step"]) != last["updates"]:
        raise ValueError(f"{run}: optimizer update count mismatch")
    weights = torch.load(pilot / "model.pt", map_location="cpu", weights_only=True)
    if any(not torch.equal(value, state["model"][key]) for key, value in weights.items()):
        raise ValueError(f"{run}: checkpoint differs from evaluated pilot")
    return state


def train(cfg, data, strategy, tau, *, from_pilot=False, deadline=None, progress=None):
    run = f"s{cfg['seed']}_{strategy}" + (f"_t{tau}" if tau else "")
    folder = RESULTS / "checkpoints" / f"e{cfg['epochs']}_{run}"
    folder.mkdir(exist_ok=True, parents=True)
    settings = dict(cfg, strategy=strategy, tau=tau)
    config = folder / "config.json"
    if config.exists() and json.loads(config.read_text()) != settings:
        raise ValueError(f"Changed configuration for {run}. Use a new run name.")
    config.write_text(json.dumps(settings, indent=2))
    final = folder / "model.pt"
    if final.exists():
        return
    torch.manual_seed(cfg["seed"])
    net = model(strategy == "supervised")
    if strategy == "random":
        save(net.state_dict(), final)
        log(folder, event="random initialization saved")
        return
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    resume = folder / "resume.pt"
    start_epoch = 0
    if resume.exists() or from_pilot:
        if resume.exists():
            state = torch.load(resume, map_location="cpu", weights_only=True)
        else:
            state = pilot_state(run, settings, len(data["fit"]) // cfg["batch"])
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"]
        del state
    fit, b = data["fit"], cfg["batch"]
    steps = len(fit)//b
    total = steps*cfg["epochs"]
    log(folder, event="start", completed_epochs=start_epoch, steps_per_epoch=steps)
    for epoch in range(start_epoch, cfg["epochs"]):
        torch.manual_seed(cfg["seed"] + 1000 + epoch)
        order = fit[torch.randperm(len(fit), device="cuda")[:steps*b]].view(steps, b)
        t0 = time.perf_counter()
        loss_sum = torch.zeros((), device="cuda")
        for j, ids in enumerate(order):
            k = epoch*steps + j
            # Epoch one ramps to peak LR. Epochs two and three share one cosine decay.
            if deadline is not None and time.monotonic() >= deadline:
                raise SystemExit("Training budget reached")
            multiplier = ((k+1)/steps if k < steps else
                          .5*(1+math.cos(math.pi*(k-steps)/(total-steps))))
            opt.param_groups[0]["lr"] = cfg["lr"]*multiplier
            loss_sum += step(net, opt, scaler, data, ids, strategy, tau)
            if j+1 in (1, 20, 100, 200, 300, 400, steps):
                loss = loss_sum.item()/(j+1)
                display = None
                if progress:
                    number, count = progress
                    fraction = ((number-1)*total + k + 1)/(count*total)
                    display = (f"Training {fraction:5.1%} | Model {number}/{count} | "
                               f"Epoch {epoch+1}/{cfg['epochs']} | Step {j+1}/{steps} | "
                               f"Mean loss {loss:.4f}")
                log(folder, display=display, epoch=epoch+1, step=j+1, mean_loss=loss,
                    seconds=time.perf_counter()-t0, lr=opt.param_groups[0]["lr"],
                    scale=scaler.get_scale(), updates=int(opt.state[next(net.parameters())]["step"].item()))
                if not math.isfinite(loss):
                    raise FloatingPointError(run)
        save(dict(epoch=epoch+1, model=net.state_dict(), optimizer=opt.state_dict(),
                  scaler=scaler.state_dict()), resume)
    save(net.state_dict(), final)
    log(folder, event="complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "03_Code/configs/primary.json")
    parser.add_argument("--extend", action="store_true", help="Continue all six scored pilots to epoch three")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if cfg["epochs"] != 1:
        parser.error("Use the one-epoch pilot configuration and --extend for continuation")
    if args.extend:
        cfg.update(epochs=3, queue_minutes=None)
        for tau in cfg["temperatures"]:
            for strategy in cfg["strategies"]:
                name = f"e1_s{cfg['seed']}_{strategy}_t{tau}"
                if not (RESULTS / "probes" / "dev" / name / "metrics.json").exists():
                    parser.error(f"Missing pilot development results for {name}")
    deadline = None if args.extend else time.monotonic() + cfg["queue_minutes"] * 60
    data = prepare(cfg)
    if not args.extend:
        train(cfg, data, "random", None)
    for tau in cfg["temperatures"]:
        for strategy in cfg["strategies"]:
            train(cfg, data, strategy, tau, from_pilot=args.extend, deadline=deadline)
    if not args.extend:
        train(cfg, data, "supervised", None, deadline=deadline)
    print("Queue complete", flush=True)
