"""Plan by default. --run explicitly launches the two fixed replications."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parents[1]
RESULTS = CODE.parent / "04_Results"
CONFIG = CODE / "configs"
PLAN = json.loads((CONFIG / "replication.json").read_text())
BASE = json.loads((CONFIG / "primary.json").read_text())
SEEDS = [PLAN["original_seed"], *PLAN["additional_seeds"]]


def conditions(seed):
    for tau in PLAN["temperatures"]:
        for strategy in PLAN["strategies"]:
            yield f"e3_s{seed}_{strategy}_t{tau}", strategy, tau


def settings(seed):
    return dict(BASE, seed=seed, epochs=PLAN["epochs"], queue_minutes=None)


def check_plan():
    if PLAN["epochs"] != 3 or SEEDS != [42, 137, 271]:
        raise ValueError("Expected the fixed three-seed design")
    if any(PLAN[k] != BASE[k] for k in ("temperatures", "strategies")):
        raise ValueError("Design differs from the original grid")
    for seed in SEEDS:
        for name, strategy, tau in conditions(seed):
            folder = RESULTS / "checkpoints" / name
            config = folder / "config.json"
            expected = dict(settings(seed), strategy=strategy, tau=tau)
            if config.exists() and json.loads(config.read_text()) != expected:
                raise ValueError(f"Check configuration for {name}")
            if seed == SEEDS[0]:
                if not config.exists() or not (RESULTS / "probes/final" / name / "metrics.json").exists():
                    raise FileNotFoundError(f"Missing original evidence for {name}")
                continue
            status = "complete" if (folder / "model.pt").exists() else (
                "resume" if (folder / "resume.pt").exists() else "pending")
            print(name, status, flush=True)


def train_replicas():
    from train import prepare, train
    data = prepare(settings(SEEDS[1]))
    total = sum(1 for seed in SEEDS[1:] for _ in conditions(seed))
    number = 0
    for seed in SEEDS[1:]:
        cfg = settings(seed)
        for _, strategy, tau in conditions(seed):
            number += 1
            policy = "preserved" if strategy == "preserve" else "randomized"
            print(f"\nModel {number}/{total} | Seed {seed} | Temperature {tau} | Color {policy}", flush=True)
            # Fresh model for each condition, with the same warmup and decay.
            train(cfg, data, strategy, tau, from_pilot=False, progress=(number, total))
            print(f"Saved model {number}/{total}", flush=True)


def evaluate_replicas():
    from probe import evaluate, prepare
    for final in (False, True):
        stage = "final" if final else "development"
        print(f"Starting {stage} evaluation", flush=True)
        data = prepare(settings(SEEDS[1]), final)
        for seed in SEEDS[1:]:
            for name, strategy, tau in conditions(seed):
                folder = RESULTS / "checkpoints" / name
                cfg = dict(settings(seed), strategy=strategy, tau=tau)
                evaluate(folder, cfg, data, final)
        del data
        print(f"Replication {stage} complete", flush=True)


def run():
    # Windows releases the lock even if the process is interrupted.
    import msvcrt
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Use the project CUDA environment")
    with (RESULTS / "logs" / "replication.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        print(datetime.now().isoformat(), "Starting training", flush=True)
        train_replicas()
        torch.cuda.empty_cache()
        print("Replication training complete", flush=True)
        evaluate_replicas()
        torch.cuda.empty_cache()
        subprocess.run([sys.executable, str(CODE / "scripts/presentation.py"), "--all-seeds"],
                       check=True)
        print(datetime.now().isoformat(), "Replication complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Execute the queue and score it")
    args = parser.parse_args()
    check_plan()
    if args.run:
        run()
    else:
        print("Plan only. Two seeds, six models each, three epochs per model.")
