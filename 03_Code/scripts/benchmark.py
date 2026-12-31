"""Short end-to-end training timing. Discard all benchmark weights."""
import gc
import json
import sys
import time
from pathlib import Path
import torch
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiment import ROOT, RESULTS, model, prepare, step

cfg = json.loads((ROOT / "03_Code/configs/primary.json").read_text())
torch.manual_seed(cfg["seed"])
data = prepare(cfg)


def measure(batch):
    torch.cuda.reset_peak_memory_stats()
    net = model()
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    for i in range(25):
        if i == 5:
            torch.cuda.synchronize()
            start = time.perf_counter()
        loss = step(net, opt, scaler, data, data["fit"][i*batch:(i+1)*batch], "invariant", .2)
    torch.cuda.synchronize()
    seconds = (time.perf_counter()-start)/20
    assert torch.isfinite(loss) and opt.state[next(net.parameters())]["step"].item() > 0
    return dict(batch=batch, seconds_per_step=seconds, seconds_per_epoch=seconds*(len(data["fit"])//batch),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                free_mib=torch.cuda.mem_get_info()[0]/2**20,
                available_ram_gib=psutil.virtual_memory().available/2**30, last_loss=loss.item())


for b in [128, 256]:
    try:
        result = measure(b)
    except torch.cuda.OutOfMemoryError:
        result = dict(batch=b, error="CUDA OOM")
    print(result, flush=True)
    with (RESULTS / "logs/benchmark.jsonl").open("a") as f:
        print(json.dumps(result), file=f)
    gc.collect()
    torch.cuda.empty_cache()
