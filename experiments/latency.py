"""Inference cost of the deployed detector.

The efficiency claim currently rests on parameter count alone, which is not
evidence that anything runs fast. The source paper reports batch-resolved
model-side latency (its Table XI) and is careful to call it model-side: feature
extraction, telemetry export and mitigation orchestration are not included, so
this is not a line-rate guarantee. Same caveat applies here.

Reports ms/sample and throughput across batch sizes, after warm-up, plus the
size of what a monitoring point actually has to load.
"""
from __future__ import annotations
import os
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedshallow.config import Config
from fedshallow.model import ShallowNet, count_parameters


def bench(model, d, batch, warmup=20, iters=100, seed=0):
    rng = np.random.default_rng(seed)
    x = torch.from_numpy(rng.normal(size=(batch, d)).astype(np.float32))
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        dt = time.perf_counter() - t0
    per_batch = dt / iters
    return {"batch": batch, "ms_per_sample": per_batch * 1000 / batch,
            "samples_per_sec": batch / per_batch}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.environ.get(
        "FEDSHALLOW_CONFIG", "configs/ciciot2023.yaml"))
    ap.add_argument("--features", type=int, default=None,
                    help="feature count; defaults to what the config's run used")
    a = ap.parse_args()

    cfg = Config.load(a.config)
    d = a.features or 40
    h = cfg.model.hidden

    torch.set_num_threads(torch.get_num_threads())
    model = ShallowNet(d, h, cfg.model.activation)
    params = count_parameters(d, h)

    rows = [bench(model, d, b) for b in (1, 32, 128, 512, 1024, 4096, 16384)]

    print("=" * 68)
    print(f"INFERENCE COST -- ShallowNet d={d}, h={h}")
    print("=" * 68)
    print(f"parameters            {params:,}")
    print(f"fp32 weights          {params * 4 / 1024:.1f} KB")
    print(f"threads               {torch.get_num_threads()}")
    print(f"cpu                   {platform.processor() or platform.machine()}")
    print("-" * 68)
    print(f"{'batch':>8}{'ms/sample':>16}{'samples/sec':>20}")
    for r in rows:
        print(f"{r['batch']:>8}{r['ms_per_sample']:>16.5f}{r['samples_per_sec']:>20,.0f}")
    print("=" * 68)
    print("Model-side only: feature extraction, telemetry export, batching and")
    print("mitigation orchestration are excluded. Not a line-rate guarantee.")

    Path("results_ciciot").mkdir(exist_ok=True)
    Path("results_ciciot/latency.json").write_text(json.dumps(
        {"features": d, "hidden": h, "parameters": params,
         "weights_kb": params * 4 / 1024,
         "threads": torch.get_num_threads(), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
