"""Command line entry points.

    python -m fedshallow.cli run     --config configs/demo.yaml
    python -m fedshallow.cli inspect --config configs/demo.yaml
    python -m fedshallow.cli matrix  --config configs/demo.yaml --sweep scaling

One config file fully determines a run, and the config hash is printed with
every result so a table can always be traced back to the settings that made it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .artifacts import bundle_from_run, save_bundle
from .config import Config
from .data.adapters import load_dataset
from .data.partition import build_federation
from .device import describe_device, resolve_device, suggest_threads
from .model import ShallowNet
from .server import FederatedServer


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _progress(*a, **kw):
    """Loading progress goes to stderr, never stdout.

    ``inspect`` emits JSON on stdout and people pipe it. Cache-building chatter
    interleaved into that stream makes the output unparseable, which is a
    silent trap the first time someone tries to script against it.
    """
    kw.pop("flush", None)
    print(*a, file=sys.stderr, flush=True, **kw)


def _build(cfg: Config):
    ds = load_dataset(cfg.data, seed=cfg.seed, progress=_progress)
    fed = build_federation(ds, cfg.partition, seed=cfg.seed)
    return ds, fed


#: Training runs each step of ``run_all.sh`` costs, at the config's own
#: ``train.rounds``. Counted from the scripts themselves -- headline.py sweeps
#: 3 granularities x 2 partition schemes x 3 seeds, which is why step 4 alone
#: dominates the headline tier and why "just run everything" is a much larger
#: commitment than the step count suggests.
RUN_COST = {
    "3  binary detector": 1, "4  multi-class headline": 18,
    "5  open-set": 3, "7  fair baselines + ceiling": 6,
    "8  local-only floor": 6, "9  cost-ratio sweep": 3,
    "10 threshold-free transfer": 8, "11 coverage transfer": 24,
    "12 aggregation rules": 9,
}
HEADLINE_STEPS = ("3  binary detector", "4  multi-class headline", "5  open-set")


def _compute_report(cfg: Config, eff_rows: int, n_features: int) -> None:
    """Measure one optimizer step here, then project the whole matrix from it.

    The projection is deliberately built from a measurement rather than a
    remembered number, because the same code is 10x apart on a GPU node and a
    2-core pod and a wrong estimate is how a night gets wasted.
    """
    from .device import benchmark_step

    dev = resolve_device(cfg.train.device)
    print("-" * 66)
    print(f"compute        {describe_device(dev)}")
    if dev.type == "cpu" and torch.cuda.is_available():
        print("               a GPU is present but train.device resolved to CPU")
    if dev.type == "cpu":
        print(f"               cgroup CPU quota suggests {suggest_threads()} threads")

    ms = benchmark_step(n_features, cfg.model.hidden, 1, cfg.train.batch_size, dev)
    per_s = cfg.train.batch_size / ms * 1000.0
    print(f"measured       {ms:.2f} ms per optimizer step "
          f"({per_s / 1e6:.2f}M samples/s) at batch {cfg.train.batch_size}")

    # one training run = train rows x local epochs x rounds, over all clients
    train_rows = eff_rows * cfg.partition.train_frac
    passes = train_rows * cfg.train.local_epochs * cfg.train.rounds
    one_run_h = passes / per_s / 3600.0
    head = sum(RUN_COST[k] for k in HEADLINE_STEPS)
    allr = sum(RUN_COST.values())
    print(f"projected      {one_run_h:.2f} h per training run "
          f"(~{passes / 1e9:.2f}B sample-passes)")
    print(f"               steps 3-6  (headline)   ~{one_run_h * head:5.1f} h"
          f"   [{head} runs]")
    print(f"               steps 3-12 (everything) ~{one_run_h * allr:5.1f} h"
          f"   [{allr} runs]")
    print("               excludes the one-off cache build and evaluation "
          "passes (~10-20% more)")
    if dev.type == "cpu" and one_run_h * allr > 24:
        print("               a GPU would cut this by roughly 10x -- this model is "
              "small enough\n               that a step is launch-bound, and the "
              "shard stays resident on device")


def cmd_preflight(cfg: Config) -> None:
    """Check the machine against the data before committing to a long parse.

    Running out of memory forty minutes into a 13 GB parse wastes the whole
    forty minutes. This estimates the cost first and says plainly whether the
    box can take it, rather than letting the kernel decide.
    """
    import shutil as _sh
    from .data import bigload

    print("=" * 66)
    print("PREFLIGHT")
    print("=" * 66)

    if cfg.data.adapter == "synthetic":
        print("synthetic adapter: no files to check.")
        _compute_report(cfg, cfg.data.synthetic_rows, cfg.data.synthetic_features)
        print("=" * 66)
        print("OK to proceed.")
        return

    files = bigload.list_csvs(cfg.data.path)
    total_bytes = sum(Path(f).stat().st_size for f in files)
    print(f"data           {len(files)} CSV files, {total_bytes / 1e9:.2f} GB on disk")

    head = pd.read_csv(files[0], nrows=2000, low_memory=False)
    head.columns = [c.strip() for c in head.columns]
    n_cols = len([c for c in head.columns if pd.api.types.is_numeric_dtype(head[c])])

    # Row estimate from one fully-counted file scaled by byte share. Counting a
    # single column of one file is cheap and exact; extrapolating from a
    # truncated read is not, because `nrows` stops early and the ratio it
    # implies is meaningless.
    probe_rows = sum(len(c) for c in pd.read_csv(
        files[0], usecols=[head.columns[0]], chunksize=500_000, low_memory=False))
    probe_bytes = Path(files[0]).stat().st_size
    est_rows = int(probe_rows * total_bytes / max(probe_bytes, 1))

    eff_rows = min(est_rows, cfg.data.subsample_rows or est_rows,
                   cfg.data.max_rows or est_rows)
    x_gb = eff_rows * n_cols * 4 / 1e9
    print(f"estimate       ~{est_rows:,} rows x ~{n_cols} numeric features")
    if eff_rows < est_rows:
        print(f"               subsampling to {eff_rows:,} rows")
    print(f"               feature matrix ~{x_gb:.1f} GB as float32")

    try:
        import psutil
        ram = psutil.virtual_memory().available / 1e9
    except Exception:
        ram = None
    # the cache directory usually does not exist yet, so walk up to the
    # nearest parent that does
    probe = Path(cfg.data.cache_dir or ".").resolve()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    disk = _sh.disk_usage(probe).free / 1e9

    print(f"available RAM  {ram:.1f} GB" if ram else "available RAM  unknown (pip install psutil)")
    print(f"free disk      {disk:.1f} GB")

    need_parse = x_gb * 1.25           # matrix + one chunk + label columns
    need_cache = x_gb * 1.05
    print("-" * 66)
    print(f"parse needs    ~{need_parse:.1f} GB RAM peak")
    print(f"cache needs    ~{need_cache:.1f} GB disk")
    if cfg.data.cache_dir:
        print(f"cache dir      {cfg.data.cache_dir}"
              f"{'  [EXISTS -- will be reused]' if bigload.cache_is_valid(cfg.data.cache_dir) else ''}")
    else:
        print("cache dir      NOT SET -- every run will reparse. Set data.cache_dir.")

    _compute_report(cfg, eff_rows, n_cols)

    print("=" * 66)
    ok = True
    if ram and need_parse > ram * 0.85:
        ok = False
        suggest = int(ram * 0.6 / (n_cols * 4) * 1e9)
        print(f"NOT ENOUGH RAM. Set data.subsample_rows to about {suggest:,} "
              f"(stratified, keeps rare families), or use a bigger node.")
    if need_cache > disk * 0.9:
        ok = False
        print("NOT ENOUGH DISK for the cache. Point data.cache_dir at a larger volume.")
    if ok:
        print("OK to proceed.")
        print("After the cache exists, X is memory-mapped and later runs cost "
              "almost no RAM.")


def cmd_inspect(cfg: Config) -> None:
    ds, fed = _build(cfg)
    print(json.dumps({"dataset": ds.summary(), "federation": fed.describe()},
                     indent=2, default=_json_default))


def _policy_table(result: dict) -> str:
    rows = result["test"]["policies"]
    head = (f"{'policy':<22}{'cost/sample':>13}{'F1 (wt)':>10}{'F1 (unwt)':>11}"
            f"{'F1 worst':>10}{'worst cost':>12}")
    lines = [head, "-" * len(head)]
    for name, r in rows.items():
        lines.append(
            f"{name:<22}{r['cost_per_sample']:>13.4f}{r['f1_weighted']:>10.4f}"
            f"{r['f1_unweighted']:>11.4f}{r['f1_worst_client']:>10.4f}"
            f"{r['worst_client_cost_per_sample']:>12.4f}")
    return "\n".join(lines)


def cmd_run(cfg: Config, save_artifacts: bool = True, quiet: bool = False) -> dict:
    ds, fed = _build(cfg)
    server = FederatedServer(cfg, fed)
    result = server.run()

    out = Path(cfg.out_dir) / f"{cfg.name}-{result['config_hash']}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2, default=_json_default))
    cfg.save(out / "config.yaml")

    if save_artifacts:
        best = max(result["test"]["policies"],
                   key=lambda k: result["test"]["policies"][k]["f1_unweighted"])
        bundle = bundle_from_run(result, server.scaler, ds.feature_names,
                                 server.feature_idx, best, server.clients)
        n_feat = int(len(server.feature_idx) if server.feature_idx is not None
                     else ds.n_features)
        model = ShallowNet(n_feat, cfg.model.hidden, cfg.model.activation)
        save_bundle(out / "artifact", server.best_weights, bundle,
                    export_onnx=True, model=model)

    if not quiet:
        h = result["federation"]["heterogeneity"]
        t = result["training"]
        d = result["test"]["discrimination"]
        c = result["test"]["calibration"]
        print(f"\nconfig {result['config_hash']}  [{cfg.name}]")
        # printed because "did it actually use the GPU?" is otherwise only
        # answerable by watching nvidia-smi during the run
        print(f"  compute        {describe_device(resolve_device(cfg.train.device))}")
        print(f"  clients        {result['federation']['n_training_clients']} training"
              f" / {result['federation']['n_unseen_clients']} unseen")
        print(f"  heterogeneity  JS {h['js_mean']:.3f} (max {h['js_max']:.3f})"
              f"  attack rate {h['attack_rate_min']:.3f}-{h['attack_rate_max']:.3f}"
              f"  size ratio {h['size_ratio']:.1f}x")
        print(f"  model          {t['n_parameters']:,} params"
              f"  ({t['bytes_per_client_per_round'] / 1024:.1f} KB/client/round)")
        print(f"  training       {t['rounds_run']} rounds, best at {t['best_round']}"
              f", {t['wall_seconds']:.1f}s, {t['aggregator']}")
        print(f"  discrimination AUC-ROC {d['auc_roc']:.4f}  AUC-PR {d['auc_pr']:.4f}")
        print(f"  calibration    ECE {c['uncalibrated']['ece']:.4f}"
              f" -> {c['temperature_scaled']['ece']:.4f} after T="
              f"{result['calibration_fit']['global_temperature']:.3f}"
              f"   Brier {c['temperature_scaled']['brier']:.5f}")
        print(f"  releases       {result['privacy_releases']['total_releases']}"
              f" aggregate releases")
        print()
        print(_policy_table(result))
        print(f"\nwritten to {out}")
    return result


SWEEPS = {
    "scaling": [("preprocess.scaling", v) for v in ("federated", "local", "none")],
    "aggregator": [("train.aggregator", v) for v in ("fedavg", "fedprox", "fedadam")],
    "partition": [("partition.scheme", v) for v in ("iid", "volume_skew", "family_skew")],
    "hidden": [("model.hidden", v) for v in (16, 32, 64, 128, 256)],
    "dp": [("eval.dp_sigma", v) for v in (0.0, 1.0, 10.0, 100.0)],
}


def _set_path(cfg: Config, path: str, value) -> None:
    node, attr = cfg, path.split(".")
    for part in attr[:-1]:
        node = getattr(node, part)
    setattr(node, attr[-1], value)


def cmd_matrix(cfg: Config, sweep: str) -> None:
    if sweep not in SWEEPS:
        raise SystemExit(f"unknown sweep {sweep!r}; have {sorted(SWEEPS)}")
    summary = []
    for path, value in SWEEPS[sweep]:
        variant = Config.from_dict(cfg.to_dict())
        variant.name = f"{cfg.name}-{sweep}={value}"
        _set_path(variant, path, value)
        print(f"\n=== {path} = {value} ===")
        r = cmd_run(variant, save_artifacts=False)
        best = min(r["test"]["policies"].values(), key=lambda x: x["cost_per_sample"])
        summary.append({
            sweep: value,
            "auc_roc": r["test"]["discrimination"]["auc_roc"],
            "ece": r["test"]["calibration"]["temperature_scaled"]["ece"],
            "best_policy": best["policy"],
            "cost_per_sample": best["cost_per_sample"],
            "f1_worst_client": best["f1_worst_client"],
        })
    print(f"\n=== sweep summary: {sweep} ===")
    print(json.dumps(summary, indent=2, default=_json_default))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="fedshallow")
    ap.add_argument("command", choices=["run", "inspect", "matrix", "preflight"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--sweep", default="scaling")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args(argv)

    cfg = Config.load(args.config)
    if args.seed is not None:
        cfg.seed = args.seed

    # Container runtimes report the HOST's core count through os.cpu_count()
    # while the cgroup caps the pod far lower, so torch spawns more threads than
    # it has cores and they contend instead of working. Pin to the real quota
    # unless the operator has already said otherwise.
    if not cfg.strict_determinism and "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(suggest_threads())

    if args.command == "preflight":
        cmd_preflight(cfg)
    elif args.command == "inspect":
        cmd_inspect(cfg)
    elif args.command == "run":
        cmd_run(cfg)
    else:
        cmd_matrix(cfg, args.sweep)


if __name__ == "__main__":
    main()
