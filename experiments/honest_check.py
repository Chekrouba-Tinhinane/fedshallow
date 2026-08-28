"""Adversarial check on the framework's own central claim.

Runs the per-client policies against global baselines a competent practitioner
would actually ship, across seeds, plus the centralized ceiling. Written to
try to *disconfirm* the claim that operating-point selection matters, because a
claim that has only ever been tested against a degenerate baseline is not a
result.
"""
from __future__ import annotations
import os
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedshallow.config import Config
from fedshallow.data.adapters import load_dataset
from fedshallow.data.partition import build_federation
from fedshallow.server import FederatedServer


def run(cfg):
    ds = load_dataset(cfg.data, seed=cfg.seed)
    fed = build_federation(ds, cfg.partition, seed=cfg.seed)
    return FederatedServer(cfg, fed).run()


def _config_path() -> str:
    """--config PATH, or the CICIoT2023 default."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.environ.get(
        "FEDSHALLOW_CONFIG", "configs/ciciot2023.yaml"))
    known, _ = ap.parse_known_args()
    return known.config


def main():
    base = Config.load(_config_path())
    seeds = [0, 1, 2]
    out = {"federated": {}, "centralized_ceiling": {}}

    for seed in seeds:
        cfg = Config.from_dict(base.to_dict()); cfg.seed = seed
        r = run(cfg)
        for name, v in r["test"]["policies"].items():
            out["federated"].setdefault(name, {"cost": [], "f1u": [], "worst": []})
            out["federated"][name]["cost"].append(v["cost_per_sample"])
            out["federated"][name]["f1u"].append(v["f1_unweighted"])
            out["federated"][name]["worst"].append(v["worst_client_cost_per_sample"])
        out.setdefault("auc", []).append(r["test"]["discrimination"]["auc_roc"])
        out.setdefault("thresholds", []).append(
            {n: p["global_threshold"] for n, p in r["operating_points"].items()})
        print(f"  seed {seed} done", flush=True)

    # centralized ceiling: one client holding everything, same model and budget
    cfg = Config.from_dict(base.to_dict())
    cfg.seed = 0
    cfg.partition.scheme = "iid"
    cfg.partition.n_clients = 1
    cfg.partition.heldout_clients = 0
    r = run(cfg)
    out["centralized_ceiling"] = {
        "auc_roc": r["test"]["discrimination"]["auc_roc"],
        "auc_pr": r["test"]["discrimination"]["auc_pr"],
        "policies": {n: v["cost_per_sample"] for n, v in r["test"]["policies"].items()},
    }
    print("  centralized ceiling done", flush=True)

    Path("results_ciciot").mkdir(exist_ok=True)
    Path("results_ciciot/honest_check.json").write_text(json.dumps(out, indent=2))

    print("\n" + "=" * 84)
    print(f"{'policy':<22}{'cost/sample':>22}{'F1 (unwt)':>20}{'worst client':>18}")
    print("=" * 84)
    order = ["P0_fixed_0.5", "P1b_global_f1", "P1c_global_youden", "P1_global",
             "P2_local", "P3_shrunk", "P4_calibrated_cost"]
    for n in order:
        if n not in out["federated"]:
            continue
        d = out["federated"][n]
        c, f, w = np.array(d["cost"]), np.array(d["f1u"]), np.array(d["worst"])
        print(f"{n:<22}{c.mean():>13.4f} ±{c.std():<7.4f}"
              f"{f.mean():>12.4f} ±{f.std():<6.4f}{w.mean():>12.4f} ±{w.std():<5.4f}")
    print("=" * 84)
    auc = np.array(out["auc"])
    print(f"federated AUC-ROC   {auc.mean():.4f} ± {auc.std():.4f}   (3 seeds)")
    print(f"centralized ceiling {out['centralized_ceiling']['auc_roc']:.4f}"
          f"   AUC-PR {out['centralized_ceiling']['auc_pr']:.4f}")
    print("\nglobal thresholds chosen per seed:")
    for i, th in enumerate(out["thresholds"]):
        print(f"  seed {i}: " + "  ".join(f"{k.split('_')[0]}={v:.3f}" for k, v in th.items()))


if __name__ == "__main__":
    main()
