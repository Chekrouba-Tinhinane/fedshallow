"""Where does per-client thresholding win, and where does it stop mattering?

The headline result was measured at one cost ratio, C_FN = 5*C_FP. A reviewer
will reasonably ask whether the whole finding is an artifact of that choice --
especially since at C_FN=5 on a 97.6%-attack capture the cost-optimal global
threshold collapses to zero, the trivial always-attack detector.

Sweeping the ratio answers it and costs almost nothing: the model is fixed, and
only the *selection* of the threshold depends on the cost. So this trains once
and re-runs every policy over the same stored counts, turning a single point
into a curve.
"""
from __future__ import annotations
import os
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedshallow.config import Config
from fedshallow.data.adapters import load_dataset
from fedshallow.data.partition import build_federation
from fedshallow.evaluate import thresholds as th
from fedshallow.server import FederatedServer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.environ.get(
        "FEDSHALLOW_CONFIG", "configs/ciciot2023.yaml"))
    ap.add_argument("--ratios", default="1,2,5,10,20,50")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()

    ratios = [float(x) for x in a.ratios.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    base = Config.load(a.config)

    per_seed = []
    for seed in seeds:
        cfg = Config.from_dict(base.to_dict()); cfg.seed = seed
        ds = load_dataset(cfg.data, seed=cfg.seed)
        fed = build_federation(ds, cfg.partition, seed=cfg.seed)
        server = FederatedServer(cfg, fed)
        server.fit_preprocessing(); server.train(); server.calibrate()

        # train once; the cost ratio only changes what happens after this point
        val_raw = server.collect_confusion("val", server.training_ids, temperature=1.0)
        val_cal = server.collect_confusion("val", server.training_ids, prior_correct=True)
        test_raw = server.collect_confusion("test", server.training_ids, temperature=1.0)
        test_cal = server.collect_confusion("test", server.training_ids, prior_correct=True)

        row = {}
        for r in ratios:
            cfp, cfn = 1.0, r
            e = cfg.eval
            pols = {
                "P0_fixed_0.5":    th.p0_fixed(val_raw, 0.5),
                "P1b_global_f1":   th.p1b_global_f1(val_raw),
                "P1_global":       th.p1_global(val_raw, cfp, cfn, e.max_fpr),
                "P2_local":        th.p2_local(val_raw, cfp, cfn, e.max_fpr),
                "P3_shrunk":       th.p3_shrunk(val_raw, cfp, cfn, e.shrinkage_kappa, e.max_fpr),
                "P4_calibrated":   th.p4_calibrated_cost(val_cal, cfp, cfn),
            }
            row[r] = {}
            for name, p in pols.items():
                sk_set = test_cal if name == "P4_calibrated" else test_raw
                res = th.evaluate_policy(p, sk_set, cfp, cfn)
                row[r][name] = {"cost": res["cost_per_sample"],
                                "tau": p.global_threshold,
                                "f1": res["f1_unweighted"],
                                "worst": res["worst_client_cost_per_sample"]}
        per_seed.append(row)
        print(f"  seed {seed} done", flush=True)

    Path("results_ciciot").mkdir(exist_ok=True)
    Path("results_ciciot/cost_sweep.json").write_text(json.dumps(
        {"ratios": ratios, "seeds": seeds, "per_seed": per_seed}, indent=2))

    names = list(per_seed[0][ratios[0]].keys())
    print("\n" + "=" * 84)
    print("COST PER SAMPLE vs COST RATIO (C_FN / C_FP), mean over seeds")
    print("=" * 84)
    print(f"{'C_FN/C_FP':>10}" + "".join(f"{n.split('_')[0]+'_'+n.split('_')[1][:6]:>13}" for n in names))
    print("-" * 84)
    for r in ratios:
        cells = []
        vals = {n: np.mean([s[r][n]["cost"] for s in per_seed]) for n in names}
        best = min(vals, key=vals.get)
        for n in names:
            mark = "*" if n == best else " "
            cells.append(f"{vals[n]:>12.4f}{mark}")
        print(f"{r:>10.0f}" + "".join(cells))
    print("=" * 84)
    print("* = best at that ratio.  Normalised: each column divided by the best")
    print("    global policy at the same ratio, so the ADVANTAGE is visible.\n")

    print(f"{'C_FN/C_FP':>10}{'best global':>14}{'P2_local':>12}{'advantage':>12}{'global tau':>13}")
    print("-" * 62)
    for r in ratios:
        glob = min(np.mean([s[r][n]["cost"] for s in per_seed])
                   for n in ("P0_fixed_0.5", "P1b_global_f1", "P1_global"))
        loc = np.mean([s[r]["P2_local"]["cost"] for s in per_seed])
        tau = np.mean([s[r]["P1_global"]["tau"] for s in per_seed])
        print(f"{r:>10.0f}{glob:>14.4f}{loc:>12.4f}{glob / max(loc, 1e-9):>11.2f}x{tau:>13.3f}")


if __name__ == "__main__":
    main()
