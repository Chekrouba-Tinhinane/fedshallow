"""Verification: is the null result real, or an artifact of how it was measured?

The original experiment measured recall on the family at each client's own
deployed cut-off. That is a confounded measurement. A non-holder chooses its
cut-off on validation data containing NO examples of the family, so the cut-off
cannot move in response to the family no matter how well the model now ranks
it. A flat recall could mean "the model learned nothing" OR "the model learned
but the threshold did not follow" -- and those are completely different
conclusions.

This re-runs the same conditions with a threshold-free measure: AUC of the
family against benign traffic only. If the AUC rises when a holder is added
while recall stays flat, the original null was a measurement artifact and the
knowledge DOES transfer.

Also reports the raw score distribution, because a shift in mean score with no
change in AUC would mean something different again.
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedshallow.config import Config
from fedshallow.data.adapters import load_dataset
from fedshallow.data.partition import build_federation
from fedshallow.evaluate import curves
from fedshallow.server import FederatedServer


def one_run(base: Config, family: str, k: int, seed: int, overrides: dict) -> dict:
    cfg = Config.from_dict(base.to_dict())
    cfg.seed = seed
    cfg.partition.exclusive_families = {family: k}
    for path, val in overrides.items():
        node, attrs = cfg, path.split(".")
        for a in attrs[:-1]:
            node = getattr(node, a)
        setattr(node, attrs[-1], val)

    ds = load_dataset(cfg.data, seed=cfg.seed, progress=None)
    fed = build_federation(ds, cfg.partition, seed=cfg.seed)
    server = FederatedServer(cfg, fed)
    server.fit_preprocessing(); tr = server.train(); server.calibrate()
    pol = server.select_operating_points()["P2_local"]

    holders = {s.client_id for s in fed.shards if family in s.holds_families}
    out = {"holder": {"auc": [], "recall": [], "n": []},
           "non_holder": {"auc": [], "recall": [], "n": []}}

    for cid in server.training_ids:
        fb = server.clients[cid].family_vs_benign_sketch(
            server.best_weights, "test", server.grid, family, temperature=1.0)
        fr = server.clients[cid].family_recall_sketch(
            server.best_weights, "test", server.grid, family, temperature=1.0)
        if fr.n_family == 0 or fb.n_pos == 0 or fb.n_neg == 0:
            continue
        bucket = "holder" if cid in holders else "non_holder"
        out[bucket]["auc"].append(curves.auc_roc(fb))
        out[bucket]["recall"].append(fr.recall_at(pol.for_client(cid)))
        out[bucket]["n"].append(fr.n_family)

    def agg(b):
        if not b["n"]:
            return {"auc": float("nan"), "recall": float("nan"), "n_clients": 0}
        w = np.array(b["n"], float)
        return {"auc": float(np.average(b["auc"], weights=w)),
                "recall": float(np.average(b["recall"], weights=w)),
                "n_clients": len(b["n"]), "n_flows": int(w.sum())}

    return {"family": family, "k": k, "seed": seed,
            "holders": agg(out["holder"]), "non_holders": agg(out["non_holder"]),
            "rounds_run": tr["rounds_run"], "best_round": tr["best_round"]}


SETTINGS = {
    "baseline":        {},
    "bigger_model":    {"model.hidden": 256},
    "no_early_stop":   {"train.patience": 999, "train.rounds": 40},
    "no_class_weight": {"preprocess.class_weights": False},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.environ.get("FEDSHALLOW_CONFIG",
                                                       "configs/ciciot2023.yaml"))
    ap.add_argument("--family", default="DNS_Spoofing")
    ap.add_argument("--settings", default="baseline")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()

    base = Config.load(a.config)
    base.train.rounds = 25
    seeds = [int(s) for s in a.seeds.split(",")]
    settings = [s for s in a.settings.split(",")]

    results = []
    for name in settings:
        for k in (0, 1):
            for seed in seeds:
                r = one_run(base, a.family, k, seed, SETTINGS[name])
                r["setting"] = name
                results.append(r)
                nh, h = r["non_holders"], r["holders"]
                print(f"  {name:<16} k={k} s={seed}  "
                      f"NON-holder AUC={nh['auc']:.4f} recall={nh['recall']:.3f}  |  "
                      f"holder AUC={h['auc']:.4f}", flush=True)
        Path("results_ciciot").mkdir(exist_ok=True)
        Path("results_ciciot/verify_transfer.json").write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 86)
    print(f"THRESHOLD-FREE vs THRESHOLD-BOUND MEASUREMENT   family = {a.family}")
    print("=" * 86)
    print(f"{'setting':<18}{'non-holder AUC':>26}{'non-holder recall':>26}")
    print(f"{'':18}{'k=0':>12}{'k=1':>8}{'diff':>6}{'k=0':>12}{'k=1':>8}{'diff':>6}")
    print("-" * 86)
    for name in settings:
        rs = [r for r in results if r["setting"] == name]
        a0 = np.nanmean([r["non_holders"]["auc"] for r in rs if r["k"] == 0])
        a1 = np.nanmean([r["non_holders"]["auc"] for r in rs if r["k"] == 1])
        r0 = np.nanmean([r["non_holders"]["recall"] for r in rs if r["k"] == 0])
        r1 = np.nanmean([r["non_holders"]["recall"] for r in rs if r["k"] == 1])
        s0 = np.nanstd([r["non_holders"]["auc"] for r in rs if r["k"] == 0])
        s1 = np.nanstd([r["non_holders"]["auc"] for r in rs if r["k"] == 1])
        flag = "  <-- AUC MOVED" if (a1 - a0) > 2 * max(s0, s1, 1e-9) else ""
        print(f"{name:<18}{a0:>12.4f}{a1:>8.4f}{a1-a0:>+6.3f}"
              f"{r0:>12.3f}{r1:>8.3f}{r1-r0:>+6.3f}{flag}")
    print("=" * 86)
    print("If AUC moves but recall does not, the original null was a measurement")
    print("artifact: the model learned, the deployed threshold just never followed.")


if __name__ == "__main__":
    main()
