"""Does coverage survive averaging?

The question: client A trains on attack family F. Clients B..J never see a
single example of it. Their updates are all averaged into one global model.
Can B..J now detect F?

If yes, weight averaging transfers *what an attack looks like* between parties
that never shared data -- which is the strongest argument for federated IDS
there is, and it is an argument nobody has measured.
If no, then a federation only covers the union of what its members already
know, and every deployment needs every family represented locally.

Design. For a family F and a holder count k:
  - exactly k training clients keep F in train and val
  - every other client has F removed from train and val
  - EVERY client keeps all of F in test
Then recall on F is measured separately for holders and non-holders, using the
per-family sketch so the number is not drowned by the volumetric floods that
dominate every pooled metric.

k = 0 is the control: nobody trained on F. Non-holder recall at k>=1 has to
beat k=0 for transfer to be real, otherwise the model is just scoring F high
because F resembles families it did see.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedshallow.config import Config
from fedshallow.data.adapters import load_dataset
from fedshallow.data.partition import build_federation
from fedshallow.server import FederatedServer


def one_run(base: Config, family: str, k: int, seed: int) -> dict:
    cfg = Config.from_dict(base.to_dict())
    cfg.seed = seed
    cfg.partition.exclusive_families = {family: k}

    ds = load_dataset(cfg.data, seed=cfg.seed)
    fed = build_federation(ds, cfg.partition, seed=cfg.seed)
    server = FederatedServer(cfg, fed)

    server.fit_preprocessing()
    server.train()
    server.calibrate()
    policies = server.select_operating_points()
    pol = policies["P2_local"]        # each client's own deployed cut-off

    holders = {s.client_id for s in fed.shards if family in s.holds_families}
    grid = server.grid
    rows = {"holder": [], "non_holder": []}
    for cid in server.training_ids:
        s = server.clients[cid].family_recall_sketch(
            server.best_weights, "test", grid, family, temperature=1.0)
        if s.n_family == 0:
            continue
        rows["holder" if cid in holders else "non_holder"].append(
            {"client": cid, "n": s.n_family, "recall": s.recall_at(pol.for_client(cid))})

    def agg(rs):
        if not rs:
            return {"recall": float("nan"), "n_clients": 0, "n_flows": 0}
        w = np.array([r["n"] for r in rs], float)
        v = np.array([r["recall"] for r in rs], float)
        return {"recall": float((w * v).sum() / w.sum()),
                "recall_unweighted": float(v.mean()),
                "n_clients": len(rs), "n_flows": int(w.sum())}

    return {"family": family, "k": k, "seed": seed,
            "holders": agg(rows["holder"]), "non_holders": agg(rows["non_holder"]),
            "auc_roc_overall": None}


def main():
    import os
    base = Config.load(os.environ.get("FEDSHALLOW_CONFIG", "configs/ciciot2023.yaml"))
    base.train.rounds = 25
    families = sys.argv[1].split(",") if len(sys.argv) > 1 else ["DNS_Spoofing"]
    ks = [int(x) for x in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["0", "1", "2", "4"])]
    seeds = [int(x) for x in (sys.argv[3].split(",") if len(sys.argv) > 3 else ["0"])]

    results = []
    for fam in families:
        for k in ks:
            for seed in seeds:
                r = one_run(base, fam, k, seed)
                results.append(r)
                h, nh = r["holders"], r["non_holders"]
                print(f"  {fam:<22} k={k}  seed={seed}  "
                      f"holder recall={h['recall']:.3f} ({h['n_clients']}c) | "
                      f"NON-holder recall={nh['recall']:.3f} ({nh['n_clients']}c, "
                      f"{nh['n_flows']} flows)", flush=True)

    Path("results_ciciot").mkdir(exist_ok=True)
    Path("results_ciciot/coverage_transfer.json").write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 78)
    print("DOES COVERAGE SURVIVE AVERAGING?   (recall on the family, at each client's own cut-off)")
    print("=" * 78)
    print(f"{'family':<24}{'holders k':>10}{'holder recall':>16}{'NON-holder recall':>20}")
    print("-" * 78)
    for fam in families:
        for k in ks:
            rs = [r for r in results if r["family"] == fam and r["k"] == k]
            if not rs:
                continue
            h = np.nanmean([r["holders"]["recall"] for r in rs])
            nh = np.nanmean([r["non_holders"]["recall"] for r in rs])
            hs = "     n/a" if np.isnan(h) else f"{h:>16.3f}"
            print(f"{fam:<24}{k:>10}{hs}{nh:>20.3f}")
    print("=" * 78)


if __name__ == "__main__":
    main()
