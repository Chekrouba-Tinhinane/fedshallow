"""Does the aggregation rule decide whether coverage transfers?

FedAvg takes a weighted mean of client weights. If one client out of ten has
learned to recognize an attack family, that knowledge enters the global model
diluted by a factor of ten, and nine clients pulling the other way may simply
wash it out. Two alternatives might not:

  FedProx  keeps clients anchored to the broadcast weights, so a client that
           moves a long way to fit a rare family is penalized -- this could
           preserve LESS, not more. Worth testing rather than assuming.
  FedAdam  treats the averaged client delta as a gradient and applies Adam on
           the server. Adam's per-coordinate scaling amplifies consistently
           small-but-nonzero directions, which is exactly what a lone holder's
           contribution looks like. This is the one with a mechanism behind it.

Protocol: family held by k clients, k in {0, 1}; recall on that family measured
for holders and non-holders separately; the quantity of interest is

    transfer(k=1) = non_holder_recall(k=1) - non_holder_recall(k=0)

computed per aggregator, because each aggregator has its own k=0 baseline.
Overall AUC is recorded too: if an aggregator trains badly at its default
settings, its transfer number is confounded and must not be compared.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedshallow.config import Config
from fedshallow.data.adapters import load_dataset
from fedshallow.data.partition import build_federation
from fedshallow.evaluate import curves, sketches as sk
from fedshallow.server import FederatedServer

FAMILY = "DNS_Spoofing"


def one_run(base: Config, aggregator: str, k: int, seed: int) -> dict:
    cfg = Config.from_dict(base.to_dict())
    cfg.seed = seed
    cfg.train.aggregator = aggregator
    cfg.partition.exclusive_families = {FAMILY: k}

    ds = load_dataset(cfg.data, seed=cfg.seed)
    fed = build_federation(ds, cfg.partition, seed=cfg.seed)
    server = FederatedServer(cfg, fed)
    server.fit_preprocessing()
    train_info = server.train()
    server.calibrate()
    pol = server.select_operating_points()["P2_local"]

    holders = {s.client_id for s in fed.shards if FAMILY in s.holds_families}
    rows = {"holder": [], "non_holder": []}
    test_sketches = []
    for cid in server.training_ids:
        fs = server.clients[cid].family_recall_sketch(
            server.best_weights, "test", server.grid, FAMILY, temperature=1.0)
        test_sketches.append(server.clients[cid].confusion_sketch(
            server.best_weights, "test", server.grid, temperature=1.0))
        if fs.n_family:
            rows["holder" if cid in holders else "non_holder"].append(
                {"n": fs.n_family, "recall": fs.recall_at(pol.for_client(cid))})

    def agg(rs):
        if not rs:
            return float("nan"), 0
        w = np.array([r["n"] for r in rs], float)
        v = np.array([r["recall"] for r in rs], float)
        return float((w * v).sum() / w.sum()), len(rs)

    h, nh_c = agg(rows["holder"])
    nh, _ = agg(rows["non_holder"])
    pooled = sk.sum_sketches([s for s in test_sketches if s.n])
    return {"aggregator": aggregator, "k": k, "seed": seed,
            "holder_recall": h, "non_holder_recall": nh,
            "auc_roc": curves.auc_roc(pooled),
            "rounds_run": train_info["rounds_run"],
            "best_round": train_info["best_round"]}


def main():
    import os
    base = Config.load(os.environ.get("FEDSHALLOW_CONFIG", "configs/ciciot2023.yaml"))
    base.train.rounds = 25
    aggregators = ["fedavg", "fedprox", "fedadam"]
    seeds = [0, 1, 2]

    results = []
    for a in aggregators:
        for k in (0, 1):
            for s in seeds:
                r = one_run(base, a, k, s)
                results.append(r)
                print(f"  {a:<9} k={k} seed={s}  AUC={r['auc_roc']:.4f}  "
                      f"holder={r['holder_recall']:.3f}  non-holder={r['non_holder_recall']:.3f}",
                      flush=True)
        Path("results_ciciot").mkdir(exist_ok=True)
        Path("results_ciciot/aggregator_transfer.json").write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 82)
    print(f"DOES THE AGGREGATION RULE CARRY COVERAGE?   family = {FAMILY}, 3 seeds")
    print("=" * 82)
    print(f"{'aggregator':<12}{'overall AUC':>14}{'holder(k=1)':>14}"
          f"{'non-holder k=0':>17}{'non-holder k=1':>17}{'transfer':>10}")
    print("-" * 82)
    for a in aggregators:
        rs = [r for r in results if r["aggregator"] == a]
        auc = np.mean([r["auc_roc"] for r in rs])
        h = np.nanmean([r["holder_recall"] for r in rs if r["k"] == 1])
        z = [r["non_holder_recall"] for r in rs if r["k"] == 0]
        o = [r["non_holder_recall"] for r in rs if r["k"] == 1]
        d = np.nanmean(o) - np.nanmean(z)
        pooled_sd = np.sqrt((np.nanstd(z) ** 2 + np.nanstd(o) ** 2) / 2)
        flag = "" if abs(d) > 2 * pooled_sd else "  (< noise)"
        print(f"{a:<12}{auc:>14.4f}{h:>14.3f}"
              f"{np.nanmean(z):>12.3f}±{np.nanstd(z):<4.3f}"
              f"{np.nanmean(o):>12.3f}±{np.nanstd(o):<4.3f}{d:>+10.3f}{flag}")
    print("=" * 82)
    print("transfer = non-holder recall at k=1 minus at k=0, per aggregator.")
    print("Compare aggregators only if their overall AUCs are comparable.")


if __name__ == "__main__":
    main()
