"""The local-only floor: does federating beat each client training alone?

The question every FL paper should answer first and most do not. If a client
does as well on its own data with its own model, the federation is overhead.
Same architecture, same preprocessing, same round budget -- the only difference
is that no weights are ever aggregated.
"""
from __future__ import annotations
import copy, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedshallow.config import Config
from fedshallow.data.adapters import load_dataset
from fedshallow.data.partition import build_federation
from fedshallow.evaluate import curves, sketches as sk
from fedshallow.fed.stats import aggregate_class_weights, local_scaler
from fedshallow.model import ShallowNet
from fedshallow.seeding import seed_everything
from fedshallow.server import FederatedServer


def _config_path() -> str:
    """``--config PATH``, else ``$FEDSHALLOW_CONFIG``, else the sample config.

    run_all.sh exports FEDSHALLOW_CONFIG *and* passes --config, so honouring
    both is what keeps this script runnable either way -- and reading the
    environment means it cannot silently fall back to the 500k sample config
    in the middle of a full-dataset sweep, which is exactly the kind of mix-up
    that produces a results table nobody can explain later.
    """
    import argparse
    import os as _os
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",
                    default=_os.environ.get("FEDSHALLOW_CONFIG",
                                            "configs/ciciot2023.yaml"))
    known, _ = ap.parse_known_args()
    return known.config


def local_only(cfg: Config) -> dict:
    seed_everything(cfg.seed)
    ds = load_dataset(cfg.data, seed=cfg.seed)
    fed = build_federation(ds, cfg.partition, seed=cfg.seed)
    server = FederatedServer(cfg, fed)          # reuse client plumbing
    server.fit_preprocessing()

    grid = sk.make_grid(cfg.eval.threshold_grid)
    e = cfg.eval
    test_sketches, val_sketches, per_client = {}, {}, {}

    for cid in server.training_ids:
        client = server.clients[cid]
        # each client fits its OWN scaler -- it has no federation to borrow from
        X, _ = client._raw("train")
        client.scaler = local_scaler(X)
        _, y = client._raw("train")
        w_pos, w_neg, _ = aggregate_class_weights([__import__(
            "fedshallow.fed.stats", fromlist=["client_label_counts"]
        ).client_label_counts(y)])

        d = int(len(server.feature_idx) if server.feature_idx is not None
                else ds.n_features)
        model = ShallowNet(d, cfg.model.hidden, cfg.model.activation, cfg.model.dropout)
        w = model.get_weights()
        # same total local-epoch budget the federated run spent on this client
        for rnd in range(cfg.train.rounds):
            w, n = client.fit(copy.deepcopy(w), w_pos, w_neg, 0.0, round_idx=rnd)
            if n == 0:
                break

        val_sketches[cid] = client.confusion_sketch(w, "val", grid, temperature=1.0)
        s = client.confusion_sketch(w, "test", grid, temperature=1.0)
        test_sketches[cid] = s
        op = curves.best_by_cost(val_sketches[cid], e.cost_fp, e.cost_fn)
        pt = curves.point_at(s, op.threshold)
        per_client[cid] = {
            "auc_roc": curves.auc_roc(s),
            "f1": pt.f1,
            "cost_per_sample": pt.cost(e.cost_fp, e.cost_fn) / max(s.n, 1),
            "n_train": client.n_train(),
        }

    pooled = sk.sum_sketches(list(test_sketches.values()))
    costs = np.array([v["cost_per_sample"] for v in per_client.values()])
    f1s = np.array([v["f1"] for v in per_client.values()])
    aucs = np.array([v["auc_roc"] for v in per_client.values()])
    return {
        "auc_roc_pooled": curves.auc_roc(pooled),
        "auc_roc_mean_client": float(aucs.mean()),
        "auc_roc_worst_client": float(aucs.min()),
        "cost_per_sample": float(costs.mean()),
        "f1_unweighted": float(f1s.mean()),
        "f1_worst_client": float(f1s.min()),
        "worst_client_cost_per_sample": float(costs.max()),
        "per_client": per_client,
    }


if __name__ == "__main__":
    base = Config.load(_config_path())
    rows = []
    for seed in (0, 1, 2):
        cfg = Config.from_dict(base.to_dict()); cfg.seed = seed
        rows.append(local_only(cfg))
        print(f"  seed {seed}: local-only cost={rows[-1]['cost_per_sample']:.4f} "
              f"AUC(mean client)={rows[-1]['auc_roc_mean_client']:.4f} "
              f"AUC(worst)={rows[-1]['auc_roc_worst_client']:.4f}", flush=True)

    agg = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows])))
           for k in ("auc_roc_pooled", "auc_roc_mean_client", "auc_roc_worst_client",
                     "cost_per_sample", "f1_unweighted", "f1_worst_client",
                     "worst_client_cost_per_sample")}
    Path("results_ciciot").mkdir(exist_ok=True)
    Path("results_ciciot/local_floor.json").write_text(json.dumps(
        {"per_seed": rows, "aggregate": agg}, indent=2))
    print("\nLOCAL-ONLY FLOOR (3 seeds, no aggregation ever)")
    for k, (m, s) in agg.items():
        print(f"  {k:<32} {m:.4f} ± {s:.4f}")
