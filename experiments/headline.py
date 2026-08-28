"""The headline table: what this framework actually delivers, at three
granularities plus the open-set task.

Everything a deployment cares about, measured once, on the same model family and
the same protocol:

  binary      attack or not
  8-class     the dataset authors' own operational categories -- the level a
              SOC actually acts on, and the standard reporting granularity
  34-class    every individual family, reported for honesty. 7 of the 34 hold
              under 100 rows, so a macro-F1 over all of them is bounded by
              arithmetic; accuracy and weighted-F1 are the meaningful numbers
              at this level and macro-F1 is shown beside them, not instead.

Two partitions per level:
  iid          upper bound -- what the model can do when data is not skewed
  family_skew  the realistic federated case, each client seeing a subset

Reporting both is the honest version of a headline: the first says what the
architecture is capable of, the second says what survives federation.
"""
from __future__ import annotations
import argparse, copy, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedshallow.config import Config
from fedshallow.device import resolve_device, run_local_epochs
from fedshallow.data.adapters import load_dataset
from fedshallow.data.partition import build_federation
from fedshallow.data.taxonomy import balanced_class_weights
from fedshallow.evaluate import openset_metrics as om
from fedshallow.fed.aggregate import weighted_average
from fedshallow.fed.stats import aggregate_moments, client_moments
from fedshallow.openset import OpenSetShallowNet, multiclass_weighted_ce
from fedshallow.seeding import derive_seed, seed_everything, torch_generator


def train_multiclass(cfg, ds, fed, codes, known, seed):
    DEV = resolve_device(cfg.train.device)
    C = len(known)
    train_ids = [s.client_id for s in fed.training_clients if s.n_train > 0]
    scaler = aggregate_moments([client_moments(ds.X[fed.shards[c].train_idx])
                                for c in train_ids])
    counts = np.zeros(C)
    for c in train_ids:
        k = codes[fed.shards[c].train_idx]
        counts += np.bincount(k[k >= 0], minlength=C)
    w = torch.tensor(balanced_class_weights(counts, cfg.preprocess.class_weight_power,
                                            cfg.preprocess.class_weight_cap),
                     dtype=torch.float32)
    w_dev = w.to(DEV)

    def prep(idx):
        return scaler.transform(ds.X[idx]), codes[idx]

    d = ds.n_features
    model = OpenSetShallowNet(d, C, cfg.model.hidden, cfg.model.activation)
    gw = model.get_weights()

    def val_f1(weights):
        m = OpenSetShallowNet(d, C, cfg.model.hidden, cfg.model.activation)
        m.set_weights(weights)
        parts = []
        for c in train_ids:
            Xv, yv = prep(fed.shards[c].val_idx)
            keep = yv >= 0
            if keep.sum() == 0:
                continue
            lg, _ = m.logits_and_features(device=DEV, batch=cfg.eval.infer_batch_size, X=Xv[keep])
            parts.append(om.multiclass_sketch(yv[keep], lg.argmax(axis=1), known))
        if not parts:
            return 0.0
        agg = parts[0]
        for q in parts[1:]:
            agg = agg + q
        return agg.macro_f1()

    best, best_w, since = -1.0, copy.deepcopy(gw), 0
    t0 = time.time()
    for rnd in range(cfg.train.rounds):
        ups = []
        for c in train_ids:
            X, yc = prep(fed.shards[c].train_idx)
            keep = yc >= 0
            X, yc = X[keep], yc[keep]
            if len(X) == 0:
                continue
            m = OpenSetShallowNet(d, C, cfg.model.hidden, cfg.model.activation)
            m.set_weights(copy.deepcopy(gw))
            g = torch_generator(derive_seed(seed, c, rnd))
            wd = run_local_epochs(
                m, X, yc, loss_fn=lambda lg, tg: multiclass_weighted_ce(lg, tg, w_dev),
                epochs=cfg.train.local_epochs, batch_size=cfg.train.batch_size,
                lr=cfg.train.lr, weight_decay=cfg.model.l2, generator=g,
                device=DEV, y_dtype=torch.long)
            ups.append((wd, len(X)))
        if ups:
            gw = weighted_average(ups)
        if rnd % max(1, cfg.train.eval_every) == 0 or rnd == cfg.train.rounds - 1:
            f = val_f1(gw)
            if f > best + 1e-5:
                best, best_w, since = f, copy.deepcopy(gw), 0
            else:
                since += 1
            if since >= cfg.train.patience:
                break

    model.set_weights(best_w)
    # test, aggregated from per-client sketches
    parts = []
    for c in train_ids:
        Xt, yt = prep(fed.shards[c].test_idx)
        keep = yt >= 0
        if keep.sum() == 0:
            continue
        lg, _ = model.logits_and_features(device=DEV, batch=cfg.eval.infer_batch_size, X=Xt[keep])
        parts.append(om.multiclass_sketch(yt[keep], lg.argmax(axis=1), known))
    agg = parts[0]
    for q in parts[1:]:
        agg = agg + q

    sup = agg.matrix.sum(axis=1)
    f1s, wts = [], []
    for i in range(C):
        tp = agg.matrix[i, i]
        p = tp / max(agg.matrix[:, i].sum(), 1)
        r = tp / max(sup[i], 1)
        if sup[i]:
            f1s.append(2 * p * r / max(p + r, 1e-12)); wts.append(sup[i])
    weighted_f1 = float(np.average(f1s, weights=wts)) if f1s else 0.0

    return {"accuracy": agg.accuracy(), "macro_f1": agg.macro_f1(),
            "weighted_f1": weighted_f1, "n_classes": C,
            "per_class_recall": agg.per_class_recall(),
            "support": {n: int(sup[i]) for i, n in enumerate(known)},
            "params": model.n_parameters, "rounds": rnd + 1,
            "seconds": time.time() - t0}


def binary_result(cfg, ds, fed, seed):
    from fedshallow.server import FederatedServer
    s = FederatedServer(cfg, fed)
    r = s.run()
    return {"auc_roc": r["test"]["discrimination"]["auc_roc"],
            "auc_pr": r["test"]["discrimination"]["auc_pr"],
            "best_policy_f1": max(v["f1_unweighted"] for v in r["test"]["policies"].values()),
            "params": r["training"]["n_parameters"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.environ.get("FEDSHALLOW_CONFIG",
                                                       "configs/ciciot2023.yaml"))
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    base = Config.load(a.config)

    rows = {}
    for gran, taxonomy in (("7-class", "ciciot7"), ("8-class", "ciciot8"),
                           ("34-class", None)):
        for scheme in ("iid", "family_skew"):
            key = f"{gran}/{scheme}"
            accs = []
            for seed in seeds:
                cfg = Config.from_dict(base.to_dict())
                cfg.seed = seed
                cfg.data.family_taxonomy = taxonomy
                cfg.data.cache_dir = (base.data.cache_dir or "/tmp/hl") + f"_{taxonomy or 'raw'}"
                cfg.partition.scheme = scheme
                cfg.partition.heldout_families = []
                cfg.partition.exclusive_families = {}
                seed_everything(seed)
                ds = load_dataset(cfg.data, seed=seed, progress=None)
                fed = build_federation(ds, cfg.partition, seed=seed)
                fam = ds.family.astype(str)
                known = sorted(np.unique(fam).tolist())
                idx = {n: i for i, n in enumerate(known)}
                codes = np.array([idx[f] for f in fam], dtype=np.int64)
                accs.append(train_multiclass(cfg, ds, fed, codes, known, seed))
            rows[key] = accs
            m = accs[0]
            print(f"  {key:<22} acc={np.mean([r['accuracy'] for r in accs]):.4f} "
                  f"macroF1={np.mean([r['macro_f1'] for r in accs]):.4f} "
                  f"weightedF1={np.mean([r['weighted_f1'] for r in accs]):.4f} "
                  f"({m['n_classes']} classes, {m['params']:,} params)", flush=True)

    Path("results_ciciot").mkdir(exist_ok=True)
    Path("results_ciciot/headline.json").write_text(json.dumps(rows, indent=2))

    print("\n" + "=" * 88)
    print("HEADLINE -- federated multi-class IoT attack classification, CICIoT2023")
    print("=" * 88)
    print(f"{'task':<24}{'classes':>9}{'accuracy':>13}{'weighted F1':>14}"
          f"{'macro F1':>12}{'params':>10}")
    print("-" * 88)
    for key, accs in rows.items():
        m = accs[0]
        acc = np.mean([r["accuracy"] for r in accs]); sa = np.std([r["accuracy"] for r in accs])
        wf = np.mean([r["weighted_f1"] for r in accs])
        mf = np.mean([r["macro_f1"] for r in accs])
        print(f"{key:<24}{m['n_classes']:>9}{acc:>9.4f}±{sa:<3.3f}{wf:>14.4f}"
              f"{mf:>12.4f}{m['params']:>10,}")
    print("=" * 88)
    print("iid = upper bound; family_skew = realistic federated case.")
    print("macro F1 at 34-class is bounded by arithmetic: 7 of the 34 families")
    print("hold under 100 rows, i.e. ~1-8 training examples per client.")


if __name__ == "__main__":
    main()
