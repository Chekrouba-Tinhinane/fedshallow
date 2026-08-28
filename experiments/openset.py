"""Federated open-set attack recognition.

Protocol. Some attack families are declared UNKNOWN. They are removed from every
client's train and validation split -- nobody, anywhere in the federation, ever
sees one -- but they survive in every client's test split. The detector must
then name the families it knows AND refuse to name the ones it does not.

``partition.heldout_families`` already implements exactly this asymmetry, which
is the nice part: the open-set protocol was already in the framework, it just
had not been used for open-set.

Everything crossing the wire is still a sum: class counts, class centroids,
score bounds, confusion matrices, OSCR counts. The privacy story does not change.

    python experiments/openset.py --config configs/ciciot2023.yaml \
        --unknown "Recon-OSScan,DNS_Spoofing,DoS-HTTP_Flood" --seeds 0,1,2
"""
from __future__ import annotations
import argparse, copy, json, os, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedshallow.config import Config
from fedshallow.device import resolve_device, run_local_epochs
from fedshallow.data.adapters import load_dataset
from fedshallow.data.partition import build_federation
from fedshallow.evaluate import openset_metrics as om
from fedshallow.evaluate import sketches as sk
from fedshallow.evaluate import thresholds as th
from fedshallow.fed.aggregate import weighted_average
from fedshallow.fed.stats import aggregate_moments, client_moments
from fedshallow.data.taxonomy import balanced_class_weights
from fedshallow.openset import (OpenSetShallowNet, aggregate_centroids,
                                aggregate_score_range, centroid_sketch,
                                multiclass_weighted_ce, normalize_scores,
                                score_range_sketch, unknown_score)
from fedshallow.openset_select import select_unknown_score, selection_regret
from fedshallow.seeding import derive_seed, seed_everything, torch_generator

SCORES = ["msp", "maxlogit", "energy", "centroid"]


def run(cfg: Config, unknown: list[str], seed: int) -> dict:
    DEV = resolve_device(cfg.train.device)
    cfg = Config.from_dict(cfg.to_dict())
    cfg.seed = seed
    cfg.partition.heldout_families = list(unknown)
    seed_everything(seed)

    ds = load_dataset(cfg.data, seed=seed, progress=None)
    fed = build_federation(ds, cfg.partition, seed=seed)
    fam = ds.family.astype(str)

    # class vocabulary = benign + every family NOT declared unknown
    known = sorted({f for f in np.unique(fam) if f not in set(unknown)})
    cls_index = {name: i for i, name in enumerate(known)}
    C = len(known)
    codes = np.array([cls_index.get(f, -1) for f in fam], dtype=np.int64)

    train_ids = [s.client_id for s in fed.training_clients if s.n_train > 0]

    # ---- round 0: federated scaler and class weights, as sums ---------------
    scaler = aggregate_moments([client_moments(ds.X[fed.shards[c].train_idx])
                                for c in train_ids])
    counts = np.zeros(C)
    for c in train_ids:
        idx = fed.shards[c].train_idx
        counts += np.bincount(codes[idx][codes[idx] >= 0], minlength=C)
    # Stabilized weights. Raw inverse frequency spans 5391:1 on the 34-label
    # vocabulary and makes a single rare row outweigh thousands of ordinary
    # ones; square-root inverse, normalized and capped, keeps rare classes
    # represented without letting one sample steer the round.
    w = torch.tensor(balanced_class_weights(counts,
                                            cfg.preprocess.class_weight_power,
                                            cfg.preprocess.class_weight_cap)
                     if cfg.preprocess.class_weights else np.ones(C),
                     dtype=torch.float32)
    w_dev = w.to(DEV)

    def prep(idx):
        return scaler.transform(ds.X[idx]), codes[idx]

    # ---- federated training -------------------------------------------------
    d = ds.n_features
    model = OpenSetShallowNet(d, C, cfg.model.hidden, cfg.model.activation)
    gw = model.get_weights()

    # Validation-driven model selection. Without it the last round is shipped
    # whatever it looks like, which is how a run that peaked at round 40 gets
    # reported at its round-80 value.
    def fed_val_macro_f1(weights) -> float:
        m = OpenSetShallowNet(d, C, cfg.model.hidden, cfg.model.activation)
        m.set_weights(weights)
        parts_v = []
        for c in train_ids:
            Xv, ycv = prep(fed.shards[c].val_idx)
            keep = ycv >= 0
            if keep.sum() == 0:
                continue
            lg, _ = m.logits_and_features(device=DEV, batch=cfg.eval.infer_batch_size, X=Xv[keep])
            parts_v.append(om.multiclass_sketch(ycv[keep], lg.argmax(axis=1), known))
        if not parts_v:
            return 0.0
        agg = parts_v[0]
        for q in parts_v[1:]:
            agg = agg + q
        return agg.macro_f1()

    best_f1, best_w, since = -1.0, copy.deepcopy(gw), 0
    for rnd in range(cfg.train.rounds):
        updates = []
        for c in train_ids:
            X, yc = prep(fed.shards[c].train_idx)
            keep = yc >= 0                      # unknown rows are absent anyway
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
            updates.append((wd, len(X)))
        if updates:
            gw = weighted_average(updates)

        if rnd % max(1, cfg.train.eval_every) == 0 or rnd == cfg.train.rounds - 1:
            f1 = fed_val_macro_f1(gw)
            if f1 > best_f1 + 1e-5:
                best_f1, best_w, since = f1, copy.deepcopy(gw), 0
            else:
                since += 1
            if since >= cfg.train.patience:
                break

    gw = best_w
    model.set_weights(gw)

    # ---- federated class centroids, from summed activations -----------------
    parts = []
    for c in train_ids:
        X, yc = prep(fed.shards[c].train_idx)
        keep = yc >= 0
        if keep.sum() == 0:
            continue
        _, feats = model.logits_and_features(device=DEV, batch=cfg.eval.infer_batch_size, X=X[keep])
        parts.append(centroid_sketch(feats, yc[keep], C))
    centroids = aggregate_centroids(parts)

    # ---- agree one score range per score, from client bounds ----------------
    per_client = {}
    for c in train_ids:
        Xv, ycv = prep(fed.shards[c].val_idx)
        if len(Xv) == 0:
            continue
        lg, ft = model.logits_and_features(device=DEV, batch=cfg.eval.infer_batch_size, X=Xv)
        per_client[c] = (lg, ft)
    ranges = {}
    for name in SCORES:
        rs = [score_range_sketch(unknown_score(name, lg, ft, centroids))
              for lg, ft in per_client.values()]
        ranges[name] = aggregate_score_range(rs) if rs else (0.0, 1.0)

    # ---- choose the unknown-score from VALIDATION only ----------------------
    # The validation split contains no unknowns by construction, so novelty is
    # manufactured: one known class erased from the output at a time, plus
    # synthetic off-manifold points. Real unknowns are never consulted here.
    val_lg = np.concatenate([lg for lg, _ in per_client.values()])
    val_ft = np.concatenate([ft for _, ft in per_client.values()])
    val_lb, val_X = [], []
    for c in train_ids:
        Xv, ycv = prep(fed.shards[c].val_idx)
        if len(Xv) == 0:
            continue
        val_lb.append(ycv); val_X.append(Xv)
    val_lb = np.concatenate(val_lb); val_X = np.concatenate(val_X)
    keep_v = val_lb >= 0
    sel = select_unknown_score(val_lg[keep_v], val_ft[keep_v], val_lb[keep_v],
                               centroids, C, model=model,
                               X_val_scaled=val_X[keep_v], seed=seed)

    # ---- test: every client, every score ------------------------------------
    grid = sk.make_grid(cfg.eval.threshold_grid)
    out = {"seed": seed, "n_known_classes": C, "unknown": list(unknown),
           "n_parameters": model.n_parameters, "val_macro_f1": best_f1,
           "class_names": known, "selection": sel.to_dict(), "scores": {}}

    mc_parts, ku_parts, oscr_parts = [], {n: [] for n in SCORES}, {n: [] for n in SCORES}
    for c in train_ids:
        idx = fed.shards[c].test_idx
        if len(idx) == 0:
            continue
        Xt, yct = prep(idx)
        lg, ft = model.logits_and_features(device=DEV, batch=cfg.eval.infer_batch_size, X=Xt)
        pred = lg.argmax(axis=1)
        is_unknown = yct < 0
        mc_parts.append(om.multiclass_sketch(yct[~is_unknown], pred[~is_unknown], known))
        correct = (pred == yct)
        for name in SCORES:
            s = normalize_scores(unknown_score(name, lg, ft, centroids), *ranges[name])
            ku_parts[name].append(om.known_unknown_sketch(is_unknown, s, grid))
            oscr_parts[name].append(om.oscr_sketch(is_unknown, correct, s, grid))

    mc = mc_parts[0]
    for p in mc_parts[1:]:
        mc = mc + p
    for name in SCORES:
        ku = sk.sum_sketches(ku_parts[name])
        osc = oscr_parts[name][0]
        for p in oscr_parts[name][1:]:
            osc = osc + p
        out["scores"][name] = om.openset_report(mc, ku, osc)

        # the operating-point question, now on the unknown-score: each client
        # must choose a cutoff for families nobody has ever seen
        per = {c: ku_parts[name][i] for i, c in enumerate(
            [c for c in train_ids if len(fed.shards[c].test_idx) > 0])}
        glob = th.p1_global(per, cfg.eval.cost_fp, cfg.eval.cost_fn)
        loc = th.p2_local(per, cfg.eval.cost_fp, cfg.eval.cost_fn)
        out["scores"][name]["reject_threshold"] = {
            "global": glob.global_threshold,
            "per_client_std": loc.meta["threshold_std"],
        }

    # what the validation-only choice cost against an oracle that saw the
    # real unknowns -- the only honest way to report a selection rule
    test_auroc = {n: out["scores"][n]["known_vs_unknown_auroc"] for n in SCORES}
    out["selection"]["regret"] = selection_regret(sel.chosen, test_auroc)

    # What actually ships. Config wins unless explicitly set to "auto"; the
    # selector's pick is recorded either way so a disagreement is visible.
    configured = cfg.eval.unknown_score
    deployed = sel.chosen if configured == "auto" else configured
    out["deployed_score"] = deployed
    out["deployed_regret"] = selection_regret(deployed, test_auroc)
    out["selector_disagrees_with_default"] = bool(sel.chosen != deployed)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.environ.get("FEDSHALLOW_CONFIG",
                                                       "configs/ciciot2023.yaml"))
    ap.add_argument("--unknown", default="Recon-OSScan,DNS_Spoofing,DoS-HTTP_Flood")
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()

    cfg = Config.load(a.config)
    cfg.train.rounds = cfg.train.rounds
    unknown = [u.strip() for u in a.unknown.split(",") if u.strip()]
    seeds = [int(s) for s in a.seeds.split(",")]

    results = []
    for s in seeds:
        r = run(cfg, unknown, s)
        results.append(r)
        best = max(r["scores"], key=lambda k: r["scores"][k]["oscr_auc"])
        print(f"  seed {s}: {r['n_known_classes']} known classes, "
              f"{r['n_parameters']:,} params, closed-set macro-F1="
              f"{r['scores']['msp']['closed_set']['macro_f1']:.3f}, best score={best}",
              flush=True)

    Path("results_ciciot").mkdir(exist_ok=True)
    Path("results_ciciot/openset.json").write_text(json.dumps(results, indent=2))

    print("\n" + "=" * 80)
    print(f"FEDERATED OPEN-SET   unknown = {', '.join(unknown)}   {len(seeds)} seeds")
    print("=" * 80)
    r0 = results[0]
    print(f"known classes {r0['n_known_classes']}   parameters {r0['n_parameters']:,}")
    cs = np.mean([r["scores"]["msp"]["closed_set"]["accuracy"] for r in results])
    f1 = np.mean([r["scores"]["msp"]["closed_set"]["macro_f1"] for r in results])
    print(f"closed-set (known families only): accuracy {cs:.4f}  macro-F1 {f1:.4f}")
    print("-" * 80)
    print(f"{'unknown-score':<14}{'known/unk AUROC':>18}{'OSCR AUC':>12}"
          f"{'CCR@5%FPR':>13}{'per-client tau sd':>19}")
    print("-" * 80)
    picks = [r["selection"]["chosen"] for r in results]
    reg = [r["selection"]["regret"]["regret"] for r in results]
    hit = [r["selection"]["regret"]["picked_oracle"] for r in results]
    avoided = [r["selection"]["regret"]["regret_avoided"] for r in results]

    for name in SCORES:
        auroc = np.mean([r["scores"][name]["known_vs_unknown_auroc"] for r in results])
        sd = np.std([r["scores"][name]["known_vs_unknown_auroc"] for r in results])
        oscr = np.mean([r["scores"][name]["oscr_auc"] for r in results])
        ccr = np.mean([r["scores"][name]["ccr_at_fpr_0.05"] for r in results])
        tsd = np.mean([r["scores"][name]["reject_threshold"]["per_client_std"]
                       for r in results])
        print(f"{name:<14}{auroc:>13.4f}±{sd:<4.3f}{oscr:>12.4f}{ccr:>13.4f}{tsd:>19.4f}")
    print("-" * 80)
    dep = [r["deployed_score"] for r in results]
    dreg = [r["deployed_regret"]["regret"] for r in results]
    dhit = [r["deployed_regret"]["picked_oracle"] for r in results]
    print(f"DEPLOYED SCORE (eval.unknown_score): {dep[0]}")
    print(f"  matched oracle  {sum(dhit)}/{len(dhit)} seeds")
    print(f"  regret          {np.mean(dreg):+.4f} AUROC")
    print("-" * 80)
    print("VALIDATION-BASED SELECTOR -- diagnostic only, not the deployed choice")
    print(f"  picked          {', '.join(picks)}")
    print(f"  matched oracle  {sum(hit)}/{len(hit)} seeds")
    print(f"  regret          {np.mean(reg):+.4f} AUROC vs the best score in hindsight")
    print(f"  vs worst choice {np.mean(avoided):+.4f} AUROC better than picking badly")
    print(f"  surrogates agree {sum(r['selection']['strategies_agree'] for r in results)}"
          f"/{len(results)} seeds")
    print("=" * 80)
    print("AUROC 0.5 = the score cannot tell a novel attack from a known one.")
    print("CCR@5%FPR = fraction of KNOWN attacks still named correctly while")
    print("            wrongly accepting at most 5% of the novel ones.")


if __name__ == "__main__":
    main()
