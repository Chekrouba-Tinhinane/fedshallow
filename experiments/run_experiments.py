"""The experiment matrix.

Six experiments, each answering one question the paper needs answered. They are
written as data rather than as prose so that the result tables and the claims
cannot drift apart.

    python experiments/run_experiments.py --config configs/demo.yaml
    python experiments/run_experiments.py --config configs/demo.yaml --only E3

E1 and E3 are the two that carry the argument. E1 says whether federated
preprocessing was worth building. E3 says whether federation rescues a family
no single client could learn alone -- which is the question this whole setup
exists to ask, and it has no centralized analogue.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fedshallow.config import Config
from fedshallow.data.adapters import load_dataset
from fedshallow.data.partition import build_federation
from fedshallow.server import FederatedServer


def _run(cfg: Config) -> dict:
    ds = load_dataset(cfg.data, seed=cfg.seed)
    fed = build_federation(ds, cfg.partition, seed=cfg.seed)
    return FederatedServer(cfg, fed).run()


def _variant(base: Config, **paths) -> Config:
    cfg = Config.from_dict(base.to_dict())
    for path, value in paths.items():
        node, attrs = cfg, path.split("__")
        for a in attrs[:-1]:
            node = getattr(node, a)
        setattr(node, attrs[-1], value)
    return cfg


def _digest(r: dict) -> dict:
    pol = r["test"]["policies"]
    best = min(pol.values(), key=lambda x: x["cost_per_sample"])
    return {
        "auc_roc": round(r["test"]["discrimination"]["auc_roc"], 4),
        "auc_pr": round(r["test"]["discrimination"]["auc_pr"], 4),
        "ece_raw": round(r["test"]["calibration"]["uncalibrated"]["ece"], 4),
        "ece_scaled": round(r["test"]["calibration"]["temperature_scaled"]["ece"], 4),
        "temperature": round(r["calibration_fit"]["global_temperature"], 3),
        "js_mean": round(r["federation"]["heterogeneity"]["js_mean"], 3),
        "best_policy": best["policy"],
        "cost_per_sample": {k: round(v["cost_per_sample"], 4) for k, v in pol.items()},
        "f1_unweighted": {k: round(v["f1_unweighted"], 4) for k, v in pol.items()},
        "f1_worst_client": {k: round(v["f1_worst_client"], 4) for k, v in pol.items()},
        "params": r["training"]["n_parameters"],
        "rounds": r["training"]["rounds_run"],
        "releases": r["privacy_releases"]["total_releases"],
    }


# --------------------------------------------------------------------------- #

def E1_preprocessing(base: Config, seeds: list[int]) -> dict:
    """Was federated preprocessing worth building?

    Three arms: one global scaler from summed sufficient statistics, each
    client scaling with its own moments, and no scaling at all. The source
    paper's centralized ablation found scaling to be the dominant stabilizing
    step; the federated question is whether the *naive* version -- which is
    what a pipeline does by accident -- is good enough.
    """
    out = {}
    for mode in ("federated", "local", "none"):
        runs = [_digest(_run(_variant(base, preprocess__scaling=mode, seed=s))) for s in seeds]
        out[mode] = _aggregate_seeds(runs)
    return out


def E2_partition(base: Config, seeds: list[int]) -> dict:
    """How much does the partitioning regime change the conclusion?

    Reported alongside the measured JS divergence so heterogeneity is an
    observed variable rather than a hidden knob.
    """
    out = {}
    for scheme in ("iid", "volume_skew", "dirichlet", "family_skew"):
        runs = [_digest(_run(_variant(base, partition__scheme=scheme, seed=s))) for s in seeds]
        out[scheme] = _aggregate_seeds(runs)
    return out


def E3_leave_one_family_out(base: Config, seeds: list[int]) -> dict:
    """Does the federation cover a family no client trained on?

    Two arms per family. In ``none_hold`` no client has it -- the federated
    analogue of the source paper's held-out-SYN collapse. In ``one_holder`` a
    single client keeps it while everyone else does not, which asks whether one
    participant's local knowledge propagates into the shared boundary.

    This has no centralized counterpart and is the most interesting experiment
    in the matrix. Either answer is publishable: if one holder rescues the
    federation, that is an argument for federation; if it does not, that is a
    limit on what weight averaging can transfer.
    """
    ds = load_dataset(base.data, seed=base.seed)
    families = sorted({str(f) for f in np.unique(ds.family) if f != "BENIGN"})

    out = {}
    for fam in families:
        none_hold = [_digest(_run(_variant(
            base, partition__heldout_families=[fam], seed=s))) for s in seeds]
        # one holder: the family survives for a single client. Implemented by
        # giving every client one family and letting the assignment place it.
        one_holder = [_digest(_run(_variant(
            base, partition__heldout_families=[], partition__families_per_client=1,
            seed=s))) for s in seeds]
        out[fam] = {
            "no_client_has_it": _aggregate_seeds(none_hold),
            "one_client_has_it": _aggregate_seeds(one_holder),
        }
    return out


def E4_threshold_policies(base: Config, seeds: list[int]) -> dict:
    """The central claim: does the operating-point policy matter, and does the
    gap widen with skew? Swept over families-per-client, which is the cleanest
    dial on heterogeneity that keeps everything else fixed."""
    out = {}
    for fpc in (1, 2, 3):
        runs = [_digest(_run(_variant(
            base, partition__families_per_client=fpc, seed=s))) for s in seeds]
        out[f"families_per_client={fpc}"] = _aggregate_seeds(runs)
    return out


def E5_aggregator(base: Config, seeds: list[int]) -> dict:
    """Does the aggregation rule matter *relative to* the operating point?

    FedAvg gets the same tuning budget as the others, per the reproducibility
    literature's finding that a well-tuned FedAvg is usually competitive.
    """
    out = {}
    for agg in ("fedavg", "fedprox", "fedadam"):
        runs = [_digest(_run(_variant(base, train__aggregator=agg, seed=s))) for s in seeds]
        out[agg] = _aggregate_seeds(runs)
    return out


def E6_privacy_noise(base: Config, seeds: list[int]) -> dict:
    """What does DP noise cost the diagnostics?

    Not a privacy claim -- a utility measurement, sweeping sigma against
    reliability-bin resolution. Sparse bins are destroyed first, which is why
    coarser bins survive larger sigma, and the trade-off is quantified here
    rather than mentioned in passing.
    """
    out = {}
    for sigma in (0.0, 1.0, 10.0, 100.0):
        for bins in (5, 15):
            runs = [_digest(_run(_variant(
                base, eval__dp_sigma=sigma, eval__calibration_bins=bins, seed=s)))
                for s in seeds]
            out[f"sigma={sigma},bins={bins}"] = _aggregate_seeds(runs)
    return out


# --------------------------------------------------------------------------- #

def _aggregate_seeds(runs: list[dict]) -> dict:
    """Mean and std across seeds. Single-seed numbers on these benchmarks are
    not trustworthy and reporting them alone is how spurious gains survive."""
    if len(runs) == 1:
        return runs[0]
    out: dict = {}
    for key in runs[0]:
        vals = [r[key] for r in runs]
        if isinstance(vals[0], dict):
            out[key] = {k: {"mean": round(float(np.mean([v[k] for v in vals])), 4),
                            "std": round(float(np.std([v[k] for v in vals])), 4)}
                        for k in vals[0]}
        elif isinstance(vals[0], (int, float)):
            out[key] = {"mean": round(float(np.mean(vals)), 4),
                        "std": round(float(np.std(vals)), 4)}
        else:
            out[key] = vals
    return out


EXPERIMENTS = {
    "E1": ("federated vs local vs no preprocessing", E1_preprocessing),
    "E2": ("partition regimes and measured heterogeneity", E2_partition),
    "E3": ("federated leave-one-attack-family-out", E3_leave_one_family_out),
    "E4": ("threshold policies vs degree of skew", E4_threshold_policies),
    "E5": ("aggregation rules under identical preprocessing", E5_aggregator),
    "E6": ("DP noise against reliability-bin resolution", E6_privacy_noise),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", nargs="*", default=None, help="e.g. --only E1 E3")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--out", default="results/experiments.json")
    args = ap.parse_args()

    base = Config.load(args.config)
    chosen = args.only or list(EXPERIMENTS)

    results = {}
    for key in chosen:
        title, fn = EXPERIMENTS[key]
        print(f"\n{'=' * 70}\n{key}: {title}\n{'=' * 70}", flush=True)
        results[key] = {"title": title, "seeds": args.seeds, "results": fn(base, args.seeds)}
        print(json.dumps(results[key]["results"], indent=2)[:2500], flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
