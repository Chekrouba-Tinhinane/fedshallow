"""Federated orchestration: the round loop, the evaluation protocol, the
operating-point comparison.

Phase order matters and is enforced here:

    0  preprocessing   aggregate moments -> global scaler; class weights;
                       optional mRMR. No model exists yet.
    1  training        rounds of local fitting and aggregation, with federated
                       validation driving early stopping and checkpointing.
    2  calibration     federated temperature scaling on validation only.
    3  operating point P1-P4 fitted on validation.
    4  test            every policy scored once on held-out counts.

Validation is what selects; test is touched once, at the end, per policy. The
run record carries the number of aggregate releases, because in a federated
system every validation round is a release and pretending otherwise is how
privacy budgets get spent without anyone noticing.
"""

from __future__ import annotations

import copy
import time
from collections import OrderedDict

import numpy as np

from .client import Client
from .config import Config
from .data.partition import Federation
from .evaluate import calibration as cal
from .evaluate import curves, sketches as sk, thresholds as th
from .fed.aggregate import build_aggregator
from .fed.dp import DPAccountantStub
from .fed.mrmr import aggregate_histograms, select_features
from .fed.stats import Scaler, aggregate_class_weights, aggregate_moments
from .model import ShallowNet, count_parameters
from .seeding import environment_fingerprint, seed_everything


class FederatedServer:
    def __init__(self, cfg: Config, federation: Federation):
        cfg.validate()
        # Before anything else: the model is initialized from torch's global
        # RNG, so seeding has to happen ahead of the first ShallowNet.
        seed_everything(cfg.seed, strict=cfg.strict_determinism)
        self.cfg = cfg
        self.federation = federation
        self.rng = np.random.default_rng(cfg.seed)
        self.accountant = DPAccountantStub()

        self.clients = {s.client_id: Client(s, federation.dataset, cfg)
                        for s in federation.shards}
        self.training_ids = [s.client_id for s in federation.training_clients if s.n_train > 0]
        self.unseen_ids = [s.client_id for s in federation.unseen_clients]

        self.scaler: Scaler | None = None
        self.feature_idx: np.ndarray | None = None
        self.w_pos = self.w_neg = 1.0
        self.global_prevalence = 0.0
        self.weights: OrderedDict | None = None
        self.best_weights: OrderedDict | None = None
        self.history: list[dict] = []

        self.grid = sk.make_grid(cfg.eval.threshold_grid)
        self.bin_edges = sk.make_bins(cfg.eval.calibration_bins)
        self.temp_grid = sk.make_temperature_grid(
            cfg.eval.temperature_min, cfg.eval.temperature_max, cfg.eval.temperature_steps)

    # ------------------------------------------------------------------ #
    # phase 0
    # ------------------------------------------------------------------ #

    def fit_preprocessing(self) -> dict:
        p = self.cfg.preprocess
        info: dict = {"scaling": p.scaling}

        sketches = [self.clients[c].moments() for c in self.training_ids]
        self.scaler = aggregate_moments(sketches, dp_sigma=self.cfg.eval.dp_sigma, rng=self.rng)
        self.accountant.record("moments")

        counts = [self.clients[c].label_counts() for c in self.training_ids]
        w_pos, w_neg, agg = aggregate_class_weights(counts)
        self.accountant.record("label_counts")
        self.global_prevalence = agg.prevalence
        if p.class_weights:
            self.w_pos, self.w_neg = w_pos, w_neg
        info.update({"w_pos": self.w_pos, "w_neg": self.w_neg,
                     "global_prevalence": agg.prevalence,
                     "n_train_total": agg.total})

        # the scaler must exist before histograms, since the MI grid is defined
        # in scaled space -- this ordering is load-bearing, not incidental
        for c in self.training_ids:
            self.clients[c].set_preprocessing(self.scaler, None)

        if p.feature_selection and p.n_features:
            hists = [self.clients[c].mi_histograms() for c in self.training_ids]
            agg_h = aggregate_histograms(hists, dp_sigma=self.cfg.eval.dp_sigma, rng=self.rng)
            self.accountant.record("mi_histograms")
            chosen, detail = select_features(agg_h, p.n_features, p.mrmr_beta)
            self.feature_idx = np.array(chosen, dtype=int)
            info["selected_features"] = chosen
            info["selection_mode"] = detail["mode"]

        for c in self.clients:
            self.clients[c].set_preprocessing(self.scaler, self.feature_idx)

        info["n_features_used"] = int(
            len(self.feature_idx) if self.feature_idx is not None
            else self.federation.dataset.n_features)
        return info

    # ------------------------------------------------------------------ #
    # phase 1
    # ------------------------------------------------------------------ #

    def _new_model(self) -> ShallowNet:
        d = int(len(self.feature_idx) if self.feature_idx is not None
                else self.federation.dataset.n_features)
        return ShallowNet(d, self.cfg.model.hidden, self.cfg.model.activation,
                          self.cfg.model.dropout)

    def _federated_val_loss(self, weights: OrderedDict) -> float:
        total, n = 0.0, 0
        for c in self.training_ids:
            s, k = self.clients[c].val_loss(weights, self.w_pos, self.w_neg)
            total += s
            n += k
        self.accountant.record("val_loss")
        return total / n if n else float("inf")

    def train(self) -> dict:
        t = self.cfg.train
        seed_everything(self.cfg.seed, strict=self.cfg.strict_determinism)
        torch_model = self._new_model()
        self.weights = torch_model.get_weights()
        aggregator = build_aggregator(
            t.aggregator, mu=t.fedprox_mu, server_lr=t.server_lr)
        prox_mu = t.fedprox_mu if t.aggregator == "fedprox" else 0.0

        best_loss, best_round, since_improve = float("inf"), -1, 0
        started = time.time()

        for rnd in range(t.rounds):
            k = max(1, int(round(t.client_fraction * len(self.training_ids))))
            selected = self.rng.choice(self.training_ids, size=k, replace=False)

            updates = []
            for cid in selected:
                w, n = self.clients[int(cid)].fit(
                    copy.deepcopy(self.weights), self.w_pos, self.w_neg,
                    prox_mu, round_idx=rnd)
                if n > 0:
                    updates.append((w, n))
            if not updates:
                continue

            self.weights = aggregator.step(self.weights, updates)

            record = {"round": rnd, "n_selected": len(updates)}
            if rnd % t.eval_every == 0 or rnd == t.rounds - 1:
                # validation runs on *all* training clients, not just the ones
                # sampled this round, so the selection signal does not drift
                # with the sampling
                loss = self._federated_val_loss(self.weights)
                record["val_loss"] = loss
                if loss < best_loss - 1e-6:
                    best_loss, best_round, since_improve = loss, rnd, 0
                    self.best_weights = copy.deepcopy(self.weights)
                else:
                    since_improve += 1
            self.history.append(record)

            if since_improve >= t.patience:
                break

        if self.best_weights is None:
            self.best_weights = copy.deepcopy(self.weights)

        return {
            "rounds_run": len(self.history),
            "best_round": best_round,
            "best_val_loss": best_loss,
            "wall_seconds": time.time() - started,
            "aggregator": t.aggregator,
            "n_parameters": count_parameters(
                int(len(self.feature_idx) if self.feature_idx is not None
                    else self.federation.dataset.n_features),
                self.cfg.model.hidden),
            "bytes_per_client_per_round": 4 * count_parameters(
                int(len(self.feature_idx) if self.feature_idx is not None
                    else self.federation.dataset.n_features),
                self.cfg.model.hidden),
        }

    # ------------------------------------------------------------------ #
    # phase 2
    # ------------------------------------------------------------------ #

    def calibrate(self) -> dict:
        """Federated temperature scaling, plus per-client and shrunken variants.

        Three temperatures are produced for every client: the global one from
        the summed NLL, the client's own, and the shrinkage of the two. Which
        one gets installed is a config decision; all three are recorded so the
        comparison is available afterwards without a rerun.
        """
        w = self.best_weights
        criterion = self.cfg.eval.temperature_criterion

        parts = {c: self.clients[c].temperature_sketch(w, "val", self.temp_grid)
                 for c in self.training_ids}
        total = sk.sum_sketches(list(parts.values()),
                                dp_sigma=self.cfg.eval.dp_sigma, rng=self.rng)
        self.accountant.record("temperature_nll")
        t_nll, nll_detail = cal.fit_temperature(total)

        # Every criterion is computed, not just the selected one, so a
        # disagreement between them is visible in the run record instead of
        # being hidden behind whichever number the config happened to pick.
        cal_parts = {c: self.clients[c].temperature_calibration_sketch(
                        w, "val", self.temp_grid, self.bin_edges)
                     for c in self.training_ids}
        cal_total = sk.sum_sketches(list(cal_parts.values()),
                                    dp_sigma=self.cfg.eval.dp_sigma, rng=self.rng)
        self.accountant.record("temperature_calibration")
        t_ece, ece_detail = cal.fit_temperature_by_criterion(cal_total, "ece")
        t_brier, brier_detail = cal.fit_temperature_by_criterion(cal_total, "brier")

        t_global = {"nll": t_nll, "ece": t_ece, "brier": t_brier}[criterion]
        detail = {"nll": nll_detail, "ece": ece_detail, "brier": brier_detail}[criterion]
        detail = dict(detail)
        detail.setdefault("nll_at_unit", nll_detail["nll_at_unit"])
        detail.setdefault("nll_at_best", nll_detail["nll_at_best"])

        per_client = {}
        for c in self.training_ids + self.unseen_ids:
            if c in parts and parts[c].n > 0:
                t_local, _ = cal.fit_temperature(parts[c])
                n_local = parts[c].n
            else:
                t_local, n_local = t_global, 0
            per_client[c] = {
                "local": float(t_local),
                "global": float(t_global),
                "shrunk": cal.shrink_temperature(
                    t_local, t_global, n_local, self.cfg.eval.shrinkage_kappa),
                "n_val": int(n_local),
            }

        for c, entry in per_client.items():
            self.clients[c].temperature = entry["shrunk"]

        return {"global_temperature": t_global,
                "criterion": criterion,
                "temperature_by_criterion": {"nll": t_nll, "ece": t_ece,
                                             "brier": t_brier},
                "criteria_agree": bool(
                    max(t_nll, t_ece, t_brier) / max(min(t_nll, t_ece, t_brier), 1e-9)
                    < 1.10),
                "ece_at_unit": ece_detail["ece_at_unit"],
                "ece_at_best": ece_detail["ece_at_best"],
                "brier_at_unit": brier_detail["brier_at_unit"],
                "brier_at_best": brier_detail["brier_at_best"],
                "nll_at_unit": detail["nll_at_unit"],
                "nll_at_best": detail["nll_at_best"],
                "improved": detail["improved"],
                "per_client": per_client}

    # ------------------------------------------------------------------ #
    # sketch collection helpers
    # ------------------------------------------------------------------ #

    def collect_confusion(self, split: str, ids: list[int], temperature=None,
                          prior_correct: bool = False) -> dict[int, sk.ConfusionSketch]:
        out = {}
        for c in ids:
            target = self.clients[c].local_prevalence("val") if prior_correct else None
            s = self.clients[c].confusion_sketch(
                self.best_weights, split, self.grid, temperature, target)
            if s.n > 0:
                out[c] = s
        self.accountant.record(f"confusion_{split}")
        return out

    def collect_calibration(self, split: str, ids: list[int],
                            temperature=None) -> dict[int, sk.CalibrationSketch]:
        out = {}
        for c in ids:
            s = self.clients[c].calibration_sketch(
                self.best_weights, split, self.bin_edges, temperature)
            if s.n > 0:
                out[c] = s
        self.accountant.record(f"calibration_{split}")
        return out

    # ------------------------------------------------------------------ #
    # phases 3 and 4
    # ------------------------------------------------------------------ #

    def select_operating_points(self) -> dict[str, th.ThresholdPolicy]:
        e = self.cfg.eval
        val_raw = self.collect_confusion("val", self.training_ids, temperature=1.0)
        val_cal = self.collect_confusion("val", self.training_ids, prior_correct=True)

        return {
            # baselines a competent practitioner would actually ship, so that
            # the per-client policies are not measured against a straw man
            "P0_fixed_0.5": th.p0_fixed(val_raw, 0.5),
            "P1b_global_f1": th.p1b_global_f1(val_raw, e.dp_sigma, self.rng),
            "P1c_global_youden": th.p1c_global_youden(val_raw, e.dp_sigma, self.rng),
            "P1_global": th.p1_global(val_raw, e.cost_fp, e.cost_fn, e.max_fpr,
                                      e.dp_sigma, self.rng),
            "P2_local": th.p2_local(val_raw, e.cost_fp, e.cost_fn, e.max_fpr),
            "P3_shrunk": th.p3_shrunk(val_raw, e.cost_fp, e.cost_fn,
                                      e.shrinkage_kappa, e.max_fpr, e.dp_sigma, self.rng),
            "P4_calibrated_cost": th.p4_calibrated_cost(val_cal, e.cost_fp, e.cost_fn),
        }

    def test(self, policies: dict[str, th.ThresholdPolicy]) -> dict:
        e = self.cfg.eval
        test_raw = self.collect_confusion("test", self.training_ids, temperature=1.0)
        test_cal = self.collect_confusion("test", self.training_ids, prior_correct=True)

        results = {}
        for name, pol in policies.items():
            sketches = test_cal if name == "P4_calibrated_cost" else test_raw
            results[name] = th.evaluate_policy(pol, sketches, e.cost_fp, e.cost_fn)

        pooled = sk.sum_sketches(list(test_raw.values()))
        pooled_cal = sk.sum_sketches(list(test_cal.values()))

        cal_raw = sk.sum_sketches(list(
            self.collect_calibration("test", self.training_ids, temperature=1.0).values()))
        cal_scaled = sk.sum_sketches(list(
            self.collect_calibration("test", self.training_ids).values()))

        out = {
            "policies": results,
            "discrimination": {
                "auc_roc": curves.auc_roc(pooled),
                "auc_pr": curves.auc_pr(pooled),
                "auc_roc_prior_corrected": curves.auc_roc(pooled_cal),
                "n_test": int(pooled.n),
                "prevalence": pooled.prevalence,
            },
            "calibration": {
                "uncalibrated": cal.calibration_report(cal_raw),
                "temperature_scaled": cal.calibration_report(cal_scaled),
            },
        }

        if self.unseen_ids:
            unseen = self.collect_confusion("test", self.unseen_ids, temperature=1.0)
            if unseen:
                out["unseen_clients"] = {
                    name: th.evaluate_policy(pol, unseen, e.cost_fp, e.cost_fn)
                    for name, pol in policies.items()
                }
        return out

    # ------------------------------------------------------------------ #

    def run(self) -> dict:
        prep = self.fit_preprocessing()
        train = self.train()
        calib = self.calibrate()
        policies = self.select_operating_points()
        test = self.test(policies)
        return {
            "config": self.cfg.to_dict(),
            "config_hash": self.cfg.hash(),
            "environment": environment_fingerprint(),
            "federation": self.federation.describe(),
            "preprocessing": prep,
            "training": train,
            "calibration_fit": calib,
            "operating_points": {k: v.to_dict() for k, v in policies.items()},
            "test": test,
            "history": self.history,
            "privacy_releases": self.accountant.summary(),
        }
