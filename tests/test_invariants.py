"""The invariants that make the federated protocol trustworthy.

Each test here pins a claim the framework makes about itself. If one of these
fails, a results table produced by this code is not comparable to a centralized
one, and the difference would otherwise show up as a mysterious accuracy gap
that gets blamed on heterogeneity.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import pytest
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)

from fedshallow.config import Config, DataConfig, PartitionConfig
from fedshallow.data.adapters import load_dataset
from fedshallow.data.partition import build_federation
from fedshallow.evaluate import calibration as cal
from fedshallow.evaluate import curves, sketches as sk, thresholds as th
from fedshallow.fed.stats import (aggregate_class_weights, aggregate_moments,
                                  client_label_counts, client_moments)


# --------------------------------------------------------------------------- #
# 1. federated preprocessing == centralized preprocessing
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("n_clients,skew", [(3, False), (17, True)])
def test_federated_moments_equal_centralized(n_clients, skew):
    """The load-bearing claim: a scaler fitted from summed sufficient
    statistics is the scaler you would have fitted on the pooled data.

    Checked under extreme volume skew too, because that is where a naive
    average-of-client-means would silently diverge.
    """
    rng = np.random.default_rng(0)
    X = rng.normal(3.0, 7.0, size=(5000, 12)) * rng.uniform(0.1, 40, size=12)

    if skew:
        sizes = (np.geomspace(5, 3000, n_clients)).astype(int)
        sizes = (sizes * len(X) / sizes.sum()).astype(int)
        sizes[-1] += len(X) - sizes.sum()
    else:
        sizes = np.full(n_clients, len(X) // n_clients)
        sizes[-1] += len(X) - sizes.sum()

    shards, start = [], 0
    for s in sizes:
        shards.append(X[start:start + s])
        start += s

    fed = aggregate_moments([client_moments(s) for s in shards if len(s)])

    np.testing.assert_allclose(fed.mean, X.mean(axis=0), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(fed.std, X.std(axis=0), rtol=1e-7, atol=1e-8)


def test_federated_class_weights_equal_centralized():
    rng = np.random.default_rng(1)
    y = (rng.random(9_000) < 0.03).astype(int)   # heavily imbalanced, as in DDoS data
    parts = np.array_split(y, 11)

    w_pos, w_neg, agg = aggregate_class_weights([client_label_counts(p) for p in parts])

    assert agg.total == len(y)
    assert agg.n_pos == int(y.sum())
    assert w_pos == pytest.approx(len(y) / (2 * y.sum()))
    assert w_neg == pytest.approx(len(y) / (2 * (len(y) - y.sum())))


def test_scaler_transform_standardizes():
    rng = np.random.default_rng(2)
    X = rng.normal(-4.0, 3.0, size=(2000, 5))
    scaler = aggregate_moments([client_moments(X[:800]), client_moments(X[800:])])
    Z = scaler.transform(X)
    np.testing.assert_allclose(Z.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(Z.std(axis=0), 1.0, atol=1e-4)


def test_constant_feature_does_not_divide_by_zero():
    X = np.hstack([np.random.default_rng(3).normal(size=(500, 2)), np.full((500, 1), 7.0)])
    scaler = aggregate_moments([client_moments(X)])
    assert np.isfinite(scaler.transform(X)).all()
    assert scaler.std[-1] == 1.0


# --------------------------------------------------------------------------- #
# 2. curves reconstructed from summed counts == curves from pooled scores
# --------------------------------------------------------------------------- #

def _scores(n=6000, seed=4, prevalence=0.2):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(int)
    p = np.clip(rng.normal(np.where(y == 1, 0.72, 0.28), 0.17), 1e-6, 1 - 1e-6)
    return y, p


def test_confusion_counts_are_additive_and_match_pooled():
    y, p = _scores()
    grid = sk.make_grid(401)

    pooled = sk.confusion_sketch(y, p, grid)
    parts = [sk.confusion_sketch(y[i::7], p[i::7], grid) for i in range(7)]
    summed = sk.sum_sketches(parts)

    np.testing.assert_array_equal(summed.tp, pooled.tp)
    np.testing.assert_array_equal(summed.fp, pooled.fp)
    np.testing.assert_array_equal(summed.fn, pooled.fn)
    np.testing.assert_array_equal(summed.tn, pooled.tn)


def test_counts_agree_with_bruteforce_at_each_threshold():
    y, p = _scores(n=1200, seed=5)
    grid = sk.make_grid(51)
    s = sk.confusion_sketch(y, p, grid)
    for i, tau in enumerate(grid):
        pred = (p >= tau).astype(int)
        assert s.tp[i] == int(((pred == 1) & (y == 1)).sum())
        assert s.fp[i] == int(((pred == 1) & (y == 0)).sum())
        assert s.fn[i] == int(((pred == 0) & (y == 1)).sum())
        assert s.tn[i] == int(((pred == 0) & (y == 0)).sum())


def test_auc_from_counts_matches_sklearn():
    """Agreement is limited only by grid resolution, so it tightens as the grid
    refines -- which is the property that justifies calling the result exact."""
    y, p = _scores(n=20_000, seed=6)
    reference = roc_auc_score(y, p)

    coarse = curves.auc_roc(sk.confusion_sketch(y, p, sk.make_grid(21)))
    fine = curves.auc_roc(sk.confusion_sketch(y, p, sk.make_grid(2001)))

    assert abs(fine - reference) < 1e-3
    assert abs(fine - reference) <= abs(coarse - reference) + 1e-9


def test_auc_pr_from_counts_matches_sklearn():
    y, p = _scores(n=20_000, seed=7, prevalence=0.08)
    ref = average_precision_score(y, p)
    got = curves.auc_pr(sk.confusion_sketch(y, p, sk.make_grid(2001)))
    assert abs(got - ref) < 0.02


def test_federated_auc_equals_centralized_auc():
    """The end-to-end claim, stated as one assertion: ten clients that never
    share a row reconstruct the pooled ROC-AUC."""
    y, p = _scores(n=30_000, seed=8)
    grid = sk.make_grid(2001)
    parts = [sk.confusion_sketch(y[i::10], p[i::10], grid) for i in range(10)]
    federated = curves.auc_roc(sk.sum_sketches(parts))
    assert abs(federated - roc_auc_score(y, p)) < 1e-3


# --------------------------------------------------------------------------- #
# 3. calibration
# --------------------------------------------------------------------------- #

def test_ece_matches_direct_computation():
    y, p = _scores(n=8000, seed=9)
    edges = sk.make_bins(15)
    s = sk.calibration_sketch(y, p, edges)

    j = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
    direct = 0.0
    for b in range(len(edges) - 1):
        m = j == b
        if m.sum() == 0:
            continue
        direct += (m.sum() / len(y)) * abs(y[m].mean() - p[m].mean())

    assert cal.expected_calibration_error(s) == pytest.approx(direct, abs=1e-12)


def test_brier_matches_sklearn():
    y, p = _scores(n=8000, seed=10)
    s = sk.calibration_sketch(y, p, sk.make_bins(15))
    assert cal.brier_score(s) == pytest.approx(brier_score_loss(y, p), abs=1e-9)


def test_calibration_sketches_are_additive():
    y, p = _scores(n=5000, seed=11)
    edges = sk.make_bins(20)
    pooled = sk.calibration_sketch(y, p, edges)
    summed = sk.sum_sketches([sk.calibration_sketch(y[i::4], p[i::4], edges) for i in range(4)])
    np.testing.assert_array_equal(summed.count, pooled.count)
    np.testing.assert_allclose(summed.sum_p, pooled.sum_p)
    np.testing.assert_allclose(summed.sum_y, pooled.sum_y)


def test_federated_temperature_recovers_known_miscalibration():
    """Take well-calibrated logits, deliberately overconfident them by 2.5x,
    and check that the summed-NLL argmin finds its way back."""
    rng = np.random.default_rng(12)
    n = 40_000
    true_logit = rng.normal(0, 2.0, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-true_logit))).astype(int)
    observed = true_logit * 2.5          # overconfident by construction

    grid = sk.make_temperature_grid(0.25, 6.0, 200)
    parts = [sk.temperature_sketch(y[i::8], observed[i::8], grid) for i in range(8)]
    T, detail = cal.fit_temperature(sk.sum_sketches(parts))

    assert T == pytest.approx(2.5, rel=0.08)
    assert detail["improved"]


def test_temperature_scaling_preserves_ranking():
    """Temperature scaling cannot change the ordering of scores, so it cannot
    change AUC. This is why it is safe to apply before choosing a threshold."""
    rng = np.random.default_rng(13)
    logits = rng.normal(0, 3, 5000)
    y = (rng.random(5000) < 1 / (1 + np.exp(-logits))).astype(int)
    a = roc_auc_score(y, cal.apply_temperature(logits, 1.0))
    b = roc_auc_score(y, cal.apply_temperature(logits, 3.7))
    assert a == pytest.approx(b, abs=1e-12)


def test_prior_correction_moves_probabilities_the_right_way():
    p = np.array([0.1, 0.3, 0.5, 0.9])
    up = cal.prior_correct(p, train_prior=0.5, target_prior=0.9)
    down = cal.prior_correct(p, train_prior=0.5, target_prior=0.1)
    assert np.all(up > p)
    assert np.all(down < p)
    # a no-op prior shift must be exactly a no-op
    np.testing.assert_allclose(cal.prior_correct(p, 0.37, 0.37), p, atol=1e-12)


# --------------------------------------------------------------------------- #
# 4. partitioning and leakage
# --------------------------------------------------------------------------- #

def _federation(**overrides):
    dcfg = DataConfig(adapter="synthetic", synthetic_rows=12_000,
                      synthetic_features=16, synthetic_families=6)
    ds = load_dataset(dcfg, seed=0)
    pcfg = PartitionConfig(**{"scheme": "family_skew", "n_clients": 8, **overrides})
    return ds, build_federation(ds, pcfg, seed=0)


def test_splits_are_disjoint_within_every_client():
    ds, fed = _federation()
    for s in fed.shards:
        allidx = np.concatenate([s.train_idx, s.val_idx, s.test_idx])
        assert len(allidx) == len(set(allidx.tolist())), "a row appears in two splits"


def test_clients_do_not_share_rows():
    ds, fed = _federation()
    seen = set()
    for s in fed.shards:
        idx = set(np.concatenate([s.train_idx, s.val_idx, s.test_idx]).tolist())
        assert not (seen & idx), "two clients hold the same row"
        seen |= idx


def test_held_out_family_absent_from_train_and_val_but_present_in_test():
    ds, fed = _federation(heldout_families=["SynLike"])
    fam = ds.family.astype(str)
    in_test = 0
    for s in fed.shards:
        assert "SynLike" not in set(fam[s.train_idx]), "held-out family leaked into training"
        assert "SynLike" not in set(fam[s.val_idx]), "held-out family leaked into validation"
        in_test += int((fam[s.test_idx] == "SynLike").sum())
    assert in_test > 0, "held-out family vanished entirely; nothing would be tested"


def test_family_skew_produces_more_heterogeneity_than_iid():
    _, skewed = _federation(scheme="family_skew", families_per_client=1)
    _, iid = _federation(scheme="iid")
    assert skewed.heterogeneity["js_mean"] > iid.heterogeneity["js_mean"]


def test_partitioning_is_deterministic_given_the_seed():
    _, a = _federation()
    _, b = _federation()
    for s1, s2 in zip(a.shards, b.shards):
        np.testing.assert_array_equal(s1.train_idx, s2.train_idx)


def test_unseen_clients_are_excluded_from_training_set():
    _, fed = _federation(heldout_clients=2)
    assert len(fed.unseen_clients) == 2
    assert len(fed.training_clients) == 6


# --------------------------------------------------------------------------- #
# 5. operating-point policies
# --------------------------------------------------------------------------- #

def _client_sketches(prevalences, n=4000, seed=20):
    rng = np.random.default_rng(seed)
    grid = sk.make_grid(201)
    out = {}
    for cid, pi in enumerate(prevalences):
        y = (rng.random(n) < pi).astype(int)
        p = np.clip(rng.normal(np.where(y == 1, 0.65, 0.35), 0.2), 1e-6, 1 - 1e-6)
        out[cid] = sk.confusion_sketch(y, p, grid)
    return out


def test_local_policy_differs_from_global_under_prevalence_skew():
    """If every client had the same optimal cut there would be nothing to
    study. This pins that the problem is real for the shipped defaults."""
    sketches = _client_sketches([0.01, 0.05, 0.30, 0.70])
    glob = th.p1_global(sketches, cost_fp=1.0, cost_fn=5.0)
    loc = th.p2_local(sketches, cost_fp=1.0, cost_fn=5.0)
    assert loc.meta["threshold_std"] > 0.02
    assert len(set(loc.per_client.values())) > 1
    assert any(abs(loc.per_client[c] - glob.global_threshold) > 0.02 for c in sketches)


def test_shrinkage_lies_between_local_and_global():
    sketches = _client_sketches([0.02, 0.4, 0.8])
    glob = th.p1_global(sketches, 1.0, 5.0)
    loc = th.p2_local(sketches, 1.0, 5.0)
    shr = th.p3_shrunk(sketches, 1.0, 5.0, kappa=2000.0)
    for c in sketches:
        lo, hi = sorted([loc.per_client[c], glob.global_threshold])
        assert lo - 1e-9 <= shr.per_client[c] <= hi + 1e-9


def test_shrinkage_limits_are_correct():
    sketches = _client_sketches([0.05, 0.5])
    glob = th.p1_global(sketches, 1.0, 5.0).global_threshold
    loc = th.p2_local(sketches, 1.0, 5.0).per_client

    almost_global = th.p3_shrunk(sketches, 1.0, 5.0, kappa=1e12)
    almost_local = th.p3_shrunk(sketches, 1.0, 5.0, kappa=1e-9)
    for c in sketches:
        assert almost_global.per_client[c] == pytest.approx(glob, abs=1e-6)
        assert almost_local.per_client[c] == pytest.approx(loc[c], abs=1e-6)


def test_closed_form_threshold_follows_the_cost_ratio():
    sketches = _client_sketches([0.2, 0.2])
    assert th.p4_calibrated_cost(sketches, 1.0, 9.0).global_threshold == pytest.approx(0.1)
    assert th.p4_calibrated_cost(sketches, 1.0, 1.0).global_threshold == pytest.approx(0.5)


def test_cost_objective_is_minimized_by_the_chosen_threshold():
    sketches = _client_sketches([0.15])
    s = sketches[0]
    op = curves.best_by_cost(s, cost_fp=1.0, cost_fn=4.0)
    all_costs = 1.0 * s.fp + 4.0 * s.fn
    assert op.cost(1.0, 4.0) == pytest.approx(all_costs.min())


def test_fpr_constraint_is_respected_when_feasible():
    sketches = _client_sketches([0.2])
    op = curves.best_by_cost(sketches[0], 1.0, 5.0, max_fpr=0.05)
    assert op.fpr <= 0.05 + 1e-9


def test_policy_evaluation_reports_both_weightings():
    sketches = _client_sketches([0.02, 0.5])
    pol = th.p1_global(sketches, 1.0, 5.0)
    rep = th.evaluate_policy(pol, sketches, 1.0, 5.0)
    for key in ("f1_weighted", "f1_unweighted", "f1_worst_client",
                "worst_client_cost_per_sample"):
        assert key in rep


# --------------------------------------------------------------------------- #
# 6. differential privacy knob
# --------------------------------------------------------------------------- #

def test_dp_noise_degrades_curves_monotonically_in_expectation():
    """Not a privacy proof -- a utility measurement. Establishes that the knob
    does something, so the noise/bin-resolution sweep is measuring a real
    effect rather than a no-op."""
    y, p = _scores(n=20_000, seed=30)
    grid = sk.make_grid(201)
    parts = [sk.confusion_sketch(y[i::5], p[i::5], grid) for i in range(5)]
    clean = curves.auc_roc(sk.sum_sketches(parts))

    errs = []
    for sigma in (5.0, 200.0):
        trials = [abs(curves.auc_roc(sk.sum_sketches(
            parts, dp_sigma=sigma, rng=np.random.default_rng(s))) - clean)
            for s in range(12)]
        errs.append(np.mean(trials))
    assert errs[1] > errs[0]


def test_zero_sigma_is_exactly_a_no_op():
    y, p = _scores(n=3000, seed=31)
    grid = sk.make_grid(101)
    parts = [sk.confusion_sketch(y[i::3], p[i::3], grid) for i in range(3)]
    a = sk.sum_sketches(parts)
    b = sk.sum_sketches(parts, dp_sigma=0.0, rng=np.random.default_rng(0))
    np.testing.assert_array_equal(a.tp, b.tp)


# --------------------------------------------------------------------------- #
# 7. config
# --------------------------------------------------------------------------- #

def test_config_hash_is_stable_and_sensitive():
    a, b = Config(), Config()
    assert a.hash() == b.hash()
    b.model.hidden = 128
    assert a.hash() != b.hash()


def test_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown config keys"):
        Config.from_dict({"model": {"hidden": 32, "widht": 4}})


def test_config_validates_split_fractions():
    cfg = Config()
    cfg.partition.train_frac = 0.9
    with pytest.raises(ValueError, match="sum to 1.0"):
        cfg.validate()


# --------------------------------------------------------------------------- #
# 8. reproducibility
#
# These exist because the framework shipped without them and was wrong. Two
# runs of config 5d551c0c1f385b80 on different machines produced ROC-AUC 0.9564
# and 0.9557: numpy was seeded so the data, partition and heterogeneity matched
# exactly, but torch was not, leaving model initialization and every shuffle to
# an unset global RNG. A matching config hash has to mean a matching run.
# --------------------------------------------------------------------------- #

from fedshallow.seeding import derive_seed, seed_everything  # noqa: E402
from fedshallow.server import FederatedServer  # noqa: E402


def _tiny_config(**over):
    from fedshallow.config import Config
    cfg = Config.from_dict({
        "seed": 7,
        "data": {"adapter": "synthetic", "synthetic_rows": 6000,
                 "synthetic_features": 12, "synthetic_families": 5},
        "partition": {"scheme": "family_skew", "n_clients": 5,
                      "families_per_client": 2},
        "model": {"hidden": 16},
        "train": {"rounds": 3, "local_epochs": 1, "batch_size": 256},
        "eval": {"threshold_grid": 101, "calibration_bins": 10,
                 "temperature_steps": 32},
    })
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def _run(cfg):
    ds = load_dataset(cfg.data, seed=cfg.seed)
    fed = build_federation(ds, cfg.partition, seed=cfg.seed)
    return FederatedServer(cfg, fed).run()


def test_same_config_gives_same_trained_model():
    """The claim the config hash makes, asserted end to end."""
    a, b = _run(_tiny_config()), _run(_tiny_config())
    assert a["config_hash"] == b["config_hash"]
    assert a["test"]["discrimination"]["auc_roc"] == pytest.approx(
        b["test"]["discrimination"]["auc_roc"], abs=1e-9)
    assert a["training"]["best_val_loss"] == pytest.approx(
        b["training"]["best_val_loss"], abs=1e-9)
    assert a["calibration_fit"]["global_temperature"] == pytest.approx(
        b["calibration_fit"]["global_temperature"], abs=1e-12)


def test_different_seed_gives_a_different_model():
    """The other half: seeding must not have flattened the run into a constant."""
    a = _run(_tiny_config())
    b = _run(_tiny_config(seed=8))
    assert a["config_hash"] != b["config_hash"]
    assert a["training"]["best_val_loss"] != pytest.approx(
        b["training"]["best_val_loss"], abs=1e-9)


def test_client_seeds_do_not_depend_on_visit_order():
    """Derived per-(client, round) seeds, not a shared stream.

    With client_fraction < 1 the sampled set varies, so a shared stream would
    make each client's update depend on how many others were drawn first.
    """
    assert derive_seed(42, 3, 0) == derive_seed(42, 3, 0)
    assert derive_seed(42, 3, 0) != derive_seed(42, 7, 0)
    assert derive_seed(42, 3, 0) != derive_seed(42, 3, 1)
    assert derive_seed(42, 3, 0) != derive_seed(43, 3, 0)


def test_seed_everything_pins_torch_initialization():
    seed_everything(123)
    a = torch.randn(64)
    seed_everything(123)
    assert torch.equal(a, torch.randn(64))


def test_partial_participation_is_reproducible():
    cfg = _tiny_config()
    cfg.train.client_fraction = 0.6
    a, b = _run(cfg), _run(_tiny_config())
    b_cfg = _tiny_config(); b_cfg.train.client_fraction = 0.6
    b = _run(b_cfg)
    assert a["training"]["best_val_loss"] == pytest.approx(
        b["training"]["best_val_loss"], abs=1e-9)


def test_run_records_environment_fingerprint():
    """A number that will not reproduce should be traceable to the environment
    rather than blamed on the code."""
    r = _run(_tiny_config())
    for key in ("torch", "numpy", "torch_threads"):
        assert key in r["environment"]


# --------------------------------------------------------------------------- #
# 9. the degenerate local threshold
#
# Surfaced by an actual run: P2_local reported F1_worst = 0.0000 while its
# pooled cost looked competitive. A client whose validation split holds almost
# no positives fits a threshold to noise and can deploy one that predicts a
# single class. The framework must expose that rather than average it away.
# --------------------------------------------------------------------------- #

def test_degenerate_local_split_is_flagged_not_silently_defaulted():
    grid = sk.make_grid(101)
    rng = np.random.default_rng(77)
    y = np.zeros(500, int)                       # a client that saw no attacks
    p = rng.random(500) * 0.3
    sketches = {0: sk.confusion_sketch(y, p, grid),
                1: sk.confusion_sketch((rng.random(500) < 0.4).astype(int),
                                       rng.random(500), grid)}
    pol = th.p2_local(sketches, 1.0, 5.0)
    assert pol.meta["detail"][0]["degenerate"] is True
    assert pol.meta["detail"][1]["degenerate"] is False


def test_shrinkage_defers_entirely_when_local_evidence_is_unusable():
    grid = sk.make_grid(101)
    rng = np.random.default_rng(78)
    sketches = {0: sk.confusion_sketch(np.zeros(400, int), rng.random(400) * 0.3, grid),
                1: sk.confusion_sketch((rng.random(4000) < 0.4).astype(int),
                                       rng.random(4000), grid)}
    glob = th.p1_global(sketches, 1.0, 5.0)
    shr = th.p3_shrunk(sketches, 1.0, 5.0, kappa=500.0)
    # the degenerate client must fall back to the federation, not to 0.5
    assert shr.per_client[0] == pytest.approx(glob.global_threshold, abs=1e-9)
    assert shr.meta["lambda"][0] == 0.0


def test_worst_client_f1_is_reported_and_can_be_zero():
    """A policy that fails one client while looking fine on average must be
    visible in the table. This pins that the column is real."""
    grid = sk.make_grid(101)
    rng = np.random.default_rng(79)
    good_y = (rng.random(3000) < 0.4).astype(int)
    good_p = np.clip(rng.normal(np.where(good_y == 1, 0.8, 0.2), 0.1), 0, 1)
    rare_y = (rng.random(3000) < 0.002).astype(int)
    rare_p = np.clip(rng.normal(0.15, 0.05), 0, 1) * np.ones(3000)
    sketches = {0: sk.confusion_sketch(good_y, good_p, grid),
                1: sk.confusion_sketch(rare_y, rare_p, grid)}
    pol = th.p1_global(sketches, 1.0, 5.0)
    rep = th.evaluate_policy(pol, sketches, 1.0, 5.0)
    assert rep["f1_worst_client"] < rep["f1_unweighted"]
    assert rep["f1_worst_client"] >= 0.0


# --------------------------------------------------------------------------- #
# 10. natural (device-level) partitioning
#
# The scheme that matters for an IoT or IIoT project: N-BaIoT ships one capture
# per physical device, Edge-IIoTset and TON_IoT carry a device column. When the
# federation is given by the data it needs no defence in review, unlike a
# Dirichlet alpha somebody chose.
# --------------------------------------------------------------------------- #

def _natural_federation(**over):
    from fedshallow.config import DataConfig, PartitionConfig
    ds = load_dataset(DataConfig(adapter="synthetic", synthetic_rows=20_000,
                                 synthetic_features=16, synthetic_families=6,
                                 synthetic_devices=8), seed=0)
    pcfg = PartitionConfig(**{"scheme": "natural", "min_client_rows": 200, **over})
    return ds, build_federation(ds, pcfg, seed=0)


def test_natural_partition_uses_one_client_per_device():
    ds, fed = _natural_federation()
    devices = {str(d) for d in np.unique(ds.group)}
    assert len(fed.shards) == len(devices)
    assigned = {s.meta["group"] for s in fed.shards}
    assert assigned == devices


def test_natural_client_holds_only_its_own_device_rows():
    ds, fed = _natural_federation()
    for s in fed.shards:
        idx = np.concatenate([s.train_idx, s.val_idx, s.test_idx])
        assert len(set(ds.group[idx].astype(str))) == 1, "a client mixes devices"


def test_natural_partition_ignores_n_clients():
    """Client count comes from the data, not from the config. A config that
    disagrees with the fleet must not silently win."""
    _, a = _natural_federation(n_clients=3)
    _, b = _natural_federation(n_clients=99)
    assert len(a.shards) == len(b.shards)


def test_small_devices_are_pooled_not_dropped():
    """Discarding a device that cannot support a three-way split would quietly
    change the population the results describe."""
    ds, fed = _natural_federation(min_client_rows=2000)
    covered = sum(len(s.train_idx) + len(s.val_idx) + len(s.test_idx) for s in fed.shards)
    assert covered == len(ds), "rows vanished when small devices were pooled"


def test_max_natural_clients_caps_the_federation():
    _, fed = _natural_federation(max_natural_clients=4)
    assert len(fed.shards) <= 5   # 4 kept + one pooled OTHER


def test_natural_scheme_errors_clearly_without_a_device_column():
    from fedshallow.config import DataConfig, PartitionConfig
    ds = load_dataset(DataConfig(adapter="synthetic", synthetic_rows=3000,
                                 synthetic_features=8), seed=0)
    ds.group = None
    with pytest.raises(ValueError, match="needs a device or site column"):
        build_federation(ds, PartitionConfig(scheme="natural"), seed=0)


def test_natural_partition_reports_real_heterogeneity():
    """Skew must be measured off the actual devices, not assumed."""
    _, fed = _natural_federation()
    h = fed.heterogeneity
    assert h["js_mean"] > 0, "a real fleet is not homogeneous"
    assert h["size_ratio"] > 1.5, "device volumes should differ"
    assert h["attack_rate_max"] > h["attack_rate_min"]


def test_iot_adapters_are_registered():
    from fedshallow.data.adapters import ADAPTERS, IOT_ADAPTERS
    for name in ("edge_iiotset", "nbaiot", "ton_iot", "ciciot2023",
                 "wustl_iiot", "x_iiotid"):
        assert name in ADAPTERS
        assert name in IOT_ADAPTERS
    # the conventional baselines stay available but are not labelled IoT
    assert "cicddos2019" in ADAPTERS and "cicddos2019" not in IOT_ADAPTERS
    assert "unsw_nb15" in ADAPTERS and "unsw_nb15" not in IOT_ADAPTERS


# --------------------------------------------------------------------------- #
# 11. temperature-selection criterion
#
# Added after the first real CICIoT2023 run. Picking T by NLL and then
# reporting ECE is a mismatch between what was optimized and what is claimed --
# on that data NLL chose 2.068, Brier chose 2.579 and ECE chose 0.250, the
# bottom of the grid. Two guards: the criterion must be selectable, and a
# boundary optimum must announce itself.
# --------------------------------------------------------------------------- #

def _temp_sketches(true_T=2.2, n=40_000, seed=90):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2.5, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    observed = z * true_T
    grid = sk.make_temperature_grid(0.25, 8.0, 140)
    edges = sk.make_bins(15)
    nll = sk.sum_sketches([sk.temperature_sketch(y[i::5], observed[i::5], grid)
                           for i in range(5)])
    calib = sk.sum_sketches([sk.temperature_calibration_sketch(
        y[i::5], observed[i::5], grid, edges) for i in range(5)])
    return nll, calib


def test_all_three_criteria_recover_a_clean_miscalibration():
    """When the data actually identifies a temperature, the criteria agree."""
    nll, calib = _temp_sketches(true_T=2.2)
    t_nll, _ = cal.fit_temperature(nll)
    t_ece, _ = cal.fit_temperature_by_criterion(calib, "ece")
    t_brier, _ = cal.fit_temperature_by_criterion(calib, "brier")
    for got in (t_nll, t_ece, t_brier):
        assert got == pytest.approx(2.2, rel=0.12)


def test_criterion_choice_is_validated():
    _, calib = _temp_sketches()
    with pytest.raises(ValueError, match="criterion must be one of"):
        cal.fit_temperature_by_criterion(calib, "accuracy")


def test_boundary_optimum_is_flagged_not_returned_silently():
    """A minimum on the first or last grid point is the search running out of
    room, not a fitted parameter."""
    rng = np.random.default_rng(91)
    n = 20_000
    z = rng.normal(0, 3.0, n)
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    # miscalibration far outside the grid, so the optimum must hit the edge
    narrow = sk.make_temperature_grid(0.9, 1.1, 20)
    calib = sk.temperature_calibration_sketch(y, z * 12.0, narrow, sk.make_bins(15))
    _, detail = cal.fit_temperature_by_criterion(calib, "brier")
    assert detail["at_grid_boundary"] is True
    assert detail["warning"] and "edge of the temperature grid" in detail["warning"]


def test_temperature_calibration_sketch_is_additive():
    grid = sk.make_temperature_grid(0.5, 4.0, 24)
    edges = sk.make_bins(10)
    rng = np.random.default_rng(92)
    z = rng.normal(0, 2, 6000)
    y = (rng.random(6000) < 1 / (1 + np.exp(-z))).astype(int)
    pooled = sk.temperature_calibration_sketch(y, z, grid, edges)
    summed = sk.sum_sketches([sk.temperature_calibration_sketch(
        y[i::4], z[i::4], grid, edges) for i in range(4)])
    np.testing.assert_allclose(summed.count, pooled.count)
    np.testing.assert_allclose(summed.sum_p, pooled.sum_p)
    np.testing.assert_allclose(summed.sum_y, pooled.sum_y)


def test_config_rejects_unknown_temperature_criterion():
    from fedshallow.config import Config
    cfg = Config()
    cfg.eval.temperature_criterion = "auc"
    with pytest.raises(ValueError, match="unknown temperature_criterion"):
        cfg.validate()


# --------------------------------------------------------------------------- #
# 12. the device path: same experiment on CPU and GPU
# --------------------------------------------------------------------------- #
#
# The GPU path is not a separate implementation -- it is the same loop with the
# shard resident on a device. These tests pin the properties that make a CUDA
# run and a CPU run comparable, and they do it without needing a GPU, so a
# machine that has none still guards the code a GPU node will execute.


def _dev_problem(n=811, d=9, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = (rng.random(n) < 0.35).astype(np.float64)
    return X, y


def _dev_run(seed, device="cpu", sample_weights=None, mu=0.0, w0=None):
    from fedshallow.device import resolve_device, run_local_epochs
    from fedshallow.model import ShallowNet, weighted_bce_with_logits
    from fedshallow.seeding import torch_generator

    X, y = _dev_problem()
    m = ShallowNet(X.shape[1], 16, "relu", 0.0)
    if w0 is not None:
        m.set_weights(w0)
    return run_local_epochs(
        m, X, y,
        loss_fn=lambda lg, tg: weighted_bce_with_logits(lg, tg, 2.0, 0.5),
        epochs=2, batch_size=128, lr=1e-3, weight_decay=1e-5,
        generator=torch_generator(seed), device=resolve_device(device),
        sample_weights=sample_weights, proximal_mu=mu)


def test_device_path_is_deterministic_given_the_seed():
    """Same seed, same weights out -- the property every reported number rests
    on. A device path that reseeded from the device RNG would break this."""
    from fedshallow.model import ShallowNet
    w0 = ShallowNet(9, 16, "relu", 0.0).get_weights()
    a, b = _dev_run(7, w0=w0), _dev_run(7, w0=w0)
    for k in a:
        assert torch.equal(a[k], b[k]), f"{k} differs across identical runs"


def test_device_path_seed_actually_changes_the_batch_order():
    """The converse. Without it, the determinism test above would also pass on
    an implementation that ignored the seed entirely."""
    from fedshallow.model import ShallowNet
    w0 = ShallowNet(9, 16, "relu", 0.0).get_weights()
    a, b = _dev_run(7, w0=w0), _dev_run(8, w0=w0)
    assert any(not torch.equal(a[k], b[k]) for k in a)


def test_device_batch_order_matches_a_plain_randperm():
    """The contract that lets a CPU run and a CUDA run be the same experiment.

    Batch order is drawn on the CPU from the supplied generator, so it does not
    depend on where the arithmetic happens. Pinning it against ``randperm``
    directly means a refactor that quietly changed the sampling -- to a device
    generator, or to DataLoader, whose iterator consumes an extra draw from the
    generator before sampling -- fails here rather than in a results table.
    """
    from fedshallow.device import _epoch_order
    from fedshallow.seeding import torch_generator

    g1, g2 = torch_generator(3), torch_generator(3)
    for _ in range(3):
        assert torch.equal(_epoch_order(500, None, g1),
                           torch.randperm(500, generator=g2))


def test_device_weighted_sampling_is_reproducible_and_balances():
    X, y = _dev_problem()
    sw = np.where(y == 1, 1.0 / y.sum(), 1.0 / (1 - y).sum())
    from fedshallow.model import ShallowNet
    w0 = ShallowNet(9, 16, "relu", 0.0).get_weights()
    a = _dev_run(11, sample_weights=sw, w0=w0)
    b = _dev_run(11, sample_weights=sw, w0=w0)
    for k in a:
        assert torch.equal(a[k], b[k])

    # and the draw really is balanced, not merely reproducible
    from fedshallow.device import _epoch_order
    from fedshallow.seeding import torch_generator
    order = _epoch_order(len(y), torch.as_tensor(sw, dtype=torch.double),
                         torch_generator(1))
    assert 0.4 < y[order.numpy()].mean() < 0.6


def test_proximal_term_changes_the_update():
    """FedProx must still bite through the device path -- a mu that silently
    did nothing would make the aggregator comparison meaningless."""
    from fedshallow.model import ShallowNet
    w0 = ShallowNet(9, 16, "relu", 0.0).get_weights()
    a, b = _dev_run(4, mu=0.0, w0=w0), _dev_run(4, mu=5.0, w0=w0)
    assert any(not torch.equal(a[k], b[k]) for k in a)


def test_empty_shard_returns_weights_untouched():
    """A client with no rows must hand back exactly what it was given, or
    weighted averaging quietly pulls the global model toward a random init."""
    from fedshallow.device import resolve_device, run_local_epochs
    from fedshallow.model import ShallowNet, weighted_bce_with_logits
    from fedshallow.seeding import torch_generator

    m = ShallowNet(9, 16, "relu", 0.0)
    before = m.get_weights()
    after = run_local_epochs(
        m, np.zeros((0, 9), np.float32), np.zeros(0), 
        loss_fn=lambda lg, tg: weighted_bce_with_logits(lg, tg, 1.0, 1.0),
        epochs=2, batch_size=8, lr=1e-3, weight_decay=0.0,
        generator=torch_generator(0), device=resolve_device("cpu"))
    for k in before:
        assert torch.equal(before[k], after[k])


def test_config_rejects_unknown_device():
    from fedshallow.config import Config
    cfg = Config()
    cfg.train.device = "tpu"
    with pytest.raises(ValueError, match="unknown train.device"):
        cfg.validate()


def test_explicit_cuda_request_fails_loudly_when_absent():
    """A job that asks for a GPU and silently gets a CPU turns a 7-hour run
    into a 3-day one without saying so. Only "auto" is allowed to fall back."""
    from fedshallow.device import resolve_device
    if torch.cuda.is_available():
        assert resolve_device("cuda").type == "cuda"
        assert resolve_device("auto").type == "cuda"
    else:
        with pytest.raises(RuntimeError, match="cuda.is_available"):
            resolve_device("cuda")
        assert resolve_device("auto").type == "cpu"


def test_predict_logits_matches_across_batch_sizes():
    """Inference batching is a throughput knob, never a result knob."""
    from fedshallow.model import ShallowNet
    X, _ = _dev_problem()
    m = ShallowNet(X.shape[1], 16, "relu", 0.0)
    np.testing.assert_allclose(m.predict_logits(X, batch_size=64),
                               m.predict_logits(X, batch_size=100000), rtol=1e-6)


# --------------------------------------------------------------------------- #
# 13. streaming evaluation == whole-array evaluation
# --------------------------------------------------------------------------- #
#
# The open-set path scores splits chunk by chunk instead of materializing the
# hidden representation for a whole split, which at 256 units costs 1 KB per row
# and is what previously exhausted a 32 GB node. Every sketch it accumulates is
# additive, so streaming must be EXACT, not approximate. These tests pin that.


def _os_fixture(n=3000, d=11, c=5, h=32, seed=3):
    from fedshallow.openset import OpenSetShallowNet
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    y = rng.integers(-1, c, n)
    return X, y, OpenSetShallowNet(d, c, h, "relu"), c


def test_streamed_centroids_match_whole_array():
    from fedshallow.device import resolve_device, stream_forward
    from fedshallow.openset import centroid_sketch

    X, y, model, C = _os_fixture()
    keep = y >= 0
    Xk, yk = X[keep], y[keep]

    _, whole = model.logits_and_features(Xk, batch=10 ** 9)
    ref = centroid_sketch(whole, yk, C)

    acc = None
    for lo, hi, ft in stream_forward(model, Xk, [lambda m, xb: m.body(xb)],
                                     device=resolve_device("cpu"), batch_size=257):
        part = centroid_sketch(ft, yk[lo:hi], C)
        acc = part if acc is None else acc + part

    np.testing.assert_array_equal(ref.counts, acc.counts)
    np.testing.assert_allclose(ref.sums, acc.sums, rtol=0, atol=1e-3)


def test_streamed_openset_sketches_match_whole_array():
    """Known/unknown counts, OSCR counts and the confusion matrix must be
    identical whether the split was scored in one block or in many."""
    from fedshallow.device import resolve_device
    from fedshallow.evaluate import openset_metrics as om
    from fedshallow.openset import (aggregate_centroids, centroid_sketch,
                                    normalize_scores, unknown_score)

    X, y, model, C = _os_fixture()
    names = [str(i) for i in range(C)]
    grid = sk.make_grid(51)
    keep = y >= 0
    _, ftk = model.logits_and_features(X[keep], batch=10 ** 9)
    cent = aggregate_centroids([centroid_sketch(ftk, y[keep], C)], min_count=1)

    lg, ft = model.logits_and_features(X, batch=10 ** 9)
    for name in ("msp", "maxlogit", "energy", "centroid"):
        s = normalize_scores(unknown_score(name, lg, ft, cent), 0.0, 1.0)
        pred, unk = lg.argmax(axis=1), y < 0
        ku_ref = om.known_unknown_sketch(unk, s, grid)
        os_ref = om.oscr_sketch(unk, pred == y, s, grid)
        mc_ref = om.multiclass_sketch(y[~unk], pred[~unk], names)

        ku = osc = mc = None
        dev = resolve_device("cpu")
        for lo in range(0, len(X), 311):                     # deliberately ragged
            hi = min(lo + 311, len(X))
            lgb, ftb = model.logits_and_features(X[lo:hi], batch=10 ** 9)
            yb, pb = y[lo:hi], lgb.argmax(axis=1)
            ub = yb < 0
            sb = normalize_scores(unknown_score(name, lgb, ftb, cent), 0.0, 1.0)
            k = om.known_unknown_sketch(ub, sb, grid)
            o = om.oscr_sketch(ub, pb == yb, sb, grid)
            m = om.multiclass_sketch(yb[~ub], pb[~ub], names)
            ku = k if ku is None else ku + k
            osc = o if osc is None else osc + o
            mc = m if mc is None else mc + m

        np.testing.assert_array_equal(ku_ref.tp, ku.tp)
        np.testing.assert_array_equal(ku_ref.fp, ku.fp)
        np.testing.assert_array_equal(os_ref.correct_known, osc.correct_known)
        np.testing.assert_array_equal(os_ref.accepted_unknown, osc.accepted_unknown)
        np.testing.assert_array_equal(mc_ref.matrix, mc.matrix)
        assert dev.type == "cpu"


def test_chunked_scaler_transform_matches_unchunked():
    """The block size of standardization is a memory knob, never a result knob."""
    from fedshallow.fed.stats import Scaler
    rng = np.random.default_rng(9)
    X = rng.normal(3.0, 7.0, size=(5000, 13)).astype(np.float32)
    sc = Scaler(X.mean(axis=0).astype(np.float64), X.std(axis=0).astype(np.float64))
    np.testing.assert_array_equal(sc.transform(X, chunk=10 ** 9),
                                  sc.transform(X, chunk=97))


def test_selector_sample_cap_keeps_every_class():
    """The selector's cap must not silently delete a rare class."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "osexp", str(Path(__file__).resolve().parents[1] / "experiments" / "openset.py"))
    osexp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(osexp)

    codes = np.concatenate([np.zeros(50_000, int), np.ones(40, int),
                            np.full(300, 2)])
    take = osexp._capped_sample(codes, cap=5_000, seed=0, floor=100)
    kept = codes[take]
    assert len(take) <= 5_500
    for cls in (0, 1, 2):
        assert (kept == cls).sum() > 0, f"class {cls} was erased by the cap"
    assert (kept == 1).sum() == 40          # a tiny class is kept whole
    # and with no cap the sample is everything
    assert len(osexp._capped_sample(codes, cap=None, seed=0)) == len(codes)


def test_config_rejects_bad_select_max_rows():
    from fedshallow.config import Config
    cfg = Config()
    cfg.eval.select_max_rows = 0
    with pytest.raises(ValueError, match="select_max_rows"):
        cfg.validate()
