"""Operating-point policies -- the experimental core of this framework.

A federated detector produces one score function but is deployed at many
vantage points with different attack prevalence. Choosing *where to cut* that
score is a separate decision from training it, and the claim under test is that
this decision matters more than which aggregation rule produced the weights.

Four policies, all evaluated under the same cost objective
``C(tau) = C_FP*FP(tau) + C_FN*FN(tau)``:

    P1 global     one tau from the summed validation counts        1 round
    P2 local      each client picks tau on its own validation      0 rounds
    P3 shrunk     tau_k = lam*tau_local + (1-lam)*tau_global       1 round
    P4 calibrated tau from costs, on calibrated probabilities      1 round

P4 is the interesting one. If probabilities are actually calibrated, the
cost-minimizing cut has a closed form -- ``tau* = C_FP / (C_FP + C_FN)`` -- and
no search is needed at all. Calibration and threshold selection turn out to be
two views of the same problem, which is why the two modules sit next to each
other.

Expected result under family skew: P2 overfits on small clients, P1 is wrong
for everyone, and P3/P4 beat both, with the gap widening as skew increases.
That is a falsifiable prediction, and disconfirming it is a real finding.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .curves import best_by_cost, best_by_f1, best_by_youden, point_at
from .sketches import ConfusionSketch, sum_sketches


@dataclass
class ThresholdPolicy:
    name: str
    #: the federation-wide threshold, where the policy has one
    global_threshold: float
    #: client id -> threshold actually deployed at that client
    per_client: dict[int, float] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def for_client(self, client_id: int) -> float:
        return float(self.per_client.get(client_id, self.global_threshold))

    def to_dict(self) -> dict:
        return {
            "policy": self.name,
            "global_threshold": float(self.global_threshold),
            "per_client": {int(k): float(v) for k, v in self.per_client.items()},
            **self.meta,
        }


# --------------------------------------------------------------------------- #

def p1_global(
    client_sketches: dict[int, ConfusionSketch],
    cost_fp: float, cost_fn: float,
    max_fpr: float | None = None,
    dp_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> ThresholdPolicy:
    """One threshold, chosen on the pooled validation counts.

    The default in every federated pipeline that thinks about thresholds at
    all. Correct when clients are exchangeable; wrong the moment prevalence
    differs, because the pooled optimum is dominated by whichever client
    contributed the most rows.
    """
    total = sum_sketches(list(client_sketches.values()), dp_sigma=dp_sigma, rng=rng)
    op = best_by_cost(total, cost_fp, cost_fn, max_fpr)
    return ThresholdPolicy(
        name="P1_global",
        global_threshold=op.threshold,
        per_client={cid: op.threshold for cid in client_sketches},
        meta={"pooled_cost": op.cost(cost_fp, cost_fn), "pooled_fpr": op.fpr},
    )


def p0_fixed(
    client_sketches: dict[int, ConfusionSketch],
    tau: float = 0.5,
) -> ThresholdPolicy:
    """The threshold nobody chose: 0.5, straight out of the sigmoid.

    Included because it is what most deployed systems actually use, and any
    claim that operating-point selection matters has to beat it.
    """
    return ThresholdPolicy(
        name=f"P0_fixed_{tau:g}",
        global_threshold=float(tau),
        per_client={cid: float(tau) for cid in client_sketches},
        meta={"rationale": "sigmoid default, no selection performed"},
    )


def p1b_global_f1(
    client_sketches: dict[int, ConfusionSketch],
    dp_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> ThresholdPolicy:
    """A *fairly tuned* global threshold, selected by F1 rather than by cost.

    This exists to keep the comparison honest. Under an inverted prior the
    cost-optimal global threshold can collapse to zero -- the trivial
    always-attack detector -- and beating that proves nothing. A competent
    practitioner facing a degenerate cost optimum would not ship it; they would
    maximize F1 instead. If per-client thresholds cannot beat *this*, the
    central claim of the framework does not hold.
    """
    total = sum_sketches(list(client_sketches.values()), dp_sigma=dp_sigma, rng=rng)
    op = best_by_f1(total)
    return ThresholdPolicy(
        name="P1b_global_f1",
        global_threshold=op.threshold,
        per_client={cid: op.threshold for cid in client_sketches},
        meta={"pooled_f1": op.f1, "rationale": "global threshold maximizing pooled F1"},
    )


def p1c_global_youden(
    client_sketches: dict[int, ConfusionSketch],
    dp_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> ThresholdPolicy:
    """Global threshold at max(TPR - FPR). Prior-insensitive by construction,
    which is exactly why it is the right third baseline on inverted priors."""
    total = sum_sketches(list(client_sketches.values()), dp_sigma=dp_sigma, rng=rng)
    op = best_by_youden(total)
    return ThresholdPolicy(
        name="P1c_global_youden",
        global_threshold=op.threshold,
        per_client={cid: op.threshold for cid in client_sketches},
        meta={"youden_j": op.tpr - op.fpr, "rationale": "global argmax(TPR - FPR)"},
    )


def p2_local(
    client_sketches: dict[int, ConfusionSketch],
    cost_fp: float, cost_fn: float,
    max_fpr: float | None = None,
) -> ThresholdPolicy:
    """Every client picks its own threshold on its own validation split.

    Costs nothing -- no communication, no privacy budget, no coordination. Its
    weakness is variance: a client with a handful of positive validation flows
    is fitting a threshold to noise, and will deploy it with full confidence.
    """
    per_client, detail = {}, {}
    for cid, s in client_sketches.items():
        if s.n_pos == 0 or s.n_neg == 0:
            # a degenerate local split cannot locate a threshold; say so rather
            # than silently returning 0.5 as if it had been estimated
            per_client[cid] = 0.5
            detail[cid] = {"degenerate": True, "n_pos": s.n_pos, "n_neg": s.n_neg}
            continue
        op = best_by_cost(s, cost_fp, cost_fn, max_fpr)
        per_client[cid] = op.threshold
        detail[cid] = {"degenerate": False, "n": s.n, "cost": op.cost(cost_fp, cost_fn)}

    values = np.array(list(per_client.values()))
    return ThresholdPolicy(
        name="P2_local",
        global_threshold=float(np.median(values)) if len(values) else 0.5,
        per_client=per_client,
        meta={"detail": detail, "threshold_std": float(values.std()) if len(values) else 0.0},
    )


def p3_shrunk(
    client_sketches: dict[int, ConfusionSketch],
    cost_fp: float, cost_fn: float,
    kappa: float = 500.0,
    max_fpr: float | None = None,
    dp_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> ThresholdPolicy:
    """Empirical-Bayes shrinkage between the local and the global threshold.

        lam_k = n_k / (n_k + kappa)
        tau_k = lam_k * tau_local_k + (1 - lam_k) * tau_global

    ``kappa`` is the validation size at which local and global evidence are
    trusted equally, so it is interpretable and can be set from how many
    positive flows a site actually observes rather than tuned blindly.
    """
    glob = p1_global(client_sketches, cost_fp, cost_fn, max_fpr, dp_sigma, rng)
    loc = p2_local(client_sketches, cost_fp, cost_fn, max_fpr)

    per_client, lambdas = {}, {}
    for cid, s in client_sketches.items():
        lam = s.n / (s.n + max(kappa, 1e-12))
        if loc.meta["detail"].get(cid, {}).get("degenerate"):
            lam = 0.0  # no usable local evidence, defer entirely to the federation
        per_client[cid] = float(lam * loc.per_client[cid] + (1 - lam) * glob.global_threshold)
        lambdas[cid] = float(lam)

    return ThresholdPolicy(
        name="P3_shrunk",
        global_threshold=glob.global_threshold,
        per_client=per_client,
        meta={"kappa": float(kappa), "lambda": lambdas},
    )


def p4_calibrated_cost(
    client_sketches: dict[int, ConfusionSketch],
    cost_fp: float, cost_fn: float,
    calibrated: bool = True,
) -> ThresholdPolicy:
    """The closed-form cut on a calibrated probability.

    Expected cost of predicting positive is ``C_FP * (1 - p)``; of predicting
    negative, ``C_FN * p``. They cross at

        tau* = C_FP / (C_FP + C_FN)

    which needs no validation search at all -- provided the probability really
    is calibrated. Pass sketches computed on *calibrated* scores (temperature
    scaled, and prior-corrected to each client's own prevalence); the whole
    policy is only as good as that assumption, which is exactly why it is worth
    testing against the searched policies rather than assumed superior.
    """
    tau = float(cost_fp / (cost_fp + cost_fn))
    per_client = {cid: tau for cid in client_sketches}
    realized = {}
    for cid, s in client_sketches.items():
        op = point_at(s, tau)
        realized[cid] = {"cost": op.cost(cost_fp, cost_fn), "fpr": op.fpr,
                         "recall": op.recall}
    return ThresholdPolicy(
        name="P4_calibrated_cost",
        global_threshold=tau,
        per_client=per_client,
        meta={"closed_form": True, "assumes_calibrated": calibrated,
              "realized": realized},
    )


# --------------------------------------------------------------------------- #

def evaluate_policy(
    policy: ThresholdPolicy,
    test_sketches: dict[int, ConfusionSketch],
    cost_fp: float, cost_fn: float,
) -> dict:
    """Score a policy on held-out test counts.

    Reports the pooled cost *and* the per-client distribution. Under
    heterogeneity a single pooled number is close to meaningless -- a policy
    that looks fine on average while failing at the smallest site is not fine,
    and ``worst_client_cost_per_sample`` is the column that exposes it.
    """
    per_client, total_cost, total_n = {}, 0.0, 0
    for cid, s in test_sketches.items():
        op = point_at(s, policy.for_client(cid))
        cost = op.cost(cost_fp, cost_fn)
        per_client[cid] = {
            "threshold": policy.for_client(cid),
            "cost": cost,
            "cost_per_sample": cost / max(s.n, 1),
            "f1": op.f1, "recall": op.recall, "precision": op.precision,
            "fpr": op.fpr, "n": int(s.n),
        }
        total_cost += cost
        total_n += s.n

    costs_ps = np.array([v["cost_per_sample"] for v in per_client.values()])
    f1s = np.array([v["f1"] for v in per_client.values()])
    sizes = np.array([v["n"] for v in per_client.values()], dtype=float)
    weights = sizes / max(sizes.sum(), 1)

    return {
        "policy": policy.name,
        "total_cost": float(total_cost),
        "cost_per_sample": float(total_cost / max(total_n, 1)),
        # sample-weighted matches a centralized number; unweighted treats every
        # client equally and is the fairness view. Report both, always.
        "f1_weighted": float(np.sum(weights * f1s)),
        "f1_unweighted": float(f1s.mean()),
        "f1_std_across_clients": float(f1s.std()),
        "f1_worst_client": float(f1s.min()),
        "worst_client_cost_per_sample": float(costs_ps.max()),
        "per_client": per_client,
    }
