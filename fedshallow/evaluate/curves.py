"""Server-side curve reconstruction from summed confusion counts.

Nothing here ever sees a prediction. Everything is derived from the four count
vectors in a ``ConfusionSketch``, which means the exact same code path produces
the curve whether it was fed one client or two hundred. ``test_curves.py``
checks the reconstruction against scikit-learn on pooled data; agreement is
exact up to the resolution of the threshold grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sketches import ConfusionSketch

EPS = 1e-12


@dataclass
class OperatingPoint:
    threshold: float
    tp: float
    fp: float
    fn: float
    tn: float

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp + EPS)

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn + EPS)

    @property
    def tpr(self) -> float:
        return self.recall

    @property
    def fpr(self) -> float:
        return self.fp / (self.fp + self.tn + EPS)

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r + EPS)

    @property
    def accuracy(self) -> float:
        total = self.tp + self.fp + self.fn + self.tn
        return (self.tp + self.tn) / (total + EPS)

    def cost(self, cost_fp: float, cost_fn: float) -> float:
        """C(tau) = C_FP * FP(tau) + C_FN * FN(tau), the source paper's
        cost-sensitive objective for turning a score into an action."""
        return cost_fp * self.fp + cost_fn * self.fn

    def to_dict(self) -> dict:
        return {
            "threshold": float(self.threshold),
            "tp": float(self.tp), "fp": float(self.fp),
            "fn": float(self.fn), "tn": float(self.tn),
            "accuracy": self.accuracy, "precision": self.precision,
            "recall": self.recall, "f1": self.f1, "fpr": self.fpr,
        }


def point_at_index(s: ConfusionSketch, i: int) -> OperatingPoint:
    return OperatingPoint(float(s.grid[i]), float(s.tp[i]), float(s.fp[i]),
                          float(s.fn[i]), float(s.tn[i]))


def point_at(s: ConfusionSketch, tau: float) -> OperatingPoint:
    """Nearest grid point to ``tau``. The grid is the resolution limit; a
    threshold finer than the grid cannot be evaluated from counts alone."""
    return point_at_index(s, int(np.argmin(np.abs(s.grid - tau))))


def roc_curve(s: ConfusionSketch) -> tuple[np.ndarray, np.ndarray]:
    """(fpr, tpr) sorted by increasing fpr, with the (0,0) and (1,1) anchors."""
    tpr = s.tp / (s.tp + s.fn + EPS)
    fpr = s.fp / (s.fp + s.tn + EPS)
    order = np.argsort(fpr, kind="stable")
    fpr, tpr = fpr[order], tpr[order]
    fpr = np.concatenate([[0.0], fpr, [1.0]])
    tpr = np.concatenate([[0.0], tpr, [1.0]])
    return fpr, tpr


def pr_curve(s: ConfusionSketch) -> tuple[np.ndarray, np.ndarray]:
    """(recall, precision) sorted by increasing recall."""
    recall = s.tp / (s.tp + s.fn + EPS)
    precision = s.tp / (s.tp + s.fp + EPS)
    # where nothing is predicted positive, precision is undefined; pin it to 1
    precision = np.where((s.tp + s.fp) > 0, precision, 1.0)
    order = np.argsort(recall, kind="stable")
    return recall[order], precision[order]


def auc_roc(s: ConfusionSketch) -> float:
    fpr, tpr = roc_curve(s)
    return float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))


def auc_pr(s: ConfusionSketch) -> float:
    recall, precision = pr_curve(s)
    area = np.trapezoid(precision, recall) if hasattr(np, "trapezoid") else np.trapz(precision, recall)
    return float(area)


# --------------------------------------------------------------------------- #
# operating-point search
# --------------------------------------------------------------------------- #

def best_by_cost(s: ConfusionSketch, cost_fp: float, cost_fn: float,
                 max_fpr: float | None = None) -> OperatingPoint:
    """argmin_tau C(tau), optionally subject to an FPR ceiling.

    The FPR constraint is the form the operational conversation usually takes:
    a scrubbing centre will state a false-alarm budget long before it will
    state a dollar cost per missed flow. When the constraint cannot be met at
    any threshold it is dropped and the unconstrained minimum is returned,
    rather than failing -- but the caller can detect this by checking the fpr.
    """
    costs = cost_fp * s.fp + cost_fn * s.fn
    feasible = np.ones_like(costs, dtype=bool)
    if max_fpr is not None:
        fpr = s.fp / (s.fp + s.tn + EPS)
        feasible = fpr <= max_fpr
        if not feasible.any():
            feasible = np.ones_like(costs, dtype=bool)
    masked = np.where(feasible, costs, np.inf)
    return point_at_index(s, int(np.argmin(masked)))


def best_by_f1(s: ConfusionSketch) -> OperatingPoint:
    precision = s.tp / (s.tp + s.fp + EPS)
    recall = s.tp / (s.tp + s.fn + EPS)
    f1 = 2 * precision * recall / (precision + recall + EPS)
    return point_at_index(s, int(np.argmax(f1)))


def best_by_youden(s: ConfusionSketch) -> OperatingPoint:
    tpr = s.tp / (s.tp + s.fn + EPS)
    fpr = s.fp / (s.fp + s.tn + EPS)
    return point_at_index(s, int(np.argmax(tpr - fpr)))


def summarize(s: ConfusionSketch, tau: float, cost_fp: float = 1.0,
              cost_fn: float = 1.0) -> dict:
    """Everything a results table needs, at one fixed operating point."""
    op = point_at(s, tau)
    return {
        **op.to_dict(),
        "auc_roc": auc_roc(s),
        "auc_pr": auc_pr(s),
        "cost": op.cost(cost_fp, cost_fn),
        "n": int(s.n),
        "prevalence": s.prevalence,
    }
