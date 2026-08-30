"""Federated preprocessing from sufficient statistics.

The ShallowNet ablation puts z-score standardization first among pipeline
components: removing it costs roughly eight accuracy points and drops ROC-AUC
from near-perfect to 0.9081. That makes the scaler the single most important
artifact in the pipeline -- and in a federated deployment you cannot fit it,
because fitting it centrally is exactly the data pooling the system exists to
avoid.

The fix is that a z-score needs only three numbers per feature: n, sum, and
sum of squares. Those are additive, so the server can reconstruct the exact
global mean and variance from per-client contributions without seeing a row.
``test_fed_stats.py`` asserts that equality against a centralized fit.

Everything in this module returns *sums*, which is what makes it compatible
with a secure aggregation layer: the server never needs an individual client's
contribution, only the total.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dp import noisy


# --------------------------------------------------------------------------- #
# moments
# --------------------------------------------------------------------------- #

@dataclass
class MomentSketch:
    """What one client uploads for standardization. Additive by construction."""
    n: int
    total: np.ndarray      # sum of x, shape (d,)
    total_sq: np.ndarray   # sum of x^2, shape (d,)

    def __add__(self, other: "MomentSketch") -> "MomentSketch":
        return MomentSketch(self.n + other.n,
                            self.total + other.total,
                            self.total_sq + other.total_sq)


def client_moments(X: np.ndarray) -> MomentSketch:
    Xd = np.asarray(X, dtype=np.float64)
    return MomentSketch(int(Xd.shape[0]), Xd.sum(axis=0), (Xd ** 2).sum(axis=0))


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, X: np.ndarray, chunk: int = 1_000_000) -> np.ndarray:
        """Standardize, in blocks, so the float64 intermediate stays bounded.

        The arithmetic is done in float64 because on near-constant features the
        float32 subtraction loses too many digits. Done in one shot on a large
        split that intermediate is 8 bytes per value -- 2.6 GB for a 7M-row
        validation split -- purely to produce a float32 result a quarter of the
        size. Blocking caps it at ``chunk`` rows and changes nothing else:
        every row is standardized by the same global mean and standard
        deviation, so the output is identical value for value.
        """
        X = np.asarray(X)
        n = X.shape[0]
        if n == 0:
            return np.zeros((0, len(self.mean)), np.float32)
        if n <= chunk:
            return ((X.astype(np.float64) - self.mean) / self.std).astype(np.float32)
        out = np.empty((n, X.shape[1]), np.float32)
        for i in range(0, n, chunk):
            block = X[i:i + chunk]
            out[i:i + chunk] = ((block.astype(np.float64) - self.mean)
                                / self.std).astype(np.float32)
        return out

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @staticmethod
    def from_dict(d: dict) -> "Scaler":
        return Scaler(np.array(d["mean"], np.float64), np.array(d["std"], np.float64))

    @staticmethod
    def identity(d: int) -> "Scaler":
        return Scaler(np.zeros(d), np.ones(d))


def aggregate_moments(
    sketches: list[MomentSketch],
    eps: float = 1e-8,
    dp_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> Scaler:
    """Server side: sum the sketches, then recover mean and population std.

    Uses Var[X] = E[X^2] - E[X]^2. The subtraction is done in float64 and the
    variance is floored at zero; on near-constant features the two terms are
    close enough that rounding can otherwise produce a small negative.
    """
    if not sketches:
        raise ValueError("no client sketches to aggregate")

    n = float(sum(s.n for s in sketches))
    if n <= 0:
        raise ValueError("aggregate sample count is zero")
    total = np.sum([s.total for s in sketches], axis=0)
    total_sq = np.sum([s.total_sq for s in sketches], axis=0)

    if dp_sigma > 0:
        total = noisy(total, dp_sigma, rng=rng)
        total_sq = noisy(total_sq, dp_sigma, rng=rng, non_negative=True)

    mean = total / n
    var = np.maximum(total_sq / n - mean ** 2, 0.0)
    std = np.sqrt(var)
    # a zero-variance feature must not divide by zero; it contributes nothing
    std[std < eps] = 1.0
    return Scaler(mean, std)


def local_scaler(X: np.ndarray, eps: float = 1e-8) -> Scaler:
    """The naive alternative: each client standardizes with its own moments.

    Kept as a first-class option because it is what a federated pipeline does
    by accident, and the ablation comparing it against ``aggregate_moments``
    is one of the results this framework exists to produce. Under volume skew
    a small client's mean is a poor estimate of the global one, and every
    client ends up mapping the same flow to a different point in feature space
    -- so the averaged model is combining incompatible input geometries.
    """
    Xd = np.asarray(X, np.float64)
    mean = Xd.mean(axis=0)
    std = Xd.std(axis=0)
    std[std < eps] = 1.0
    return Scaler(mean, std)


# --------------------------------------------------------------------------- #
# class balance
# --------------------------------------------------------------------------- #

@dataclass
class LabelCounts:
    n_pos: int
    n_neg: int

    def __add__(self, other: "LabelCounts") -> "LabelCounts":
        return LabelCounts(self.n_pos + other.n_pos, self.n_neg + other.n_neg)

    @property
    def total(self) -> int:
        return self.n_pos + self.n_neg

    @property
    def prevalence(self) -> float:
        return self.n_pos / self.total if self.total else 0.0


def client_label_counts(y: np.ndarray) -> LabelCounts:
    y = np.asarray(y)
    return LabelCounts(int((y == 1).sum()), int((y == 0).sum()))


def aggregate_class_weights(counts: list[LabelCounts]) -> tuple[float, float, LabelCounts]:
    """Global w+ = N/(2*N_pos), w- = N/(2*N_neg), from summed counts.

    Two numbers per client. Note what this does *not* fix: the weighted loss
    rebalances the gradient, but it leaves the learned decision threshold tied
    to the training prevalence. When attack traffic dominates during an
    incident, that prevalence inverts and the threshold has to move with it --
    which is what the operating-point policies in ``evaluate.thresholds`` are
    for.
    """
    if not counts:
        raise ValueError("no client label counts to aggregate")
    agg = counts[0]
    for c in counts[1:]:
        agg = agg + c
    if agg.n_pos == 0 or agg.n_neg == 0:
        return 1.0, 1.0, agg
    w_pos = agg.total / (2.0 * agg.n_pos)
    w_neg = agg.total / (2.0 * agg.n_neg)
    return float(w_pos), float(w_neg), agg
