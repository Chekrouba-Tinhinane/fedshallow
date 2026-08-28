"""Everything a client uploads at evaluation time.

The organizing idea of this whole framework: a centralized engineer holds a
matrix of (y_true, score) pairs and calls a plotting library. A federated
engineer cannot -- but every curve that library draws is a histogram
underneath, and histograms are sums. So instead of moving predictions, the
server broadcasts a *shared grid* and each client returns counts on it.

Three sketches cover every diagnostic in the pipeline:

  ConfusionSketch  -> ROC, PR, F1-vs-tau, AUC, and the cost objective C(tau)
  CalibrationSketch-> reliability diagram, ECE, Brier score
  TemperatureSketch-> federated temperature scaling

All three are additive, so the server needs only the total and never an
individual client's contribution. Sizes are trivial: a 201-point threshold
grid is 804 integers, a 15-bin reliability sketch is 45 numbers, and a 96-point
temperature sketch is 96 floats. Nothing here is a communication concern.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..fed.dp import noisy


# --------------------------------------------------------------------------- #
# confusion counts on a shared threshold grid
# --------------------------------------------------------------------------- #

@dataclass
class ConfusionSketch:
    grid: np.ndarray   # (M,) thresholds, identical on every client
    tp: np.ndarray     # (M,)
    fp: np.ndarray     # (M,)
    fn: np.ndarray     # (M,)
    tn: np.ndarray     # (M,)
    n_pos: int
    n_neg: int

    def __add__(self, other: "ConfusionSketch") -> "ConfusionSketch":
        if not np.array_equal(self.grid, other.grid):
            raise ValueError("cannot sum sketches computed on different threshold grids")
        return ConfusionSketch(
            self.grid, self.tp + other.tp, self.fp + other.fp,
            self.fn + other.fn, self.tn + other.tn,
            self.n_pos + other.n_pos, self.n_neg + other.n_neg,
        )

    @property
    def n(self) -> int:
        return self.n_pos + self.n_neg

    @property
    def prevalence(self) -> float:
        return self.n_pos / self.n if self.n else 0.0


def make_grid(n_points: int = 201) -> np.ndarray:
    """The shared threshold grid. Must be fixed before any client evaluates.

    Resolution bounds how finely an operating point can be chosen; 201 points
    gives a step of 0.005, which is finer than the noise on any realistic
    validation set.
    """
    return np.linspace(0.0, 1.0, int(n_points))


def confusion_sketch(y: np.ndarray, p: np.ndarray, grid: np.ndarray) -> ConfusionSketch:
    """Counts at every grid threshold, in O(n log n) rather than O(n*M).

    Prediction rule is ``p >= tau``, matching the source paper's
    ``yhat = 1[phat >= tau*]``.
    """
    y = np.asarray(y).astype(np.int64)
    p = np.asarray(p, np.float64)
    pos = np.sort(p[y == 1])
    neg = np.sort(p[y == 0])
    n_pos, n_neg = len(pos), len(neg)

    # count of scores >= tau, for each tau, via one binary search per grid point
    tp = n_pos - np.searchsorted(pos, grid, side="left")
    fp = n_neg - np.searchsorted(neg, grid, side="left")
    return ConfusionSketch(
        grid=np.asarray(grid, np.float64),
        tp=tp.astype(np.int64), fp=fp.astype(np.int64),
        fn=(n_pos - tp).astype(np.int64), tn=(n_neg - fp).astype(np.int64),
        n_pos=int(n_pos), n_neg=int(n_neg),
    )


# --------------------------------------------------------------------------- #
# calibration bins
# --------------------------------------------------------------------------- #

@dataclass
class CalibrationSketch:
    edges: np.ndarray     # (J+1,)
    count: np.ndarray     # (J,)  n_j
    sum_p: np.ndarray     # (J,)  sum of predicted probabilities in bin j
    sum_y: np.ndarray     # (J,)  sum of labels in bin j
    sum_sq_err: float     # sum of (p - y)^2, for the Brier score

    def __add__(self, other: "CalibrationSketch") -> "CalibrationSketch":
        if not np.array_equal(self.edges, other.edges):
            raise ValueError("cannot sum calibration sketches with different bin edges")
        return CalibrationSketch(
            self.edges, self.count + other.count,
            self.sum_p + other.sum_p, self.sum_y + other.sum_y,
            self.sum_sq_err + other.sum_sq_err,
        )

    @property
    def n(self) -> int:
        return int(self.count.sum())


def make_bins(n_bins: int = 15) -> np.ndarray:
    return np.linspace(0.0, 1.0, int(n_bins) + 1)


def calibration_sketch(y: np.ndarray, p: np.ndarray, edges: np.ndarray) -> CalibrationSketch:
    """Three numbers per bin. That is the entire reliability diagram."""
    y = np.asarray(y, np.float64)
    p = np.asarray(p, np.float64)
    j = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
    n_bins = len(edges) - 1
    return CalibrationSketch(
        edges=np.asarray(edges, np.float64),
        count=np.bincount(j, minlength=n_bins).astype(np.int64),
        sum_p=np.bincount(j, weights=p, minlength=n_bins),
        sum_y=np.bincount(j, weights=y, minlength=n_bins),
        sum_sq_err=float(np.sum((p - y) ** 2)),
    )


# --------------------------------------------------------------------------- #
# temperature scaling
# --------------------------------------------------------------------------- #

@dataclass
class TemperatureSketch:
    temperatures: np.ndarray   # (T,) shared grid
    nll_sum: np.ndarray        # (T,) sum of per-sample NLL at each temperature
    n: int

    def __add__(self, other: "TemperatureSketch") -> "TemperatureSketch":
        if not np.array_equal(self.temperatures, other.temperatures):
            raise ValueError("cannot sum temperature sketches with different grids")
        return TemperatureSketch(self.temperatures, self.nll_sum + other.nll_sum,
                                 self.n + other.n)


def make_temperature_grid(lo: float = 0.25, hi: float = 5.0, steps: int = 96) -> np.ndarray:
    """Geometric spacing: a temperature is a scale factor, so equal ratios
    matter more than equal differences."""
    return np.geomspace(max(lo, 1e-3), hi, int(steps))


def temperature_sketch(y: np.ndarray, logits: np.ndarray,
                       temperatures: np.ndarray) -> TemperatureSketch:
    """Negative log-likelihood at each candidate temperature.

    NLL is a sum over samples, which is the whole reason temperature scaling
    federates in a single round: the server sums the per-client curves and
    takes the argmin of the total. No gradients, no iteration, no extra
    communication beyond one vector of floats.

    Uses the numerically stable form
        NLL = max(z,0) - z*y + log(1 + exp(-|z|)),  z = logit / T
    """
    y = np.asarray(y, np.float64)
    logits = np.asarray(logits, np.float64)
    T = np.asarray(temperatures, np.float64)

    z = logits[None, :] / T[:, None]                       # (T, n)
    nll = np.maximum(z, 0) - z * y[None, :] + np.log1p(np.exp(-np.abs(z)))
    return TemperatureSketch(T, nll.sum(axis=1), int(len(y)))


@dataclass
class TemperatureCalibrationSketch:
    """Reliability bins at *every* candidate temperature, not just the best.

    Added after a real run exposed the problem: on CICIoT2023 the NLL-optimal
    temperature (T=2.068) improved NLL 0.0806 -> 0.0498 and Brier 0.01334 ->
    0.00995, yet made ECE *worse*, 0.0141 -> 0.0167. NLL, Brier and ECE are
    different objectives and their minimizers do not coincide; picking by NLL
    and then reporting ECE is a silent mismatch between what was optimized and
    what is claimed.

    Carrying the bins for the whole grid costs T*J*3 numbers -- 4,320 at the
    default 96 temperatures and 15 bins -- which is nothing, and it lets the
    server minimize whichever criterion the paper actually reports.
    """
    temperatures: np.ndarray   # (T,)
    edges: np.ndarray          # (J+1,)
    count: np.ndarray          # (T, J)
    sum_p: np.ndarray          # (T, J)
    sum_y: np.ndarray          # (T, J)
    sum_sq_err: np.ndarray     # (T,) for Brier at each temperature

    def __add__(self, other: "TemperatureCalibrationSketch") -> "TemperatureCalibrationSketch":
        if not np.array_equal(self.temperatures, other.temperatures) or \
           not np.array_equal(self.edges, other.edges):
            raise ValueError("cannot sum sketches with different grids")
        return TemperatureCalibrationSketch(
            self.temperatures, self.edges,
            self.count + other.count, self.sum_p + other.sum_p,
            self.sum_y + other.sum_y, self.sum_sq_err + other.sum_sq_err)

    @property
    def n(self) -> int:
        return int(self.count[0].sum()) if len(self.count) else 0


def temperature_calibration_sketch(
    y: np.ndarray, logits: np.ndarray,
    temperatures: np.ndarray, edges: np.ndarray,
) -> TemperatureCalibrationSketch:
    y = np.asarray(y, np.float64)
    logits = np.asarray(logits, np.float64)
    T = np.asarray(temperatures, np.float64)
    n_bins = len(edges) - 1

    count = np.zeros((len(T), n_bins))
    sum_p = np.zeros((len(T), n_bins))
    sum_y = np.zeros((len(T), n_bins))
    sq = np.zeros(len(T))

    for i, temp in enumerate(T):
        p = 1.0 / (1.0 + np.exp(-logits / max(temp, 1e-9)))
        j = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
        count[i] = np.bincount(j, minlength=n_bins)
        sum_p[i] = np.bincount(j, weights=p, minlength=n_bins)
        sum_y[i] = np.bincount(j, weights=y, minlength=n_bins)
        sq[i] = np.sum((p - y) ** 2)

    return TemperatureCalibrationSketch(T, np.asarray(edges, np.float64),
                                        count, sum_p, sum_y, sq)


@dataclass
class FamilyRecallSketch:
    """Detection counts for ONE attack family, at every grid threshold.

    Every row of a family is a positive, so recall on that family is just
    "how many of its flows scored above tau" divided by how many there were --
    two additive numbers per threshold. That makes it possible to ask a
    question no pooled metric can answer: does a client that never trained on
    family F still detect F, because some *other* client did and the weights
    were averaged?

    Aggregate accuracy cannot see this. On CICIoT2023 the ten largest families
    cover 87.5% of rows, so a family with 40 rows can go completely undetected
    while every headline number stays at 0.99.
    """
    family: str
    grid: np.ndarray
    detected: np.ndarray   # (M,) family flows scoring >= tau
    n_family: int

    def __add__(self, other: "FamilyRecallSketch") -> "FamilyRecallSketch":
        if self.family != other.family or not np.array_equal(self.grid, other.grid):
            raise ValueError("cannot sum recall sketches for different families or grids")
        return FamilyRecallSketch(self.family, self.grid,
                                  self.detected + other.detected,
                                  self.n_family + other.n_family)

    def recall_at(self, tau: float) -> float:
        if self.n_family == 0:
            return float("nan")
        i = int(np.argmin(np.abs(self.grid - tau)))
        return float(self.detected[i] / self.n_family)


def family_recall_sketch(y: np.ndarray, p: np.ndarray, family_labels: np.ndarray,
                         family: str, grid: np.ndarray) -> FamilyRecallSketch:
    mask = np.asarray(family_labels).astype(str) == str(family)
    scores = np.sort(np.asarray(p, np.float64)[mask])
    n = int(mask.sum())
    detected = n - np.searchsorted(scores, grid, side="left")
    return FamilyRecallSketch(str(family), np.asarray(grid, np.float64),
                              detected.astype(np.int64), n)


# --------------------------------------------------------------------------- #
# server-side summation
# --------------------------------------------------------------------------- #

def sum_sketches(parts: list, dp_sigma: float = 0.0,
                 rng: np.random.Generator | None = None):
    """Aggregate a list of like-typed sketches, optionally under DP noise.

    Counts are clipped non-negative after noising: a negative bin count is
    meaningless and would put a hole in a reliability diagram. This is also
    where the noise/resolution trade-off bites -- sparse bins are destroyed
    first, which is why coarser bins survive a larger sigma.
    """
    if not parts:
        raise ValueError("no sketches to aggregate")
    agg = parts[0]
    for p in parts[1:]:
        agg = agg + p
    if dp_sigma <= 0:
        return agg

    if isinstance(agg, ConfusionSketch):
        return ConfusionSketch(
            agg.grid,
            noisy(agg.tp, dp_sigma, rng=rng, non_negative=True),
            noisy(agg.fp, dp_sigma, rng=rng, non_negative=True),
            noisy(agg.fn, dp_sigma, rng=rng, non_negative=True),
            noisy(agg.tn, dp_sigma, rng=rng, non_negative=True),
            agg.n_pos, agg.n_neg,
        )
    if isinstance(agg, CalibrationSketch):
        return CalibrationSketch(
            agg.edges,
            noisy(agg.count, dp_sigma, rng=rng, non_negative=True),
            noisy(agg.sum_p, dp_sigma, rng=rng, non_negative=True),
            noisy(agg.sum_y, dp_sigma, rng=rng, non_negative=True),
            float(noisy(agg.sum_sq_err, dp_sigma, rng=rng, non_negative=True)),
        )
    if isinstance(agg, TemperatureSketch):
        return TemperatureSketch(agg.temperatures,
                                 noisy(agg.nll_sum, dp_sigma, rng=rng), agg.n)
    if isinstance(agg, TemperatureCalibrationSketch):
        return TemperatureCalibrationSketch(
            agg.temperatures, agg.edges,
            noisy(agg.count, dp_sigma, rng=rng, non_negative=True),
            noisy(agg.sum_p, dp_sigma, rng=rng, non_negative=True),
            noisy(agg.sum_y, dp_sigma, rng=rng, non_negative=True),
            noisy(agg.sum_sq_err, dp_sigma, rng=rng, non_negative=True))
    return agg
