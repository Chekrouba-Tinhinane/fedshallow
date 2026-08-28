"""Calibration: measuring it, and fixing it, without moving any data.

Two things happen here and they are worth keeping distinct.

*Measurement* is the reliability diagram, ECE and Brier score, reconstructed
from summed bin counts. The source paper reports ECE = 0.0010 and Brier =
0.0004 on one split and is careful to say those numbers "should not be
extrapolated to unseen attack families, different class priors, or distinct
telemetry schemas" -- which in a federation is not a caveat but the normal
case, since every client *is* a different class prior.

*Correction* is temperature scaling, Platt scaling, and prior shift. The
theoretical result to keep in mind is that global calibration error stays
lower-bounded even when client label distributions are constrained: one global
scalar cannot calibrate every client at once under heterogeneity. So all three
correctors are offered in global, local, and shrunken form, and which one wins
is an experimental question this framework is built to answer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sketches import (CalibrationSketch, TemperatureCalibrationSketch,
                       TemperatureSketch)

EPS = 1e-12


# --------------------------------------------------------------------------- #
# measurement
# --------------------------------------------------------------------------- #

@dataclass
class ReliabilityCurve:
    centers: np.ndarray      # mean predicted probability per occupied bin
    accuracies: np.ndarray   # observed positive rate per occupied bin
    weights: np.ndarray      # n_j / n
    counts: np.ndarray

    def to_dict(self) -> dict:
        return {
            "confidence": self.centers.tolist(),
            "accuracy": self.accuracies.tolist(),
            "weight": self.weights.tolist(),
            "count": self.counts.tolist(),
        }


def reliability(s: CalibrationSketch) -> ReliabilityCurve:
    occupied = s.count > 0
    n = max(int(s.count.sum()), 1)
    return ReliabilityCurve(
        centers=s.sum_p[occupied] / s.count[occupied],
        accuracies=s.sum_y[occupied] / s.count[occupied],
        weights=s.count[occupied] / n,
        counts=s.count[occupied],
    )


def expected_calibration_error(s: CalibrationSketch) -> float:
    """ECE = sum_m (|B_m|/N) * |acc(B_m) - conf(B_m)|, exactly the source
    paper's definition, computed on the aggregate rather than on pooled rows."""
    c = reliability(s)
    if len(c.centers) == 0:
        return 0.0
    return float(np.sum(c.weights * np.abs(c.accuracies - c.centers)))


def maximum_calibration_error(s: CalibrationSketch) -> float:
    c = reliability(s)
    return float(np.max(np.abs(c.accuracies - c.centers))) if len(c.centers) else 0.0


def brier_score(s: CalibrationSketch) -> float:
    n = int(s.count.sum())
    return float(s.sum_sq_err / n) if n else 0.0


# --------------------------------------------------------------------------- #
# correction: temperature scaling
# --------------------------------------------------------------------------- #

def fit_temperature(sketch: TemperatureSketch) -> tuple[float, dict]:
    """argmin_T of the summed NLL. One round, one argmin, no gradients.

    Temperature scaling is argmax-preserving, so accuracy at a *fixed decision
    rule* is untouched -- it moves confidences only. That property is why it is
    the right first corrector: it cannot damage the discrimination the training
    pipeline worked for.
    """
    T = sketch.temperatures
    mean_nll = sketch.nll_sum / max(sketch.n, 1)
    i = int(np.argmin(mean_nll))
    at_boundary = i in (0, len(T) - 1)
    return float(T[i]), {
        "temperature": float(T[i]),
        "at_grid_boundary": at_boundary,
        "warning": (f"NLL optimum sits at the edge of the temperature grid "
                    f"[{T[0]:.3f}, {T[-1]:.3f}]; widen it."
                    if at_boundary else None),
        "nll_at_best": float(mean_nll[i]),
        "nll_at_unit": float(np.interp(1.0, T, mean_nll)),
        "improved": bool(mean_nll[i] < np.interp(1.0, T, mean_nll)),
        "grid": T.tolist(),
        "mean_nll": mean_nll.tolist(),
    }


def fit_temperature_by_criterion(
    sketch: TemperatureCalibrationSketch,
    criterion: str = "ece",
) -> tuple[float, dict]:
    """Choose the temperature that minimizes the metric you actually report.

    ``criterion`` is "ece" or "brier". Use this when the paper's calibration
    table is an ECE table -- minimizing NLL and reporting ECE is a mismatch
    between the objective and the claim, and on real data the two disagree.

    Returns the full curve for every criterion so the disagreement is visible
    rather than hidden behind one number.
    """
    T = sketch.temperatures
    n = max(sketch.n, 1)

    occupied = sketch.count > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        conf = np.where(occupied, sketch.sum_p / np.maximum(sketch.count, 1), 0.0)
        acc = np.where(occupied, sketch.sum_y / np.maximum(sketch.count, 1), 0.0)
    ece = np.sum((sketch.count / n) * np.abs(acc - conf), axis=1)
    brier = sketch.sum_sq_err / n

    curves = {"ece": ece, "brier": brier}
    if criterion not in curves:
        raise ValueError(f"criterion must be one of {sorted(curves)}, got {criterion!r}")

    i = int(np.argmin(curves[criterion]))
    unit = int(np.argmin(np.abs(T - 1.0)))

    # A minimum sitting on the first or last grid point is not a minimum, it is
    # the search running out of room. On CICIoT2023 the ECE criterion does
    # exactly this: 96% of flows land in one reliability bin, so the ECE curve
    # is nearly flat and the argmin slides to the grid edge. Returning that
    # silently would dress an artefact up as a fitted parameter.
    at_boundary = i in (0, len(T) - 1)
    spread = float(curves[criterion].max() - curves[criterion].min())

    return float(T[i]), {
        "criterion": criterion,
        "at_grid_boundary": at_boundary,
        "curve_spread": spread,
        "degenerate": bool(at_boundary or spread < 1e-4),
        "warning": (
            f"{criterion} optimum sits at the edge of the temperature grid "
            f"[{T[0]:.3f}, {T[-1]:.3f}] and the curve spans only {spread:.2e}; "
            f"the criterion is not identifying a temperature on this data. "
            f"Widen the grid or use a criterion that is not dominated by one "
            f"reliability bin." if at_boundary else None),
        "temperature": float(T[i]),
        "ece_at_best": float(ece[i]),
        "brier_at_best": float(brier[i]),
        "ece_at_unit": float(ece[unit]),
        "brier_at_unit": float(brier[unit]),
        "improved": bool(curves[criterion][i] < curves[criterion][unit]),
        "grid": T.tolist(),
        "ece_curve": ece.tolist(),
        "brier_curve": brier.tolist(),
    }


def apply_temperature(logits: np.ndarray, T: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(logits, np.float64) / max(T, EPS)))


def shrink_temperature(t_local: float, t_global: float, n_local: int,
                       kappa: float = 500.0) -> float:
    """T_k = lambda*T_local + (1-lambda)*T_global with lambda = n/(n+kappa).

    Empirical-Bayes shrinkage toward the federation. A client with plenty of
    validation data keeps its own estimate; a client with fifty samples, whose
    local fit is mostly noise, is pulled to the global one. ``kappa`` is the
    sample count at which the two are trusted equally.
    """
    lam = n_local / (n_local + max(kappa, EPS))
    return float(lam * t_local + (1.0 - lam) * t_global)


# --------------------------------------------------------------------------- #
# correction: prior shift
# --------------------------------------------------------------------------- #

def prior_correct(p: np.ndarray, train_prior: float, target_prior: float) -> np.ndarray:
    """Re-base probabilities from the training prevalence to a local one.

        p' / (1 - p')  =  p / (1 - p) * [pi_t (1 - pi_s)] / [(1 - pi_t) pi_s]

    Often the largest single win under heterogeneity, and it costs nothing:
    every client already knows its own attack prevalence. It is also the
    correction the source paper asks for in its own future work, where it notes
    that during a severe incident attack traffic can dominate and invert the
    prior the threshold was chosen under.
    """
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    pi_s = float(np.clip(train_prior, EPS, 1 - EPS))
    pi_t = float(np.clip(target_prior, EPS, 1 - EPS))
    odds = (p / (1 - p)) * (pi_t * (1 - pi_s)) / ((1 - pi_t) * pi_s)
    return odds / (1.0 + odds)


# --------------------------------------------------------------------------- #
# correction: Platt scaling
# --------------------------------------------------------------------------- #

def fit_platt(logits: np.ndarray, y: np.ndarray, iters: int = 100,
              lr: float = 0.1) -> tuple[float, float]:
    """Fit sigma(a*z + b) by Newton-ish gradient descent on the local NLL.

    Two parameters instead of one. Federating it needs gradient aggregation
    rather than a grid, so it is provided as a *local* corrector -- useful for
    per-client calibration where communication is zero anyway. For the global
    case prefer temperature scaling, which needs one round.
    """
    z = np.asarray(logits, np.float64)
    t = np.asarray(y, np.float64)
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(a * z + b)))
        ga = float(np.mean((p - t) * z))
        gb = float(np.mean(p - t))
        a -= lr * ga
        b -= lr * gb
    return float(a), float(b)


def apply_platt(logits: np.ndarray, a: float, b: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(a * np.asarray(logits, np.float64) + b)))


def calibration_report(s: CalibrationSketch) -> dict:
    return {
        "ece": expected_calibration_error(s),
        "mce": maximum_calibration_error(s),
        "brier": brier_score(s),
        "reliability": reliability(s).to_dict(),
        "n": int(s.count.sum()),
    }
