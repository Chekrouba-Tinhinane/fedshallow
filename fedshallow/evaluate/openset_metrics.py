"""Open-set evaluation from additive sketches.

Three questions, three sketches, all sums:

  1. "Is this flow from a family I know?"  -> a binary problem on the
     unknown-score, so ``ConfusionSketch`` handles it with no new code and the
     existing P1-P4 threshold policies choose the cutoff.
  2. "Which known family is it?"           -> ``MultiClassSketch``, a C x C
     confusion matrix, additive.
  3. "Both at once"                        -> the OSCR curve, which is the only
     honest open-set metric: it plots correct-classification rate on knowns
     against false-unknown-acceptance, so a model cannot win by rejecting
     everything or by never rejecting anything.

Reporting closed-set accuracy alone on an open-set problem is the standard
failure. A detector that labels every novel attack as its nearest known family
scores perfectly on closed-set accuracy while being useless in deployment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .curves import EPS, auc_roc
from .sketches import ConfusionSketch, confusion_sketch


# --------------------------------------------------------------------------- #
# multi-class confusion
# --------------------------------------------------------------------------- #

@dataclass
class MultiClassSketch:
    """C x C counts of (true class, predicted class). Additive."""
    matrix: np.ndarray     # (C, C) int
    class_names: list[str]

    def __add__(self, other: "MultiClassSketch") -> "MultiClassSketch":
        if self.class_names != other.class_names:
            raise ValueError("cannot sum sketches with different class vocabularies")
        return MultiClassSketch(self.matrix + other.matrix, self.class_names)

    @property
    def n(self) -> int:
        return int(self.matrix.sum())

    def accuracy(self) -> float:
        return float(np.trace(self.matrix) / max(self.n, 1))

    def per_class_recall(self) -> dict[str, float]:
        out = {}
        for i, name in enumerate(self.class_names):
            support = self.matrix[i].sum()
            out[name] = float(self.matrix[i, i] / support) if support else float("nan")
        return out

    def macro_f1(self) -> float:
        f1s = []
        for i in range(len(self.class_names)):
            tp = self.matrix[i, i]
            fn = self.matrix[i].sum() - tp
            fp = self.matrix[:, i].sum() - tp
            p = tp / (tp + fp + EPS)
            r = tp / (tp + fn + EPS)
            if self.matrix[i].sum():
                f1s.append(2 * p * r / (p + r + EPS))
        return float(np.mean(f1s)) if f1s else 0.0

    def to_dict(self) -> dict:
        return {"accuracy": self.accuracy(), "macro_f1": self.macro_f1(),
                "per_class_recall": self.per_class_recall(),
                "support": {n: int(self.matrix[i].sum())
                            for i, n in enumerate(self.class_names)},
                "n": self.n}


def multiclass_sketch(y_true: np.ndarray, y_pred: np.ndarray,
                      class_names: list[str]) -> MultiClassSketch:
    C = len(class_names)
    t = np.asarray(y_true, np.int64)
    p = np.asarray(y_pred, np.int64)
    keep = (t >= 0) & (t < C) & (p >= 0) & (p < C)
    mat = np.bincount(t[keep] * C + p[keep], minlength=C * C).reshape(C, C)
    return MultiClassSketch(mat.astype(np.int64), list(class_names))


# --------------------------------------------------------------------------- #
# known vs unknown
# --------------------------------------------------------------------------- #

def known_unknown_sketch(is_unknown: np.ndarray, score01: np.ndarray,
                         grid: np.ndarray) -> ConfusionSketch:
    """Reuses the binary machinery: "unknown" is just the positive class.

    So known/unknown AUROC, the cost curve, and every threshold policy come for
    free, which is the whole reason the unknown-score is normalized to [0, 1].
    """
    return confusion_sketch(np.asarray(is_unknown).astype(np.int64), score01, grid)


def known_unknown_auroc(s: ConfusionSketch) -> float:
    return auc_roc(s)


# --------------------------------------------------------------------------- #
# OSCR
# --------------------------------------------------------------------------- #

@dataclass
class OSCRSketch:
    """Counts for the OSCR curve, on a shared unknown-score grid.

    At each threshold:
      ``correct_known``  known flows accepted AND classified correctly
      ``accepted_known`` known flows accepted at all
      ``accepted_unknown`` unknown flows wrongly accepted
    Plus the totals. Every field is a sum, so the curve federates.
    """
    grid: np.ndarray
    correct_known: np.ndarray
    accepted_known: np.ndarray
    accepted_unknown: np.ndarray
    n_known: int
    n_unknown: int

    def __add__(self, other: "OSCRSketch") -> "OSCRSketch":
        if not np.array_equal(self.grid, other.grid):
            raise ValueError("cannot sum OSCR sketches on different grids")
        return OSCRSketch(self.grid,
                          self.correct_known + other.correct_known,
                          self.accepted_known + other.accepted_known,
                          self.accepted_unknown + other.accepted_unknown,
                          self.n_known + other.n_known,
                          self.n_unknown + other.n_unknown)

    def curve(self) -> tuple[np.ndarray, np.ndarray]:
        """(false-unknown-acceptance rate, correct-classification rate)."""
        fpr = self.accepted_unknown / max(self.n_unknown, 1)
        ccr = self.correct_known / max(self.n_known, 1)
        order = np.argsort(fpr, kind="stable")
        return fpr[order], ccr[order]

    def oscr_auc(self) -> float:
        fpr, ccr = self.curve()
        fpr = np.concatenate([[0.0], fpr, [1.0]])
        ccr = np.concatenate([[0.0], ccr, [ccr[-1] if len(ccr) else 0.0]])
        area = np.trapezoid(ccr, fpr) if hasattr(np, "trapezoid") else np.trapz(ccr, fpr)
        return float(area)

    def ccr_at_fpr(self, target: float = 0.05) -> float:
        """The number an operator actually asks for: how much do I still
        classify correctly at a false-alarm budget I can live with."""
        fpr, ccr = self.curve()
        ok = fpr <= target
        return float(ccr[ok].max()) if ok.any() else 0.0


def oscr_sketch(is_unknown: np.ndarray, correct: np.ndarray,
                score01: np.ndarray, grid: np.ndarray) -> OSCRSketch:
    """``correct`` = the predicted known class matched the true one."""
    is_unknown = np.asarray(is_unknown).astype(bool)
    correct = np.asarray(correct).astype(bool)
    s = np.asarray(score01, np.float64)

    known = ~is_unknown
    # accepted means the unknown-score is BELOW the threshold
    k_scores = np.sort(s[known])
    u_scores = np.sort(s[is_unknown])
    ck_scores = np.sort(s[known & correct])

    accepted_known = np.searchsorted(k_scores, grid, side="right")
    accepted_unknown = np.searchsorted(u_scores, grid, side="right")
    correct_known = np.searchsorted(ck_scores, grid, side="right")

    return OSCRSketch(np.asarray(grid, np.float64),
                      correct_known.astype(np.int64),
                      accepted_known.astype(np.int64),
                      accepted_unknown.astype(np.int64),
                      int(known.sum()), int(is_unknown.sum()))


def openset_report(mc: MultiClassSketch, ku: ConfusionSketch,
                   oscr: OSCRSketch) -> dict:
    return {
        "closed_set": mc.to_dict(),
        "known_vs_unknown_auroc": known_unknown_auroc(ku),
        "oscr_auc": oscr.oscr_auc(),
        "ccr_at_fpr_0.05": oscr.ccr_at_fpr(0.05),
        "ccr_at_fpr_0.10": oscr.ccr_at_fpr(0.10),
        "n_known": oscr.n_known, "n_unknown": oscr.n_unknown,
    }
