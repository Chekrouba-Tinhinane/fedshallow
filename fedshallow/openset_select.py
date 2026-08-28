"""Choosing the unknown-score using validation data only.

STATUS, stated up front because it matters for how the output should be used:
this selector is a DIAGNOSTIC, not yet a reliable automatic decision. Measured
against an oracle allowed to see the real unknowns, mean-rank combination chose
a score costing up to 0.27 AUROC. Minimax combination (below) is better but has
been validated on two granularities and two seeds only. Until it is validated
more widely, ``eval.unknown_score`` defaults to the robust choice rather than to
whatever this returns, and the selector's job is to report the evidence --
surrogate rankings, centroid viability, and realized regret -- so a human can
see whether the default is being contradicted.

The underlying difficulty is real and worth naming: surrogate novelty is not
real novelty. Synthetic outliers sit far from every class, so centroid distance
finds them trivially; a genuinely novel attack often sits CLOSE to a known class
(reconnaissance traffic resembles benign traffic in flow features), which is
precisely where centroid distance fails. A surrogate that is easier than the
real task in a direction that flatters one score will mis-rank it.

The problem this has to solve first: **the validation set contains no unknowns.**
That is not an oversight, it is the definition of the open-set protocol -- an
unknown family is one no client has ever observed, so it cannot appear in
anyone's validation split either. A selector that peeks at real unknowns to
choose a score is not a selector, it is a test-set leak.

So novelty has to be manufactured from data that is available. Two ways, both
implemented, because they fail differently:

**masked leave-one-class-out.** For each known class c, recompute the score with
class c erased from the model's output -- its logit column dropped, its centroid
removed -- then ask how well the remaining machinery flags class-c validation
rows as unknown. Averaged over c, that estimates "how good is this score at
noticing a class the model has no output for". It is an approximation: the body
of the network still trained on class c, so its representation is not naive
about it the way it would be about a genuinely unseen family. The approximation
is deliberate -- true leave-one-out would need one full federated retraining per
class, and the whole point of a selector is that it must be cheap enough to run.

**synthetic outliers.** Points placed off the data manifold on purpose --
between class manifolds by extreme mixup, and beyond it by inflating the scaled
feature space. No retraining and no label assumptions, but the outliers are
easier than real novel attacks, so absolute numbers from this strategy mean
little and only the *ranking* it produces is used.

Neither is trusted blindly. ``selection_regret`` in the experiment measures what
the choice actually cost against an oracle that was allowed to see the real
unknowns -- which is the only honest way to report a selection rule.

Everything here runs on the server from client sketches or on a client over its
own validation rows; no raw features cross the wire.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .evaluate.curves import auc_roc
from .evaluate.sketches import confusion_sketch, make_grid
from .openset import Centroids, normalize_scores, unknown_score

SCORES = ("msp", "maxlogit", "energy", "centroid")


# --------------------------------------------------------------------------- #
# masked leave-one-class-out
# --------------------------------------------------------------------------- #

def _mask_class(logits: np.ndarray, centroids: Centroids | None, c: int):
    """Erase one class from the model's output, as if it had never been a class."""
    keep = [j for j in range(logits.shape[1]) if j != c]
    masked_logits = logits[:, keep]
    masked_centroids = None
    if centroids is not None:
        masked_centroids = Centroids(
            mean=centroids.mean[keep], std=centroids.std[keep],
            counts=centroids.counts[keep], present=centroids.present[keep])
    return masked_logits, masked_centroids


def masked_loco_scores(logits: np.ndarray, features: np.ndarray,
                       labels: np.ndarray, centroids: Centroids,
                       n_classes: int, min_support: int = 30) -> dict[str, float]:
    """AUROC per score for "spot the class the model no longer has an output for".

    Averaged unweighted over classes on purpose: weighting by support would let
    the two dominant flood categories decide the ranking, and the score has to
    work for a rare novel family, not an abundant one.
    """
    per_score: dict[str, list[float]] = {s: [] for s in SCORES}

    for c in range(n_classes):
        held = labels == c
        if held.sum() < min_support or (~held).sum() < min_support:
            continue
        ml, mc = _mask_class(logits, centroids, c)
        for name in SCORES:
            try:
                s = unknown_score(name, ml, features, mc)
            except Exception:
                continue
            if not np.isfinite(s).all():
                s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
            lo, hi = float(np.percentile(s, 0.1)), float(np.percentile(s, 99.9))
            s01 = normalize_scores(s, lo, hi)
            sk = confusion_sketch(held.astype(np.int64), s01, make_grid(201))
            if sk.n_pos and sk.n_neg:
                per_score[name].append(auc_roc(sk))

    return {k: float(np.mean(v)) if v else float("nan") for k, v in per_score.items()}


# --------------------------------------------------------------------------- #
# synthetic outliers
# --------------------------------------------------------------------------- #

def synthetic_outliers(X_scaled: np.ndarray, labels: np.ndarray,
                       n: int = 5000, seed: int = 0) -> np.ndarray:
    """Off-manifold points, from two mechanisms that fail in different directions.

    Half by extreme mixup between rows of *different* classes -- these land in
    the gaps between class manifolds, where a genuinely novel attack of a
    familiar kind would sit. Half by inflating the scaled space, which after
    standardization is roughly unit-variance, so sampling at 3x that scale is
    reliably outside it.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X_scaled, np.float64)
    if len(X) < 4:
        return np.zeros((0, X.shape[1]))

    half = n // 2
    i = rng.integers(0, len(X), half)
    j = rng.integers(0, len(X), half)
    different = labels[i] != labels[j]
    i, j = i[different], j[different]
    lam = rng.uniform(0.4, 0.6, len(i))[:, None]
    between = lam * X[i] + (1 - lam) * X[j]

    d = X.shape[1]
    beyond = rng.normal(0.0, 3.0, size=(n - len(between), d))

    return np.vstack([between, beyond]) if len(between) else beyond


def synthetic_scores(model, X_val_scaled: np.ndarray, labels: np.ndarray,
                     centroids: Centroids, n: int = 5000,
                     seed: int = 0) -> dict[str, float]:
    """AUROC per score for real validation rows against synthetic outliers."""
    out = synthetic_outliers(X_val_scaled, labels, n, seed)
    if len(out) == 0:
        return {s: float("nan") for s in SCORES}

    lg_in, ft_in = model.logits_and_features(X_val_scaled.astype(np.float32))
    lg_out, ft_out = model.logits_and_features(out.astype(np.float32))

    res = {}
    for name in SCORES:
        s_in = unknown_score(name, lg_in, ft_in, centroids)
        s_out = unknown_score(name, lg_out, ft_out, centroids)
        both = np.concatenate([s_in, s_out])
        both = np.nan_to_num(both, nan=0.0, posinf=0.0, neginf=0.0)
        lo, hi = float(np.percentile(both, 0.1)), float(np.percentile(both, 99.9))
        y = np.concatenate([np.zeros(len(s_in), np.int64), np.ones(len(s_out), np.int64)])
        sk = confusion_sketch(y, normalize_scores(both, lo, hi), make_grid(201))
        res[name] = auc_roc(sk) if sk.n_pos and sk.n_neg else float("nan")
    return res


# --------------------------------------------------------------------------- #
# does the centroid score's assumption actually hold?
# --------------------------------------------------------------------------- #

def centroid_viability(features: np.ndarray, labels: np.ndarray,
                       centroids: Centroids, n_classes: int,
                       min_support: int = 30) -> dict:
    """Test the centroid score's premise directly instead of simulating novelty.

    Added after the surrogate strategies picked the wrong score half the time.
    The masked leave-one-class-out surrogate is structurally biased toward the
    centroid score: erasing class c's centroid makes class-c points far from
    every remaining centroid almost by construction, so the surrogate rewards
    centroid distance whether or not the premise behind it holds.

    The premise is that each class is ONE compact blob in the hidden layer. That
    is checkable directly, with no novelty needed:

        separation_c = (distance from centroid c to its nearest other centroid)
                       / (mean distance of class-c points to centroid c)

    Above 1, the class is tighter than the gap to its neighbour and a single
    centroid describes it well. Below 1, the class sprawls across the gap and a
    centroid is the wrong model of it -- which is exactly what happens to coarse
    categories like "Flood" that merge a dozen distinct techniques.

    Cheap: uses the centroids and validation features already computed, and
    reports a number that is inspectable rather than a hidden heuristic.
    """
    seps = []
    per_class = {}
    for c in range(n_classes):
        if not centroids.present[c]:
            continue
        m = labels == c
        if m.sum() < min_support:
            continue
        f = np.asarray(features[m], np.float64)
        within = float(np.sqrt(((f - centroids.mean[c]) ** 2).sum(axis=1)).mean())
        others = [j for j in range(n_classes)
                  if j != c and centroids.present[j]]
        if not others or within <= 1e-9:
            continue
        between = float(min(np.sqrt(((centroids.mean[c] - centroids.mean[j]) ** 2).sum())
                            for j in others))
        seps.append(between / within)
        per_class[int(c)] = round(between / within, 3)

    mean_sep = float(np.mean(seps)) if seps else 0.0
    # squashed to [0, 1]: 1.0 separation is the break-even point where a class
    # is exactly as wide as the gap to its neighbour
    viability = float(np.clip(mean_sep, 0.0, 2.0) / 2.0)
    return {"mean_separation": mean_sep, "viability": viability,
            "per_class_separation": per_class,
            "verdict": ("centroid modelling is sound" if mean_sep >= 1.0
                        else "classes are broader than the gaps between them; "
                             "a single centroid is the wrong model")}


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #

@dataclass
class Selection:
    chosen: str
    strategy: str
    loco: dict = field(default_factory=dict)
    synthetic: dict = field(default_factory=dict)
    combined: dict = field(default_factory=dict)
    agree: bool = False
    viability: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"chosen": self.chosen, "strategy": self.strategy,
                "loco_auroc": self.loco, "synthetic_auroc": self.synthetic,
                "combined_rank_score": self.combined,
                "strategies_agree": self.agree,
                "centroid_viability": self.viability}


def _rank(d: dict[str, float]) -> dict[str, float]:
    """Rank-normalize, so two strategies on different scales can be combined.

    Raw AUROCs are not comparable across strategies -- synthetic outliers are
    much easier than a held-out class, so its numbers sit higher for every
    score. Ranks are.
    """
    valid = {k: v for k, v in d.items() if np.isfinite(v)}
    if not valid:
        return {k: 0.0 for k in d}
    order = sorted(valid, key=lambda k: -valid[k])
    n = len(order)
    out = {k: 0.0 for k in d}
    for pos, k in enumerate(order):
        out[k] = (n - pos) / n
    return out


def select_unknown_score(logits, features, labels, centroids, n_classes,
                         model=None, X_val_scaled=None,
                         strategy: str = "combined", seed: int = 0) -> Selection:
    """Pick the unknown-score from validation data alone.

    ``strategy``: "loco", "synthetic", or "combined" (mean of the two rank
    vectors). Combined is the default because the two surrogates disagree in
    different places, and a rank average is more stable than either alone.
    """
    loco = masked_loco_scores(logits, features, labels, centroids, n_classes)
    synth = {}
    if model is not None and X_val_scaled is not None:
        synth = synthetic_scores(model, X_val_scaled, labels, centroids, seed=seed)

    if strategy == "loco" or not synth:
        combined = _rank(loco)
        used = "loco"
    elif strategy == "synthetic":
        combined = _rank(synth)
        used = "synthetic"
    else:
        r1, r2 = _rank(loco), _rank(synth)
        combined = {k: 0.5 * (r1.get(k, 0.0) + r2.get(k, 0.0)) for k in SCORES}
        used = "combined"

    viability = centroid_viability(features, labels, centroids, n_classes)

    # MINIMAX, not mean-rank. Measured on CICIoT2023, each surrogate carries a
    # strong and opposite bias: masked-LOCO ranks MSP first (0.997) though MSP
    # is worst on real unknowns, and synthetic outliers rank centroid first
    # (0.968) though centroid falls to chance on real unknowns at coarse
    # granularity. Averaging their ranks lets whichever surrogate is more
    # confident install its favourite, which is how the mean-rank version
    # picked a score costing 0.27 AUROC.
    #
    # A score that neither surrogate hates is the safer bet than one that a
    # single surrogate loves, so the combination takes the WORST rank a score
    # receives and maximizes that. On the measured data this is what identifies
    # maxlogit/energy -- never first under either surrogate, never far down
    # either, and never worse than second on the real task at any granularity
    # tested, whereas centroid ranges from best (0.886) to chance (0.504).
    if used == "combined" and synth:
        r1, r2 = _rank(loco), _rank(synth)
        combined = {k: min(r1.get(k, 0.0), r2.get(k, 0.0)) for k in SCORES}

    chosen = max(combined, key=lambda k: combined[k])
    # ties (maxlogit and energy are near-identical by construction) resolve to
    # the one with the better worst-case surrogate AUROC, then alphabetically,
    # so the choice is deterministic rather than dict-order dependent
    top = [k for k in SCORES if abs(combined[k] - combined[chosen]) < 1e-9]
    if len(top) > 1:
        def worst_surrogate(k):
            vals = [v for v in (loco.get(k), synth.get(k)) if v is not None and np.isfinite(v)]
            return min(vals) if vals else -1.0
        chosen = max(sorted(top), key=worst_surrogate)
    best_loco = max(loco, key=lambda k: loco[k] if np.isfinite(loco[k]) else -1)
    best_syn = (max(synth, key=lambda k: synth[k] if np.isfinite(synth[k]) else -1)
                if synth else best_loco)

    return Selection(chosen=chosen, strategy=used, loco=loco, synthetic=synth,
                     combined=combined, agree=bool(best_loco == best_syn),
                     viability=viability)


def selection_regret(selected: str, test_auroc: dict[str, float]) -> dict:
    """What the choice actually cost, against an oracle allowed to see unknowns.

    This is the number that says whether the selector is worth having. A rule
    that picks a score with no reference to how that score performs on the real
    task is not validated by its own internal metric -- only by this.
    """
    valid = {k: v for k, v in test_auroc.items() if np.isfinite(v)}
    if not valid:
        return {"selected": selected, "regret": float("nan")}
    oracle = max(valid, key=lambda k: valid[k])
    worst = min(valid, key=lambda k: valid[k])
    return {
        "selected": selected,
        "selected_test_auroc": valid.get(selected, float("nan")),
        "oracle": oracle, "oracle_test_auroc": valid[oracle],
        "worst": worst, "worst_test_auroc": valid[worst],
        "regret": float(valid[oracle] - valid.get(selected, np.nan)),
        "regret_avoided": float(valid.get(selected, np.nan) - valid[worst]),
        "picked_oracle": bool(selected == oracle),
    }
