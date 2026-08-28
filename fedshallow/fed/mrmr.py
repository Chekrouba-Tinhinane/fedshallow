"""Federated mRMR feature selection from aggregated joint histograms.

ShallowNet selects features with

    S_mRMR(j) = I(X_j; Y) - beta * mean_{k in S} I(X_j; X_k)

which needs mutual information over the *pooled* training data. Mutual
information is not additive, so it cannot be averaged across clients -- but the
joint histograms it is computed from are. Clients bin their features against a
grid the server broadcasts, upload integer counts, and the server estimates MI
on the summed table. The estimate is exactly the one a centralized fit would
produce at the same bin resolution.

Communication, stated rather than hidden: the relevance term costs d*B*2
counts per client and is negligible. The redundancy term costs d*d*Bp*Bp -- at
d=82 and Bp=8 that is about 1.7 MB per client, sent once before training
starts, not per round. For very wide feature spaces set
``preprocess.mi_bins`` lower or disable selection; the ShallowNet ablation
found selection to be a marginal effect next to standardization, so it is off
by default here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dp import noisy


@dataclass
class MIHistograms:
    """One client's contribution. Integer counts, additive."""
    xy: np.ndarray    # (d, B, 2)
    xx: np.ndarray | None  # (d, d, Bp, Bp) or None when redundancy is skipped

    def __add__(self, other: "MIHistograms") -> "MIHistograms":
        xx = None if self.xx is None or other.xx is None else self.xx + other.xx
        return MIHistograms(self.xy + other.xy, xx)


def _digitize(Xs: np.ndarray, bins: int, lo: float = -3.0, hi: float = 3.0) -> np.ndarray:
    """Bin standardized features on a grid fixed by the server.

    The grid is defined in scaled space, so it is identical on every client
    without any extra negotiation -- the global scaler already fixed it.
    """
    edges = np.linspace(lo, hi, bins - 1)
    return np.clip(np.digitize(Xs, edges), 0, bins - 1).astype(np.int64)


def client_histograms(
    Xs: np.ndarray,
    y: np.ndarray,
    bins: int = 16,
    pair_bins: int = 8,
    redundancy: bool = True,
    max_rows_pairwise: int = 20_000,
    seed: int = 0,
) -> MIHistograms:
    """Compute the joint count tables one client uploads.

    ``max_rows_pairwise`` subsamples the redundancy table. Relevance always
    uses every row; redundancy is a pairwise nuisance term and a bounded
    subsample keeps the cost predictable on large silos. The subsample size is
    a config knob rather than a hidden constant so the approximation is
    visible in the run record.
    """
    Xs = np.asarray(Xs, np.float64)
    y = np.asarray(y).astype(np.int64)
    n, d = Xs.shape

    codes = _digitize(Xs, bins)
    xy = np.zeros((d, bins, 2), np.int64)
    for j in range(d):
        flat = codes[:, j] * 2 + y
        xy[j] = np.bincount(flat, minlength=bins * 2).reshape(bins, 2)

    xx = None
    if redundancy and d > 1:
        rng = np.random.default_rng(seed)
        rows = np.arange(n) if n <= max_rows_pairwise else rng.choice(n, max_rows_pairwise, False)
        pcodes = _digitize(Xs[rows], pair_bins)
        xx = np.zeros((d, d, pair_bins, pair_bins), np.int64)
        offset = np.arange(d)[None, :] * (pair_bins * pair_bins)
        for j in range(d):
            idx = offset + pcodes[:, j:j + 1] * pair_bins + pcodes
            xx[j] = np.bincount(
                idx.ravel(), minlength=d * pair_bins * pair_bins
            ).reshape(d, pair_bins, pair_bins)

    return MIHistograms(xy, xx)


def aggregate_histograms(
    parts: list[MIHistograms],
    dp_sigma: float = 0.0,
    rng: np.random.Generator | None = None,
) -> MIHistograms:
    agg = parts[0]
    for p in parts[1:]:
        agg = agg + p
    if dp_sigma > 0:
        xx = None if agg.xx is None else noisy(agg.xx, dp_sigma, rng=rng, non_negative=True)
        agg = MIHistograms(noisy(agg.xy, dp_sigma, rng=rng, non_negative=True), xx)
    return agg


def _mi_from_joint(joint: np.ndarray) -> float:
    """Plug-in MI estimate in bits from a joint count table."""
    total = joint.sum()
    if total <= 0:
        return 0.0
    p = joint / total
    px = p.sum(axis=1, keepdims=True)
    py = p.sum(axis=0, keepdims=True)
    denom = px * py
    mask = (p > 0) & (denom > 0)
    return float(np.sum(p[mask] * np.log2(p[mask] / denom[mask])))


def select_features(
    hist: MIHistograms,
    n_features: int,
    beta: float = 1.0,
) -> tuple[list[int], dict]:
    """Greedy mRMR on the aggregated tables. Runs entirely on the server."""
    d = hist.xy.shape[0]
    n_features = int(min(max(1, n_features), d))

    relevance = np.array([_mi_from_joint(hist.xy[j]) for j in range(d)])

    if hist.xx is None or beta == 0.0:
        order = np.argsort(-relevance)[:n_features]
        chosen = sorted(order.tolist())
        return chosen, {"relevance": relevance.tolist(), "mode": "relevance_only"}

    redundancy = np.zeros((d, d))
    for j in range(d):
        for k in range(j + 1, d):
            mi = _mi_from_joint(hist.xx[j, k])
            redundancy[j, k] = redundancy[k, j] = mi

    selected = [int(np.argmax(relevance))]
    remaining = set(range(d)) - set(selected)
    while len(selected) < n_features and remaining:
        best, best_score = None, -np.inf
        for j in remaining:
            score = relevance[j] - beta * float(np.mean(redundancy[j, selected]))
            if score > best_score:
                best, best_score = j, score
        selected.append(int(best))
        remaining.discard(best)

    return sorted(selected), {
        "relevance": relevance.tolist(),
        "selection_order": selected,
        "mode": "mrmr",
    }
