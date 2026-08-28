"""Open-set recognition: naming the attack, and refusing to name the unknown one.

The binary detector answers "attack or not". This answers two harder questions
at once: *which* attack family, and *is this a family I have never seen*.

Why this belongs in this project rather than being a separate one: the earlier
threshold-free re-measurement found that the shared model ranks a never-seen
family about as well for every client as for the one that trained on it. What
non-holders lacked was not knowledge but a way to set an operating point for
something they had never observed. Open-set recognition is the formal statement
of that problem, so the whole operating-point machinery already built here
applies to it unchanged.

That is the design principle throughout this module. An unknown-score is a
scalar per flow, exactly like the binary detector's probability, so:

  * ``ConfusionSketch`` over (known vs unknown) gives the known/unknown AUROC
    with no new aggregation code;
  * the P1-P4 threshold policies choose the unknown-cutoff per client, which is
    precisely the "cannot calibrate for what you have not seen" problem;
  * class centroids are means of hidden activations, so they are SUMS, and they
    federate through the same additive protocol as everything else.

Four unknown-scores are provided because they fail differently and the point is
to compare them, not to assume one.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .model import ACTIVATIONS

EPS = 1e-12


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #

class OpenSetShallowNet(nn.Module):
    """Same one-hidden-layer body as the binary detector, C outputs instead of 1.

    Deliberately the same shape: the contribution is the protocol, not the
    architecture, and keeping the body identical means the binary and open-set
    results are comparable rather than confounded by capacity.

    ``hidden_features`` is exposed because the centroid and distance scores need
    the representation, not just the logits.
    """

    def __init__(self, n_features: int, n_classes: int, hidden: int = 64,
                 activation: str = "relu", dropout: float = 0.0):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}")
        self.n_features = int(n_features)
        self.n_classes = int(n_classes)
        self.hidden = int(hidden)

        body: list[nn.Module] = [nn.Linear(n_features, hidden), ACTIVATIONS[activation]()]
        if dropout > 0:
            body.append(nn.Dropout(dropout))
        self.body = nn.Sequential(*body)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_weights(self) -> OrderedDict:
        return OrderedDict((k, v.detach().cpu().clone()) for k, v in self.state_dict().items())

    def set_weights(self, w: OrderedDict) -> None:
        self.load_state_dict(w)

    @torch.no_grad()
    def logits_and_features(self, X: np.ndarray, batch: int = 8192,
                            device: "torch.device | str | None" = None):
        """Logits and hidden activations from ONE forward pass.

        The unknown-scores need both -- maxlogit and energy read the logits,
        centroid distance reads the representation -- and computing them
        separately would double the cost of every open-set evaluation.
        """
        self.eval()
        if device is not None:
            self.to(device)
        dev = next(self.parameters()).device
        L, H = [], []
        for i in range(0, len(X), batch):
            xb = torch.from_numpy(
                np.ascontiguousarray(X[i:i + batch], np.float32)).to(dev)
            h = self.body(xb)
            L.append(self.head(h).cpu().numpy())
            H.append(h.cpu().numpy())
        if not L:
            return (np.zeros((0, self.n_classes), np.float32),
                    np.zeros((0, self.hidden), np.float32))
        return np.concatenate(L), np.concatenate(H)


# --------------------------------------------------------------------------- #
# federated class centroids
# --------------------------------------------------------------------------- #

@dataclass
class CentroidSketch:
    """Per-class sums of hidden activations. Additive, like everything else.

    A class centroid is a mean, and a mean is a sum over a count -- so the
    server can build global centroids from client contributions without seeing a
    single activation vector, using the same protocol as the feature scaler.
    Cost is C*(h+1) numbers per client, sent once after training.
    """
    sums: np.ndarray     # (C, h)
    counts: np.ndarray   # (C,)
    sq_sums: np.ndarray  # (C, h) -- for per-class spread, used to whiten distances

    def __add__(self, other: "CentroidSketch") -> "CentroidSketch":
        return CentroidSketch(self.sums + other.sums, self.counts + other.counts,
                              self.sq_sums + other.sq_sums)


def centroid_sketch(features: np.ndarray, labels: np.ndarray, n_classes: int) -> CentroidSketch:
    h = features.shape[1] if len(features) else 0
    sums = np.zeros((n_classes, h))
    sq = np.zeros((n_classes, h))
    counts = np.zeros(n_classes)
    for c in range(n_classes):
        m = labels == c
        if m.any():
            block = features[m].astype(np.float64)
            sums[c] = block.sum(axis=0)
            sq[c] = (block ** 2).sum(axis=0)
            counts[c] = int(m.sum())
    return CentroidSketch(sums, counts, sq)


@dataclass
class Centroids:
    mean: np.ndarray     # (C, h)
    std: np.ndarray      # (C, h)
    counts: np.ndarray   # (C,)
    present: np.ndarray  # (C,) bool -- classes anyone actually held

    def distances(self, features: np.ndarray, whiten: bool = True) -> np.ndarray:
        """Distance from each row to every class centroid, shape (n, C).

        Whitened by per-class spread so a class that occupies a broad region of
        the representation is not penalized against a tight one -- without it
        the score mostly measures class variance.
        """
        f = np.asarray(features, np.float64)
        out = np.full((len(f), len(self.mean)), np.inf)
        for c in range(len(self.mean)):
            if not self.present[c]:
                continue
            diff = f - self.mean[c]
            if whiten:
                diff = diff / np.maximum(self.std[c], 1e-6)
            out[:, c] = np.sqrt((diff ** 2).sum(axis=1))
        return out


def aggregate_centroids(parts: list[CentroidSketch], min_count: int = 10) -> Centroids:
    agg = parts[0]
    for p in parts[1:]:
        agg = agg + p
    n = np.maximum(agg.counts, 1)[:, None]
    mean = agg.sums / n
    var = np.maximum(agg.sq_sums / n - mean ** 2, 0.0)
    return Centroids(mean=mean, std=np.sqrt(var), counts=agg.counts,
                     present=agg.counts >= min_count)


# --------------------------------------------------------------------------- #
# unknown-scores
# --------------------------------------------------------------------------- #

def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.maximum(e.sum(axis=1, keepdims=True), EPS)


def score_msp(logits: np.ndarray, **_) -> np.ndarray:
    """1 - max softmax probability. The standard weak baseline.

    Weak because softmax normalizes away the overall magnitude: a flow that
    resembles nothing at all can still produce a confident-looking distribution
    once the logits are squashed onto the simplex.
    """
    return 1.0 - _softmax(logits).max(axis=1)


def score_maxlogit(logits: np.ndarray, **_) -> np.ndarray:
    """Negative max logit, kept before normalization.

    Retains the magnitude softmax discards, which is usually why it beats MSP.
    """
    return -np.asarray(logits, np.float64).max(axis=1)


def score_energy(logits: np.ndarray, temperature: float = 1.0, **_) -> np.ndarray:
    """Negative free energy, -T * logsumexp(logits / T).

    A smooth aggregate over all classes rather than only the top one, which is
    what makes it robust when a flow is moderately similar to several known
    families at once -- the case where a genuinely novel attack usually lands.
    """
    z = np.asarray(logits, np.float64) / max(temperature, EPS)
    m = z.max(axis=1, keepdims=True)
    lse = (m.squeeze(1) + np.log(np.exp(z - m).sum(axis=1)))
    return -temperature * lse


def score_centroid(logits: np.ndarray, features: np.ndarray = None,
                   centroids: Centroids = None, **_) -> np.ndarray:
    """Distance to the nearest known class centroid in the hidden layer.

    The only score here that consults the representation instead of the output
    layer -- which matters given the earlier finding that the shared
    representation carries more about an unseen family than the output layer
    expresses.
    """
    if features is None or centroids is None:
        raise ValueError("centroid score needs hidden features and fitted centroids")
    return centroids.distances(features).min(axis=1)


SCORES = {"msp": score_msp, "maxlogit": score_maxlogit,
          "energy": score_energy, "centroid": score_centroid}


def unknown_score(name: str, logits, features=None, centroids=None,
                  temperature: float = 1.0) -> np.ndarray:
    if name not in SCORES:
        raise ValueError(f"unknown score {name!r}; have {sorted(SCORES)}")
    return SCORES[name](logits, features=features, centroids=centroids,
                        temperature=temperature)


def normalize_scores(s: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Map an unbounded score to [0, 1] using bounds agreed across the federation.

    Necessary because the threshold grid and every sketch in this framework live
    on [0, 1]. The bounds must come from aggregated statistics, not per client,
    or two clients would put the same flow at different points on the grid and
    the summed counts would be meaningless.
    """
    s = np.asarray(s, np.float64)
    if not np.isfinite(hi - lo) or hi - lo < EPS:
        return np.clip(s, 0.0, 1.0)
    return np.clip((s - lo) / (hi - lo), 0.0, 1.0)


# --------------------------------------------------------------------------- #
# score-range agreement
# --------------------------------------------------------------------------- #

@dataclass
class ScoreRangeSketch:
    """Bounds and a coarse histogram, so the server can fix a shared score range."""
    lo: float
    hi: float
    n: int

    def __add__(self, other: "ScoreRangeSketch") -> "ScoreRangeSketch":
        return ScoreRangeSketch(min(self.lo, other.lo), max(self.hi, other.hi),
                                self.n + other.n)


def score_range_sketch(scores: np.ndarray) -> ScoreRangeSketch:
    s = np.asarray(scores, np.float64)
    if len(s) == 0:
        return ScoreRangeSketch(np.inf, -np.inf, 0)
    # robust bounds: extreme outliers would flatten the grid for everyone else
    return ScoreRangeSketch(float(np.percentile(s, 0.1)),
                            float(np.percentile(s, 99.9)), int(len(s)))


def aggregate_score_range(parts: list[ScoreRangeSketch]) -> tuple[float, float]:
    agg = parts[0]
    for p in parts[1:]:
        agg = agg + p
    if not np.isfinite(agg.lo) or not np.isfinite(agg.hi):
        return 0.0, 1.0
    return agg.lo, agg.hi


def multiclass_weighted_ce(logits: torch.Tensor, targets: torch.Tensor,
                           weights: torch.Tensor | None = None) -> torch.Tensor:
    """Class-weighted cross-entropy, the multi-class analogue of the weighted BCE.

    Weights come from globally aggregated class counts, so a family holding 13
    flows is not simply ignored by the optimizer.
    """
    return nn.functional.cross_entropy(logits, targets, weight=weights)
