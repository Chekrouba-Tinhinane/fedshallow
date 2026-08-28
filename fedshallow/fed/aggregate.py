"""Server-side aggregation rules.

Three are provided so that the claim "the operating point matters more than
the aggregator" can actually be tested rather than asserted. The reproducibility
literature is consistent on this point: a carefully tuned FedAvg is usually
competitive with more elaborate rules, so FedAvg here is a first-class baseline
that gets the same tuning budget as everything else, not a straw man.
"""

from __future__ import annotations

from collections import OrderedDict

import torch


Weights = "OrderedDict[str, torch.Tensor]"


def _zeros_like(w: Weights) -> Weights:
    return OrderedDict((k, torch.zeros_like(v)) for k, v in w.items())


def weighted_average(updates: list[tuple[Weights, int]]) -> Weights:
    """FedAvg: sum_k (n_k / n) * w_k.

    Weighting by local training-set size is what makes the aggregate match a
    centralized epoch in expectation. It is also what makes a large client
    dominate, which is precisely why the evaluation module reports both
    sample-weighted and unweighted client metrics.
    """
    if not updates:
        raise ValueError("no client updates to aggregate")
    total = float(sum(n for _, n in updates))
    if total <= 0:
        raise ValueError("aggregate client sample count is zero")

    out = _zeros_like(updates[0][0])
    for weights, n in updates:
        scale = n / total
        for k, v in weights.items():
            out[k] = out[k] + v.to(out[k].dtype) * scale
    return out


class FedAvg:
    name = "fedavg"

    def __init__(self, **_: object) -> None:
        pass

    def step(self, global_weights: Weights, updates: list[tuple[Weights, int]]) -> Weights:
        return weighted_average(updates)


class FedProx(FedAvg):
    """Aggregation is identical to FedAvg; the proximal term lives client-side.

    Held separately anyway so the run record names the algorithm that was
    actually used, and so ``mu`` is carried in one place.
    """
    name = "fedprox"

    def __init__(self, mu: float = 0.01, **_: object) -> None:
        self.mu = float(mu)


class FedAdam:
    """Server-side adaptive optimization over the aggregated pseudo-gradient.

    The averaged client delta is treated as a gradient and fed to Adam on the
    server. Worth including because it is markedly less sensitive to the client
    learning rate than plain FedAvg, which shrinks the hyperparameter search --
    a real consideration when a single federated run is expensive.
    """
    name = "fedadam"

    def __init__(self, server_lr: float = 1e-2, beta1: float = 0.9,
                 beta2: float = 0.99, eps: float = 1e-3, **_: object) -> None:
        self.lr, self.b1, self.b2, self.eps = server_lr, beta1, beta2, eps
        self._m: Weights | None = None
        self._v: Weights | None = None
        self._t = 0

    def step(self, global_weights: Weights, updates: list[tuple[Weights, int]]) -> Weights:
        avg = weighted_average(updates)
        delta = OrderedDict((k, avg[k] - global_weights[k].to(avg[k].dtype))
                            for k in avg)

        if self._m is None:
            self._m, self._v = _zeros_like(delta), _zeros_like(delta)
        self._t += 1

        out: Weights = OrderedDict()
        for k, g in delta.items():
            if not torch.is_floating_point(g):
                out[k] = avg[k]
                continue
            self._m[k] = self.b1 * self._m[k] + (1 - self.b1) * g
            self._v[k] = self.b2 * self._v[k] + (1 - self.b2) * g.pow(2)
            m_hat = self._m[k] / (1 - self.b1 ** self._t)
            v_hat = self._v[k] / (1 - self.b2 ** self._t)
            out[k] = global_weights[k].to(g.dtype) + self.lr * m_hat / (v_hat.sqrt() + self.eps)
        return out


AGGREGATORS = {"fedavg": FedAvg, "fedprox": FedProx, "fedadam": FedAdam}


def build_aggregator(name: str, **kwargs):
    if name not in AGGREGATORS:
        raise ValueError(f"unknown aggregator {name!r}; have {sorted(AGGREGATORS)}")
    return AGGREGATORS[name](**kwargs)
