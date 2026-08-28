"""Optional differential-privacy noise on aggregated statistics.

Scope note, stated plainly because it matters for how results are read: this
module adds calibrated Gaussian noise to aggregates so that the noise/utility
trade-off can be *measured*. It is not a privacy accountant and it does not
implement secure aggregation. The framework is written so that every quantity
crossing the wire is a sum, which is what makes it compatible with a secure
aggregation layer -- but supplying that layer is out of scope, and claiming a
formal (eps, delta) guarantee from this file would be wrong.
"""

from __future__ import annotations

import numpy as np


class DPAccountantStub:
    """Counts how many aggregate releases a run performs.

    Not a privacy accountant. Its only job is to make the number of releases
    visible, because the usual failure in federated evaluation is validating
    every round and never noticing that each validation is another release.
    """

    def __init__(self) -> None:
        self.releases: list[str] = []

    def record(self, what: str) -> None:
        self.releases.append(what)

    @property
    def n_releases(self) -> int:
        return len(self.releases)

    def summary(self) -> dict:
        by_kind: dict[str, int] = {}
        for r in self.releases:
            by_kind[r] = by_kind.get(r, 0) + 1
        return {"total_releases": self.n_releases, "by_kind": by_kind}


def noisy(
    value: np.ndarray | float,
    sigma: float,
    sensitivity: float = 1.0,
    rng: np.random.Generator | None = None,
    non_negative: bool = False,
) -> np.ndarray | float:
    """Add N(0, (sigma * sensitivity)^2) to an aggregate.

    ``non_negative`` clips counts back to zero afterwards; a negative bin count
    is meaningless downstream and would corrupt a reliability diagram.
    """
    if sigma <= 0:
        return value
    rng = rng or np.random.default_rng()
    arr = np.asarray(value, dtype=np.float64)
    out = arr + rng.normal(0.0, sigma * sensitivity, size=arr.shape)
    if non_negative:
        out = np.maximum(out, 0.0)
    return out if arr.ndim else float(out)
