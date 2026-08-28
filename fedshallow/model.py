"""The ShallowNet detector: one hidden layer, and deliberately nothing more.

    a = phi(W1 @ x + b1)
    l = W2 @ a + b2
    p = sigmoid(l)

Parameter count is h*(d+1) + (h+1). At d=82, h=256 that is 21,505 -- and the
source paper's ablation shows accuracy already saturates at h=16 (1,313
parameters), which is the fact that makes this architecture the right one to
federate. A 1,313-parameter model is ~5 KB per client per round, so
communication stops being the bottleneck and the experiment budget can be
spent on ablations instead.

The architecture is not the contribution and is not meant to be tuned for
novelty. Keep it fixed; vary the pipeline around it.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn

ACTIVATIONS = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "sigmoid": nn.Sigmoid,
}


class ShallowNet(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64,
                 activation: str = "relu", dropout: float = 0.0):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation {activation!r}; have {sorted(ACTIVATIONS)}")
        self.n_features = int(n_features)
        self.hidden = int(hidden)
        layers: list[nn.Module] = [nn.Linear(n_features, hidden), ACTIVATIONS[activation]()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns logits, not probabilities.

        Kept as logits so the loss can use the numerically stable
        BCE-with-logits form, and so temperature scaling has something to
        divide before the sigmoid.
        """
        return self.net(x).squeeze(-1)

    # ------------------------------------------------------------------ #

    @property
    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_weights(self) -> OrderedDict:
        return OrderedDict((k, v.detach().cpu().clone()) for k, v in self.state_dict().items())

    def set_weights(self, weights: OrderedDict) -> None:
        self.load_state_dict(weights)

    @torch.no_grad()
    def predict_logits(self, X: np.ndarray, batch_size: int = 8192,
                       device: "torch.device | str | None" = None) -> np.ndarray:
        """Scores in chunks, on ``device`` when one is given.

        Evaluation is not free at full scale -- a run scores millions of
        validation rows every other round -- so this follows training onto the
        GPU rather than handing back what training just won. ``device=None``
        keeps the model wherever it already is, which is what the deployment
        artifact and the latency benchmark want.
        """
        self.eval()
        if device is not None:
            self.to(device)
        dev = next(self.parameters()).device
        out = []
        for i in range(0, len(X), batch_size):
            chunk = torch.from_numpy(
                np.ascontiguousarray(X[i:i + batch_size], np.float32)).to(dev)
            out.append(self(chunk).cpu().numpy())
        return np.concatenate(out) if out else np.array([], np.float32)

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray, temperature: float = 1.0,
                      batch_size: int = 8192,
                      device: "torch.device | str | None" = None) -> np.ndarray:
        logits = self.predict_logits(X, batch_size, device)
        return 1.0 / (1.0 + np.exp(-logits / max(temperature, 1e-6)))

    def export_onnx(self, path: str) -> None:
        """Deployment export. The detector runs at a monitoring point, not in
        a training framework, so the exported graph is part of the artifact."""
        self.eval()
        dummy = torch.zeros(1, self.n_features)
        torch.onnx.export(
            self, dummy, path,
            input_names=["flow_features"], output_names=["logit"],
            dynamic_axes={"flow_features": {0: "batch"}, "logit": {0: "batch"}},
            opset_version=17,
        )


def weighted_bce_with_logits(
    logits: torch.Tensor, targets: torch.Tensor, w_pos: float, w_neg: float
) -> torch.Tensor:
    """Per-class weighted BCE, the objective from the source paper.

    L = -(1/B) sum [ w+ y log sigma(l) + w- (1-y) log(1 - sigma(l)) ]

    Computed through ``binary_cross_entropy_with_logits`` so the log-sum-exp
    stays stable, with a per-sample weight selecting w+ or w-.
    """
    weights = torch.where(targets > 0.5,
                          torch.full_like(targets, w_pos),
                          torch.full_like(targets, w_neg))
    return nn.functional.binary_cross_entropy_with_logits(
        logits, targets, weight=weights, reduction="mean"
    )


def count_parameters(n_features: int, hidden: int) -> int:
    """h*(d+1) + (h+1), quoted in the capacity table."""
    return hidden * (n_features + 1) + (hidden + 1)
