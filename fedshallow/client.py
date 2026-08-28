"""The client side of the protocol.

A client owns its rows and never returns them. Everything it sends upward is
either a model update or an additive sketch. In simulation the "client" is an
object in this process; in a real deployment it is a process at a monitoring
point. The boundary is kept narrow deliberately -- every public method here is
one message in the protocol, which is what makes swapping the simulation engine
for a real transport a thin adapter rather than a rewrite.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch

from .config import Config
from .data.adapters import Dataset
from .data.partition import ClientShard
from .device import resolve_device, run_local_epochs
from .evaluate import sketches as sk
from .fed.mrmr import MIHistograms, client_histograms
from .fed.stats import (LabelCounts, MomentSketch, Scaler, client_label_counts,
                        client_moments, local_scaler)
from .model import ShallowNet, weighted_bce_with_logits
from .seeding import derive_seed, torch_generator


class Client:
    def __init__(self, shard: ClientShard, dataset: Dataset, cfg: Config):
        self.shard = shard
        self.ds = dataset
        self.cfg = cfg
        self.scaler: Scaler = Scaler.identity(dataset.n_features)
        self.feature_idx: np.ndarray | None = None
        # per-client calibration artifacts, filled in after training
        self.temperature: float = 1.0
        self.platt: tuple[float, float] | None = None

    # ------------------------------------------------------------------ #
    # raw access (never leaves the client)
    # ------------------------------------------------------------------ #

    def _raw(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        idx = {"train": self.shard.train_idx,
               "val": self.shard.val_idx,
               "test": self.shard.test_idx}[split]
        return self.ds.X[idx], self.ds.y[idx]

    def _prepared(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        X, y = self._raw(split)
        if len(X) == 0:
            d = len(self.feature_idx) if self.feature_idx is not None else self.ds.n_features
            return np.zeros((0, d), np.float32), y
        Xs = self.scaler.transform(X)
        if self.feature_idx is not None:
            Xs = Xs[:, self.feature_idx]
        return Xs, y

    def n_train(self) -> int:
        return int(len(self.shard.train_idx))

    def n_val(self) -> int:
        return int(len(self.shard.val_idx))

    def local_prevalence(self, split: str = "train") -> float:
        _, y = self._raw(split)
        return float(y.mean()) if len(y) else 0.0

    # ------------------------------------------------------------------ #
    # round 0: preprocessing statistics
    # ------------------------------------------------------------------ #

    def moments(self) -> MomentSketch:
        """Uploaded once. n, sum(x), sum(x^2) -- nothing reconstructible."""
        X, _ = self._raw("train")
        if len(X) == 0:
            d = self.ds.n_features
            return MomentSketch(0, np.zeros(d), np.zeros(d))
        return client_moments(X)

    def label_counts(self) -> LabelCounts:
        _, y = self._raw("train")
        return client_label_counts(y)

    def mi_histograms(self) -> MIHistograms:
        X, y = self._raw("train")
        p = self.cfg.preprocess
        Xs = self.scaler.transform(X) if len(X) else X
        return client_histograms(
            Xs, y, bins=p.mi_bins, pair_bins=max(4, p.mi_bins // 2),
            redundancy=p.mrmr_beta > 0, seed=self.cfg.seed + self.shard.client_id,
        )

    def set_preprocessing(self, scaler: Scaler, feature_idx: np.ndarray | None) -> None:
        """Install the artifacts the server derived from aggregated statistics.

        In ``local`` scaling mode the client ignores the global scaler and fits
        its own -- the naive baseline the ablation exists to discredit.
        """
        if self.cfg.preprocess.scaling == "federated":
            self.scaler = scaler
        elif self.cfg.preprocess.scaling == "local":
            X, _ = self._raw("train")
            self.scaler = local_scaler(X) if len(X) else Scaler.identity(self.ds.n_features)
        else:
            self.scaler = Scaler.identity(self.ds.n_features)
        self.feature_idx = feature_idx

    # ------------------------------------------------------------------ #
    # training
    # ------------------------------------------------------------------ #

    def fit(
        self,
        global_weights: OrderedDict,
        w_pos: float,
        w_neg: float,
        proximal_mu: float = 0.0,
        round_idx: int = 0,
    ) -> tuple[OrderedDict, int]:
        """Local epochs of weighted BCE, starting from the broadcast weights.

        Randomness is derived from (base seed, client id, round) rather than
        drawn from a shared stream, so this client's update depends only on its
        own identity and the round number -- not on how many other clients
        happened to be sampled before it.

        Runs wherever ``train.device`` points. The shard is moved to the device
        once and batched by index there; see ``device.run_local_epochs`` for why
        that, rather than a per-batch transfer, is what makes a GPU worth using
        on a model this small.
        """
        X, y = self._prepared("train")
        if len(X) == 0:
            return global_weights, 0

        gen = torch_generator(derive_seed(self.cfg.seed, self.shard.client_id, round_idx))

        t = self.cfg.train
        model = ShallowNet(X.shape[1], self.cfg.model.hidden,
                           self.cfg.model.activation, self.cfg.model.dropout)
        model.set_weights(global_weights)

        sample_weights = None
        if t.balanced_batches and 0 < y.mean() < 1:
            # sampling weights, not loss weights: draws roughly balanced batches
            sample_weights = np.where(y == 1, 1.0 / max(y.sum(), 1),
                                      1.0 / max((1 - y).sum(), 1))

        weights = run_local_epochs(
            model, X, y,
            loss_fn=lambda logits, targets: weighted_bce_with_logits(
                logits, targets, w_pos, w_neg),
            epochs=t.local_epochs, batch_size=t.batch_size, lr=t.lr,
            weight_decay=self.cfg.model.l2, generator=gen,
            device=resolve_device(t.device), sample_weights=sample_weights,
            # FedProx: penalize drift from the broadcast weights, which is what
            # keeps heterogeneous clients from pulling apart
            proximal_mu=proximal_mu, y_dtype=torch.float32,
        )
        return weights, int(len(X))

    # ------------------------------------------------------------------ #
    # evaluation sketches
    # ------------------------------------------------------------------ #

    def _scores(self, weights: OrderedDict, split: str, temperature: float | None,
                prior_correct_to: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from .evaluate.calibration import prior_correct as _prior_correct

        X, y = self._prepared(split)
        if len(X) == 0:
            return y, np.array([], np.float64), np.array([], np.float64)

        model = ShallowNet(X.shape[1], self.cfg.model.hidden,
                           self.cfg.model.activation, self.cfg.model.dropout)
        model.set_weights(weights)
        logits = model.predict_logits(
            X, batch_size=self.cfg.eval.infer_batch_size,
            device=resolve_device(self.cfg.train.device)).astype(np.float64)

        T = self.temperature if temperature is None else temperature
        p = 1.0 / (1.0 + np.exp(-logits / max(T, 1e-6)))
        if prior_correct_to is not None:
            p = _prior_correct(p, self.local_prevalence("train"), prior_correct_to)
        return y, p, logits

    def confusion_sketch(self, weights, split, grid, temperature=None,
                         prior_correct_to=None) -> sk.ConfusionSketch:
        y, p, _ = self._scores(weights, split, temperature, prior_correct_to)
        return sk.confusion_sketch(y, p, grid)

    def calibration_sketch(self, weights, split, edges, temperature=None,
                           prior_correct_to=None) -> sk.CalibrationSketch:
        y, p, _ = self._scores(weights, split, temperature, prior_correct_to)
        return sk.calibration_sketch(y, p, edges)

    def temperature_sketch(self, weights, split, temperatures) -> sk.TemperatureSketch:
        y, _, logits = self._scores(weights, split, temperature=1.0, prior_correct_to=None)
        return sk.temperature_sketch(y, logits, temperatures)

    def temperature_calibration_sketch(self, weights, split, temperatures, edges):
        """Reliability bins at every candidate temperature, so the server can
        minimize ECE or Brier instead of NLL. Still one round, still additive."""
        y, _, logits = self._scores(weights, split, temperature=1.0, prior_correct_to=None)
        return sk.temperature_calibration_sketch(y, logits, temperatures, edges)

    def family_recall_sketch(self, weights, split, grid, family,
                             temperature=None) -> sk.FamilyRecallSketch:
        """How many of one family's flows this client detects, per threshold."""
        idx = {"train": self.shard.train_idx, "val": self.shard.val_idx,
               "test": self.shard.test_idx}[split]
        y, p, _ = self._scores(weights, split, temperature, None)
        fams = self.ds.family[idx].astype(str)
        return sk.family_recall_sketch(y, p, fams, family, grid)

    def family_vs_benign_sketch(self, weights, split, grid, family,
                                temperature=None) -> sk.ConfusionSketch:
        """Confusion counts on (this family + benign) only -- nothing else.

        Recall at a deployed threshold cannot answer the transfer question on
        its own. A non-holder picks its threshold on validation data containing
        no examples of the family, so the threshold cannot move in response to
        the family however well the model now ranks it. Measuring recall there
        confounds "the model did not learn" with "the threshold did not move".

        The AUC of this sketch is threshold-free: it asks only whether the
        model *ranks* the family above benign traffic, which is the question
        actually at issue.
        """
        idx = {"train": self.shard.train_idx, "val": self.shard.val_idx,
               "test": self.shard.test_idx}[split]
        y, p, _ = self._scores(weights, split, temperature, None)
        fams = self.ds.family[idx].astype(str)
        keep = (fams == str(family)) | (fams == "BENIGN")
        return sk.confusion_sketch(y[keep], p[keep], grid)

    def val_loss(self, weights: OrderedDict, w_pos: float, w_neg: float) -> tuple[float, int]:
        """Weighted validation loss, returned as a sum plus a count so the
        server can form the sample-weighted federation loss by addition."""
        X, y = self._prepared("val")
        if len(X) == 0:
            return 0.0, 0
        model = ShallowNet(X.shape[1], self.cfg.model.hidden,
                           self.cfg.model.activation, self.cfg.model.dropout)
        model.set_weights(weights)
        logits = torch.from_numpy(model.predict_logits(
            X, batch_size=self.cfg.eval.infer_batch_size,
            device=resolve_device(self.cfg.train.device)))
        loss = weighted_bce_with_logits(logits, torch.from_numpy(y.astype(np.float32)),
                                        w_pos, w_neg)
        return float(loss.item()) * len(y), int(len(y))
