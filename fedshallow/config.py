"""Configuration layer.

Every experiment is fully described by one YAML file. The config object is
hashed so that any run can be traced back to the exact settings that produced
it -- this hash is embedded in the deployment artifact manifest.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml


def _coerce(cls, payload: dict[str, Any]):
    """Build a nested dataclass tree from a plain dict, rejecting unknown keys.

    A typo in a YAML key is otherwise silently ignored, and the run proceeds
    with the default -- which is the kind of bug that only surfaces when a
    result refuses to reproduce. Unknown keys are an error here, deliberately.

    ``from __future__ import annotations`` makes every annotation a string, so
    field types are resolved with ``get_type_hints`` rather than read off the
    ``Field`` object, which would otherwise hand back ``"DataConfig"`` and skip
    the recursion.
    """
    if not is_dataclass(cls):
        return payload
    if not isinstance(payload, dict):
        raise ValueError(f"expected a mapping for {cls.__name__}, got {type(payload).__name__}")

    known = {f.name: f for f in fields(cls)}
    unknown = set(payload) - set(known)
    if unknown:
        raise ValueError(
            f"unknown config keys for {cls.__name__}: {sorted(unknown)}; "
            f"valid keys are {sorted(known)}"
        )

    hints = get_type_hints(cls)
    kwargs = {}
    for name in known:
        if name not in payload:
            continue
        value = payload[name]
        hint = hints.get(name)
        if is_dataclass(hint) and isinstance(value, dict):
            kwargs[name] = _coerce(hint, value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


@dataclass
class DataConfig:
    #: one of {"synthetic", "cicddos2019", "unsw_nb15"}
    adapter: str = "synthetic"
    #: directory or glob holding the raw CSVs; ignored by the synthetic adapter
    path: str | None = None
    label_column: str = "label"
    #: column carrying the attack family, used for family-skew partitioning
    family_column: str | None = "family"
    #: column carrying a capture day, used for cross-day protocols
    day_column: str | None = None
    #: column naming the natural federation unit -- a device in N-BaIoT, an
    #: edge node in Edge-IIoTset, a site in an IIoT testbed. Use "__source__"
    #: when the split is the file layout rather than a column. Set it and use
    #: partition.scheme="natural" to get a partition the data gives you instead
    #: of one you invented.
    client_column: str | None = None
    #: cap rows for fast iteration; null means use everything
    max_rows: int | None = None
    #: Directory for the parsed-once cache. Parsing 13 GB of CSV takes minutes
    #: and every experiment would otherwise repeat it; with a cache the second
    #: run onward loads in seconds and X is memory-mapped, so a 47M-row matrix
    #: never has to sit in RAM in full. Delete the directory to force a reparse.
    cache_dir: str | None = None
    #: Stream the CSVs in two passes and preallocate, instead of concatenating
    #: DataFrames. Required above roughly 5M rows: pandas reads float64, so a
    #: naive concat of the full CICIoT2023 needs ~35 GB before it can downcast.
    chunked: bool = True
    #: rows per read_csv chunk during the streaming pass
    chunk_rows: int = 250_000
    #: keep a stratified subsample, drawn so rare families survive. Applied
    #: after parsing and before caching. null keeps everything.
    subsample_rows: int | None = None
    #: never drop a family below this many rows when subsampling
    subsample_min_per_family: int = 500
    #: Regroup fine-grained families into deployable categories before anything
    #: else. "ciciot8" gives the dataset authors' own 7 attack categories plus
    #: benign. Leave null for the raw 34 labels -- but note that 7 of those hold
    #: under 100 rows, so a macro-F1 over all of them is capped by arithmetic.
    family_taxonomy: str | None = None
    #: synthetic-adapter knobs
    synthetic_rows: int = 60_000
    synthetic_features: int = 32
    synthetic_families: int = 7
    synthetic_attack_rate: float = 0.35
    #: synthetic device fleet, so partition.scheme="natural" runs without data
    synthetic_devices: int = 8


@dataclass
class PartitionConfig:
    #: one of {"natural", "family_skew", "volume_skew", "dirichlet", "iid",
    #: "cross_day"}. Prefer "natural" whenever the dataset carries a device or
    #: site column -- a real partition needs no defence in review, a
    #: synthesized one does.
    scheme: str = "family_skew"
    #: cap on clients under "natural"; the largest groups are kept and the
    #: remainder pooled into one "OTHER" client rather than silently dropped
    max_natural_clients: int | None = None
    #: groups smaller than this are pooled into "OTHER" instead of becoming
    #: clients that cannot support a three-way split
    min_client_rows: int = 200
    n_clients: int = 10
    #: families per client under family_skew
    families_per_client: int = 2
    #: Zipf exponent for volume_skew; higher means more extreme size imbalance
    volume_zipf: float = 1.3
    #: concentration for dirichlet label skew
    dirichlet_alpha: float = 0.5
    #: entire clients withheld from training, used for unseen-client evaluation
    heldout_clients: int = 0
    #: attack families withheld from every client's training data
    heldout_families: list[str] = field(default_factory=list)
    #: {family: number_of_clients_that_keep_it}. The family is removed from the
    #: TRAIN and VAL splits of every other client but stays in EVERY client's
    #: TEST split. This is what makes the coverage-transfer question askable:
    #: if one client trains on a family and the others still detect it, the
    #: knowledge moved through weight averaging. Set the count to 0 to hold the
    #: family out of the entire federation.
    exclusive_families: dict = field(default_factory=dict)
    #: per-client split fractions, applied before any transform is fitted
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15


@dataclass
class PreprocessConfig:
    #: "federated" fits one global scaler from summed sufficient statistics;
    #: "local" lets each client scale with its own moments (the naive baseline);
    #: "none" disables scaling entirely (the ablation).
    scaling: str = "federated"
    #: enable federated mRMR feature selection
    feature_selection: bool = False
    #: number of features to retain when feature_selection is on
    n_features: int | None = None
    #: relevance/redundancy trade-off, beta in [0, 1]
    mrmr_beta: float = 1.0
    #: histogram bins used to estimate mutual information from aggregates
    mi_bins: int = 16
    #: derive class weights from globally aggregated counts
    class_weights: bool = True
    #: exponent on inverse class frequency. 1.0 is the raw inverse, which on
    #: CICIoT2023 spans 5391:1 and destabilizes training; 0.5 (square-root) is
    #: the stable default; 0.0 disables weighting.
    class_weight_power: float = 0.5
    #: ceiling on any single class weight, after normalizing to mean 1
    class_weight_cap: float = 20.0


@dataclass
class ModelConfig:
    hidden: int = 64
    activation: str = "relu"
    l2: float = 1e-5
    dropout: float = 0.0


@dataclass
class TrainConfig:
    #: server-side rounds
    rounds: int = 40
    #: fraction of clients sampled per round
    client_fraction: float = 1.0
    #: local epochs per selected client per round
    local_epochs: int = 2
    batch_size: int = 512
    lr: float = 1e-3
    #: "fedavg" | "fedprox" | "fedadam"
    aggregator: str = "fedavg"
    fedprox_mu: float = 0.01
    server_lr: float = 1e-2
    #: stop when the federated validation objective has not improved for N rounds
    patience: int = 8
    #: run federated validation every N rounds
    eval_every: int = 1
    balanced_batches: bool = False
    #: "auto" | "cpu" | "cuda" | "cuda:N". "auto" uses a GPU when one is
    #: available and falls back silently; "cuda" asked for explicitly fails
    #: loudly if there is none, because a job that quietly drops to CPU turns a
    #: 7-hour run into a 3-day one without saying so.
    #:
    #: The device changes float reduction order, not the experiment: batches are
    #: drawn from the same CPU generator on both paths, so the two visit
    #: identical rows in identical order (asserted in the test suite).
    device: str = "auto"


@dataclass
class EvalConfig:
    #: resolution of the shared threshold grid broadcast to clients
    threshold_grid: int = 201
    #: reliability-diagram bins
    calibration_bins: int = 15
    #: temperature grid searched by federated temperature scaling
    temperature_min: float = 0.25
    temperature_max: float = 5.0
    temperature_steps: int = 96
    #: cost of a false positive / false negative in C(tau)
    cost_fp: float = 1.0
    cost_fn: float = 5.0
    #: optional cap used by the FPR-constrained operating point
    max_fpr: float | None = None
    #: Unknown-score for open-set rejection: "maxlogit" | "energy" | "msp" |
    #: "centroid" | "auto".
    #:
    #: Default is maxlogit on a WORST-CASE argument, not an average one. Across
    #: the granularities measured on CICIoT2023:
    #:     maxlogit  0.940 (7-class) / 0.822 (34-class)  -> worst case 0.822
    #:     centroid  0.558 (7-class) / 0.886 (34-class)  -> worst case 0.558
    #:     msp       0.733 (7-class) / 0.655 (34-class)  -> worst case 0.655
    #: Centroid can win outright and can also fall to chance; maxlogit never
    #: dropped below second. For a system that must not fail silently, the score
    #: that cannot collapse beats the score with the better average.
    #:
    #: "auto" runs the validation-only selector. It is a DIAGNOSTIC: measured
    #: against an oracle it chose a score costing up to 0.27 AUROC, because
    #: surrogate novelty is not real novelty. Use it to see the evidence, not to
    #: make the decision unattended.
    unknown_score: str = "maxlogit"
    #: what federated temperature scaling minimizes: "nll" | "ece" | "brier".
    #: Minimize whatever the paper reports. On CICIoT2023 the NLL-optimal
    #: temperature improved NLL and Brier but made ECE worse -- the criteria
    #: genuinely disagree, so the choice has to be explicit.
    temperature_criterion: str = "ece"
    #: shrinkage strength for policy P3; larger pulls clients toward the global
    #: tau. Set it from typical client validation size: lambda = n/(n+kappa), so
    #: kappa well below n makes shrinkage a no-op.
    shrinkage_kappa: float = 500.0
    #: Gaussian noise added to every aggregated statistic; 0 disables DP
    dp_sigma: float = 0.0
    dp_clip_count: float = 1.0
    #: Cap on the validation rows handed to the unknown-score SELECTOR.
    #:
    #: The selector is the one component that must hold the hidden
    #: representation in memory, because it indexes it repeatedly; at 256 units
    #: that is 1 KB per row, so a full 7M-row validation split needs ~7 GB
    #: before any copy is made. Everything else in the open-set path is
    #: streamed and needs no cap.
    #:
    #: Capping is defensible here specifically because the selector is a
    #: diagnostic: its output is a RANKING of four scores, not a reported
    #: metric, and a ranking does not need millions of rows. Set to null to use
    #: every validation row.
    select_max_rows: int | None = 200_000
    #: rows per forward pass during evaluation. Scoring is a real cost at full
    #: scale -- ~7M validation rows every other round -- so this is deliberately
    #: much larger than the training batch, where it only affects throughput and
    #: never the result.
    infer_batch_size: int = 65536


@dataclass
class Config:
    name: str = "default"
    seed: int = 42
    out_dir: str = "results"
    #: pin reductions to one thread and refuse nondeterministic kernels.
    #: Buys bit-exact reproducibility at a real wall-clock cost; use it to
    #: verify a result, not to produce every result.
    strict_determinism: bool = False
    data: DataConfig = field(default_factory=DataConfig)
    partition: PartitionConfig = field(default_factory=PartitionConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    # ------------------------------------------------------------------ #

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        payload = yaml.safe_load(Path(path).read_text()) or {}
        return _coerce(cls, payload)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Config":
        return _coerce(cls, payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def hash(self) -> str:
        """Stable content hash. Two runs with the same hash are the same experiment."""
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=True))

    def validate(self) -> None:
        p = self.partition
        total = p.train_frac + p.val_frac + p.test_frac
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split fractions must sum to 1.0, got {total}")
        if p.heldout_clients >= p.n_clients:
            raise ValueError("heldout_clients must leave at least one training client")
        if self.preprocess.scaling not in {"federated", "local", "none"}:
            raise ValueError(f"unknown scaling mode {self.preprocess.scaling!r}")
        if self.train.aggregator not in {"fedavg", "fedprox", "fedadam"}:
            raise ValueError(f"unknown aggregator {self.train.aggregator!r}")
        if self.eval.unknown_score not in {"maxlogit", "energy", "msp",
                                           "centroid", "auto"}:
            raise ValueError(f"unknown unknown_score {self.eval.unknown_score!r}")
        if self.eval.temperature_criterion not in {"nll", "ece", "brier"}:
            raise ValueError(
                f"unknown temperature_criterion {self.eval.temperature_criterion!r}")
        if not 0 < self.train.client_fraction <= 1:
            raise ValueError("client_fraction must lie in (0, 1]")
        dev = str(self.train.device).strip().lower()
        if dev != "auto" and dev != "cpu" and not dev.startswith("cuda"):
            raise ValueError(
                f"unknown train.device {self.train.device!r}; "
                f"use 'auto', 'cpu', 'cuda' or 'cuda:N'")
        if self.eval.infer_batch_size < 1:
            raise ValueError("eval.infer_batch_size must be >= 1")
        if self.eval.select_max_rows is not None and self.eval.select_max_rows < 1:
            raise ValueError("eval.select_max_rows must be >= 1 or null")
        if self.preprocess.feature_selection and not self.preprocess.n_features:
            raise ValueError("feature_selection requires n_features")
