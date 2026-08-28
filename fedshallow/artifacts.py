"""Versioned deployment artifacts.

The source paper is emphatic that the feature schema, scaler statistics,
selected feature indices, model weights and decision threshold "must be
versioned together," because changing any one of them alters score behaviour
even when the architecture is untouched.

Federation makes that worse, not better. Those artifacts are now produced in
different places: the scaler comes from aggregated moments, the weights from
aggregation, the temperature from a summed NLL curve, and the threshold from a
policy that may differ per client. A deployment is only reproducible if the
whole set travels together under one hash.

A bundle here is a directory with a manifest. The manifest records a SHA-256
over the artifact contents plus the config hash that produced them, so a
monitoring point can refuse to load a mismatched set rather than silently
scoring flows with last week's scaler and this week's weights.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

MANIFEST_VERSION = "1.0"


@dataclass
class ClientProfile:
    """What differs per monitoring point. The model is shared; this is not."""
    client_id: int
    threshold: float
    temperature: float = 1.0
    train_prevalence: float = 0.0
    deploy_prevalence: float | None = None
    notes: str = ""


@dataclass
class Bundle:
    config_hash: str
    feature_names: list[str]
    feature_indices: list[int] | None
    scaler_mean: list[float]
    scaler_std: list[float]
    hidden: int
    activation: str
    class_weights: dict
    policy: str
    global_threshold: float
    clients: list[ClientProfile] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    manifest_version: str = MANIFEST_VERSION

    def payload(self) -> dict:
        d = asdict(self)
        d["clients"] = [asdict(c) for c in self.clients]
        return d

    def digest(self, weights_bytes: bytes) -> str:
        blob = json.dumps(self.payload(), sort_keys=True, separators=(",", ":")).encode()
        h = hashlib.sha256()
        h.update(blob)
        h.update(weights_bytes)
        return h.hexdigest()


def save_bundle(
    path: str | Path,
    weights,
    bundle: Bundle,
    export_onnx: bool = False,
    model=None,
) -> dict:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)

    weights_path = out / "weights.pt"
    torch.save(weights, weights_path)
    weights_bytes = weights_path.read_bytes()

    digest = bundle.digest(weights_bytes)
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "digest": digest,
        "config_hash": bundle.config_hash,
        "files": {"weights": "weights.pt", "bundle": "bundle.json"},
        **bundle.payload(),
    }
    (out / "bundle.json").write_text(json.dumps(bundle.payload(), indent=2))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    if export_onnx and model is not None:
        # ONNX is the deployment format, not a correctness dependency. A
        # missing exporter must not invalidate a completed run -- it is
        # recorded as unavailable and the bundle stays loadable.
        try:
            model.set_weights(weights)
            model.export_onnx(str(out / "model.onnx"))
            manifest["files"]["onnx"] = "model.onnx"
        except Exception as exc:  # noqa: BLE001 - optional dependency, any failure
            manifest["onnx_export"] = f"unavailable: {type(exc).__name__}: {exc}"
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    return manifest


def load_bundle(path: str | Path, verify: bool = True) -> tuple[dict, dict]:
    """Load a bundle and, by default, refuse a set whose digest does not match.

    A monitoring point that loads mismatched artifacts does not crash -- it
    scores traffic slightly wrong, forever, and nobody notices. Verification is
    on by default for that reason.
    """
    p = Path(path)
    manifest = json.loads((p / "manifest.json").read_text())
    payload = json.loads((p / "bundle.json").read_text())

    if verify:
        clients = [ClientProfile(**c) for c in payload.pop("clients", [])]
        rebuilt = Bundle(clients=clients, **payload)
        actual = rebuilt.digest((p / "weights.pt").read_bytes())
        if actual != manifest["digest"]:
            raise ValueError(
                f"artifact digest mismatch: manifest says {manifest['digest'][:12]}, "
                f"contents hash to {actual[:12]}. Refusing to load a mixed set."
            )
        payload["clients"] = [asdict(c) for c in clients]

    return manifest, payload


def bundle_from_run(result: dict, scaler, feature_names: list[str],
                    feature_indices, policy_name: str, clients) -> Bundle:
    """Assemble the bundle for whichever operating-point policy is shipping."""
    policy = result["operating_points"][policy_name]
    profiles = []
    for cid, tau in policy["per_client"].items():
        c = clients.get(int(cid))
        profiles.append(ClientProfile(
            client_id=int(cid),
            threshold=float(tau),
            temperature=float(getattr(c, "temperature", 1.0)) if c else 1.0,
            train_prevalence=float(c.local_prevalence("train")) if c else 0.0,
        ))
    return Bundle(
        config_hash=result["config_hash"],
        feature_names=list(feature_names),
        feature_indices=None if feature_indices is None else [int(i) for i in feature_indices],
        scaler_mean=np.asarray(scaler.mean).tolist(),
        scaler_std=np.asarray(scaler.std).tolist(),
        hidden=int(result["config"]["model"]["hidden"]),
        activation=str(result["config"]["model"]["activation"]),
        class_weights={"w_pos": result["preprocessing"]["w_pos"],
                       "w_neg": result["preprocessing"]["w_neg"]},
        policy=policy_name,
        global_threshold=float(policy["global_threshold"]),
        clients=profiles,
        metrics=result["test"]["policies"][policy_name] | {} if policy_name in result["test"]["policies"] else {},
    )
