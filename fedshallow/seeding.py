"""Reproducibility.

A framework whose selling point is that a config hash identifies an experiment
has to actually deliver that. It did not: numpy was seeded, so the data, the
partition and the heterogeneity matched across machines, but torch was never
seeded -- which left the initial model weights and every shuffle order to a
global RNG nobody had set. Two runs of the same config landed on ROC-AUC
0.9564 and 0.9557.

Two rules fix it.

**Seed torch as well as numpy.** Obvious in hindsight, and the reason the bug
hid so well is that everything *visible* in the run header was numpy-driven and
matched perfectly.

**Derive a seed per (client, round) instead of consuming a shared stream.**
A single global stream makes results depend on the order clients happen to be
visited, so a run with ``client_fraction < 1`` is unreproducible even when
seeded: sampling clients {3, 7} draws different randomness than {7, 3}. Seeds
derived from (base, client_id, round) make each client's local training depend
on nothing but its own identity and the round number.

Bit-exact equality also needs single-threaded reductions -- float addition is
not associative and BLAS chooses its split by thread count. ``seed_everything``
takes ``strict`` for that, off by default because it costs real wall-clock.
"""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import torch


def derive_seed(base: int, *parts: object) -> int:
    """A stable seed from a base and any tuple of identifiers.

    Uses BLAKE2b rather than ``hash()``, which is salted per process and would
    reintroduce exactly the nondeterminism this exists to remove.
    """
    key = "|".join([str(base), *(str(p) for p in parts)]).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "big")


def seed_everything(seed: int, strict: bool = False) -> None:
    """Seed every RNG the pipeline touches.

    ``strict`` additionally pins reductions to one thread and asks torch to
    refuse nondeterministic kernels, which buys bit-exact reproducibility at a
    real speed cost. Use it to verify a result, not to produce every result.
    """
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if strict:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        os.environ["PYTHONHASHSEED"] = str(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.set_num_threads(1)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def torch_generator(seed: int) -> torch.Generator:
    """A local generator for a DataLoader, so shuffling does not consume the
    global stream and become order-dependent."""
    g = torch.Generator()
    g.manual_seed(int(seed) % (2 ** 63 - 1))
    return g


def environment_fingerprint() -> dict:
    """Recorded in every run so a number that will not reproduce can be traced
    to the environment rather than to the code."""
    return {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_threads": torch.get_num_threads(),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cuda": torch.cuda.is_available(),
        # which device did the arithmetic, recorded per run. CPU and GPU agree
        # on batch order by construction but not on float reduction order, so a
        # result that will not reproduce to the last decimal is traceable here
        # rather than mysterious.
        "cuda_device": (torch.cuda.get_device_name(0)
                        if torch.cuda.is_available() else None),
    }
