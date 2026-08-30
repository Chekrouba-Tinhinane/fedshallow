"""Where the arithmetic happens, and how batches are drawn.

Two things live here, and they are related.

**Device selection.** The detector is small on purpose -- 12k parameters at
h=256 -- and a small model is exactly the case where a GPU is *not*
automatically faster. Each optimizer step is dominated by kernel-launch
overhead rather than by arithmetic, so a naive port that ships one batch at a
time across the PCIe bus can easily lose to a CPU. What makes the GPU win here
is keeping the whole client shard resident in device memory for the duration of
its local epochs and slicing batches out of it with an index, so a round costs
launches and no transfers. At full scale one client's training shard is
3.29M x 46 float32 = 605 MB, which fits with room to spare.

**Batch-order equivalence.** The CPU path uses ``DataLoader``. If the device
path drew its batches differently, a GPU run and a CPU run would not be the
same experiment, and every number in the results tables would silently become
device-dependent. So this module reproduces DataLoader's sampling *exactly*
rather than approximately:

    shuffle=True             -> torch.randperm(n, generator=g)
    WeightedRandomSampler    -> torch.multinomial(w, n, replacement=True, generator=g)

Those are the calls ``RandomSampler`` and ``WeightedRandomSampler`` make
internally, driven from the same generator, so the two paths visit identical
rows in identical order. What remains different is float reduction order inside
cuBLAS, which moves results in the last few decimals and nothing more.

``tests/test_invariants.py`` asserts the equivalence by running the device path
with ``device="cpu"`` and comparing weights bit-for-bit against the DataLoader
path -- which means the GPU code path is covered by the test suite even on a
machine that has no GPU.
"""

from __future__ import annotations

import os
from collections import OrderedDict

import numpy as np
import torch

__all__ = ["resolve_device", "describe_device", "run_local_epochs",
           "batched_forward", "stream_forward", "suggest_threads",
           "benchmark_step"]


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #

def resolve_device(spec: str = "auto") -> torch.device:
    """``"auto"`` | ``"cpu"`` | ``"cuda"`` | ``"cuda:N"`` -> a concrete device.

    ``"auto"`` prefers CUDA when it is actually usable and falls back silently,
    so the same config runs on a GPU node and a laptop. ``"cuda"`` asked for
    explicitly is a hard requirement: if it is unavailable that is a
    misconfigured job, and failing loudly beats spending thirty hours on the
    CPU while believing otherwise.
    """
    spec = (spec or "auto").strip().lower()
    if spec == "auto":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if spec.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"config asked for device={spec!r} but torch.cuda.is_available() is "
                f"False. Either install a CUDA build of torch, or set "
                f"train.device: auto to fall back to CPU."
            )
        return torch.device(spec)
    if spec == "cpu":
        return torch.device("cpu")
    raise ValueError(f"unknown device {spec!r}; use 'auto', 'cpu', 'cuda' or 'cuda:N'")


def describe_device(dev: torch.device) -> str:
    if dev.type == "cuda":
        i = dev.index or 0
        p = torch.cuda.get_device_properties(i)
        return (f"cuda:{i} {p.name}  {p.total_memory / 2**30:.1f} GB  "
                f"cc{p.major}.{p.minor}")
    return f"cpu  {torch.get_num_threads()} threads"


def suggest_threads() -> int:
    """How many threads torch should use on this machine.

    Kubeflow and most container runtimes report the *host's* core count through
    ``os.cpu_count()`` while the cgroup limits the pod to far fewer. Torch then
    spawns more workers than it has cores to run them on, and they spend their
    time fighting over the same caches -- a pod limited to 8 CPUs can run
    measurably slower with 64 threads than with 8. The cgroup quota is the
    number that matters, so read it where it exists.
    """
    for quota_f, period_f in (("/sys/fs/cgroup/cpu.max", None),
                              ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
                               "/sys/fs/cgroup/cpu/cpu.cfs_period_us")):
        try:
            if period_f is None:
                quota, period = open(quota_f).read().split()
                if quota == "max":
                    continue
                q, p = int(quota), int(period)
            else:
                q, p = int(open(quota_f).read()), int(open(period_f).read())
            if q > 0 and p > 0:
                return max(1, int(q // p))
        except (OSError, ValueError):
            continue
    return max(1, os.cpu_count() or 1)


# --------------------------------------------------------------------------- #
# batch order -- identical to DataLoader, by construction
# --------------------------------------------------------------------------- #

def _epoch_order(n: int, sample_weights: torch.Tensor | None,
                 gen: torch.Generator) -> torch.Tensor:
    """One epoch's row order, drawn exactly as DataLoader would draw it."""
    if sample_weights is None:
        return torch.randperm(n, generator=gen)
    return torch.multinomial(sample_weights, n, replacement=True, generator=gen)


# --------------------------------------------------------------------------- #
# the training loop both paths share
# --------------------------------------------------------------------------- #

def run_local_epochs(
    model: torch.nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    *,
    loss_fn,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    generator: torch.Generator,
    device: torch.device,
    sample_weights: np.ndarray | None = None,
    proximal_mu: float = 0.0,
    y_dtype=torch.float32,
) -> OrderedDict:
    """Local epochs with the client's shard resident on ``device``.

    The shard is transferred once, up front. Batches are then views into that
    resident tensor, selected by an index drawn on the CPU from ``generator`` --
    on the CPU so that the sequence does not depend on the device's RNG, which
    is what keeps a CUDA run and a CPU run comparable.

    ``loss_fn(logits, targets) -> scalar`` keeps this usable by the binary
    detector (weighted BCE) and the multi-class / open-set heads (weighted CE)
    without either importing the other.

    Returns CPU weights, because the next thing that happens to them is
    aggregation with other clients' weights, and the aggregator has no reason to
    care where they were computed.
    """
    n = len(X)
    if n == 0:
        return OrderedDict((k, v.detach().cpu().clone())
                           for k, v in model.state_dict().items())

    model = model.to(device)
    model.train()

    Xt = torch.from_numpy(np.ascontiguousarray(X, np.float32)).to(device, non_blocking=True)
    yt = torch.from_numpy(np.ascontiguousarray(y)).to(y_dtype).to(device, non_blocking=True)

    sw = None
    if sample_weights is not None:
        # kept on the CPU: torch.multinomial must run against the same
        # generator the DataLoader path used, and that generator is a CPU one.
        sw = torch.as_tensor(sample_weights, dtype=torch.double)

    anchor = ([p.detach().clone() for p in model.parameters()]
              if proximal_mu > 0 else None)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    for _ in range(epochs):
        order = _epoch_order(n, sw, generator).to(device, non_blocking=True)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xt[idx]), yt[idx])
            if anchor is not None:
                prox = sum(((p - a) ** 2).sum()
                           for p, a in zip(model.parameters(), anchor))
                loss = loss + 0.5 * proximal_mu * prox
            loss.backward()
            opt.step()

    return OrderedDict((k, v.detach().cpu().clone())
                       for k, v in model.state_dict().items())


# --------------------------------------------------------------------------- #
# inference
# --------------------------------------------------------------------------- #

def benchmark_step(n_features: int, hidden: int, n_out: int, batch_size: int,
                   device: torch.device, steps: int = 30) -> float:
    """Milliseconds per optimizer step for this exact model shape, measured.

    An estimate of "how long will the full run take" is worth very little when
    it comes from someone else's machine: thread count, cgroup quota, memory
    bandwidth and GPU model move it by an order of magnitude. Measuring the real
    step here, on the box that will do the work, turns the projection in
    ``preflight`` from a guess into arithmetic.

    Thirty steps after a warm-up is enough because the step is the same every
    time -- there is no data-dependent branching in a dense two-layer network.
    """
    model = torch.nn.Sequential(
        torch.nn.Linear(n_features, hidden), torch.nn.ReLU(),
        torch.nn.Linear(hidden, n_out)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lf = (torch.nn.BCEWithLogitsLoss() if n_out == 1 else torch.nn.CrossEntropyLoss())
    x = torch.randn(batch_size, n_features, device=device)
    y = (torch.rand(batch_size, 1, device=device) if n_out == 1
         else torch.randint(0, n_out, (batch_size,), device=device))

    def one():
        opt.zero_grad(set_to_none=True)
        lf(model(x), y).backward()
        opt.step()

    import time as _t
    for _ in range(8):
        one()

    # Best of several trials, not the mean. On a shared node another tenant's
    # burst inflates a trial; nothing makes one artificially fast. The minimum
    # is therefore the honest estimate of what this machine can sustain, and a
    # mean would quietly turn one noisy neighbour into a wrong projection.
    best = float("inf")
    for _ in range(3):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = _t.perf_counter()
        for _ in range(steps):
            one()
        if device.type == "cuda":
            torch.cuda.synchronize()
        best = min(best, (_t.perf_counter() - t0) / steps * 1000.0)
    return best


@torch.no_grad()
def stream_forward(model: torch.nn.Module, X: np.ndarray, fns, *,
                   device: torch.device, batch_size: int = 65536):
    """Like ``batched_forward``, but yields each chunk instead of concatenating.

    This exists because the concatenated form is what makes open-set evaluation
    run out of memory. The hidden representation is 256 floats per row against
    46 for the input, so materializing it for a whole split costs more than the
    split itself: 7.2 GB for a 7M-row validation set, before the caller has
    made a single copy.

    Every consumer of those activations in this framework -- class centroids,
    confusion counts, OSCR counts -- is an additive sketch. A sketch built by
    accumulating over chunks is therefore *identical* to one built from the
    whole array, and the peak drops to one chunk.

    Yields ``(start, stop, *arrays)`` so a caller that also needs to index a
    parallel label array knows which rows it is holding.
    """
    model = model.to(device)
    model.eval()
    n = len(X)
    for i in range(0, n, batch_size):
        xb = torch.from_numpy(
            np.ascontiguousarray(X[i:i + batch_size], np.float32)
        ).to(device, non_blocking=True)
        yield (i, min(i + batch_size, n),
               *[fn(model, xb).detach().cpu().numpy() for fn in fns])


@torch.no_grad()
def batched_forward(model: torch.nn.Module, X: np.ndarray, fns, *,
                    device: torch.device, batch_size: int = 65536) -> tuple:
    """Forward pass in chunks, returning one numpy array per entry in ``fns``.

    Evaluation is not a rounding error in this system: a full-scale run scores
    ~7M validation rows every other round, plus the test set at several
    temperatures and thresholds. Running that on the CPU while training on the
    GPU would hand back most of what the GPU just won.

    Each ``fn`` maps the model and a device batch to a device tensor -- one for
    logits, one for hidden activations, and so on -- so a caller that needs both
    pays for a single forward pass rather than two.
    """
    model = model.to(device)
    model.eval()
    outs: list[list[np.ndarray]] = [[] for _ in fns]
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(
            np.ascontiguousarray(X[i:i + batch_size], np.float32)
        ).to(device, non_blocking=True)
        for j, fn in enumerate(fns):
            outs[j].append(fn(model, xb).detach().cpu().numpy())
    return tuple(np.concatenate(o) if o else None for o in outs)
