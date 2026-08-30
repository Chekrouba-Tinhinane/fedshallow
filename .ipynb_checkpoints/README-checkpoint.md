# FedShallow

Federated flow-level DDoS detection with a shallow detector and a **calibrated, per-client operating point**.

The thesis, in the register of the ShallowNet paper this is built after:

> Much of the federated intrusion-detection literature implicitly links federated detection quality to the aggregation algorithm. This work examines a narrower hypothesis: for binary flow-level DDoS detection across heterogeneous vantage points, a carefully engineered shallow federated pipeline with per-client calibrated operating points can approach centralized detection quality without centralizing flow records — and **the operating-point protocol matters more than the choice of aggregation rule**.

The architecture is not the contribution and should not be tuned for novelty. The pipeline and the evaluation protocol are.

---

## Why a shallow model is the right thing to federate

ShallowNet reports 21,505 parameters at `h=256`, and its own ablation shows accuracy already saturates at `h=16` — 1,313 parameters. That is roughly **5 KB per client per round**, so communication stops being the bottleneck and the experiment budget goes into ablations instead of into waiting. The demo config below trains a 10-client federation end to end in about 20 seconds on two CPU cores.

Binary classification with a scalar score also means every diagnostic is an aggregatable count, which is what makes the evaluation protocol below possible at all.

---

## The idea that makes federated evaluation work

A centralized engineer holds a matrix of `(y_true, score)` pairs and calls a plotting library. A federated engineer cannot — but **every curve that library draws is a histogram underneath, and histograms are sums.**

So the server broadcasts a *shared grid* and each client returns counts on it:

| Sketch | What the client sends | What the server reconstructs |
|---|---|---|
| `ConfusionSketch` | TP/FP/FN/TN at each of M thresholds | ROC, PR, F1-vs-τ, AUC, the cost curve `C(τ)` |
| `CalibrationSketch` | `(n_j, Σp, Σy)` per probability bin | reliability diagram, ECE, MCE, Brier |
| `TemperatureSketch` | summed NLL at each candidate temperature | federated temperature scaling, in one round |

All three are additive, so the server needs only the total and never an individual contribution — which is what makes the protocol compatible with a secure-aggregation layer. Sizes are trivial: a 201-point threshold grid is 804 integers.

`tests/test_invariants.py` asserts that the reconstruction matches scikit-learn on pooled data. Ten clients that never share a row recover the pooled ROC-AUC to within 1e-3.

---

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests/ -q                                  # 51 invariant tests
python -m fedshallow.cli run --config configs/demo.yaml      # ~20s, synthetic data
```

The demo needs no data at all — a synthetic flow generator produces attack families with deliberately different separability, including a rare `SynLike` family placed close to the benign manifold so that leave-one-family-out reproduces the collapse the source paper reports for held-out SYN floods.

```
config c5fb84b2788cb461  [demo]
  clients        8 training / 2 unseen
  heterogeneity  JS 0.188 (max 0.354)  attack rate 0.074-0.469  size ratio 1.7x
  model          833 params  (3.3 KB/client/round)
  discrimination AUC-ROC 0.9613  AUC-PR 0.9337
  calibration    ECE 0.0835 -> 0.0493 after T=0.644
  releases       35 aggregate releases

policy                  cost/sample   F1 (wt)  F1 (unwt)  F1 worst  worst cost
------------------------------------------------------------------------------
P1_global                    0.2118    0.6818     0.6295    0.1609      0.3987
P2_local                     0.2166    0.6744     0.6187    0.0000      0.4141
P3_shrunk                    0.2093    0.6886     0.6370    0.1408      0.3899
P4_calibrated_cost           0.2563    0.6190     0.5664    0.1943      0.4604
```

Rerun it — the numbers are identical every time, on any machine with the same
torch and numpy. See **Reproducibility** below for why that took a bug fix.

Two lines in that table repay a second look. **P3 wins on cost and on
worst-client cost**, which is the predicted result: shrinkage beats both the
pooled threshold and the purely local one. And **P2's worst-client F1 is exactly
0.0000** while its pooled cost looks competitive — a client whose validation
split holds almost no positives fits a threshold to noise and deploys one that
predicts a single class. That is the entire argument for the `f1_worst_client`
column, appearing unprompted in the first run.

## Choosing a dataset

**CICDDoS2019 and UNSW-NB15 are not IoT datasets.** They are conventional
network telemetry from enterprise-style testbeds, with no MQTT, CoAP, Modbus or
DNP3 anywhere. The ShallowNet paper says so itself in its limitations: results
on them "should not be extrapolated to SCADA, EV-charging, or industrial-control
networks, which differ in feature schema, protocol semantics, and operational
risk." A 2026 dataset-centric review of IoT/IIoT intrusion detection scores
CIC-DDoS2019 low for exactly this reason -- "absence of modern IoT protocols,
realistic attack behavior, and modern attack diversity."

They stay in the framework as *comparison baselines* against the source paper.
They should not carry an IoT deployment claim.

For an IoT or IIoT project, pick from these instead:

| adapter | dataset | why | natural clients |
|---|---|---|---|
| `edge_iiotset` | Edge-IIoTset | IoT **and** IIoT protocols (MQTT, CoAP, Modbus), 14 attack classes, published explicitly for centralized **and federated** learning | partial |
| `nbaiot` | N-BaIoT | 9 **real commercial devices** (doorbell, thermostat, baby monitor, cameras) infected with Mirai and BASHLITE | **yes — one client per device** |
| `ton_iot` | TON_IoT | heterogeneous IoT/IIoT telemetry (fridge, garage door, Modbus, thermostat, weather) plus network and OS logs | **yes** |
| `ciciot2023` | CICIoT2023 | 105 real IoT devices, 33 attacks, DDoS-heavy — the direct swap for CICDDoS2019 | partial |
| `wustl_iiot` | WUSTL-IIoT-2021 | industrial SCADA-style process control | no |
| `x_iiotid` | X-IIoTID | connectivity- and device-agnostic IIoT | no |

**Recommendation: Edge-IIoTset as the primary, N-BaIoT as the second.**
Edge-IIoTset covers both IoT and IIoT and was built for federated learning, so
the framing needs no defence. N-BaIoT is the one where **the federation is real**
— nine physical devices, one client each.

### Why the natural partition matters

A synthesized partition is a modelling choice a reviewer can argue with. A
device column is the deployment. `partition.scheme: natural` builds one client
per device and measures whatever heterogeneity the real fleet has, instead of
whatever a Dirichlet alpha was set to:

```yaml
data:
  adapter: nbaiot
  client_column: __source__   # in N-BaIoT the file IS the device
partition:
  scheme: natural             # client count comes from the data, not the config
  min_client_rows: 500        # smaller devices pool into one OTHER client
  heldout_clients: 2          # two devices never trained on
```

Devices too small to support a three-way split are **pooled, never dropped** —
discarding them would quietly change the population the results describe, and a
test asserts no rows go missing.

`configs/demo_natural.yaml` runs this shape on synthetic devices with no data at
all, and it is worth looking at because the policy ranking flips:

```
config 2f74819479a62e70  [demo_natural]
  clients        6 training / 2 unseen
  heterogeneity  JS 0.129 (max 0.209)  attack rate 0.212-0.442  size ratio 4.7x
  discrimination AUC-ROC 0.9929  AUC-PR 0.9919
  calibration    ECE 0.0138 -> 0.0086 after T=0.754

policy                  cost/sample   F1 (wt)  F1 (unwt)  F1 worst  worst cost
------------------------------------------------------------------------------
P1_global                    0.0585    0.9473     0.9304    0.8228      0.2487
P2_local                     0.0578    0.9562     0.9353    0.8395      0.2124
P3_shrunk                    0.0552    0.9565     0.9352    0.8302      0.2358
P4_calibrated_cost           0.0533    0.9546     0.9366    0.8302      0.2358
```

**P4 wins here and lost on the family-skew demo.** That is the hypothesis
behaving exactly as stated: the closed-form cut `tau* = C_FP/(C_FP+C_FN)` is
optimal *only if the probabilities are calibrated*. ECE is 0.0086 here against
0.0493 there, and the ranking follows. Calibration quality is what decides
whether you need to search for a threshold at all — which is the paper's
argument in one table.

### Before you train anything

```bash
python -m fedshallow.cli inspect --config configs/nbaiot.yaml
```

prints the family histogram, the per-device row counts, and the measured JS
divergence. Column names differ between releases of most of these datasets, so
the adapters resolve `label` / `Label` / `Attack_label` and `attack_cat` /
`Attack_type` / `type` leniently — but check what you actually got before
believing a number.

## Plugging in your data

Edit `configs/cicddos2019.yaml` or `configs/unsw_nb15.yaml` and point `data.path` at the CSV directory:

```yaml
data:
  adapter: cicddos2019
  path: data/CICDDoS2019/03-11
  label_column: Label
  family_column: Label      # the original attack label becomes the family
  max_rows: 400000          # cap while iterating; null for everything
```

The adapter maps every attack label to `y=1` and `BENIGN` to `y=0`, keeps the original label as the attack family (which is what drives family-skew partitioning), drops identifier columns that would leak the split — Flow ID, Source IP, Destination IP, Timestamp — factorizes residual categoricals, and removes constant columns.

Check what you got before training anything:

```bash
python -m fedshallow.cli inspect --config configs/cicddos2019.yaml
```

---

## The four operating-point policies

All evaluated under the source paper's cost objective `C(τ) = C_FP·FP(τ) + C_FN·FN(τ)`:

| | Policy | Communication | Idea |
|---|---|---|---|
| **P1** | global | 1 round | one τ from the summed validation counts |
| **P2** | local | **0 rounds** | each client fits τ on its own validation split |
| **P3** | shrunk | 1 round | `τₖ = λₖτ_local + (1−λₖ)τ_global`, `λₖ = nₖ/(nₖ+κ)` |
| **P4** | calibrated cost | 1 round | closed form `τ* = C_FP/(C_FP+C_FN)` on calibrated probabilities |

P4 is the interesting one: if probabilities are actually calibrated, the cost-minimizing cut has a closed form and needs no search. Calibration and threshold selection turn out to be two views of one problem, which is why the two modules sit next to each other.

`κ` is interpretable — it is the validation size at which local and global evidence are trusted equally, so it can be set from how many positive flows a site actually observes rather than tuned blindly.

Every policy is reported with **both weightings and the tail**: sample-weighted F1 (comparable to a centralized number), unweighted F1 (every client counts once — the fairness view), the standard deviation across clients, the worst client's F1, and the worst client's cost per sample. Under heterogeneity a single pooled number is close to meaningless; a policy that looks fine on average while failing at the smallest site is not fine.

---

## The experiment matrix

```bash
PYTHONPATH=. python experiments/run_experiments.py --config configs/demo.yaml --seeds 0 1 2
PYTHONPATH=. python experiments/run_experiments.py --config configs/demo.yaml --only E1 E3
```

| | Question |
|---|---|
| **E1** | federated vs naive-local vs no preprocessing |
| **E2** | partition regimes, reported against measured JS divergence |
| **E3** | federated leave-one-attack-family-out |
| **E4** | threshold policies vs degree of skew |
| **E5** | aggregation rules under identical preprocessing |
| **E6** | DP noise against reliability-bin resolution |

**E1 already produces a result worth writing up** (3 seeds, demo config):

| scaling | AUC-ROC | AUC-PR | ECE (scaled) | P1 cost | P3 cost |
|---|---|---|---|---|---|
| **federated** | **0.9547 ± 0.004** | **0.9376 ± 0.002** | **0.0242 ± 0.011** | **0.2499** | **0.2213** |
| local | 0.9326 ± 0.010 | 0.8876 ± 0.007 | 0.0921 ± 0.001 | 0.3050 | 0.2779 |
| none | 0.9425 ± 0.004 | 0.9224 ± 0.003 | 0.0330 ± 0.010 | 0.2864 | 0.2680 |

Naive per-client scaling is **worse than no scaling at all**, and costs roughly 4× in calibration error. The mechanism: under volume skew a small client's mean is a poor estimate of the global one, so every client maps the same flow to a different point in feature space, and weight averaging is then combining incompatible input geometries. This is the kind of thing a federated pipeline does by accident, and it is invisible unless you build the federated scaler to compare against.

**E3 is the experiment with no centralized analogue.** Two arms per family: *no client has it* (the federated version of the held-out-SYN collapse), and *one client has it* (does one participant's local knowledge propagate into the shared boundary?). Either answer is publishable — one rescuing the federation is an argument for federation; one failing to is a limit on what weight averaging transfers.

---

## Reproducibility

The first version of this framework shipped with a bug worth describing, because
it is the exact failure the config hash is supposed to prevent.

Two runs of the same config on different machines produced ROC-AUC **0.9564**
and **0.9557**. The config hash matched. The partition matched, the measured
heterogeneity matched, the fitted temperature matched to three decimals — because
all of those are numpy-driven and numpy *was* seeded. Torch never was, so the
initial model weights and every shuffle order came from an unset global RNG. The
bug hid precisely because everything visible in the run header was correct.

`fedshallow/seeding.py` fixes it with two rules:

- **Seed torch as well as numpy**, before the first `ShallowNet` is constructed.
- **Derive a seed per (client, round)** rather than consuming a shared stream.
  With `client_fraction < 1` the sampled set varies, so a shared stream makes a
  client's update depend on how many others were drawn before it — sampling
  {3, 7} draws different randomness than {7, 3}. `derive_seed(base, client, round)`
  uses BLAKE2b, not `hash()`, which is salted per process and would reintroduce
  the same problem.

Bit-exact equality also needs single-threaded reductions, since float addition is
not associative and BLAS picks its split by thread count. Set
`strict_determinism: true` for that; it is off by default because it costs real
wall-clock. Every run records a `torch` / `numpy` / thread-count fingerprint, so a
number that will not reproduce can be traced to the environment rather than to
the code.

Four tests now pin this, including `test_same_config_gives_same_trained_model`
and its converse — a seed that flattened every run into a constant would pass the
first test and fail the second.

## Federated preprocessing

A z-score needs only `n`, `Σx`, `Σx²` per feature, and those are additive. The server reconstructs the **exact** global mean and variance without seeing a row:

```python
scaler = aggregate_moments([client_moments(X_k) for k in clients])
# test_federated_moments_equal_centralized asserts this equals a centralized fit
# to 1e-9, including under 600x volume skew
```

Same for class weights (`w± = N/(2N±)` from two integers per client) and for **federated mRMR**: mutual information is not additive, but the joint histograms it is estimated from are. Clients bin against a grid the server broadcasts — defined in scaled space, so it needs no extra negotiation — upload integer counts, and the server estimates MI on the summed table. Communication is stated rather than hidden: the redundancy term costs `d·d·Bp·Bp`, about 1.7 MB per client at `d=82, Bp=8`, sent once before training rather than per round.

Ordering is load-bearing and enforced in `server.fit_preprocessing`: the scaler must exist before the histograms, because the MI grid lives in scaled space.

---

## Deployment artifacts

The source paper insists the feature schema, scaler statistics, feature indices, weights and threshold be versioned together, because changing any one alters score behaviour even when the architecture is untouched. Federation makes this worse — those artifacts are now produced in *different places*.

`save_bundle` writes a directory with `weights.pt`, `bundle.json`, `manifest.json`, and optionally `model.onnx`, under a SHA-256 over the artifact contents plus the config hash. `load_bundle` verifies by default and refuses a mismatched set, because a monitoring point that loads mismatched artifacts does not crash — it scores traffic slightly wrong, forever, and nobody notices.

Per-client profiles carry the threshold, the temperature, and the training prevalence, since those are exactly what differs between vantage points.

---

## Layout

```
fedshallow/
  config.py            YAML → dataclasses, unknown keys rejected, content-hashed
  model.py             ShallowNet: one hidden layer, weighted BCE-with-logits
  client.py            the client side of the protocol — one method per message
  server.py            phase order: preprocess → train → calibrate → τ → test
  artifacts.py         versioned bundle with digest verification
  cli.py               run / inspect / matrix
  data/
    adapters.py        synthetic + CICDDoS2019 + UNSW-NB15
    partition.py       family/volume/dirichlet/iid/cross-day + JS & Hellinger
  fed/
    stats.py           federated moments, class weights
    mrmr.py            federated MI from aggregated joint histograms
    aggregate.py       FedAvg / FedProx / FedAdam
    dp.py              DP noise knob + release counter
  evaluate/
    sketches.py        the three additive sketches
    curves.py          ROC / PR / AUC / cost, reconstructed from sums
    calibration.py     ECE, Brier, temperature scaling, Platt, prior shift
    thresholds.py      P1–P4 and policy scoring
tests/test_invariants.py   34 tests
experiments/run_experiments.py
```

---

## Scope, stated plainly

Delimiting scope is part of the method, not an apology for it:

- **Binary detection only.** Attack-family attribution and root-cause analysis are separate modeling problems.
- **Offline replay, not line rate.** Reported cost is model-side; feature extraction, telemetry export, batching and mitigation orchestration are not measured.
- **DP noise is a utility knob, not a guarantee.** `fed/dp.py` adds calibrated Gaussian noise so the noise/utility trade-off can be *measured*. It is not a privacy accountant. `DPAccountantStub` counts aggregate releases only — but it counts them, because every validation round is a release and that is how budgets get spent unnoticed.
- **No secure aggregation implementation.** The protocol is written so everything crossing the wire is a sum, which is what makes it *compatible* with such a layer. Supplying the cryptography is out of scope; claiming a formal (ε, δ) guarantee from this code would be wrong.
- **No adversarial robustness, model poisoning, or Byzantine clients.**
- **Simulation engine, not a deployment transport.** The `Client` boundary is deliberately narrow — one public method per protocol message — so a Flower or NVFlare adapter is a shim rather than a rewrite.

---

## Suggested build order

1. Reproduce centralized ShallowNet on your data as the **ceiling**, and per-client local-only models as the **floor**. Report ceiling / floor / federated together — it is the most honest table shape in this literature.
2. Federated preprocessing and its tests. **Do this before any training.**
3. FedAvg over the shallow net; tune it as hard as you tune anything else, and report the budget.
4. The evaluation server and the four policies. *This is where the contribution lives.*
5. E1–E6, three seeds minimum.
