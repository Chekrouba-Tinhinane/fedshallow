# FedShallow — what exists, what it shows, and whether to stop

Written as an honest inventory, not a highlight reel. Numbers are from
CICIoT2023, 457,492 flows (2 of 169 shards, verified representative to 0.00117
in class proportion), 10 federated clients, no raw data leaving any client.

---

## 1. The system

~6,000 lines, 56 invariant tests passing, runs end to end on real data.

| | |
|---|---|
| binary detector | **AUC-ROC 0.9962** ± 0.0009 |
| 7-class attack category | **accuracy 0.9900**, weighted-F1 **0.9902** |
| open-set (2 categories unseen) | known/unknown **AUROC 0.9400**, CCR@5%FPR **0.8962** |
| closed-set within open-set run | **accuracy 0.9988** |
| model size | 2,689 params (binary) → 18,463 (34-class) |
| communication | **10.5 KB** per client per round |
| inference | **12.1M flows/sec** (batch 16384, 2 CPU cores); 25k/sec single-flow |
| training | 122 s for 10 clients on 457k flows, 2 cores |

Also built: streaming loader + memory-mapped cache for the full 47M-row dataset,
preflight resource check, versioned deployment artifacts with digest
verification, ONNX export, and a Kubeflow runbook.

**This is a working, efficient, deployable system.** That part is done.

---

## 2. Findings that are actually worth reporting

Ordered by how confident I am and how useful they are.

### 2.1 DoS and DDoS are not separable at flow level *(high confidence, immediately useful)*

The confusion matrix showed **36.7% of DoS flows classified as DDoS**. This is
not a model failure. CICIoT2023's DoS and DDoS classes are the same techniques —
UDP, TCP, SYN, HTTP flood, fragmentation — differing only in how many sources
participate, which is a property of the aggregate across flows and invisible in
any single flow's features.

Merging them into one "Flood" category:

| | 8-class | 7-class (merged) |
|---|---|---|
| accuracy | 0.8901 | **0.9900** |
| weighted F1 | 0.8880 | **0.9902** |

Anyone doing multi-class work on this dataset should know this. The distinction,
if operationally needed, belongs to a source-counting stage *above* the flow
classifier.

### 2.2 The operating point matters more than the aggregation rule *(high confidence)*

Same weights, same training, only the cut-off changes (3 seeds, cost/sample):

| configuration | cost/sample |
|---|---|
| federated + τ=0.5 (what most systems ship) | 0.0716 |
| **local-only, no federation at all** | **0.0370** |
| federated + best global threshold | 0.0220 |
| federated + per-client threshold | **0.0148** |

Two things fall out. Per-client selection beats the best *fairly tuned* global
rule by **1.5×** (4.5σ across seeds) — and I checked P1 was not a straw man;
the cost-optimal global rule beat τ=0.5, F1-optimal and Youden. More striking:
**a well-federated model with a default threshold is worse than not federating
at all.** The threshold choice swamps the entire benefit of federation.

Holds across cost ratios 1–50, peaking at moderate ratios (1.05×–1.50×).

### 2.3 Federation earns its keep in the tail, not the mean *(high confidence)*

| | AUC-ROC |
|---|---|
| centralized (pooled data) | 0.9977 |
| federated | 0.9962 ± 0.0009 |
| local-only, mean client | 0.9876 ± 0.0047 |
| local-only, **worst** client | **0.9424 ± 0.0411** |

Federation costs 0.15% against pooled training and lifts the worst device from
0.94 to ~0.996. The argument for FL here is not better average accuracy — it is
that a device which cannot learn alone gets rescued.

### 2.4 Federated evaluation from sums *(engineering, verified)*

Every diagnostic reconstructed from additive sketches: ROC, PR, AUC, reliability
diagrams, ECE, Brier, temperature scaling, multi-class confusion, OSCR. Ten
clients that never share a row recover the pooled ROC-AUC to within 1e-3 of
scikit-learn — asserted as a test. This is what makes everything else possible
without moving data.

### 2.5 Naive per-client scaling is worse than no scaling at all *(high confidence)*

| scaling | AUC-ROC | ECE |
|---|---|---|
| federated (summed sufficient statistics) | **0.9547** | **0.0242** |
| per-client local | 0.9326 | 0.0921 |
| none | 0.9425 | 0.0330 |

~4× worse calibration than doing it properly. Under volume skew each client maps
the same flow to a different point in feature space, so weight averaging combines
incompatible input geometries. A federated pipeline falls into this by accident.

### 2.6 The unknown-score choice inverts with granularity *(medium confidence, 2 seeds)*

| | centroid | maxlogit | energy | msp |
|---|---|---|---|---|
| 34-class | **0.886** | 0.822 | 0.820 | 0.655 |
| 7-class | 0.558 | **0.940** | 0.940 | 0.733 |

MSP — the standard baseline in most open-set papers — is worst at **both**.
Ships with maxlogit as default on a worst-case argument: it never dropped below
second, while centroid ranges from best-available to chance.

### 2.7 Validation-only score selection does not work *(negative result, diagnosed)*

Two surrogate-novelty strategies, both strongly and oppositely biased:
masked-LOCO ranks MSP first (worst on the real task); synthetic outliers rank
centroid first (chance on the real task). Mean-rank and minimax combination both
pick wrong on 1 of 2 seeds, costing 0.27 AUROC.

Mechanism: synthetic outliers sit *far* from every class where centroid distance
finds them trivially; real novel attacks sit *close* to a known class —
reconnaissance resembles benign traffic — which is exactly where centroid fails.

A hypothesis was tested and **rejected**: class geometry (separation 1.67–1.95,
"sound") did not predict centroid failure.

### 2.8 Coverage transfer: no evidence, honestly reported *(inconclusive, n=8)*

Adding one client that trains on a rare family changes non-holder ranking by
**+0.023 AUROC, 5/8 seeds positive, p=0.054**. Same answer under FedAvg,
FedProx and FedAdam (all overall AUC 0.9955–0.9969, so not confounded).

**Important correction inside this:** my first version claimed local training was
worth ~10× what averaging delivers. That was a measurement artifact — recall read
at each client's own cut-off, which cannot move for a family it has never seen.
Re-measured threshold-free, the holder ranks the family **no better** than
clients that never saw it (gap −0.008, p=0.71). The 100%-vs-67% recall gap is
*entirely* about where the cut-off sits.

That reframes the whole thing: **the coverage problem and the threshold problem
are the same problem.** A client cannot set a sensible cut-off for an attack it
has never observed, even though the shared model ranks it fine.

### 2.9 Temperature scaling by NLL made calibration worse *(verified)*

NLL improved 0.0806→0.0498 and Brier 0.01334→0.00995, but ECE went
0.0141→**0.0167**. The three criteria pick 2.068, 2.579 and 0.250. Optimising one
and reporting another is a silent mismatch; the criterion is now selectable and a
boundary optimum is flagged rather than returned.

---

## 3. Bugs found — each would have silently corrupted results

| bug | consequence if unfixed |
|---|---|
| `BenignTraffic` not matched as benign | every row labelled attack, model trains on one class, **run completes normally** with plausible metrics |
| torch never seeded | same config gave different numbers on different machines |
| class weights spanning 5391:1 | training oscillated; macro-F1 0.256 |
| non-holder clients had no test rows of the held-out family | the coverage experiment measured nothing at all |
| loader concatenating DataFrames | OOM partway through 13 GB |

---

## 4. What is genuinely weak

1. **457k of 47M rows.** Everything above is 2 of 169 shards. Verified
   representative, but a reviewer will ask, and the full run is already built.
2. **macro-F1 0.682 at 7-class.** Web (259 rows) recall 0.250, BruteForce
   (120 rows) 0.429. Data-starved, not broken — they have ~100× more rows in the
   full dataset.
3. **Coverage transfer inconclusive** at p=0.054. Either commit more seeds or
   report it as "no evidence" and move on.
4. **No comparison to published baselines** under an identical split.
5. **One dataset.** TON_IoT as an external test set is the strongest missing
   experiment; it needs feature-schema alignment first.
6. **No inference latency measured under real feature extraction** — the 12.1M
   flows/sec is model-side only, as the source paper is careful to say about its
   own figure.

---

## 5. Should you stop?

**Almost — but not yet. One thing is worth doing first.**

**Run the full dataset.** Everything is built: config, streaming loader, cache,
runbook. It is ~30 hours of unsupervised compute. It converts every number above
from "2 of 169 shards" to the full 47M flows, and it is the single most likely
fix for the one genuinely weak headline number (macro-F1). Highest
value-per-effort remaining by a wide margin, and it needs none of your attention.

**Then stop.** What you would have at that point:

- a working, efficient, deployable federated IoT IDS with strong headline numbers
- a contribution that is stated narrowly and supported: *the operating point
  matters more than the aggregation rule* — with fair baselines, error bars,
  ceiling and floor, and a cost-ratio curve
- an open-set extension with a real finding (score choice inverts with
  granularity; the standard baseline is worst) and an honest negative result
  about automatic selection
- a dataset-level finding (DoS/DDoS at flow level) that is immediately useful to
  anyone else using CICIoT2023
- a documented correction of your own earlier claim, which is the strongest
  signal of a careful piece of work that exists

**What I would NOT do:** chase the coverage-transfer question further. It has
absorbed a lot of effort, the answer is "no evidence", and it is now better told
as one paragraph inside the threshold story than as a result of its own.

**If you want exactly one more thing after the full run:** TON_IoT as an external
test set. Train on CICIoT2023, test on attack types that do not exist in it.
Genuinely novel attacks rather than held-out labels — nobody in the federated IDS
literature does that, and it would settle the open-set claim properly.
