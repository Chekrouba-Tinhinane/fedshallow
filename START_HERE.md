# START HERE

Everything you need, in order. This supersedes `RUNBOOK.md` (kept for the
detailed troubleshooting section).

---

## Step 0 — install and verify (2 minutes)

```bash
cd ~
tar xzf fedshallow.tar.gz
cd fedshallow
pip install -r requirements.txt
export PYTHONPATH=$PWD
python -m pytest tests/ -q
```

**Expected: `65 passed`.** If not, stop — nothing downstream is trustworthy.

Prove it runs before you touch your data:

```bash
python -m fedshallow.cli run --config configs/demo.yaml
```

Takes ~20 s on synthetic data and needs no files. If this prints a policy table,
the installation is good.

---

## Step 1 — point it at your data (2 lines)

Edit these two lines in **`configs/ciciot2023.yaml`**, **`configs/ciciot2023_5m.yaml`**
and **`configs/ciciot2023_full.yaml`**:

```yaml
  path:      /home/jovyan/data/CICIoT2023/wataiData/csv/CICIoT2023
  cache_dir: /home/jovyan/data/.fedshallow_cache/ciciot2023_full
```

Check the path is right:

```bash
ls /home/jovyan/data/CICIoT2023/wataiData/csv/CICIoT2023 | head -3
```

> **`cache_dir` must be on a persistent volume.** Kubeflow wipes `/tmp` on
> restart and you would reparse 13 GB. Give each config its **own** cache
> directory — the cache is keyed by directory, not by config, so sharing one
> between a subsampled and a full run silently reuses the wrong data.

---

## Step 2 — preflight (1 minute, do not skip)

```bash
python -m fedshallow.cli preflight --config configs/ciciot2023_full.yaml
```

Prints estimated rows (accurate to a few rows), matrix size, your free RAM and
disk, and a verdict. **If it says NOT ENOUGH RAM it tells you what
`subsample_rows` to set.** The subsample is stratified — every family keeps ≥500
rows where it has them — so rare families survive, which a uniform sample would
destroy.

It also **times one optimizer step on your actual hardware** and projects the
whole matrix from it:

```
compute        cuda:0 NVIDIA A100-SXM4-40GB  39.6 GB  cc8.0
measured       0.31 ms per optimizer step (13.21M samples/s) at batch 4096
projected      0.06 h per training run (~2.94B sample-passes)
               steps 3-6  (headline)   ~  1.4 h   [22 runs]
               steps 3-12 (everything) ~  4.9 h   [78 runs]
```

**Trust this over any table in this file.** The same code is more than 10×
apart on a GPU node and a 2-core pod, so a projection measured on your box beats
one remembered from someone else's. Check the `compute` line says `cuda` — if it
says `cpu` while you are paying for a GPU, see the next section.

---

## Step 3 — the quick tier first (unattended)

Do **not** go straight to the full dataset. This runs the identical pipeline at
~10x speed and surfaces any path, memory or version problem in minutes rather
than after a wasted night. Preflight told you what it will cost here.

```bash
nohup bash run_all.sh configs/ciciot2023_5m.yaml > logs_5m.txt 2>&1 &
tail -f logs_5m.txt
```

`nohup` matters — a Jupyter terminal that loses its websocket kills a foreground
job. `Ctrl-C` on `tail` is safe; it stops watching, not the run.

---

## Step 4 — the full run (unattended)

Only after the 5M tier finished clean:

```bash
nohup bash run_all.sh configs/ciciot2023_full.yaml > logs_full.txt 2>&1 &
tail -f logs_full.txt
```

The first step builds the cache (one parse, ~35 min). Every step after loads it
memory-mapped in seconds.

---

## What each step gives you

| # | command | produces |
|---|---|---|
| 0 | `pytest tests/ -q` | 65 invariant tests |
| 1 | `cli preflight` | resource verdict + measured runtime projection |
| 2 | `cli inspect` | row counts, family histogram, measured heterogeneity — **builds the cache** |
| **3** | `cli run` | **binary detector** — AUC-ROC, calibration, 7 threshold policies |
| **4** | `headline.py` | **multi-class** at 7-, 8- and 34-class × iid and family_skew |
| **5** | `openset.py` | **open-set** — AUROC, OSCR, CCR@5%FPR, 4 unknown-scores |
| **6** | `latency.py` | **inference speed** — ms/sample and throughput by batch size |
| 7 | `honest_check.py` | fair global baselines, 3 seeds, centralized ceiling |
| 8 | `local_floor.py` | local-only floor — does federating beat training alone |
| 9 | `cost_sweep.py` | threshold advantage across cost ratios 1–50 |
| 10 | `verify_transfer.py` | threshold-free coverage measurement |
| 11 | `coverage_transfer.py` | does knowledge spread by averaging |
| 12 | `aggregator_transfer.py` | FedAvg vs FedProx vs FedAdam |

**Steps 3–6 are your headline. Steps 7–12 are the supporting analysis.**
If you are short on time, run 0–6 on the full dataset and 7–12 on the 5M tier —
those measure *relative* differences between conditions, which hold at 5M.

---

## Running one piece at a time

```bash
export PYTHONPATH=$PWD
export FEDSHALLOW_CONFIG=configs/ciciot2023_full.yaml   # used by steps 11–12

python -m fedshallow.cli run       --config $FEDSHALLOW_CONFIG
python experiments/headline.py     --config $FEDSHALLOW_CONFIG --seeds 0,1,2
python experiments/openset.py      --config $FEDSHALLOW_CONFIG --unknown "Recon,Spoofing" --seeds 0,1,2
python experiments/latency.py      --config $FEDSHALLOW_CONFIG
```

---

## Using the GPU

`train.device` is set to `auto` in the three ciciot configs, so a visible GPU is
used automatically and a machine without one falls back to CPU. To make a GPU
mandatory — worth doing on a GPU node, so a driver problem fails in one second
instead of quietly costing you three days:

```yaml
train:
  device: cuda      # instead of auto
```

Check it is actually working:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"
python -m fedshallow.cli run --config configs/demo.yaml | head -3   # prints the device
```

**Why this helps so much on a model this small.** A step on a 46→256→1 network
is dominated by kernel-launch overhead, not arithmetic, so the naive port — ship
one batch across the bus per step — usually *loses* to a CPU. What wins is
keeping the whole client shard resident in device memory for its local epochs
and slicing batches out by index. That is what `fedshallow/device.py` does; at
full scale one client's shard is 3.29M × 46 float32 = **605 MB**, so it fits
with room to spare.

**CPU and GPU runs remain the same experiment.** Batch order is drawn on the CPU
from the run's own generator, so both devices visit identical rows in identical
order; only float reduction order differs, which moves results in the last few
decimals. Three tests pin this.

If you are stuck on CPU, set the thread count explicitly:

```bash
export OMP_NUM_THREADS=8      # your real CPU limit, not what nproc reports
```

Container runtimes report the *host's* core count while the cgroup caps the pod
much lower, and torch then spawns threads that fight each other. The CLI reads
the cgroup quota and pins threads for you, but an explicit value always wins.

---

## Expected runtimes

Run `preflight` for numbers measured on your own hardware — the table below is
an order-of-magnitude guide, not a promise.

| | 5M tier | full 47M |
|---|---|---|
| cache build (once, CPU-bound either way) | ~4 min | ~35 min |
| **GPU** — headline (steps 0–6) | ~20 min | **~2.5 h** |
| **GPU** — everything (steps 0–12) | ~1 h | **~7 h** |
| 8 CPU cores — headline | ~2.5 h | ~23 h |
| 8 CPU cores — everything | ~8 h | ~3 days |

The reason "everything" is so much larger than the step count suggests: step 4
alone is 3 granularities × 2 partition schemes × 3 seeds = **18 training runs**,
and step 11 is 24. All 13 steps together come to **78 training runs**. Preflight
prints that arithmetic explicitly.

Cache building is single-threaded CSV parsing and does not move with a GPU or
with more cores.

---

## What to send back

Small and specific beats a wall of log:

```bash
cd ~/fedshallow
tar czf results_full.tar.gz results_ciciot/ results/*/result.json logs/
```

Or paste the final `====` summary table from steps 1, 3, 4, 5 and 6.

---

## If something breaks

| symptom | fix |
|---|---|
| `preflight` says `cpu` on a GPU node | `python -c "import torch;print(torch.cuda.is_available())"`. False means the torch build has no CUDA — reinstall a cu- build |
| CUDA out of memory | lower `train.batch_size`, or `eval.infer_batch_size` if it fails during scoring |
| `no CSV files matched` | `data.path` is wrong — check with `ls` |
| `no label column found` | the error lists the columns it saw; set `data.label_column` |
| `mapped every row to attack` | benign is spelled differently in your copy; the error prints the common values — add it to `BENIGN_TOKENS` in `fedshallow/data/adapters.py` |
| `Killed` / OOMKilled | set `subsample_rows` to what preflight suggested; once the cache exists this cannot recur |
| results changed after editing a config | the cache is keyed by **directory**. Point `cache_dir` somewhere new or delete the old one |
| very slow | check `nproc`; raise `train.batch_size`, lower `train.rounds` to 40 for a first answer |

---

## The settings that matter, and why

These are already set in the configs. Changing them will change your numbers.

| setting | value | why |
|---|---|---|
| `data.family_taxonomy` | `ciciot7` | merges DoS into DDoS as "Flood". At flow level they are the same techniques differing only in source count. Leaving them split costs **36.7%** of DoS rows to confusion: accuracy 0.9900 → 0.8901 |
| `model.hidden` | `256` | 64 saturates for the **binary** task; multi-class needs more |
| `preprocess.class_weight_power` | `0.5` | raw inverse frequency spans 5391:1 here and destabilises training |
| `eval.unknown_score` | `maxlogit` | chosen on **worst case**, not average: never dropped below second, while `centroid` ranges from best to chance |
| `eval.shrinkage_kappa` | scales with client size | λ = n/(n+κ); κ far below n makes shrinkage a no-op. Sweep it |
| `train.device` | `auto` | GPU when present, CPU otherwise. Set `cuda` on a GPU node so a driver fault fails fast instead of silently costing days |
| `eval.infer_batch_size` | `65536` | scoring millions of validation rows every other round is a real cost; this is a throughput knob and never changes a result |

---

## Two numbers to check when the full run finishes

1. **macro-F1 at 7-class.** It was 0.682 on 457k rows because Web (259 rows) and
   BruteForce (120 rows) are data-starved. They have ~100× more rows in the full
   set. If this does not improve, that is a finding worth reporting.
2. **Coverage transfer** (step 11). It was inconclusive at p=0.054 on 8 seeds.
   More data may resolve it either way.

---

## File map

```
START_HERE.md            this file
STOCKTAKE.md             what the project has, what is weak, what to do next
RUNBOOK.md               detailed troubleshooting
run_all.sh               the ordered driver

configs/
  demo.yaml              synthetic, no data needed — proves the install
  ciciot2023.yaml        500k smoke test (tuned settings)
  ciciot2023_5m.yaml     5M stratified — run this first
  ciciot2023_full.yaml   all 47M rows
  edge_iiotset.yaml  nbaiot.yaml  ton_iot.yaml  wustl_iiot.yaml
  cicddos2019.yaml  unsw_nb15.yaml     (non-IoT comparison baselines)

fedshallow/              the framework
experiments/             the 9 experiment scripts
tests/                   65 invariant tests
results_ciciot/          result tables from the runs so far
```
