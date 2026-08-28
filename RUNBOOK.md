# Runbook — full CICIoT2023 on Kubeflow JupyterLab

Read the runtime table before starting. The full dataset is ~100× the sample we
worked on, and the full experiment matrix is an overnight job, not a coffee break.

---

## Step 0 — setup (2 minutes)

```bash
cd ~
tar xzf fedshallow.tar.gz && cd fedshallow
pip install -r requirements.txt
python -m pytest tests/ -q          # expect: 56 passed
export PYTHONPATH=$PWD
```

If the 56 tests don't pass, stop — nothing downstream is trustworthy.

**Then point the config at your data.** Edit `configs/ciciot2023_5m.yaml` and
`configs/ciciot2023_full.yaml`, the two lines under `data:`:

```yaml
  path:      /home/jovyan/data/CICIoT2023/wataiData/csv/CICIoT2023
  cache_dir: /home/jovyan/data/.fedshallow_cache/ciciot2023_5m
```

`cache_dir` must be on a **persistent volume**, not the container's `/tmp` —
Kubeflow wipes that on restart and you'd reparse 13 GB.

---

## Step 1 — preflight (1 minute) — do not skip

```bash
python -m fedshallow.cli preflight --config configs/ciciot2023_full.yaml
```

It prints estimated rows, matrix size, your free RAM and disk, and a verdict.
The row estimate is exact to within a few rows.

**If it says NOT ENOUGH RAM**, it also tells you what `subsample_rows` to use.
Put that number in the config. The subsample is *stratified* — every attack
family keeps at least 500 rows where it has them. A uniform sample would delete
Uploading_Attack (13 rows) and Recon-PingSweep (16), which are exactly the
families the coverage experiment needs.

---

## Step 2 — run the 5M tier first

Do this **before** committing a machine overnight. It runs the identical
pipeline at ~10× the speed and will surface any path, memory or version problem
in minutes instead of hours.

```bash
nohup bash run_all.sh configs/ciciot2023_5m.yaml > logs_5m.txt 2>&1 &
tail -f logs_5m.txt
```

`nohup` matters: a Jupyter terminal that loses its websocket kills a foreground
job, and these are long. `Ctrl-C` on `tail` is safe — it stops watching, not the run.

The first command builds the cache (one parse). Everything after loads it
memory-mapped in seconds.

---

## Step 3 — the full run

Only once the 5M tier finished clean:

```bash
nohup bash run_all.sh configs/ciciot2023_full.yaml > logs_full.txt 2>&1 &
tail -f logs_full.txt
```

---

## Runtimes to expect

Measured on 2 CPU cores at 457k rows and scaled. A Kubeflow node with more cores
will be faster roughly in proportion, since local training dominates.

| step | 5M tier | full 47M |
|---|---|---|
| cache build (once) | ~4 min | ~35 min |
| main run | ~4 min | ~36 min |
| fair baselines + ceiling (4 runs) | ~16 min | ~2.5 h |
| local-only floor (3 seeds) | ~13 min | ~2 h |
| coverage transfer (24 runs) | ~1.6 h | ~14 h |
| aggregator transfer (18 runs) | ~1.2 h | ~11 h |
| **total** | **~3.5 h** | **~30 h** |

If 30 hours is too long, run steps 0–5 on full and steps 6–7 on the 5M tier.
The coverage and aggregator findings are about *relative* differences between
conditions, and those hold at 5M; the headline table benefits most from full scale.

---

## Running one piece at a time

```bash
export PYTHONPATH=$PWD
export FEDSHALLOW_CONFIG=configs/ciciot2023_full.yaml   # used by steps 6-7

python -m fedshallow.cli inspect --config $FEDSHALLOW_CONFIG
python -m fedshallow.cli run     --config $FEDSHALLOW_CONFIG
python experiments/honest_check.py     --config $FEDSHALLOW_CONFIG
python experiments/local_floor.py      --config $FEDSHALLOW_CONFIG
python experiments/coverage_transfer.py "DNS_Spoofing,Recon-OSScan" "0,1,2,4" "0,1,2"
python experiments/aggregator_transfer.py
```

---

## What to paste back

Small and specific beats a wall of log. From each step:

| step | paste |
|---|---|
| 0 | the `N passed` line |
| 1 | the whole preflight block (~15 lines) |
| 2 | the first ~25 lines of `inspect` — row count, attack rate, family histogram, heterogeneity |
| 3 | the run header and the policy table (~15 lines) |
| 4 | the final `====` table from honest_check |
| 5 | the `LOCAL-ONLY FLOOR` block |
| 6 | the final `DOES COVERAGE SURVIVE AVERAGING?` table |
| 7 | the final `DOES THE AGGREGATION RULE CARRY COVERAGE?` table |

Or just send me the JSON files, which carry everything:

```bash
cd ~/fedshallow && tar czf results_full.tar.gz results_ciciot/ results/*/result.json
```

---

## If something breaks

**`no CSV files matched`** — `data.path` is wrong. Check with
`ls /home/jovyan/data/CICIoT2023/wataiData/csv/CICIoT2023 | head`.

**`no label column found`** — the error lists the columns it did see. Set
`data.label_column` to the right one.

**`label column mapped every row to attack`** — the benign class is spelled
differently in your copy. The error prints the most common raw values; add the
benign spelling to `BENIGN_TOKENS` in `fedshallow/data/adapters.py`.

**Killed / OOMKilled** — the node ran out of RAM during the parse. Set
`subsample_rows` to what preflight suggested. Once the cache exists this cannot
recur, because the matrix is memory-mapped from then on.

**Very slow** — check `nproc`. Local training is CPU-bound; raise
`train.batch_size` and reduce `train.rounds` to 20 if you need a first answer
sooner. Both are in the config.

**Reparse when you didn't want one** — the cache is keyed by directory, not by
config. If you change `subsample_rows`, point `cache_dir` somewhere new or
delete the old one, otherwise you silently reuse the previous sample.

---

## One caveat about scale

Two things will shift at 47M rows and are worth watching rather than being
surprised by:

- **`shrinkage_kappa`** is the validation size at which local and global
  evidence are weighted equally. At 457k rows clients held ~7k validation rows;
  at 47M they hold ~700k. The full config already sets `kappa: 50000`, but it is
  the one parameter in policy P3 and it deserves a sensitivity sweep in the paper.
- **Rare families stop being rare.** Uploading_Attack had 13 rows in the sample
  and will have ~1,300 in the full set. The leave-one-family-out and coverage
  experiments may behave quite differently — that is a finding, not a bug, and
  comparing the 5M and full results is itself worth a paragraph.
