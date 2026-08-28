#!/usr/bin/env bash
# Every step, in order, logged.  Usage:
#     bash run_all.sh configs/ciciot2023_5m.yaml
# Each step writes its own log under logs/<config-name>/ and its result tables
# under results_ciciot/.  Safe to re-run: the parsed-data cache is reused.
set -u
CFG="${1:-configs/ciciot2023_5m.yaml}"
LOG="logs/$(basename "${CFG%.yaml}")"
mkdir -p "$LOG"
export FEDSHALLOW_CONFIG="$CFG"
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
step () { echo; echo "════ $1 ════"; date; }

step "0   invariant tests"            ; python -m pytest tests/ -q                                   2>&1 | tee "$LOG/00_tests.log"
step "1   preflight"                  ; python -m fedshallow.cli preflight --config "$CFG"            2>&1 | tee "$LOG/01_preflight.log"
step "2   inspect  (builds the cache)"; python -m fedshallow.cli inspect   --config "$CFG"            2>&1 | tee "$LOG/02_inspect.log"

echo; echo "########## HEADLINE ##########"
step "3   binary detector"            ; python -m fedshallow.cli run       --config "$CFG"            2>&1 | tee "$LOG/03_binary.log"
step "4   multi-class, 3 granularities"; python experiments/headline.py    --config "$CFG" --seeds 0,1,2 2>&1 | tee "$LOG/04_headline.log"
step "5   open-set recognition"       ; python experiments/openset.py      --config "$CFG" --unknown "Recon,Spoofing" --seeds 0,1,2 2>&1 | tee "$LOG/05_openset.log"
step "6   inference latency"          ; python experiments/latency.py      --config "$CFG"            2>&1 | tee "$LOG/06_latency.log"

echo; echo "########## SUPPORTING ANALYSIS ##########"
step "7   fair baselines + ceiling"   ; python experiments/honest_check.py --config "$CFG"            2>&1 | tee "$LOG/07_baselines.log"
step "8   local-only floor"           ; python experiments/local_floor.py  --config "$CFG"            2>&1 | tee "$LOG/08_floor.log"
step "9   cost-ratio sweep"           ; python experiments/cost_sweep.py   --config "$CFG" --seeds 0,1,2 2>&1 | tee "$LOG/09_costsweep.log"

echo; echo "########## STRESS TESTS (optional, slowest) ##########"
step "10  threshold-free transfer"    ; python experiments/verify_transfer.py --config "$CFG" --settings baseline --seeds 0,1,2,3,4,5,6,7 2>&1 | tee "$LOG/10_verify.log"
step "11  coverage transfer"          ; python experiments/coverage_transfer.py "DNS_Spoofing,Recon-OSScan" "0,1,2,4" "0,1,2" 2>&1 | tee "$LOG/11_coverage.log"
step "12  aggregation rules"          ; python experiments/aggregator_transfer.py                     2>&1 | tee "$LOG/12_aggregator.log"

step "DONE"
echo "logs      -> $LOG/"
echo "tables    -> results_ciciot/"
echo "artifacts -> results/"
