#!/bin/bash
# chain_after.sh — start ONE train+eval chain, optionally only after another chain's log
# reports CHAIN DONE (so a host runs a fixed number of trainings at a time).
# plans/plan_must_run_2026-11-25.md. Runs INSIDE a host allocation (no srun).
#   nohup bash scripts/sphere_mesh/iso_log/mustrun/chain_after.sh [--after <chain_log>] \
#       --variant k4 --model geo_ring4_s43 --workers 27 [--no_floor_too] > /dev/null 2>&1 &
# Log: geodesic_propagation/eval_propagation_debug/_logs_icml_hosts/chain_<variant>_<model>.log
set -o pipefail
AFTER=""; VARIANT=""; MODEL=""; WORKERS=24; NF=""
while [[ $# -gt 0 ]]; do case "$1" in
  --after) AFTER="$2"; shift 2;; --variant) VARIANT="$2"; shift 2;; --model) MODEL="$2"; shift 2;;
  --workers) WORKERS="$2"; shift 2;; --no_floor_too) NF="--no_floor_too"; shift;;
  *) echo "Unknown option: $1"; exit 1;; esac; done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"
HL=geodesic_propagation/eval_propagation_debug/_logs_icml_hosts
LOG="$HL/chain_${VARIANT}_${MODEL}.log"
if [ -n "$AFTER" ]; then
  echo "[after] $(date '+%F %T') waiting for CHAIN DONE in $AFTER" > "$LOG.wait"
  until grep -q "CHAIN DONE" "$AFTER" 2>/dev/null; do sleep 120; done
fi
bash scripts/sphere_mesh/iso_log/train/train_and_eval_chain.sh --variant "$VARIANT" --model "$MODEL" $NF \
    --extra "--num_workers $WORKERS" > "$LOG" 2>&1
