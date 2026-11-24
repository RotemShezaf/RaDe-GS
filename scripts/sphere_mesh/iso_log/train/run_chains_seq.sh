#!/bin/bash
# run_chains_seq.sh — run several train_and_eval_chain.sh jobs ONE AFTER ANOTHER in the same
# GPU allocation, optionally starting only after another chain's log reports CHAIN DONE.
# plan_geodesic_paper_report_skill_2026-11-17.md phase 6 (Huberman reruns, user Q29-Q31).
#
# Usage (inside a host allocation):
#   nohup bash scripts/sphere_mesh/iso_log/train/run_chains_seq.sh [--after <chain_log>] \
#       --tag rerun  k4:deep_ring4_f32c  k2:deep_ring4_f32c  > <log> 2>&1 &
# Each chain writes  <logs>/chain_<variant>_<model>.<tag>.log  (the name the watchdog tracks).
set -o pipefail
AFTER=""; TAG="seq"; SPECS=()
while [[ $# -gt 0 ]]; do case "$1" in
  --after) AFTER="$2"; shift 2;; --tag) TAG="$2"; shift 2;;
  *) SPECS+=("$1"); shift;; esac; done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"
HL=geodesic_propagation/eval_propagation_debug/_logs_icml_hosts
if [ -n "$AFTER" ]; then
  echo "[seq] $(date '+%F %T') waiting for CHAIN DONE in $AFTER"
  until grep -q "CHAIN DONE" "$AFTER" 2>/dev/null; do sleep 120; done
fi
for spec in "${SPECS[@]}"; do
  variant="${spec%%:*}"; model="${spec##*:}"
  log="$HL/chain_${variant}_${model}.${TAG}.log"
  if grep -q "CHAIN DONE" "$log" 2>/dev/null; then echo "[seq] $spec already done"; continue; fi
  echo "[seq] $(date '+%F %T') starting $spec -> $log"
  bash scripts/sphere_mesh/iso_log/train/train_and_eval_chain.sh --variant "$variant" --model "$model" \
      --no_floor_too > "$log" 2>&1 || echo "[seq] $spec exited with an error (see $log)"
done
echo "[seq] $(date '+%F %T') all chains finished"
