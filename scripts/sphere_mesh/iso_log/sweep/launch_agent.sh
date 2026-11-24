#!/bin/bash
# launch_agent.sh — start ONE `wandb agent` for the dataset-size sweep INSIDE an
# existing GPU allocation (no srun; shares the allocation's GPU with other jobs —
# fourgpu QOS, plan_sphere_icml_experiments_2026-11-16.md). Each agent runs the
# grid's trials one after another until the sweep is exhausted.
# Usage: nohup bash scripts/sphere_mesh/iso_log/sweep/launch_agent.sh <ENTITY/PROJECT/SWEEP_ID> \
#            [--workers 24] [--eval_parallel 3] [--count N] > <log> 2>&1 &
set -eo pipefail
SWEEP="$1"; shift || { echo "usage: launch_agent.sh <sweep path> [--workers N] [--eval_parallel N] [--count N]"; exit 2; }
WORKERS=24; EVAL_PAR=3; COUNT=""
while [[ $# -gt 0 ]]; do case "$1" in
  --workers) WORKERS="$2"; shift 2;; --eval_parallel) EVAL_PAR="$2"; shift 2;;
  --count) COUNT="$2"; shift 2;; *) echo "Unknown option: $1"; exit 1;; esac; done
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
export SWEEP_NUM_WORKERS="$WORKERS" SWEEP_EVAL_PARALLEL="$EVAL_PAR"
echo "[agent] $(date '+%F %T') host=$(hostname) sweep=$SWEEP workers=$WORKERS"
if [ -n "$COUNT" ]; then wandb agent --count "$COUNT" "$SWEEP"; else wandb agent "$SWEEP"; fi
echo "[agent] $(date '+%F %T') agent exited"
