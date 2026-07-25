#!/bin/bash
# Step 3d dispatcher — round-robin 24 shapes across gipdeep7/9/10/11/12/13/14.
# Each per-shape job (~stash + Phase A re-embed + Phase B protected-remesh) runs
# under srun on its assigned node.  Logs go to _step3d_logs/.
#
# Usage:
#   bash dispatch_step3d.sh                # async launch all 24
#   bash dispatch_step3d.sh --dry          # show planned srun commands
#   bash dispatch_step3d.sh --skip cat0/sweep_u17,dog0/sweep_u17
set -eo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
COMBOS_TXT="$ROOT/scripts/tosca/subdivide/step3d_2026-05-22/combos_smoke.txt"
WORKER="$ROOT/scripts/tosca/subdivide/step3d_2026-05-22/run_one_shape.sh"
LOG_DIR="$ROOT/scripts/tosca/subdivide/step3d_2026-05-22/_step3d_logs"
mkdir -p "$LOG_DIR"

NODE_LIST=(gipdeep7 gipdeep9 gipdeep10 gipdeep11 gipdeep12 gipdeep13 gipdeep14)
CPUS_PER_JOB=8
TIME=04:00:00

DRY=0
SKIP_CSV=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry)  DRY=1; shift ;;
    --skip) SKIP_CSV="$2"; shift 2 ;;
    *) echo "unknown $1" >&2; exit 2 ;;
  esac
done

declare -A SKIP_SET=()
IFS=',' read -ra _a <<< "$SKIP_CSV"
for k in "${_a[@]}"; do SKIP_SET["$k"]=1; done

JOBS=()
while IFS='|' read -r shape sweep; do
  [[ -z "$shape" || "$shape" == \#* ]] && continue
  key="$shape/$sweep"
  [[ -n "${SKIP_SET[$key]:-}" ]] && { echo "[skip] $key"; continue; }
  JOBS+=("$shape|$sweep")
done < "$COMBOS_TXT"

echo "Total jobs: ${#JOBS[@]}"
echo "Nodes: ${NODE_LIST[*]}  CPUs/job=$CPUS_PER_JOB  time=$TIME"

i=0
for entry in "${JOBS[@]}"; do
  IFS='|' read -r shape sweep <<< "$entry"
  node="${NODE_LIST[$((i % ${#NODE_LIST[@]}))]}"
  log="$LOG_DIR/${shape}_${sweep}.log"
  cmd="srun --nodelist=$node --cpus-per-task=$CPUS_PER_JOB --time=$TIME --job-name=s3d_${shape}_${sweep} bash -lc 'bash $WORKER $shape $sweep' &> $log"
  if [[ "$DRY" == 1 ]]; then
    printf '[%2d] %-10s %-12s/%s\n' "$i" "$node" "$shape" "$sweep"
    echo "     $cmd"
  else
    echo "[$i] launching $shape/$sweep on $node -> $log"
    eval "$cmd &"
  fi
  i=$((i+1))
done
echo "Dispatched $i jobs."
