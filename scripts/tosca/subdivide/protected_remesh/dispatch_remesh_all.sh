#!/bin/bash
# dispatch_remesh_all.sh — launch protected-remesh on all entries from
# tosca_all_ncc_3d.txt, round-robin across the listed nodes via srun.
#
# Each per-shape job calls batch_remesh_one.sh which decides
# target_V = min(3.3M, int(1.20*V_in)) and max_V = min(3.5M, int(1.35*V_in)),
# stashes prior outputs with a timestamp, and runs protected_remesh_embedded.py.
#
# Usage:
#   bash dispatch_remesh_all.sh                # launch everything async
#   bash dispatch_remesh_all.sh --dry          # print the planned srun commands
#   bash dispatch_remesh_all.sh --skip dog0/sweep_u15,victoria0/sweep_u15
set -eo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
SOURCES_TXT="$ROOT/DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"
WRAPPER="$ROOT/scripts/tosca/subdivide/protected_remesh/batch_remesh_one.sh"
LOG_DIR="$ROOT/_remesh_v3_logs"
mkdir -p "$LOG_DIR"

# Nodes with their CPU budget; max parallel jobs per node = budget / 8.
# Adjust as needed.  gipdeep10 EXCLUDED (user training job 80266).
NODE_LIST=(gipdeep7 gipdeep9 gipdeep11 gipdeep12 gipdeep13 gipdeep14)
CPUS_PER_JOB=8
TIME=01:00:00

DRY=0
SKIP_CSV=""
METHOD="isotropic"     # isotropic (default) | butterfly
EMBED_BEFORE="1"       # butterfly only
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry) DRY=1; shift ;;
    --skip) SKIP_CSV="$2"; shift 2 ;;
    --method) METHOD="$2"; shift 2 ;;
    --embed_before) EMBED_BEFORE="$2"; shift 2 ;;
    --sources) SOURCES_TXT="$2"; shift 2 ;;
    --nodes) IFS=',' read -ra NODE_LIST <<< "$2"; shift 2 ;;   # override node round-robin
    *) echo "unknown $1" >&2; exit 2 ;;
  esac
done
echo "Sources: $SOURCES_TXT  ·  method=$METHOD  embed_before=$EMBED_BEFORE"

declare -A SKIP_SET=()
IFS=',' read -ra _a <<< "$SKIP_CSV"
for k in "${_a[@]}"; do SKIP_SET["$k"]=1; done

# Build job list
JOBS=()
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  shape=$(echo "$line" | awk -F/ '{print $9}')
  sweep=$(basename "$line")
  key="$shape/$sweep"
  [[ -n "${SKIP_SET[$key]:-}" ]] && { echo "[skip] $key"; continue; }
  JOBS+=("$shape|$sweep")
done < "$SOURCES_TXT"

echo "Total jobs to dispatch: ${#JOBS[@]}"
echo "Nodes: ${NODE_LIST[*]}"

i=0
for entry in "${JOBS[@]}"; do
  IFS='|' read -r shape sweep <<< "$entry"
  node="${NODE_LIST[$((i % ${#NODE_LIST[@]}))]}"
  log="$LOG_DIR/${shape}_${sweep}.log"
  cmd="srun --nodelist=$node --cpus-per-task=$CPUS_PER_JOB --time=$TIME --job-name=remesh_${shape}_${sweep} bash -lc 'bash $WRAPPER $shape $sweep $METHOD $EMBED_BEFORE' &> $log"
  if [[ "$DRY" == 1 ]]; then
    echo "[$i] $node  $shape/$sweep"
    echo "    $cmd"
  else
    echo "[$i] launching $shape/$sweep on $node -> $log"
    eval "$cmd &"
  fi
  i=$((i+1))
done
echo "Dispatched $i jobs."
# Wait for the backgrounded srun jobs so a detached/nohup launch keeps them alive
# (without this the srun children are orphaned when the launching shell exits).
[[ "$DRY" == 1 ]] || { echo "waiting for $i remesh jobs ..."; wait; echo "ALL REMESH JOBS DONE."; }
