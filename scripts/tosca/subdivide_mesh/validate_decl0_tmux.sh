#!/usr/bin/env bash
# validate_decl0_tmux.sh — run validate_decimate_l0.py per shape (one CPU srun each,
# round-robin across repo-mounted nodes, in a detached tmux session). Resumable:
# skips a shape whose validate_decl0.json already exists.
#
# Usage:
#   bash scripts/tosca/subdivide_mesh/validate_decl0_tmux.sh \
#       --root TrainData/TOSCA/mesh_multilevel_subset \
#       [--l0_root DIR] [--nodes "..."] [--max_parallel N] [--session NAME] [--dry_run]
set -euo pipefail
cd "$(dirname "$0")/../../.."

ROOT="TrainData/TOSCA/mesh_multilevel_subset"
L0_ROOT="TrainData/TOSCA/mesh_multilevel"
NODES="gipdeep13 gipdeep9 gipdeep6 gipdeep12"
MAX_PARALLEL=12
CPUS=4
TIME="00:30:00"
SESSION="validate_decl0"
DRY_RUN=0
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root) ROOT="$2"; shift 2;;
    --l0_root) L0_ROOT="$2"; shift 2;;
    --nodes) NODES="$2"; shift 2;;
    --max_parallel) MAX_PARALLEL="$2"; shift 2;;
    --cpus) CPUS="$2"; shift 2;;
    --time) TIME="$2"; shift 2;;
    --session) SESSION="$2"; shift 2;;
    --force) FORCE=1; shift;;
    --dry_run) DRY_RUN=1; shift;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done

mapfile -t SHAPES < <(
  for d in "$ROOT"/*/; do
    s=$(basename "$d")
    if compgen -G "${d}level_1_v*/gt_geodesic.npz" > /dev/null 2>&1; then echo "$s"; fi
  done | sort
)
echo "[validate] ${#SHAPES[@]} shapes in $ROOT ; nodes=[$NODES] max_parallel=$MAX_PARALLEL"
read -ra NODE_ARR <<< "$NODES"
DRIVER="scripts/tosca/subdivide_mesh/validate_decimate_l0.py"
LOGDIR="$ROOT/_validate_logs"; mkdir -p "$LOGDIR"

if [[ $DRY_RUN -eq 1 ]]; then
  echo "[dry-run] ${#SHAPES[@]} shapes: ${SHAPES[*]:0:5} ..."; exit 0
fi

WORK=$(mktemp)
{
  echo 'set -e'; echo "cd $(pwd)"
  echo 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate geo_splat'
  i=0
  for s in "${SHAPES[@]}"; do
    if [[ $FORCE -eq 0 && -f "$ROOT/$s/validate_decl0.json" ]]; then continue; fi
    node="${NODE_ARR[$((i % ${#NODE_ARR[@]}))]}"
    echo "srun --nodelist=$node --cpus-per-task=$CPUS --time=$TIME --job-name=valdecl0_$s \
python $DRIVER --shape $s --root $ROOT --l0_root $L0_ROOT > $LOGDIR/$s.log 2>&1 || true &"
    echo "while [[ \$(jobs -r | wc -l) -ge $MAX_PARALLEL ]]; do sleep 5; done"
    i=$((i+1))
  done
  echo 'wait'; echo "echo ALL_DONE > $LOGDIR/_ALL_DONE"
} > "$WORK"
tmux new-session -d -s "$SESSION" "bash $WORK"
echo "[validate] dispatched in tmux '$SESSION'. logs: $LOGDIR/<shape>.log ; marker: $LOGDIR/_ALL_DONE"
