#!/usr/bin/env bash
# rebuild_levels_decimate_l0_tmux.sh — rebuild non-L0 mesh levels (subset-QEM from L0)
# for every TOSCA mesh-multilevel shape, one CPU srun per shape, round-robin across
# nodes, in a detached tmux session. Resumable (skips shapes whose out manifest is ok).
#
# Each shape is an INDEPENDENT CPU job (no GPU), so one-srun-per-job is the correct
# idiom here (per scripts/CLAUDE.md). cat* shapes are dispatched FIRST.
#
# Usage:
#   bash scripts/tosca/subdivide_mesh/rebuild_levels_decimate_l0_tmux.sh \
#       [--out_root DIR] [--nodes "gipdeep13 gipdeep7 gipdeep1"] [--max_parallel N] \
#       [--cpus 4] [--session NAME] [--cat_only] [--dry_run]
set -euo pipefail
cd "$(dirname "$0")/../../.."        # repo root

IN_ROOT="TrainData/TOSCA/mesh_multilevel"
OUT_ROOT="TrainData/TOSCA/mesh_multilevel"     # default: in-place (backs up old levels)
NODES="gipdeep13 gipdeep7 gipdeep1"
MAX_PARALLEL=6
CPUS=4
TIME="01:00:00"
SESSION="rebuild_decl0"
CAT_ONLY=0
DRY_RUN=0
EXTRA_ARGS=""
EXCLUDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out_root) OUT_ROOT="$2"; shift 2;;
    --in_root) IN_ROOT="$2"; shift 2;;
    --nodes) NODES="$2"; shift 2;;
    --max_parallel) MAX_PARALLEL="$2"; shift 2;;
    --cpus) CPUS="$2"; shift 2;;
    --time) TIME="$2"; shift 2;;
    --session) SESSION="$2"; shift 2;;
    --cat_only) CAT_ONLY=1; shift;;
    --dry_run) DRY_RUN=1; shift;;
    --extra) EXTRA_ARGS="$2"; shift 2;;
    --exclude) EXCLUDE="$2"; shift 2;;   # space-separated shapes to skip (e.g. "david3")
    *) echo "unknown arg $1"; exit 2;;
  esac
done

# shapes = on-disk dirs that have a level_0_v*/gt_geodesic.npz (cat* first)
mapfile -t ALL_SHAPES < <(
  for d in "$IN_ROOT"/*/; do
    s=$(basename "$d")
    for x in $EXCLUDE; do [[ "$s" == "$x" ]] && continue 2; done
    if compgen -G "${d}level_0_v*/gt_geodesic.npz" > /dev/null 2>&1; then echo "$s"; fi
  done | sort
)
# cat* first, then the rest
CATS=(); RESN=()
for s in "${ALL_SHAPES[@]}"; do
  if [[ "$s" == cat* ]]; then CATS+=("$s"); else RESN+=("$s"); fi
done
if [[ $CAT_ONLY -eq 1 ]]; then SHAPES=("${CATS[@]}"); else SHAPES=("${CATS[@]}" "${RESN[@]}"); fi

echo "[launch] ${#SHAPES[@]} shapes (cat-first); nodes=[$NODES] max_parallel=$MAX_PARALLEL cpus=$CPUS"
echo "[launch] in_root=$IN_ROOT out_root=$OUT_ROOT session=$SESSION"
read -ra NODE_ARR <<< "$NODES"

DRIVER="scripts/tosca/subdivide_mesh/rebuild_levels_decimate_l0.py"
LOGDIR="$OUT_ROOT/_rebuild_logs"
mkdir -p "$LOGDIR"

if [[ $DRY_RUN -eq 1 ]]; then
  echo "[dry-run] would dispatch:"; i=0
  for s in "${SHAPES[@]}"; do
    node="${NODE_ARR[$((i % ${#NODE_ARR[@]}))]}"
    echo "  srun --nodelist=$node --cpus-per-task=$CPUS --time=$TIME python $DRIVER --shape $s --in_root $IN_ROOT --out_root $OUT_ROOT --skip_existing $EXTRA_ARGS"
    i=$((i+1))
  done
  exit 0
fi

# Build the worker loop run inside tmux (round-robin node + max_parallel pool).
WORK=$(mktemp)
{
  echo 'set -e'
  echo "cd $(pwd)"
  echo 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate geo_splat'
  i=0
  for s in "${SHAPES[@]}"; do
    node="${NODE_ARR[$((i % ${#NODE_ARR[@]}))]}"
    echo "srun --nodelist=$node --cpus-per-task=$CPUS --time=$TIME --job-name=decl0_$s \
python $DRIVER --shape $s --in_root $IN_ROOT --out_root $OUT_ROOT --skip_existing $EXTRA_ARGS \
> $LOGDIR/$s.log 2>&1 &"
    echo "while [[ \$(jobs -r | wc -l) -ge $MAX_PARALLEL ]]; do sleep 5; done"
    i=$((i+1))
  done
  echo 'wait'
  echo "echo ALL_DONE > $LOGDIR/_ALL_DONE"
} > "$WORK"

tmux new-session -d -s "$SESSION" "bash $WORK"
echo "[launch] dispatched in tmux session '$SESSION'. Attach: tmux attach -t $SESSION"
echo "[launch] logs: $LOGDIR/<shape>.log ; completion marker: $LOGDIR/_ALL_DONE"
