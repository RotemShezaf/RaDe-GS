#!/usr/bin/env bash
# fanout_vtp_wolf.sh — fan the 64-source VTP of each wolf across ALL free nodes/cores.
# One srun per (shape, source-chunk), round-robin over nodes, max_parallel pool, in a
# detached tmux. Resumable via --skip_existing on the chunk part file.
set -euo pipefail
cd "$(dirname "$0")/../../.."

SHAPES=("wolf0" "wolf1" "wolf2")
NODES=(gipdeep6 gipdeep9 gipdeep10 gipdeep12)
NUM_SOURCES=64
CHUNK=4
MAX_PARALLEL=32
TIME="03:00:00"
SESSION="wolf_vtp"
OUT="TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2"
LOG="$OUT/_wolf_finer_logs/vtp"
DRY=0
[[ "${1:-}" == "--dry_run" ]] && DRY=1

mkdir -p "$LOG"
WORK=$(mktemp)
{
  echo 'set -e'; echo "cd $(pwd)"
  echo 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate geo_splat'
  i=0
  for s in "${SHAPES[@]}"; do
    start=0
    while [[ $start -lt $NUM_SOURCES ]]; do
      end=$((start + CHUNK)); [[ $end -gt $NUM_SOURCES ]] && end=$NUM_SOURCES
      node="${NODES[$((i % ${#NODES[@]}))]}"
      printf -v tag "%s_%03d_%03d" "$s" "$start" "$end"
      echo "srun --nodelist=$node --cpus-per-task=1 --time=$TIME --job-name=vtp_$tag \
python scripts/tosca/subdivide_mesh/build_l0_v2_parallel.py vtp --shape $s --start $start --end $end --skip_existing \
> $LOG/$tag.log 2>&1 &"
      echo "while [[ \$(jobs -r | wc -l) -ge $MAX_PARALLEL ]]; do sleep 3; done"
      start=$end; i=$((i+1))
    done
  done
  echo 'wait'
  echo "echo VTP_ALL_DONE > $LOG/_VTP_DONE"
} > "$WORK"

if [[ $DRY -eq 1 ]]; then echo "=== $(grep -c '^srun' "$WORK") srun jobs ==="; grep '^srun' "$WORK" | head -6; echo "..."; grep '^srun' "$WORK" | tail -3; exit 0; fi
tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" "bash $WORK"
echo "[fanout_vtp] dispatched $(grep -c '^srun' "$WORK") chunk jobs in tmux '$SESSION'"
echo "[fanout_vtp] logs: $LOG/<shape>_<a>_<b>.log ; done: $LOG/_VTP_DONE"
