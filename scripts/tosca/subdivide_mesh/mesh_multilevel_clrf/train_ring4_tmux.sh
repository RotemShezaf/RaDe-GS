#!/bin/bash
# train_ring4_tmux.sh — launch the mesh-multilevel-clrf RING-4 INDEX-PE training in a
# detached tmux session via srun on a GPU node. A/B twin of train_ring3_tmux.sh; defaults
# to gipdeep11 and session train_clrf_r4 so it runs alongside the ring-3 run.
#
# USAGE:
#   bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/train_ring4_tmux.sh [options]
#
# OPTIONS:
#   --node NAME       SLURM node            (default: gipdeep11)
#   --gpus N          Number of GPUs        (default: 1)
#   --cpus N          CPUs per task         (default: 6)
#   --time HH:MM:SS   SLURM time limit      (default: 48:00:00)
#   --session NAME    tmux session name     (default: train_clrf_r4)
#   --extra "ARGS"    Extra CLI overrides forwarded to the training script
#   --dry_run         Print the commands without executing
#
# Attach:   tmux attach -t <session>
set -eo pipefail

NODE="gipdeep11"
GPUS=1
CPUS=6
TIME="48:00:00"
SESSION="train_clrf_r4"
CONDA_ENV="geo_splat"
EXTRA=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --node)    NODE="$2";    shift 2 ;;
    --gpus)    GPUS="$2";    shift 2 ;;
    --cpus)    CPUS="$2";    shift 2 ;;
    --time)    TIME="$2";    shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --extra)   EXTRA="$2";   shift 2 ;;
    --dry_run) DRY_RUN=true; shift   ;;
    --help|-h) sed -n '2,/^set -eo/p' "$0" | grep '^#' | sed 's/^# \?//'; exit 0 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
FIT="$ROOT/scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/train_ring4.sh"
SAVE_DIR="$ROOT/checkpoints/subdivide_mesh/tosca_mm_clrf_82_index_ring4"
mkdir -p "$SAVE_DIR"   # ensure log_file path is writable before training starts

TRAIN_CMD="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate $CONDA_ENV && bash $FIT $EXTRA"
SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --job-name=clrf_r4_train --pty bash -lc '$TRAIN_CMD'"

echo "============================================================"
echo "Train mesh-multilevel-clrf-82 RING-4 INDEX-PE  |  session=$SESSION"
echo "  node=$NODE gpus=$GPUS cpus=$CPUS time=$TIME"
echo "  config=models/configs/subdivide_mesh/combined_tosca_mm_clrf_82_index_ring4.yaml"
echo "  save_dir=$SAVE_DIR"
echo "  extra=${EXTRA:-<none>}"
echo "  srun: $SRUN_CMD"
echo "============================================================"
[ "$DRY_RUN" = true ] && { echo "[DRY RUN]"; exit 0; }

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' exists — sending command..."
  tmux send-keys -t "$SESSION" "$SRUN_CMD" Enter
else
  echo "Creating tmux session '$SESSION'..."
  tmux new-session -d -s "$SESSION"
  sleep 1
  tmux send-keys -t "$SESSION" "$SRUN_CMD" Enter
fi
echo "Launched. Attach with:  tmux attach -t $SESSION"
