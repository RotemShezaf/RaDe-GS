#!/bin/bash
# train_index_tmux.sh — launch the mesh-multilevel INDEX-PE training in a detached tmux
# session via srun on a GPU node. A/B twin of train_tmux.sh (none); defaults to gipdeep9
# and session train_mm_index so it runs alongside the none run for encoding comparison.
#
# USAGE:
#   bash scripts/tosca/subdivide_mesh/mesh_multilevel/train_index_tmux.sh [options]
#
# OPTIONS:
#   --node NAME       SLURM node            (default: gipdeep9)
#   --gpus N          Number of GPUs        (default: 1)
#   --cpus N          CPUs per task         (default: 6)
#   --time HH:MM:SS   SLURM time limit      (default: 48:00:00)
#   --session NAME    tmux session name     (default: train_mm_index)
#   --extra "ARGS"    Extra CLI overrides forwarded to the training script
#   --dry_run         Print the commands without executing
#
# Attach:   tmux attach -t <session>
set -eo pipefail

NODE="gipdeep9"
GPUS=1
CPUS=6
TIME="48:00:00"
SESSION="train_mm_index"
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
FIT="$ROOT/scripts/tosca/subdivide_mesh/mesh_multilevel/train_index.sh"
SAVE_DIR="$ROOT/checkpoints/subdivide_mesh/tosca_mesh_multilevel_87_index_ring3"
mkdir -p "$SAVE_DIR"   # ensure log_file path is writable before training starts

TRAIN_CMD="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate $CONDA_ENV && bash $FIT $EXTRA"
SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --job-name=mm_index_train --pty bash -lc '$TRAIN_CMD'"

echo "============================================================"
echo "Train mesh-multilevel-87 INDEX-PE  |  session=$SESSION"
echo "  node=$NODE gpus=$GPUS cpus=$CPUS time=$TIME"
echo "  config=models/configs/subdivide_mesh/combined_tosca_mesh_multilevel_index_ring3.yaml"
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
