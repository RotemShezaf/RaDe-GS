#!/bin/bash
# train_geo_ring3_2layer_tmux.sh — launch clrf-81 TIGHT geo ring3 2-layer (cap46 d2) training (GPU) in detached tmux via srun.
# OPTIONS: --node NAME (default gipdeep12) --gpus N (1) --cpus N (6) --time HH:MM:SS (48:00:00)
#          --session NAME (train_c81_gr3_2L) --extra "ARGS" --dry_run
set -eo pipefail
NODE="gipdeep12"; GPUS=1; CPUS=6; TIME="48:00:00"; SESSION="train_c81_gr3_2L"; CONDA_ENV="geo_splat"; EXTRA=""; DRY_RUN=false
while [[ $# -gt 0 ]]; do case "$1" in
  --node) NODE="$2"; shift 2;; --gpus) GPUS="$2"; shift 2;; --cpus) CPUS="$2"; shift 2;;
  --time) TIME="$2"; shift 2;; --session) SESSION="$2"; shift 2;; --extra) EXTRA="$2"; shift 2;;
  --dry_run) DRY_RUN=true; shift;; *) echo "Unknown option: $1"; exit 1;; esac; done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
FIT="$ROOT/scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/train_geo_ring3_2layer.sh"
SAVE_DIR="$ROOT/checkpoints/subdivide_mesh/tosca_mm_clrf_81_tight_geo_ring3_2layer"
mkdir -p "$SAVE_DIR"
TRAIN_CMD="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate $CONDA_ENV && bash $FIT $EXTRA"
SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --job-name=c81_gr32L --pty bash -lc '$TRAIN_CMD'"
echo "Train clrf-81 geo ring3 2-layer (cap46 d2) | session=$SESSION node=$NODE gpus=$GPUS save=$SAVE_DIR"
echo "  srun: $SRUN_CMD"
[ "$DRY_RUN" = true ] && { echo "[DRY RUN]"; exit 0; }
if tmux has-session -t "$SESSION" 2>/dev/null; then tmux send-keys -t "$SESSION" "$SRUN_CMD" Enter
else tmux new-session -d -s "$SESSION"; sleep 1; tmux send-keys -t "$SESSION" "$SRUN_CMD" Enter; fi
echo "Launched. Attach: tmux attach -t $SESSION"
