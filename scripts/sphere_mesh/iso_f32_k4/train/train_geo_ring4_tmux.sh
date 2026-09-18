#!/bin/bash
# train_geo_ring4_tmux.sh — launch sphere_iso_mm_80_f32_k4 geo ring4 training (GPU) in tmux via srun.
# OPTIONS: --node NAME (gipdeep13) --gpus N (1) --cpus N (50) --time HH:MM:SS (48:00:00)
#          --session NAME (train_sphf32k4_ring4) --extra "ARGS" --dry_run
set -eo pipefail
NODE="gipdeep13"; GPUS=1; CPUS=50; TIME="48:00:00"; SESSION="train_sphf32k4_ring4"; CONDA_ENV="geo_splat"; EXTRA=""; DRY_RUN=false
while [[ $# -gt 0 ]]; do case "$1" in
  --node) NODE="$2"; shift 2;; --gpus) GPUS="$2"; shift 2;; --cpus) CPUS="$2"; shift 2;;
  --time) TIME="$2"; shift 2;; --session) SESSION="$2"; shift 2;; --extra) EXTRA="$2"; shift 2;;
  --dry_run) DRY_RUN=true; shift;; *) echo "Unknown option: $1"; exit 1;; esac; done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
FIT="$ROOT/scripts/sphere_mesh/iso_f32_k4/train/train_geo_ring4.sh"
SAVE_DIR="$ROOT/checkpoints/sphere/mesh_multilevel_iso_f32_k4/sphere_iso_mm_80_f32_k4_geo_ring4"
mkdir -p "$SAVE_DIR"
TRAIN_CMD="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate $CONDA_ENV && bash $FIT $EXTRA"
SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --job-name=sphf32k4_ring4 --pty bash -lc '$TRAIN_CMD'"
echo "Train sphere_iso_mm_80_f32_k4 geo ring4 | session=$SESSION node=$NODE gpus=$GPUS cpus=$CPUS save=$SAVE_DIR"
[ "$DRY_RUN" = true ] && { echo "[DRY RUN] $SRUN_CMD"; exit 0; }
if tmux has-session -t "$SESSION" 2>/dev/null; then tmux send-keys -t "$SESSION" "$SRUN_CMD" Enter
else tmux new-session -d -s "$SESSION"; sleep 1; tmux send-keys -t "$SESSION" "$SRUN_CMD" Enter; fi
echo "Launched. Attach: tmux attach -t $SESSION"
