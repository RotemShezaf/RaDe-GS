#!/bin/bash
# train_geo_ring4_tmux.sh — launch sphere_iso_mm_80_f64_k4 geo ring4_f32c training (GPU) in tmux via srun.
# OPTIONS: --node NAME --gpus N (1) --cpus N (6) --time HH:MM:SS (48:00:00)
#          --session NAME (train_sphf64k4_ring4_f32c) --extra "ARGS" --dry_run
set -eo pipefail
NODE="gipdeep9"; GPUS=1; CPUS=6; TIME="48:00:00"; SESSION="train_sphf64k4_ring4_f32c"; CONDA_ENV="geo_splat"; EXTRA=""; DRY_RUN=false
while [[ $# -gt 0 ]]; do case "$1" in
  --node) NODE="$2"; shift 2;; --gpus) GPUS="$2"; shift 2;; --cpus) CPUS="$2"; shift 2;;
  --time) TIME="$2"; shift 2;; --session) SESSION="$2"; shift 2;; --extra) EXTRA="$2"; shift 2;;
  --dry_run) DRY_RUN=true; shift;; *) echo "Unknown option: $1"; exit 1;; esac; done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
FIT="$ROOT/scripts/sphere_mesh/iso_f64_k4/train/train_geo_ring4_f32c.sh"
SAVE_DIR="$ROOT/checkpoints/sphere/mesh_multilevel_iso_f64_k4/sphere_iso_mm_80_f64_k4_geo_ring4_f32c"
mkdir -p "$SAVE_DIR"
TRAIN_CMD="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate $CONDA_ENV && bash $FIT $EXTRA"
SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --job-name=sphf64k4_ring4_f32c --pty bash -lc '$TRAIN_CMD'"
echo "Train sphere_iso_mm_80_f64_k4 geo ring4_f32c | session=$SESSION node=$NODE gpus=$GPUS save=$SAVE_DIR"
[ "$DRY_RUN" = true ] && { echo "[DRY RUN] $SRUN_CMD"; exit 0; }
if tmux has-session -t "$SESSION" 2>/dev/null; then tmux send-keys -t "$SESSION" "$SRUN_CMD" Enter
else tmux new-session -d -s "$SESSION"; sleep 1; tmux send-keys -t "$SESSION" "$SRUN_CMD" Enter; fi
echo "Launched. Attach: tmux attach -t $SESSION"
