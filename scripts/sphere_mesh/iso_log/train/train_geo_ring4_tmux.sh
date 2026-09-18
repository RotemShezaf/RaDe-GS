#!/bin/bash
# train_geo_ring4_tmux.sh — launch ONE sphere_iso_log ring4 training (GPU) in tmux via srun.
# Usage: bash train_geo_ring4_tmux.sh --variant uniform|k1|k2|k4
# OPTIONS: --node NAME (gipdeep13) --gpus N (1) --cpus N (32) --time HH:MM:SS (48:00:00)
#          --session NAME (train_sphisolog_<variant>) --extra "ARGS" --dry_run
# Decision L14 (plan_sphere_iso_log16_2026-08-04): all four variants run
# concurrently on gipdeep13, 1 GPU + 32 CPU each (num_workers 30 in the configs).
set -eo pipefail
VARIANT=""; NODE="gipdeep13"; GPUS=1; CPUS=32; TIME="48:00:00"; SESSION=""; CONDA_ENV="geo_splat"; EXTRA=""; DRY_RUN=false
while [[ $# -gt 0 ]]; do case "$1" in
  --variant) VARIANT="$2"; shift 2;;
  --node) NODE="$2"; shift 2;; --gpus) GPUS="$2"; shift 2;; --cpus) CPUS="$2"; shift 2;;
  --time) TIME="$2"; shift 2;; --session) SESSION="$2"; shift 2;; --extra) EXTRA="$2"; shift 2;;
  --dry_run) DRY_RUN=true; shift;; *) echo "Unknown option: $1"; exit 1;; esac; done
case "$VARIANT" in
  uniform|k1|k2|k4) ;;
  *) echo "--variant must be uniform|k1|k2|k4 (got '${VARIANT:-}')" >&2; exit 2 ;;
esac
SESSION="${SESSION:-train_sphisolog_$VARIANT}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
FIT="$ROOT/scripts/sphere_mesh/iso_log/train/train_geo_ring4.sh"
SAVE_DIR="$ROOT/checkpoints/sphere/mesh_multilevel_iso_log/sphere_iso_log_mm_80_${VARIANT}_geo_ring4"
mkdir -p "$SAVE_DIR"
TRAIN_CMD="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate $CONDA_ENV && bash $FIT --variant $VARIANT $EXTRA"
SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --job-name=sphisolog_$VARIANT --pty bash -lc '$TRAIN_CMD'"
echo "Train sphere_iso_log_mm_80_${VARIANT} geo ring4 | session=$SESSION node=$NODE gpus=$GPUS cpus=$CPUS save=$SAVE_DIR"
[ "$DRY_RUN" = true ] && { echo "[DRY RUN] $SRUN_CMD"; exit 0; }
if tmux has-session -t "$SESSION" 2>/dev/null; then tmux send-keys -t "$SESSION" "$SRUN_CMD" Enter
else tmux new-session -d -s "$SESSION"; sleep 1; tmux send-keys -t "$SESSION" "$SRUN_CMD" Enter; fi
echo "Launched. Attach: tmux attach -t $SESSION"
