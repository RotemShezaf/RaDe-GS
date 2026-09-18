#!/bin/bash
# train_geo_ring4_tmux.sh — launch ONE sphere_iso_log ring4 training (GPU) in tmux via srun.
# Usage: bash train_geo_ring4_tmux.sh --variant uniform|k1|k2|k4 [--model geo_ring4|deep_ring4|deep_ring4_f32c]
# OPTIONS: --node NAME (gipdeep13) --gpus N (1) --cpus N (32) --time HH:MM:SS (48:00:00)
#          --session NAME (train_sphisolog_<variant>[_<model>]) --extra "ARGS" --dry_run
# Models (plan_deep_accurate_solver_2026-09-18.md D29):
#   geo_ring4       : 2-layer geodesic_center-PE transformer (DEFAULT; 2026-08-05 study)
#   deep_ring4      : DeepAccurateSolver (arXiv:2602.22275v1 Fig. 3), FULL float64 model
#   deep_ring4_f32c : DeepAccurateSolver, boundary-cast float32 model
# Decision L14 (plan_sphere_iso_log16_2026-08-04): variants run concurrently on gipdeep13,
# 1 GPU + 32 CPU each (num_workers 30 in the configs).
set -eo pipefail
VARIANT=""; MODEL="geo_ring4"; NODE="gipdeep13"; GPUS=1; CPUS=32; TIME="48:00:00"; SESSION=""; CONDA_ENV="geo_splat"; EXTRA=""; DRY_RUN=false
while [[ $# -gt 0 ]]; do case "$1" in
  --variant) VARIANT="$2"; shift 2;; --model) MODEL="$2"; shift 2;;
  --node) NODE="$2"; shift 2;; --gpus) GPUS="$2"; shift 2;; --cpus) CPUS="$2"; shift 2;;
  --time) TIME="$2"; shift 2;; --session) SESSION="$2"; shift 2;; --extra) EXTRA="$2"; shift 2;;
  --dry_run) DRY_RUN=true; shift;; *) echo "Unknown option: $1"; exit 1;; esac; done
case "$VARIANT" in
  uniform|k1|k2|k4) ;;
  *) echo "--variant must be uniform|k1|k2|k4 (got '${VARIANT:-}')" >&2; exit 2 ;;
esac
case "$MODEL" in
  geo_ring4|deep_ring4|deep_ring4_f32c) ;;
  *) echo "--model must be geo_ring4|deep_ring4|deep_ring4_f32c (got '$MODEL')" >&2; exit 2 ;;
esac
if [ -z "$SESSION" ]; then
  if [ "$MODEL" = "geo_ring4" ]; then SESSION="train_sphisolog_$VARIANT"; else SESSION="train_sphisolog_${VARIANT}_${MODEL}"; fi
fi
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
FIT="$ROOT/scripts/sphere_mesh/iso_log/train/train_geo_ring4.sh"
CONFIG="$ROOT/models/configs/sphere/mesh_multilevel_iso_log/combined_sphere_iso_log_mm_80_${VARIANT}_${MODEL}.yaml"
[ -f "$CONFIG" ] || { echo "config not found: $CONFIG" >&2; exit 2; }
SAVE_DIR="$ROOT/checkpoints/sphere/mesh_multilevel_iso_log/sphere_iso_log_mm_80_${VARIANT}_${MODEL}"
[ "$DRY_RUN" = true ] || mkdir -p "$SAVE_DIR"
TRAIN_CMD="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate $CONDA_ENV && bash $FIT --variant $VARIANT --model $MODEL $EXTRA"
SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --job-name=sphisolog_${VARIANT}_${MODEL} --pty bash -lc '$TRAIN_CMD'"
echo "Train sphere_iso_log_mm_80_${VARIANT} ${MODEL} | session=$SESSION node=$NODE gpus=$GPUS cpus=$CPUS save=$SAVE_DIR"
[ "$DRY_RUN" = true ] && { echo "[DRY RUN] $SRUN_CMD"; exit 0; }
if tmux has-session -t "$SESSION" 2>/dev/null; then tmux send-keys -t "$SESSION" "$SRUN_CMD" Enter
else tmux new-session -d -s "$SESSION"; sleep 1; tmux send-keys -t "$SESSION" "$SRUN_CMD" Enter; fi
echo "Launched. Attach: tmux attach -t $SESSION"
