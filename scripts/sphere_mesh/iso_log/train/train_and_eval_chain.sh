#!/bin/bash
# train_and_eval_chain.sh — train ONE sphere_iso_log model, then auto-chain its FM
# evals (spheres 80..99 x 16 levels): with floors, and (--no_floor_too) the
# paper-faithful --no_floor run. Added 2026-11-16
# (plan_sphere_icml_experiments_2026-11-16.md, decisions Q29/Q32).
#
# Runs INSIDE an existing GPU allocation (no srun) — designed for the shared
# 1-GPU "host" allocations used under the fourgpu QOS:
#   nohup bash scripts/sphere_mesh/iso_log/train/train_and_eval_chain.sh \
#       --variant k4 --model deep_ring3_f32c --no_floor_too > <log> 2>&1 &
#
# OPTIONS:
#   --variant {uniform,k1,k2,k4}     dataset
#   --model NAME                     config suffix, e.g. geo_ring4, deep_ring4_f32c,
#                                    deep_ring3_f32c (ring parsed from 'ringN')
#   --no_floor_too                   also run the --no_floor eval fleet
#   --eval_parallel N                concurrent eval jobs (default 3)
#   --skip_train                     only run the eval fleets (checkpoint must exist)
#   --extra "ARGS"                   extra trainer CLI args
set -eo pipefail
VARIANT=""; MODEL=""; NO_FLOOR_TOO=false; EVAL_PARALLEL=3; SKIP_TRAIN=false; EXTRA=""
while [[ $# -gt 0 ]]; do case "$1" in
  --variant) VARIANT="$2"; shift 2;; --model) MODEL="$2"; shift 2;;
  --no_floor_too) NO_FLOOR_TOO=true; shift;; --eval_parallel) EVAL_PARALLEL="$2"; shift 2;;
  --skip_train) SKIP_TRAIN=true; shift;; --extra) EXTRA="$2"; shift 2;;
  *) echo "Unknown option: $1"; exit 1;; esac; done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$ROOT"
NAME="sphere_iso_log_mm_80_${VARIANT}_${MODEL}"
CONFIG="models/configs/sphere/mesh_multilevel_iso_log/combined_${NAME}.yaml"
[ -f "$CONFIG" ] || { echo "config not found: $CONFIG" >&2; exit 2; }
RING="$(echo "$MODEL" | sed -n 's/.*ring\([0-9]\).*/\1/p')"
[ -n "$RING" ] || { echo "cannot parse ring from --model $MODEL" >&2; exit 2; }
SAVE_DIR="checkpoints/sphere/mesh_multilevel_iso_log/${NAME}"
CKPT="$SAVE_DIR/best_model.pth"
echo "[chain] $(date '+%F %T') $NAME ring=$RING host=$(hostname)"
if [ "$SKIP_TRAIN" != true ]; then
  # shellcheck disable=SC2086
  python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" $EXTRA
  echo "[chain] $(date '+%F %T') training finished"
fi
[ -f "$CKPT" ] || { echo "[chain] checkpoint missing: $CKPT" >&2; exit 3; }
FLEET="scripts/sphere_mesh/iso_log/eval/eval_checkpoint_fleet.py"
python "$FLEET" --train_config "$CONFIG" --model_path "$CKPT" --ring "$RING" \
    --tag "$NAME" --parallel "$EVAL_PARALLEL"
if [ "$NO_FLOOR_TOO" = true ]; then
  python "$FLEET" --train_config "$CONFIG" --model_path "$CKPT" --ring "$RING" \
      --tag "$NAME" --parallel "$EVAL_PARALLEL" --no_floor
fi
echo "[chain] $(date '+%F %T') CHAIN DONE $NAME"
