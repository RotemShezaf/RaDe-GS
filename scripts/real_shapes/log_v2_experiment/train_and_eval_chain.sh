#!/bin/bash
# train_and_eval_chain.sh — train ONE <prefix>_log_v2_k4 model of a real-shape dataset, then
# FM-evaluate it on the held-out shapes x 16 log levels. Copy of
# scripts/tosca/subdivide_mesh/mesh_multilevel_log_v2/train_and_eval_chain_tosca.sh with the paths of
# _paths.py (plans/plan_smal_log_v2_fig5_2026-12-23.md). Runs INSIDE an existing GPU allocation (no srun).
#   nohup bash scripts/real_shapes/log_v2_experiment/train_and_eval_chain.sh --dataset SMAL_r \
#       --model geo_ring4 --workers 30 [--no_floor_too] [--skip_train] [--resume] [--eval_parallel 4] > /dev/null 2>&1 &
# Log: geodesic_propagation/eval_propagation_debug/_logs_real_shapes/chain_<name>.log
# The trainer runs with --save_last (last_model.pth every epoch) so that --resume, used by watchdog.sh
# after a preemption, restarts from the last finished epoch; progress-bar lines are dropped from the log.
set -o pipefail
DS=""; MODEL=""; WORKERS=24; NF=false; SKIP_TRAIN=false; RESUME=false; EVAL_PARALLEL=3
while [[ $# -gt 0 ]]; do case "$1" in
  --dataset) DS="$2"; shift 2;; --model) MODEL="$2"; shift 2;; --workers) WORKERS="$2"; shift 2;;
  --no_floor_too) NF=true; shift;; --skip_train) SKIP_TRAIN=true; shift;; --resume) RESUME=true; shift;;
  --eval_parallel) EVAL_PARALLEL="$2"; shift 2;; *) echo "Unknown option: $1"; exit 1;; esac; done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
case "$DS" in SMAL_r) PREFIX=smal;; FAUST_r) PREFIX=faust;; *) echo "--dataset must be SMAL_r or FAUST_r" >&2; exit 2;; esac
DLOW="$(echo "$DS" | tr A-Z a-z)"; NAME="${PREFIX}_log_v2_k4_${MODEL}"
CONFIG="models/configs/$DLOW/mesh_multilevel_log_v2/combined_${NAME}.yaml"
[ -f "$CONFIG" ] || { echo "config not found: $CONFIG" >&2; exit 2; }
RING="$(echo "$MODEL" | sed -n 's/.*ring\([0-9]\).*/\1/p')"
CKPT="checkpoints/$DLOW/mesh_multilevel_log_v2/${NAME}/best_model.pth"
HL=geodesic_propagation/eval_propagation_debug/_logs_real_shapes; mkdir -p "$HL"
LOG="$HL/chain_${NAME}.log"
MESH_ROOT="TrainData/$DS/mesh_multilevel_log_v2"
SHAPES="@DataSets/configs/$DLOW/mesh_multilevel_log_v2_k4/gaussian_sources/eval_shapes.txt"
{
  echo "[chain] $(date '+%F %T') $NAME ring=$RING host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-all}"
  if [ "$SKIP_TRAIN" != true ]; then
    RES=(); [ "$RESUME" = true ] && RES=(--resume)
    python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" --num_workers "$WORKERS" --save_last "${RES[@]}" 2>&1 \
      | stdbuf -oL tr '\r' '\n' | grep --line-buffered -vE '%\|.*(it/s|s/it)' ; rc=${PIPESTATUS[0]}
    [ "$rc" -eq 0 ] || { echo "[chain] TRAINING FAILED rc=$rc"; exit 3; }
    echo "[chain] $(date '+%F %T') training finished"
  fi
  [ -f "$CKPT" ] || { echo "[chain] checkpoint missing: $CKPT"; exit 3; }
  FLEET="scripts/sphere_mesh/iso_log/eval/eval_checkpoint_fleet.py"
  python "$FLEET" --train_config "$CONFIG" --model_path "$CKPT" --ring "$RING" --tag "$NAME" \
      --mesh_root "$MESH_ROOT" --shape_names "$SHAPES" --parallel "$EVAL_PARALLEL"
  if [ "$NF" = true ]; then
    python "$FLEET" --train_config "$CONFIG" --model_path "$CKPT" --ring "$RING" --tag "$NAME" \
        --mesh_root "$MESH_ROOT" --shape_names "$SHAPES" --parallel "$EVAL_PARALLEL" --no_floor
  fi
  echo "[chain] $(date '+%F %T') CHAIN DONE $NAME"
} > "$LOG" 2>&1
