#!/bin/bash
# train_and_eval_chain_tosca.sh — train ONE tosca_log_v2_k4 model, then FM-evaluate it on the
# 18 EVAL-ONLY shapes x 16 log levels (plans/plan_must_run_2026-11-25.md, Phase B). Runs INSIDE
# an existing GPU allocation (no srun), optionally only after another chain reports CHAIN DONE.
#   nohup bash scripts/tosca/subdivide_mesh/mesh_multilevel_log_v2/train_and_eval_chain_tosca.sh \
#       --model geo_ring4 --workers 27 [--after <chain_log>] [--no_floor_too] [--skip_train] > /dev/null 2>&1 &
# Log: geodesic_propagation/eval_propagation_debug/_logs_icml_hosts/chain_tosca_log_v2_k4_<model>.log
set -o pipefail
MODEL=""; WORKERS=24; AFTER=""; NF=false; SKIP_TRAIN=false; EVAL_PARALLEL=3
while [[ $# -gt 0 ]]; do case "$1" in
  --model) MODEL="$2"; shift 2;; --workers) WORKERS="$2"; shift 2;; --after) AFTER="$2"; shift 2;;
  --no_floor_too) NF=true; shift;; --skip_train) SKIP_TRAIN=true; shift;;
  --eval_parallel) EVAL_PARALLEL="$2"; shift 2;; *) echo "Unknown option: $1"; exit 1;; esac; done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
NAME="tosca_log_v2_k4_${MODEL}"
CONFIG="models/configs/tosca/mesh_multilevel_log_v2/combined_${NAME}.yaml"
[ -f "$CONFIG" ] || { echo "config not found: $CONFIG" >&2; exit 2; }
RING="$(echo "$MODEL" | sed -n 's/.*ring\([0-9]\).*/\1/p')"
CKPT="checkpoints/tosca/mesh_multilevel_log_v2/${NAME}/best_model.pth"
HL=geodesic_propagation/eval_propagation_debug/_logs_icml_hosts
LOG="$HL/chain_${NAME}.log"
if [ -n "$AFTER" ]; then
  echo "[after] $(date '+%F %T') waiting for CHAIN DONE in $AFTER" > "$LOG.wait"
  until grep -q "CHAIN DONE" "$AFTER" 2>/dev/null; do sleep 120; done
fi
{
  echo "[chain] $(date '+%F %T') $NAME ring=$RING host=$(hostname)"
  if [ "$SKIP_TRAIN" != true ]; then
    python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" --num_workers "$WORKERS" || exit 3
    echo "[chain] $(date '+%F %T') training finished"
  fi
  [ -f "$CKPT" ] || { echo "[chain] checkpoint missing: $CKPT"; exit 3; }
  FLEET="scripts/sphere_mesh/iso_log/eval/eval_checkpoint_fleet.py"
  SHAPES="@DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_log_v2_k4/gaussian_sources/eval_shapes.txt"
  python "$FLEET" --train_config "$CONFIG" --model_path "$CKPT" --ring "$RING" --tag "$NAME" \
      --mesh_root TrainData/TOSCA/mesh_multilevel_log_v2 --shape_names "$SHAPES" --parallel "$EVAL_PARALLEL"
  if [ "$NF" = true ]; then
    python "$FLEET" --train_config "$CONFIG" --model_path "$CKPT" --ring "$RING" --tag "$NAME" \
        --mesh_root TrainData/TOSCA/mesh_multilevel_log_v2 --shape_names "$SHAPES" --parallel "$EVAL_PARALLEL" --no_floor
  fi
  echo "[chain] $(date '+%F %T') CHAIN DONE $NAME"
} > "$LOG" 2>&1
