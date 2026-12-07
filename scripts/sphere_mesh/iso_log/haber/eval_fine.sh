#!/usr/bin/env bash
# eval_fine.sh — FM-evaluate ONE sphere_iso_log checkpoint on meshes OUTSIDE its training
# ladder (plan_haber_h_embedding_correction_2026-12-01, steps E-2 / E-10).
# Run INSIDE a GPU host allocation (no srun). Resumable (--skip_existing in the fleet).
#
#   bash scripts/sphere_mesh/iso_log/haber/eval_fine.sh --name sphere_iso_log_mm_80_k4_geo_ring4 \
#       --mesh_root TrainData/Sphere/mesh_multilevel_iso --levels 5,3 --shapes 80-99 \
#       --parallel 8 [--arith float64] [--no_floor] [--cfg_dir DIR] [--ckpt_dir DIR] [--ring 4]
#
# Meshes: h_min/2 = mesh_multilevel_iso level 5 (V=27,200), h_min/4 = level 3 (108,800),
# h_min/8 = level 1 (435,200); h_min/16 = mesh_multilevel_iso_fine level 1 (1,740,800);
# in-between resolutions = mesh_multilevel_iso_log_mid levels 1-8.
# Log: geodesic_propagation/eval_propagation_debug/_logs_icml_hosts/haber_<tag>.log
set -euo pipefail
cd "$(dirname "$0")/../../../.."
NAME=""; MESH_ROOT="TrainData/Sphere/mesh_multilevel_iso"; LEVELS="5,3"; SHAPES="80-99"
PAR=8; ARITH=""; NOFLOOR=""; RING=4
CFG_DIR="models/configs/sphere/mesh_multilevel_iso_log"
CKPT_DIR="checkpoints/sphere/mesh_multilevel_iso_log"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) NAME="$2"; shift 2;;        --mesh_root) MESH_ROOT="$2"; shift 2;;
    --levels) LEVELS="$2"; shift 2;;    --shapes) SHAPES="$2"; shift 2;;
    --parallel) PAR="$2"; shift 2;;     --arith) ARITH="$2"; shift 2;;
    --no_floor) NOFLOOR="--no_floor"; shift;;  --ring) RING="$2"; shift 2;;
    --cfg_dir) CFG_DIR="$2"; shift 2;;  --ckpt_dir) CKPT_DIR="$2"; shift 2;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
[[ -z "$NAME" ]] && { echo "--name is required"; exit 2; }
ROOT_TAG="$(basename "$MESH_ROOT")"
TAG="haber_${NAME}_${ROOT_TAG}_L${LEVELS//,/-}"
EXTRA=()
[[ -n "$ARITH" ]] && EXTRA+=(--arith_dtype "$ARITH")
[[ -n "$NOFLOOR" ]] && EXTRA+=($NOFLOOR)
LOG="geodesic_propagation/eval_propagation_debug/_logs_icml_hosts/${TAG}${ARITH:+_$ARITH}${NOFLOOR:+_nofloor}.log"
echo "[eval_fine] $(date '+%F %T') $TAG arith=${ARITH:-checkpoint} -> $LOG"
python scripts/sphere_mesh/iso_log/eval/eval_checkpoint_fleet.py \
    --train_config "$CFG_DIR/combined_${NAME}.yaml" \
    --model_path "$CKPT_DIR/${NAME}/best_model.pth" \
    --ring "$RING" --tag "$TAG" --mesh_root "$MESH_ROOT" \
    --shapes "$SHAPES" --levels "$LEVELS" --parallel "$PAR" "${EXTRA[@]}" > "$LOG" 2>&1
tail -1 "$LOG"
