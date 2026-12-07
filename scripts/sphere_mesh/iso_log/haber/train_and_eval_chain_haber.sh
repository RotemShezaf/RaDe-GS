#!/usr/bin/env bash
# train_and_eval_chain_haber.sh — train ONE Haber-experiment arm, then evaluate it on
# every evaluation set of plan_haber_h_embedding_correction_2026-12-01 (steps E-8 / E-9).
# Runs INSIDE an existing GPU host allocation (no srun):
#
#   nohup bash scripts/sphere_mesh/iso_log/haber/train_and_eval_chain_haber.sh \
#       --name sphere_iso_log_mm_80_k4_hfmm_corr_ring4 > <log> 2>&1 &
#
#   --name NAME        arm = config models/configs/sphere/mesh_multilevel_iso_log_haber/combined_NAME.yaml
#   --eval_parallel N  concurrent eval jobs per fleet (default 6)
#   --skip_train       evaluation only (checkpoint must exist)
#   --skip_fine8       skip the V=435,200 level (h_min/8)
#   --h_min H          value for the frozen-h control of h-embedding arms (default 0.0465)
#
# Evaluation sets (held-out spheres 80-99; 80-84 at V=435,200):
#   trained 16 log levels | 8 in-between resolutions | h_min/2, /4 (V=27,200, 108,800) | h_min/8
# Runs: float32 everywhere; float64 arithmetic on the fine levels; correction arms
# (name contains _corr) also WITHOUT floors; h-embedding arms (_hemb / _hlin) also with
# the embedded h frozen at h_min on the fine levels.
set -eo pipefail
NAME=""; PAR=6; SKIP_TRAIN=false; SKIP_FINE8=false; HMIN=0.0465
while [[ $# -gt 0 ]]; do case "$1" in
  --name) NAME="$2"; shift 2;; --eval_parallel) PAR="$2"; shift 2;;
  --skip_train) SKIP_TRAIN=true; shift;; --skip_fine8) SKIP_FINE8=true; shift;;
  --h_min) HMIN="$2"; shift 2;;
  *) echo "Unknown option: $1"; exit 1;; esac; done
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
CONFIG="models/configs/sphere/mesh_multilevel_iso_log_haber/combined_${NAME}.yaml"
CKPT="checkpoints/sphere/mesh_multilevel_iso_log_haber/${NAME}/best_model.pth"
[ -f "$CONFIG" ] || { echo "config not found: $CONFIG" >&2; exit 2; }
echo "[chain] $(date '+%F %T') $NAME host=$(hostname)"
if [ "$SKIP_TRAIN" != true ]; then
  python models/train_gaussian_patch_transformer.py --train_config "$CONFIG"
  echo "[chain] $(date '+%F %T') training finished"
fi
[ -f "$CKPT" ] || { echo "[chain] checkpoint missing: $CKPT" >&2; exit 3; }
FLEET="scripts/sphere_mesh/iso_log/eval/eval_checkpoint_fleet.py"
G=TrainData/Sphere
fleet() {  # $1=tag-suffix $2=mesh_root $3=levels $4=shapes  rest = extra fleet args
  local sfx="$1" root="$2" lv="$3" sh="$4"; shift 4
  python "$FLEET" --train_config "$CONFIG" --model_path "$CKPT" --ring 4 \
      --tag "haber_${NAME}_${sfx}" --mesh_root "$root" --levels "$lv" --shapes "$sh" \
      --parallel "$PAR" "$@" || echo "[chain] WARNING: fleet ${sfx} $* had failures"
}
all_sets() {  # extra fleet args applied to every set
  fleet trained "$G/mesh_multilevel_iso_log"     1-16 80-99 "$@"
  fleet between "$G/mesh_multilevel_iso_log_mid" 1-8  80-99 "$@"
  fleet fine24  "$G/mesh_multilevel_iso"         5,3  80-99 "$@"
}
all_sets
fleet fine24 "$G/mesh_multilevel_iso" 5,3 80-99 --arith_dtype float64
if [[ "$NAME" == *_corr* ]]; then all_sets --no_floor; fi
if [[ "$NAME" == *_hemb* || "$NAME" == *_hlin* ]]; then
  fleet fine24 "$G/mesh_multilevel_iso" 5,3 80-99 --extra "--h_override $HMIN" --log_suffix _hfix
fi
if [ "$SKIP_FINE8" != true ]; then
  fleet fine8 "$G/mesh_multilevel_iso" 1 80-84
  fleet fine8 "$G/mesh_multilevel_iso" 1 80-84 --arith_dtype float64
fi
echo "[chain] $(date '+%F %T') CHAIN DONE $NAME"
