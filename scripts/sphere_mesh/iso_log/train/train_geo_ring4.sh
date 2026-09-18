#!/bin/bash
# train_geo_ring4.sh — sphere_iso_log_mm_80_<variant> ring-4 fit (GPU) for ONE model config.
# Usage: bash train_geo_ring4.sh --variant uniform|k1|k2|k4 [--model geo_ring4|deep_ring4|deep_ring4_f32c] [extra train args]
#   geo_ring4       : 2-layer geodesic_center-PE transformer (2026-08-05 allocation study; DEFAULT)
#   deep_ring4      : DeepAccurateSolver (arXiv:2602.22275v1 Fig. 3), FULL float64 model     (2026-09-18)
#   deep_ring4_f32c : DeepAccurateSolver, boundary-cast float32 model on the f64 data          (2026-09-18)
# Config: models/configs/sphere/mesh_multilevel_iso_log/combined_sphere_iso_log_mm_80_<variant>_<model>.yaml
# See plans/plan_deep_accurate_solver_2026-09-18.md (D29).
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
VARIANT=""; MODEL="geo_ring4"
while [[ "${1:-}" == "--variant" || "${1:-}" == "--model" ]]; do
  case "$1" in
    --variant) VARIANT="$2"; shift 2;;
    --model)   MODEL="$2";   shift 2;;
  esac
done
case "$VARIANT" in
  uniform|k1|k2|k4) ;;
  *) echo "--variant must be uniform|k1|k2|k4 (got '${VARIANT:-}')" >&2; exit 2 ;;
esac
case "$MODEL" in
  geo_ring4|deep_ring4|deep_ring4_f32c) ;;
  *) echo "--model must be geo_ring4|deep_ring4|deep_ring4_f32c (got '$MODEL')" >&2; exit 2 ;;
esac
CONFIG="models/configs/sphere/mesh_multilevel_iso_log/combined_sphere_iso_log_mm_80_${VARIANT}_${MODEL}.yaml"
[ -f "$CONFIG" ] || { echo "config not found: $CONFIG" >&2; exit 2; }
python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" "$@"
