#!/bin/bash
# train_geo_ring4.sh — sphere_iso_log_mm_80_<variant> geo ring4 fit (GPU).
# Usage: bash train_geo_ring4.sh --variant uniform|k1|k2|k4 [extra train args]
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
VARIANT=""
if [[ "${1:-}" == "--variant" ]]; then VARIANT="$2"; shift 2; fi
case "$VARIANT" in
  uniform|k1|k2|k4) ;;
  *) echo "--variant must be uniform|k1|k2|k4 (got '${VARIANT:-}')" >&2; exit 2 ;;
esac
CONFIG="models/configs/sphere/mesh_multilevel_iso_log/combined_sphere_iso_log_mm_80_${VARIANT}_geo_ring4.yaml"
python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" "$@"
