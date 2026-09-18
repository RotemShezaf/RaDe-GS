#!/bin/bash
# train_geo_ring4.sh — sphere_iso_mm_80_f64_k4 geo ring4_f32c (FLOAT64 pipeline, V^4) fit (GPU).
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
CONFIG="models/configs/sphere/mesh_multilevel_iso_f64_k4/combined_sphere_iso_mm_80_f64_k4_geo_ring4_f32c.yaml"
python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" "$@"
