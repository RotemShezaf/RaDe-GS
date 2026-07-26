#!/bin/bash
# train_geo_ring3.sh — sphere_iso_mm_80 geo ring3 (cap34, use_r1_min:true) fit (GPU).
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
CONFIG="models/configs/sphere/mesh_multilevel_iso/combined_sphere_iso_mm_80_geo_ring3.yaml"
python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" "$@"
