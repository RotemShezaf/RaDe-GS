#!/bin/bash
# train_geo_ring4.sh — sphere_mm_80 MMP geo ring4 (cap62, use_r1_min:true) fit (GPU).
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
CONFIG="models/configs/sphere/mesh_multilevel/combined_sphere_mm_80_geo_ring4.yaml"
python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" "$@"
