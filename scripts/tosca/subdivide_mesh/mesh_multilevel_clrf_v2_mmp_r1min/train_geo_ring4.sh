#!/bin/bash
# train_geo_ring4.sh — clrf-v2-84 MMP-R1MIN geo ring4 (cap64 d4, use_r1_min:true) fit (GPU).
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
CONFIG="models/configs/subdivide_mesh/v2_mmp_r1min/combined_tosca_mm_clrf_v2_84_mmp_r1min_geo_ring4.yaml"
python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" "$@"
