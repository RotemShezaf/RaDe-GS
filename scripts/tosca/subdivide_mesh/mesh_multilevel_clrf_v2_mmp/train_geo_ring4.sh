#!/bin/bash
# train_geo_ring4.sh — clrf-v2-84 MMP geo ring4 (model cap 83, d4) fitting script (GPU).
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
CONFIG="models/configs/subdivide_mesh/v2_mmp/combined_tosca_mm_clrf_v2_84_mmp_geo_ring4.yaml"
python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" "$@"
