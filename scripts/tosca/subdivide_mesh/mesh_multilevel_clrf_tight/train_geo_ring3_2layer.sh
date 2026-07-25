#!/bin/bash
# train_geo_ring3_2layer.sh — clrf-81 TIGHT geo ring3 2-layer (cap46 d2) fitting script (GPU).
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
CONFIG="models/configs/subdivide_mesh/combined_tosca_mm_clrf_81_tight_geo_ring3_2layer.yaml"
python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" "$@"
