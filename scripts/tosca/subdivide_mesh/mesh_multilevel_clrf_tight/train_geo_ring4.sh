#!/bin/bash
# train_geo_ring4.sh — clrf-81 TIGHT geo ring4 (cap80 d4) fitting script (GPU).
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
CONFIG="models/configs/subdivide_mesh/combined_tosca_mm_clrf_81_tight_geo_ring4.yaml"
python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" "$@"
