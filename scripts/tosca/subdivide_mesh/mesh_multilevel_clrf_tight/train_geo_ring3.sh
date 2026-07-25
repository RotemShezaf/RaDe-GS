#!/bin/bash
# train_geo_ring3.sh — clrf-81 TIGHT geo ring3 (cap60 d4) fitting script (GPU).
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
CONFIG="models/configs/subdivide_mesh/combined_tosca_mm_clrf_81_tight_geo_ring3.yaml"
python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" "$@"
