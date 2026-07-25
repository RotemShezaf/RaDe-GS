#!/bin/bash
# Compute geodesic GT for tosca_mesh90 (64 sources, 32 current).
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
bash scripts/tosca/subdivide_mesh/compute_mesh_geodesic_all.sh --shapes_file DataSets/configs/tosca/subdivide_mesh/dataset_90/gaussian_sources/tosca_mesh90_shapes.txt --num_sources 64 --current_sources 32 "$@"
