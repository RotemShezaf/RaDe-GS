#!/bin/bash
# Build multi-level meshes for the tosca_mesh90 dataset (parallel srun).
set -eo pipefail
cd . 2>/dev/null || cd "$(git rev-parse --show-toplevel)"
bash scripts/tosca/subdivide_mesh/create_mesh_levels_all.sh --shapes_file DataSets/configs/tosca/subdivide_mesh/dataset_90/gaussian_sources/tosca_mesh90_shapes.txt "$@"
