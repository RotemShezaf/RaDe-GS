#!/bin/bash
# Per-node launcher: gipdeep13 (64 CPUs available)
# Shapes: michael0  (2 sweeps — full run)
# CPUs matched to available idle on node
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/geodesic_sources_txt_tmux.sh" \
    --sources_txt DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt \
    --node gipdeep13 \
    --cpus 64 \
    --time 72:00:00 \
    --session tosca_geo_ncc3d_gipdeep13 \
    --shapes michael0 \
    --extra "--num_sources 64 --num_parallel_outputs 1" \
    "$@"
