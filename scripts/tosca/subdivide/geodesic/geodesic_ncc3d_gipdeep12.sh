#!/bin/bash
# Per-node launcher: gipdeep12 (48 CPUs available)
# Shapes: dog0  (2 sweeps — u15 auto-resume + u17 full run)
# CPUs matched to available idle on node
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/geodesic_sources_txt_tmux.sh" \
    --sources_txt DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt \
    --node gipdeep12 \
    --cpus 48 \
    --time 72:00:00 \
    --session tosca_geo_ncc3d_gipdeep12 \
    --shapes dog0 \
    --extra "--num_sources 64 --num_parallel_outputs 1" \
    "$@"
