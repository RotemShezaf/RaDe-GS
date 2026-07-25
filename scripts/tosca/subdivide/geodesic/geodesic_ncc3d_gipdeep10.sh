#!/bin/bash
# Per-node launcher: gipdeep10 (76 CPUs available)
# Shapes: michael2  (2 sweeps — u14 auto-resume + u17 full run)
# CPUs capped at 64 (standard)
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/geodesic_sources_txt_tmux.sh" \
    --sources_txt DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt \
    --node gipdeep10 \
    --cpus 64 \
    --time 72:00:00 \
    --session tosca_geo_ncc3d_gipdeep10 \
    --shapes michael2 \
    --extra "--num_sources 64 --num_parallel_outputs 1" \
    "$@"
