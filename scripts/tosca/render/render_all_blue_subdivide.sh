#!/bin/bash
#
# Render synthetic COLMAP datasets for ALL TOSCA shapes with √3 subdivision
# of the GT mesh. Generates output dirs of the form
#   TrainData/TOSCA/SyntheticColmapData/blue_texture/<shape>/high_res_subdivide_<N>/decoupled_appearance/
#
# Each shape is √3-subdivided enough times to exceed --target_vertex_count
# vertices (default 700,000), then downsampled back to the original colmap-res
# vertex count for the COLMAP mesh used during rendering. The full subdivided
# mesh is cached as the GT under TrainData/TOSCA/processed/<shape>/.
#
# Thin wrapper around render_all_blue.sh.
#
# USAGE:
#   bash scripts/tosca/render/render_all_blue_subdivide.sh [options]
#
# OPTIONS (forwarded to render_all_blue.sh):
#   --shapes LIST             Comma-separated shapes (e.g. cat0,cat2)
#   --animals LIST            Animal names without index (e.g. cat,dog)
#   --all                     Render all shapes (filtered to high_res available)
#   --max_parallel N          Parallel rendering jobs
#   --num_views N             Camera views (default: from render_all_blue.sh)
#   --target_vertex_count N   GT subdivision target (default: 700000)
#   --dry_run                 Print commands without executing
#
# EXAMPLES:
#   bash scripts/tosca/render/render_all_blue_subdivide.sh --all --dry_run
#   bash scripts/tosca/render/render_all_blue_subdivide.sh --shapes cat0,cat2

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TARGET_VERTEX_COUNT=2,000,000
FORWARD_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --target_vertex_count)
            TARGET_VERTEX_COUNT="$2"
            shift 2
            ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *)
            FORWARD_ARGS+=("$1")
            shift
            ;;
    esac
done

# Pipe target_vertex_count through render_all_tosca.sh (added flag).
exec bash "$SCRIPT_DIR/render_all_blue.sh" "${FORWARD_ARGS[@]}" \
    --target_vertex_count "$TARGET_VERTEX_COUNT"
