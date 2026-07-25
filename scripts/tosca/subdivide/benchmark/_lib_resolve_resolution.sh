#!/bin/bash
# _lib_resolve_resolution.sh — shared helper for tosca/subdivide/benchmark scripts.
#
# Extracts the per-shape subdivide resolution (e.g. high_res_subdivide_butterfly_3)
# from a Gaussian sources .txt file whose lines look like:
#   TrainData/TOSCA/SyntheticColmapData/<texture>_texture/<shape>/<resolution>/...
#
# Usage:
#   source "$SCRIPT_DIR/_lib_resolve_resolution.sh"
#   res=$(resolve_subdivide_resolution "<shape>" "<texture>" "<sources_txt>")
#   [ -n "$res" ] || echo "shape not in sources file"

resolve_subdivide_resolution() {
    local shape="$1" texture="$2" sources_txt="$3"
    [ -f "$sources_txt" ] || return 1
    grep -E "/${texture}_texture/${shape}/" "$sources_txt" \
        | head -n 1 \
        | sed -E "s|.*/${texture}_texture/${shape}/([^/]+)/.*|\1|"
}

# Default sources file used by all subdivide benchmark wrappers.
DEFAULT_SUBDIVIDE_SOURCES_TXT="DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_blue.txt"
