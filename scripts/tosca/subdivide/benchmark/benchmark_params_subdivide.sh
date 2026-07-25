#!/bin/bash
#
# benchmark_params_subdivide.sh — Run benchmark_params.sh on the
# √3-subdivided variant of a single TOSCA shape.
#
# Looks up the cached subdivided source dir under
#   $SYNTH_DATA_BASE/<texture>_texture/<shape>/<resolution>_subdivide_<N>/
# and forwards `--resolution <resolution>_subdivide_<N>` to the parent.
#
# USAGE:
#   bash scripts/tosca/subdivide/benchmark/benchmark_params_subdivide.sh [options]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT="$SCRIPT_DIR/../../benchmark/benchmark_params.sh"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$PROJECT_ROOT"
source "$SCRIPT_DIR/_lib_resolve_resolution.sh"

SHAPE="cat0"
TEXTURE="blue"
RESOLUTION="high_res"
SYNTH_DATA_BASE="TrainData/TOSCA/SyntheticColmapData"
SOURCES_TXT="$DEFAULT_SUBDIVIDE_SOURCES_TXT"
DRY_RUN=false
FORWARD_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --shape)           SHAPE="$2";           shift 2 ;;
        --texture)         TEXTURE="$2";         FORWARD_ARGS+=("--texture" "$2"); shift 2 ;;
        --resolution)      RESOLUTION="$2";      shift 2 ;;
        --synth_data_base) SYNTH_DATA_BASE="$2"; FORWARD_ARGS+=("--synth_data_base" "$2"); shift 2 ;;
        --sources_txt)     SOURCES_TXT="$2";     shift 2 ;;
        --dry_run)         DRY_RUN=true;         FORWARD_ARGS+=("--dry_run"); shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *)                 FORWARD_ARGS+=("$1"); shift   ;;
    esac
done

effective_resolution=$(resolve_subdivide_resolution "$SHAPE" "$TEXTURE" "$SOURCES_TXT")
if [ -z "$effective_resolution" ]; then
    echo "ERROR: shape '$SHAPE' (texture=$TEXTURE) not found in sources file: $SOURCES_TXT"
    exit 1
fi
echo "[subdivide] $SHAPE  resolution=$effective_resolution  (from $SOURCES_TXT)"

if [ "$DRY_RUN" = true ]; then
    echo "  (dry-run) bash $PARENT --shape $SHAPE --resolution $effective_resolution ${FORWARD_ARGS[*]}"
    exit 0
fi

exec bash "$PARENT" --shape "$SHAPE" --resolution "$effective_resolution" "${FORWARD_ARGS[@]}"
