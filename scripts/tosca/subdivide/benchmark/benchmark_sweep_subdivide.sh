#!/bin/bash
#
# benchmark_sweep_subdivide.sh — Run benchmark_sweep.sh on √3-subdivided
# TOSCA datasets.
#
# For each shape, looks up the subdivided source directory
#   $SYNTH_DATA_BASE/<texture>_texture/<shape>/<resolution>_subdivide_<N>/
# (created by render_all_blue_subdivide.sh) and invokes the parent
# benchmark_sweep.sh once per shape with the correct
# `--colmap_resolutions <resolution>_subdivide_<N>`.
#
# evaluate_benchmark.py auto-detects subdivision from the model output
# path and uses the cached subdivided GT mesh, so no extra GT flag is
# required here.
#
# USAGE:
#   bash scripts/tosca/subdivide/benchmark/benchmark_sweep_subdivide.sh [options]
#
# OPTIONS (mirror benchmark_sweep.sh, with subdivide auto-resolution):
#   --shapes LIST           Comma-separated shapes (default: all 17)
#   --animals LIST          Animal groups (expanded by parent)
#   --textures LIST         Default: blue
#   --colmap_resolutions L  Default: high_res (subdivide suffix added per-shape)
#   --synth_data_base DIR   Default: TrainData/TOSCA/SyntheticColmapData
#   ...all other benchmark_sweep.sh options forwarded as-is

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT="$SCRIPT_DIR/../../benchmark/benchmark_sweep.sh"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$PROJECT_ROOT"
source "$SCRIPT_DIR/_lib_resolve_resolution.sh"

# Defaults that we need to peek at for resolution resolution.
SHAPES="cat0,cat2,centaur0,centaur1,centaur5,david0,dog0,gorilla5,gorilla8,horse0,horse10,michael0,michael2,michael16,victoria0,victoria2,wolf0"
ANIMALS=""
TEXTURES="blue"
COLMAP_RESOLUTIONS="high_res"
SYNTH_DATA_BASE="TrainData/TOSCA/SyntheticColmapData"
SOURCES_TXT="$DEFAULT_SUBDIVIDE_SOURCES_TXT"
DRY_RUN=false
FORWARD_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --shapes)             SHAPES="$2";             shift 2 ;;
        --animals)            ANIMALS="$2";            shift 2 ;;
        --textures)           TEXTURES="$2";           shift 2 ;;
        --colmap_resolutions) COLMAP_RESOLUTIONS="$2"; shift 2 ;;
        --synth_data_base)    SYNTH_DATA_BASE="$2";    FORWARD_ARGS+=("--synth_data_base" "$2"); shift 2 ;;
        --sources_txt)        SOURCES_TXT="$2";        shift 2 ;;
        --dry_run)            DRY_RUN=true;            FORWARD_ARGS+=("--dry_run"); shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *)                    FORWARD_ARGS+=("$1");    shift   ;;
    esac
done

# Expand animals → shapes (mirror parent logic loosely).
if [ -n "$ANIMALS" ]; then
    EXPANDED=""
    IFS=',' read -ra A <<< "$ANIMALS"
    for animal in "${A[@]}"; do
        for d in "TrainData/TOSCA/processed/${animal}"*; do
            [ -d "$d" ] || continue
            name="$(basename "$d")"
            EXPANDED="${EXPANDED}${EXPANDED:+,}${name}"
        done
    done
    [ -n "$EXPANDED" ] && SHAPES="$EXPANDED"
fi

IFS=',' read -ra SHAPE_ARRAY        <<< "$SHAPES"
IFS=',' read -ra TEXTURE_ARRAY      <<< "$TEXTURES"
IFS=',' read -ra RESOLUTION_ARRAY   <<< "$COLMAP_RESOLUTIONS"

PRIMARY_TEXTURE="${TEXTURE_ARRAY[0]}"

echo "============================================================"
echo "TOSCA Benchmark Sweep (subdivide) — per-shape dispatch"
echo "============================================================"
echo "  Shapes:          ${SHAPE_ARRAY[*]}"
echo "  Textures:        ${TEXTURE_ARRAY[*]}"
echo "  Base resolution: ${RESOLUTION_ARRAY[*]}"
echo "  Synth base:      $SYNTH_DATA_BASE"
echo ""

OVERALL_RC=0
for shape in "${SHAPE_ARRAY[@]}"; do
    for resolution in "${RESOLUTION_ARRAY[@]}"; do
        sub_res=$(resolve_subdivide_resolution "$shape" "$PRIMARY_TEXTURE" "$SOURCES_TXT")
        if [ -z "$sub_res" ]; then
            echo "[SKIP] $shape — not in sources file: $SOURCES_TXT"
            continue
        fi
        effective_resolution="$sub_res"
        echo "[RUN ] $shape  resolution=$effective_resolution  (from $SOURCES_TXT)"
        if [ "$DRY_RUN" = true ]; then
            echo "  (dry-run) bash $PARENT --shapes $shape --textures $TEXTURES --colmap_resolutions $effective_resolution ${FORWARD_ARGS[*]}"
        else
            bash "$PARENT" \
                --shapes "$shape" \
                --textures "$TEXTURES" \
                --colmap_resolutions "$effective_resolution" \
                "${FORWARD_ARGS[@]}" || OVERALL_RC=$?
        fi
    done
done

exit "$OVERALL_RC"
