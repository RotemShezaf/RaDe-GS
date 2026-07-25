#!/bin/bash
#
# benchmark_sweep_r11_subdivide.sh — Round-11 sweep on √3-subdivided TOSCA.
# Per-shape wrapper that looks up <res>_subdivide_<N> and invokes the
# parent benchmark_sweep_r11.sh once per shape.
#
# USAGE:
#   bash scripts/tosca/subdivide/benchmark/benchmark_sweep_r11_subdivide.sh [options]
#
# All options of benchmark_sweep_r11.sh are forwarded; --colmap_resolutions
# is overridden per-shape.

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT="$SCRIPT_DIR/../../benchmark/benchmark_sweep_r11.sh"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$PROJECT_ROOT"
source "$SCRIPT_DIR/_lib_resolve_resolution.sh"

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

if [ -n "$ANIMALS" ]; then
    EXPANDED=""
    IFS=',' read -ra A <<< "$ANIMALS"
    for animal in "${A[@]}"; do
        for d in "TrainData/TOSCA/processed/${animal}"*; do
            [ -d "$d" ] || continue
            EXPANDED="${EXPANDED}${EXPANDED:+,}$(basename "$d")"
        done
    done
    [ -n "$EXPANDED" ] && SHAPES="$EXPANDED"
fi

IFS=',' read -ra SHAPE_ARRAY      <<< "$SHAPES"
IFS=',' read -ra TEXTURE_ARRAY    <<< "$TEXTURES"
IFS=',' read -ra RESOLUTION_ARRAY <<< "$COLMAP_RESOLUTIONS"
PRIMARY_TEXTURE="${TEXTURE_ARRAY[0]}"

OVERALL_RC=0
for shape in "${SHAPE_ARRAY[@]}"; do
    for resolution in "${RESOLUTION_ARRAY[@]}"; do
        sub_res=$(resolve_subdivide_resolution "$shape" "$PRIMARY_TEXTURE" "$SOURCES_TXT")
        if [ -z "$sub_res" ]; then
            echo "[SKIP] $shape — not in sources file: $SOURCES_TXT"
            continue
        fi
        effective_resolution="$sub_res"
        echo "[RUN ] r11  $shape  resolution=$effective_resolution  (from $SOURCES_TXT)"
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
