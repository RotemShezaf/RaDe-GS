#!/bin/bash
#
# calculate_sdf_sources_txt.sh — Generic per-Gaussian SDF runner driven by a
# plain-text file listing Gaussian output directories.
#
# CONTRACT:
#   - Does NOT emit --side_override to calculate_sdf.py (caller may pass it
#     explicitly via --side_override or --extra).
#   - Does NOT default --search_mode; caller controls via --search_mode or
#     --extra.  For a dedicated Mode-C runner, use
#     scripts/sdf/calculate_sdf_sources_txt_mode_c.sh.
#
# Each non-comment, non-blank line in the txt file is treated as an absolute
# path to a Gaussian splatting output directory (e.g. .../sweep_uK/) that
# contains a point_cloud/ subdirectory.  The Colmap source path is derived
# as the parent directory of the model path.
#
# Runs:
#   python calculate_sdf.py -s <parent_of_model> -m <model_path> --eval [extra ...]
#
# USAGE:
#   bash scripts/sdf/calculate_sdf_sources_txt.sh [options]
#
# OPTIONS:
#   --sources_txt FILE        Default: DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt
#   --shapes LIST             Comma-separated shapes to keep (default: all in txt)
#   --animals LIST            Comma-separated animals to expand (e.g. cat,dog)
#   --search_mode MODE        alpha|derivative|laplacian|binary (default: unset → calculate_sdf.py default)
#   --side_override SIDE      above|below|all_cameras (default: unset → none)
#   --output_suffix SUFFIX    Passed as --output_suffix to calculate_sdf.py (default: none)
#   --max_parallel N          Parallel calculate_sdf.py jobs (default: 1 — GPU-bound)
#   --sequential              Alias for --max_parallel 1
#   --skip_existing           Skip if centers_sdf[_SUFFIX].ply already exists in latest iteration
#   --extra "ARGS"            Extra args forwarded verbatim to calculate_sdf.py
#   --dry_run                 Print commands without executing
#   --help|-h                 Show this help

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

# Load animal→index map and expand_animals() helper
source "$PROJECT_ROOT/scripts/tosca/tosca_animal_map.sh"

# ============================================================================
# Defaults
# ============================================================================
DEFAULT_SOURCES_TXT="DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"
SOURCES_TXT="$DEFAULT_SOURCES_TXT"
SHAPES_FILTER=""
ANIMALS_FILTER=""
SEARCH_MODE=""
SIDE_OVERRIDE=""
OUTPUT_SUFFIX=""
MAX_PARALLEL=1
SKIP_EXISTING=false
DRY_RUN=false
EXTRA=""

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --sources_txt)    SOURCES_TXT="$2";    shift 2 ;;
        --shapes)         SHAPES_FILTER="$2";  shift 2 ;;
        --animals)        ANIMALS_FILTER="$2"; shift 2 ;;
        --search_mode)    SEARCH_MODE="$2";    shift 2 ;;
        --side_override)  SIDE_OVERRIDE="$2";  shift 2 ;;
        --output_suffix)  OUTPUT_SUFFIX="$2";  shift 2 ;;
        --max_parallel)   MAX_PARALLEL="$2";   shift 2 ;;
        --sequential)     MAX_PARALLEL=1;      shift   ;;
        --skip_existing)  SKIP_EXISTING=true;  shift   ;;
        --dry_run)        DRY_RUN=true;        shift   ;;
        --extra)          EXTRA="$2";          shift 2 ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ============================================================================
# Validate
# ============================================================================
cd "$PROJECT_ROOT"

[[ "$SOURCES_TXT" = /* ]] || SOURCES_TXT="$PROJECT_ROOT/$SOURCES_TXT"
if [ ! -f "$SOURCES_TXT" ]; then
    echo "Error: sources_txt not found: $SOURCES_TXT" >&2
    exit 1
fi

SDF_SCRIPT="$PROJECT_ROOT/calculate_sdf.py"
if [ ! -f "$SDF_SCRIPT" ]; then
    echo "Error: calculate_sdf.py not found: $SDF_SCRIPT" >&2
    exit 1
fi

# ============================================================================
# Expand --animals to shape list
# ============================================================================
if [ -n "$ANIMALS_FILTER" ]; then
    expanded="$(expand_animals "$ANIMALS_FILTER")"
    if [ -z "$expanded" ]; then
        echo "Error: No shapes found for animals: $ANIMALS_FILTER" >&2
        exit 1
    fi
    if [ -n "$SHAPES_FILTER" ]; then
        SHAPES_FILTER="${SHAPES_FILTER},${expanded}"
    else
        SHAPES_FILTER="$expanded"
    fi
    echo "Expanded animals '$ANIMALS_FILTER' -> shapes: $expanded"
fi

# Build fast lookup set from SHAPES_FILTER
declare -A _SHAPE_ALLOWED=()
if [ -n "$SHAPES_FILTER" ]; then
    IFS=',' read -ra _sa <<< "$SHAPES_FILTER"
    for s in "${_sa[@]}"; do
        _SHAPE_ALLOWED["$s"]=1
    done
fi

# ============================================================================
# Build mode arguments (all optional — empty by default → no flag emitted)
# ============================================================================
MODE_ARGS=""
[ -n "$SEARCH_MODE" ]    && MODE_ARGS="$MODE_ARGS --search_mode $SEARCH_MODE"
[ -n "$SIDE_OVERRIDE" ]  && MODE_ARGS="$MODE_ARGS --side_override $SIDE_OVERRIDE"
[ -n "$OUTPUT_SUFFIX" ]  && MODE_ARGS="$MODE_ARGS --output_suffix $OUTPUT_SUFFIX"

# ============================================================================
# Build job list from txt file
# ============================================================================
declare -a JOB_LABELS=()
declare -a JOB_CMDS=()
declare -a JOB_LOGS=()
SKIPPED=0

while IFS= read -r line; do
    # Skip blank lines and comments
    [[ -z "$line" || "$line" == \#* ]] && continue

    model_path="$line"
    source_path="$(dirname "$model_path")"

    # Extract shape name from path: .../ncc_3d_texture/<shape>/<res>/...
    shape="$(echo "$model_path" | grep -oP '[^/]+_texture/\K[a-z]+[0-9]+(?=/)')"
    if [ -z "$shape" ]; then
        echo "  Warning: cannot extract shape from path, skipping: $model_path" >&2
        SKIPPED=$(( SKIPPED + 1 ))
        continue
    fi

    # Apply shape filter
    if [ "${#_SHAPE_ALLOWED[@]}" -gt 0 ] && [ -z "${_SHAPE_ALLOWED[$shape]+_}" ]; then
        SKIPPED=$(( SKIPPED + 1 ))
        continue
    fi

    # Validate directory exists and has point_cloud/
    if [ ! -d "$model_path" ] || [ ! -d "$model_path/point_cloud" ]; then
        echo "  Warning: output not found or missing point_cloud/: $model_path" >&2
        SKIPPED=$(( SKIPPED + 1 ))
        continue
    fi

    # Skip-existing check: look for centers_sdf[_SUFFIX].ply in latest iteration
    if [ "$SKIP_EXISTING" = true ]; then
        latest_iter=$(ls "$model_path/point_cloud" 2>/dev/null \
                      | sed -n 's/^iteration_//p' | sort -n | tail -1)
        if [ -n "$latest_iter" ]; then
            sdf_suffix="${OUTPUT_SUFFIX:+_$OUTPUT_SUFFIX}"
            sdf_ply="$model_path/point_cloud/iteration_${latest_iter}/centers_sdf${sdf_suffix}.ply"
            if [ -f "$sdf_ply" ]; then
                echo "  [skip] ${model_path#$PROJECT_ROOT/} (centers_sdf${sdf_suffix}.ply exists)"
                SKIPPED=$(( SKIPPED + 1 ))
                continue
            fi
        fi
    fi

    CMD="python $SDF_SCRIPT -s $source_path -m $model_path --eval $MODE_ARGS $EXTRA"
    LOG="$model_path/calculate_sdf.log"
    label="${model_path#$PROJECT_ROOT/}"
    JOB_LABELS+=("$label")
    JOB_CMDS+=("$CMD")
    JOB_LOGS+=("$LOG")
done < "$SOURCES_TXT"

TOTAL=${#JOB_LABELS[@]}
if [ "$TOTAL" -eq 0 ]; then
    echo "Nothing to do — all outputs skipped or filtered (skipped: $SKIPPED)."
    exit 0
fi

# ============================================================================
# Print configuration
# ============================================================================
echo "============================================================"
echo "Calculate SDF — sources-txt launcher (mode: ${SEARCH_MODE:-<default>})"
echo "============================================================"
echo "  Sources txt:   $SOURCES_TXT"
echo "  Shape filter:  ${SHAPES_FILTER:-all}"
echo "  Search mode:   ${SEARCH_MODE:-<default>}"
echo "  Side override: ${SIDE_OVERRIDE:-<none>}"
echo "  Output suffix: ${OUTPUT_SUFFIX:-<none>}"
echo "  Max parallel:  $MAX_PARALLEL"
echo "  Skip existing: $SKIP_EXISTING"
echo "  Dry run:       $DRY_RUN"
echo "  Extra:         ${EXTRA:-<none>}"
echo "  Total jobs:    $TOTAL  (skipped: $SKIPPED)"
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "============================================================"
    echo "DRY RUN — commands that would be executed:"
    echo "============================================================"
    for i in "${!JOB_LABELS[@]}"; do
        echo ""
        echo "  [$(( i + 1 ))/$TOTAL] ${JOB_LABELS[$i]}"
        echo "  ${JOB_CMDS[$i]}"
    done
    exit 0
fi

# ============================================================================
# Parallel pool helpers  (mirrors compute_geodesic_sources_txt.sh)
# ============================================================================
FAILED_OUTPUTS=()

declare -a _PIDS=()
declare -a _LABELS=()

_reap_one() {
    wait -n 2>/dev/null || true
    local new_pids=() new_labels=()
    local reaped=0
    for i in "${!_PIDS[@]}"; do
        local pid="${_PIDS[$i]}"
        if [ "$reaped" -eq 0 ] && ! kill -0 "$pid" 2>/dev/null; then
            local rc=0
            wait "$pid" 2>/dev/null || rc=$?
            local label="${_LABELS[$i]}"
            if [ "$rc" -eq 0 ]; then
                echo "  ✓ $label"
            else
                echo "  ✗ $label — FAILED (exit $rc)"
                FAILED_OUTPUTS+=("$label")
            fi
            reaped=1
        else
            new_pids+=("$pid")
            new_labels+=("${_LABELS[$i]}")
        fi
    done
    _PIDS=("${new_pids[@]+"${new_pids[@]}"}")
    _LABELS=("${new_labels[@]+"${new_labels[@]}"}")
}

_throttle() {
    while [ "${#_PIDS[@]}" -ge "$MAX_PARALLEL" ]; do
        _reap_one
    done
}

_drain() {
    while [ "${#_PIDS[@]}" -gt 0 ]; do
        _reap_one
    done
}

_cleanup() {
    for pid in "${_PIDS[@]+"${_PIDS[@]}"}"; do
        kill "$pid" 2>/dev/null || true
    done
}
trap _cleanup EXIT INT TERM

# ============================================================================
# Launch jobs
# ============================================================================
echo "Launching $TOTAL jobs (max_parallel=$MAX_PARALLEL)..."
echo ""
for i in "${!JOB_LABELS[@]}"; do
    _throttle
    echo "  → [$(( i + 1 ))/$TOTAL] ${JOB_LABELS[$i]}"
    ( ${JOB_CMDS[$i]} > "${JOB_LOGS[$i]}" 2>&1 ) &
    _PIDS+=("$!")
    _LABELS+=("${JOB_LABELS[$i]}")
done

_drain

echo ""
echo "============================================================"
echo "Done.  Jobs: $TOTAL  Skipped: $SKIPPED  Failed: ${#FAILED_OUTPUTS[@]}"
if [ "${#FAILED_OUTPUTS[@]}" -gt 0 ]; then
    echo "Failed outputs:"
    for f in "${FAILED_OUTPUTS[@]}"; do
        echo "  - $f"
    done
    exit 1
fi
