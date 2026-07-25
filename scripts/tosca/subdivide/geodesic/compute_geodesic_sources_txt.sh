#!/bin/bash
#
# compute_geodesic_sources_txt.sh — Compute geodesic distances for TOSCA
# Gaussian outputs listed in a plain-text file.
#
# Each non-comment, non-blank line in the txt file is treated as an absolute
# path to a Gaussian splatting output directory (the sweep_u* or output folder
# containing a point_cloud/ subdirectory).  The TOSCA shape name is extracted
# automatically from the path via the pattern:
#   .../ncc_3d_texture/<shape>/<resolution>/...
#
# Runs compute_gaussian_geodesic_distances_tosca.py with:
#   --gaussian_output <path>
#   --shape <shape>
#   --mesh_type gt
#   --embed_gaussians
#   --num_sources N
#   [--max_gauss_mesh_dist_for_source F]
#   [--n_jobs N_JOBS]
#
# USAGE:
#   bash scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt.sh \
#       --sources_txt DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt
#
# OPTIONS:
#   --sources_txt FILE             Path to txt file with Gaussian output paths (required)
#   --shapes LIST                  Comma-separated shapes to process (default: all in txt)
#   --animals LIST                 Comma-separated animal names to expand (e.g. cat,dog)
#   --num_sources N                FPS source vertices (default: 32)
#   --geodesic_method METHOD       'mmp' (default), 'vtp' (exact, requires manifold mesh), or 'fmm'
#   --num_parallel_outputs N       Number of outputs to run concurrently (default: 4)
#   --max_gauss_mesh_dist_for_source F
#                                  Exclude Gaussians farther than F from mesh surface
#                                  from source-selection pool (default: unset)
#   --n_jobs N                     Internal parallelism per Python process (default: auto)
#   --skip_merge                   Skip automatic merge of partials into gt_geodesic.npz
#   --dry_run                      Print commands without executing
#   --sequential                   Run jobs one at a time
#   --data_root DIR                Preprocessed TOSCA data root
#                                  (default: TrainData/TOSCA/processed)
#   --help|-h                      Show this help text

set -e

# Load animal→index map and expand_animals() helper
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../../../tosca/tosca_animal_map.sh"

# ============================================================================
# Defaults
# ============================================================================
SOURCES_TXT=""
SHAPES_FILTER=""
ANIMALS_FILTER=""
NUM_SOURCES=32
GEODESIC_METHOD="mmp"
NUM_PARALLEL_OUTPUTS=4
MAX_GAUSS_MESH_DIST=""
N_JOBS_OVERRIDE=""
DRY_RUN=false
SEQUENTIAL=false
SKIP_MERGE=false
DATA_ROOT="TrainData/TOSCA/processed"

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --sources_txt)               SOURCES_TXT="$2";               shift 2 ;;
        --shapes)                    SHAPES_FILTER="$2";              shift 2 ;;
        --animals)                   ANIMALS_FILTER="$2";             shift 2 ;;
        --num_sources)               NUM_SOURCES="$2";                shift 2 ;;
        --geodesic_method)           GEODESIC_METHOD="$2";            shift 2 ;;
        --num_parallel_outputs|--n_batches)
                                     NUM_PARALLEL_OUTPUTS="$2";       shift 2 ;;
        --max_gauss_mesh_dist_for_source)
                                     MAX_GAUSS_MESH_DIST="$2";        shift 2 ;;
        --n_jobs)                    N_JOBS_OVERRIDE="$2";            shift 2 ;;
        --dry_run)                   DRY_RUN=true;                    shift   ;;
        --sequential)                SEQUENTIAL=true;                 shift   ;;
        --skip_merge)                SKIP_MERGE=true;                 shift   ;;
        --data_root)                 DATA_ROOT="$2";                  shift 2 ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ============================================================================
# Validate
# ============================================================================
if [ -z "$SOURCES_TXT" ]; then
    echo "Error: --sources_txt is required." >&2
    exit 1
fi

PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$PROJECT_ROOT"

if [ ! -f "$SOURCES_TXT" ] && [ ! -f "$PROJECT_ROOT/$SOURCES_TXT" ]; then
    echo "Error: sources_txt not found: $SOURCES_TXT" >&2
    exit 1
fi
# Resolve relative paths
[[ "$SOURCES_TXT" = /* ]] || SOURCES_TXT="$PROJECT_ROOT/$SOURCES_TXT"

COMPUTE_SCRIPT="$PROJECT_ROOT/GenerateData/compute_gaussian_geodesic_distances_tosca.py"
if [ ! -f "$COMPUTE_SCRIPT" ]; then
    echo "Error: Python compute script not found: $COMPUTE_SCRIPT" >&2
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
    # Merge with any explicit --shapes
    if [ -n "$SHAPES_FILTER" ]; then
        SHAPES_FILTER="${SHAPES_FILTER},${expanded}"
    else
        SHAPES_FILTER="$expanded"
    fi
    echo "Expanded animals '$ANIMALS_FILTER' -> shapes: $expanded"
fi

# Build a fast lookup set from SHAPES_FILTER (comma-separated)
declare -A _SHAPE_ALLOWED=()
if [ -n "$SHAPES_FILTER" ]; then
    IFS=',' read -ra _sa <<< "$SHAPES_FILTER"
    for s in "${_sa[@]}"; do
        _SHAPE_ALLOWED["$s"]=1
    done
fi

# ============================================================================
# Parallelism configuration
# ============================================================================
MAX_PARALLEL=$(($(nproc) - 1))
[ "$MAX_PARALLEL" -lt 1 ] && MAX_PARALLEL=1

if [ -n "$N_JOBS_OVERRIDE" ]; then
    N_JOBS="$N_JOBS_OVERRIDE"
else
    N_JOBS=$(( MAX_PARALLEL / NUM_PARALLEL_OUTPUTS ))
    [ "$N_JOBS" -lt 1 ] && N_JOBS=1
fi

# ============================================================================
# Build job list from txt file
# ============================================================================
declare -a JOB_LABELS=()
declare -a JOB_CMDS=()
declare -a GAUSS_OUT_PATHS=()
SKIPPED=0

# Regex to extract shape: .../<texture_dir>/<shape>/<resolution>/...
# Works for ncc_3d_texture, blue_texture, colors_texture, etc.
SHAPE_RE='[^/]_texture/([a-z]+[0-9]+)/'

while IFS= read -r line; do
    # Skip blank lines and comments
    [[ -z "$line" || "$line" == \#* ]] && continue

    gauss_out="$line"

    # Extract shape name from path
    shape="$(echo "$gauss_out" | grep -oP '[^/]+_texture/\K[a-z]+[0-9]+(?=/)')"
    if [ -z "$shape" ]; then
        echo "  Warning: cannot extract shape from path, skipping: $gauss_out" >&2
        SKIPPED=$(( SKIPPED + 1 ))
        continue
    fi

    # Apply shape filter
    if [ "${#_SHAPE_ALLOWED[@]}" -gt 0 ] && [ -z "${_SHAPE_ALLOWED[$shape]+_}" ]; then
        SKIPPED=$(( SKIPPED + 1 ))
        continue
    fi

    # Validate directory exists and has point_cloud/
    if [ ! -d "$gauss_out" ] || [ ! -d "$gauss_out/point_cloud" ]; then
        echo "  Warning: output not found or missing point_cloud/: $gauss_out" >&2
        SKIPPED=$(( SKIPPED + 1 ))
        continue
    fi

    # Build Python command
    DIST_ARG=""
    [ -n "$MAX_GAUSS_MESH_DIST" ] && DIST_ARG="--max_gauss_mesh_dist_for_source $MAX_GAUSS_MESH_DIST"

    CMD="python $COMPUTE_SCRIPT \
        --gaussian_output $gauss_out \
        --shape $shape \
        --data_root $DATA_ROOT \
        --mesh_type gt \
        --embed_gaussians \
        --num_sources $NUM_SOURCES \
        --geodesic_method $GEODESIC_METHOD \
        --n_jobs $N_JOBS \
        $DIST_ARG"

    # Use relative path as label (strip project root prefix)
    label="${gauss_out#$PROJECT_ROOT/}"
    JOB_LABELS+=("$label")
    JOB_CMDS+=("$CMD")
    GAUSS_OUT_PATHS+=("$gauss_out")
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
echo "TOSCA Geodesic — sources-txt launcher"
echo "============================================================"
echo "  Sources txt:             $SOURCES_TXT"
echo "  Shape filter:            ${SHAPES_FILTER:-all}"
echo "  Num sources (FPS):       $NUM_SOURCES"
echo "  Geodesic method:         $GEODESIC_METHOD"
echo "  Max gauss mesh dist:     ${MAX_GAUSS_MESH_DIST:-unset (no filter)}"
echo "  Parallel outputs:        $NUM_PARALLEL_OUTPUTS"
echo "  Jobs per output:         $N_JOBS"
  echo "  Sequential:              $SEQUENTIAL"
echo "  Dry run:                 $DRY_RUN"
echo "  Total outputs:           $TOTAL  (skipped: $SKIPPED)"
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
# Parallel pool helpers  (mirrors compute_geodesic_tosca_all.sh)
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
    while [ "${#_PIDS[@]}" -ge "$NUM_PARALLEL_OUTPUTS" ]; do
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
# Dispatch
# ============================================================================
START_TIME=$(date +%s)

echo "============================================================"
echo "Dispatching $TOTAL outputs ($NUM_PARALLEL_OUTPUTS concurrent)"
echo "============================================================"
echo ""

for i in "${!JOB_LABELS[@]}"; do
    _throttle
    label="${JOB_LABELS[$i]}"
    cmd="${JOB_CMDS[$i]}"
    echo "  → [$(( i + 1 ))/$TOTAL] $label"

    if [ "$SEQUENTIAL" = true ]; then
        if eval "$cmd"; then
            echo "  ✓ $label"
        else
            echo "  ✗ $label — FAILED"
            FAILED_OUTPUTS+=("$label")
        fi
    else
        eval "$cmd" &
        _PIDS+=("$!")
        _LABELS+=("$label")
    fi
done

[ "$SEQUENTIAL" = false ] && _drain

# ============================================================================
# Merge partial results → gt_geodesic.npz
# ============================================================================
FAILED_MERGES=()

if [ "$SKIP_MERGE" = false ] && [ "$DRY_RUN" = false ]; then
    echo ""
    echo "============================================================"
    echo "Merging partial results"
    echo "============================================================"
    echo ""

    # Only merge outputs that succeeded (not in FAILED_OUTPUTS)
    declare -A _FAILED_SET=()
    for f in "${FAILED_OUTPUTS[@]+"${FAILED_OUTPUTS[@]}"}"; do
        _FAILED_SET["$f"]=1
    done

    for i in "${!GAUSS_OUT_PATHS[@]}"; do
        gauss_out="${GAUSS_OUT_PATHS[$i]}"
        label="${JOB_LABELS[$i]}"

        # Skip outputs whose compute step failed
        if [ -n "${_FAILED_SET[$label]+_}" ]; then
            echo "  ↷ skip (compute failed): $label"
            continue
        fi

        # Skip if no partials exist (shouldn't happen for successful run)
        partial_dir="$gauss_out/geodesic_distance/gt_partial"
        if [ ! -d "$partial_dir" ] || [ -z "$(ls "$partial_dir"/*.npz 2>/dev/null)" ]; then
            echo "  ↷ skip (no partials found): $label"
            continue
        fi

        # Skip if already merged
        if [ -f "$gauss_out/geodesic_distance/gt_geodesic.npz" ]; then
            echo "  ↷ skip (already merged): $label"
            continue
        fi

        echo "  → merging: $label"
        if python "$COMPUTE_SCRIPT" --gaussian_output "$gauss_out" --merge_only; then
            echo "  ✓ merged: $label"
        else
            echo "  ✗ merge FAILED: $label"
            FAILED_MERGES+=("$label")
        fi
    done
fi

# ============================================================================
# Summary
# ============================================================================
END_TIME=$(date +%s)
ELAPSED=$(( END_TIME - START_TIME ))

echo ""
echo "============================================================"
echo "Done"
echo "============================================================"
echo "  Total time:    ${ELAPSED}s ($(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s)"
echo "  Processed:     $TOTAL  (skipped: $SKIPPED)"
echo "  Failed (compute): ${#FAILED_OUTPUTS[@]}"
echo "  Failed (merge):   ${#FAILED_MERGES[@]}"

TOTAL_FAILED=$(( ${#FAILED_OUTPUTS[@]} + ${#FAILED_MERGES[@]} ))

if [ "${#FAILED_OUTPUTS[@]}" -gt 0 ]; then
    echo ""
    echo "Failed compute outputs:"
    for f in "${FAILED_OUTPUTS[@]}"; do
        echo "  - $f"
    done
fi

if [ "${#FAILED_MERGES[@]}" -gt 0 ]; then
    echo ""
    echo "Failed merges:"
    for f in "${FAILED_MERGES[@]}"; do
        echo "  - $f"
    done
fi

[ "$TOTAL_FAILED" -gt 0 ] && exit 1

echo ""
echo "All outputs complete."
