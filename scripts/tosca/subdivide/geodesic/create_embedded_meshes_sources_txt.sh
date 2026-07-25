#!/bin/bash
#
# create_embedded_meshes_sources_txt.sh — Build & save embedded meshes for
# TOSCA Gaussian outputs listed in a plain-text file.
#
# Runs compute_gaussian_geodesic_distances_tosca.py with --mesh_only for each
# output, creating (or reloading) the embedded mesh cache at:
#   <gaussian_output>/geodesic_distance/embedded_mesh/
#
# After all jobs finish a validation pass reads each mesh_statistics.json and
# checks that n_holes == n_holes_gt, n_non_manifold_edges == 0, and
# n_connected_components == n_connected_components_gt (allows multi-component
# meshes such as gorilla with 38 components / 32 holes by design).
#
# USAGE:
#   bash scripts/tosca/subdivide/geodesic/create_embedded_meshes_sources_txt.sh \
#       --sources_txt DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt
#
# OPTIONS:
#   --sources_txt FILE             Path to txt file with Gaussian output paths (required)
#   --shapes LIST                  Comma-separated shapes to process (default: all in txt)
#   --animals LIST                 Comma-separated animal names to expand (e.g. cat,dog)
#   --num_parallel_outputs N       Number of outputs to run concurrently (default: 4)
#   --force                        Rebuild mesh even if cache already exists (--force_mesh)
#   --skip_existing                Skip outputs that already have a cached mesh (default: true)
#   --dry_run                      Print commands without executing
#   --sequential                   Run jobs one at a time
#   --data_root DIR                Preprocessed TOSCA data root
#                                  (default: TrainData/TOSCA/processed)
#   --optimize_mesh                Run CGAL/pymeshlab isotropic remeshing on the
#                                  subdivided GT mesh before embedding (removes
#                                  near-degenerate sliver triangles that hang MMP).
#                                  Cache lives next to the source mesh under
#                                  ``*_subdivide_*_remeshed_te<edge>_h<hausdorff>.ply``.
#                                  A serialized pre-pass builds one cache entry per
#                                  unique (shape, subdivide_steps) before parallel
#                                  dispatch starts (race-free).
#   --optimize_target_edge LEN     Target edge length for remeshing
#                                  (default: auto = 0.85 * input mesh mean edge length).
#   --optimize_max_hausdorff DIST  Hausdorff bound (default: auto = 2%% of target edge).
#   --force_optimize_mesh          Force rebuild of the remesh cache even if present.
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
NUM_PARALLEL_OUTPUTS=4
FORCE=false
DRY_RUN=false
SEQUENTIAL=false
DATA_ROOT="TrainData/TOSCA/processed"
OPTIMIZE_MESH=false
OPTIMIZE_TARGET_EDGE=""
OPTIMIZE_MAX_HAUSDORFF=""
FORCE_OPTIMIZE_MESH=false

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --sources_txt)               SOURCES_TXT="$2";               shift 2 ;;
        --shapes)                    SHAPES_FILTER="$2";              shift 2 ;;
        --animals)                   ANIMALS_FILTER="$2";             shift 2 ;;
        --num_parallel_outputs|--n_batches)
                                     NUM_PARALLEL_OUTPUTS="$2";       shift 2 ;;
        --force)                     FORCE=true;                      shift   ;;
        --dry_run)                   DRY_RUN=true;                    shift   ;;
        --sequential)                SEQUENTIAL=true;                 shift   ;;
        --data_root)                 DATA_ROOT="$2";                  shift 2 ;;
        --optimize_mesh)             OPTIMIZE_MESH=true;              shift   ;;
        --optimize_target_edge)      OPTIMIZE_TARGET_EDGE="$2";       shift 2 ;;
        --optimize_max_hausdorff)    OPTIMIZE_MAX_HAUSDORFF="$2";     shift 2 ;;
        --force_optimize_mesh)       FORCE_OPTIMIZE_MESH=true;        shift   ;;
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

PYTHON="/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python"
if [ ! -f "$PYTHON" ]; then
    PYTHON="$PROJECT_ROOT/.venv/bin/python"
fi
if [ ! -f "$PYTHON" ]; then
    PYTHON="$(which python3)"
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

# Build a fast lookup set from SHAPES_FILTER (comma-separated)
declare -A _SHAPE_ALLOWED=()
if [ -n "$SHAPES_FILTER" ]; then
    IFS=',' read -ra _sa <<< "$SHAPES_FILTER"
    for s in "${_sa[@]}"; do
        _SHAPE_ALLOWED["$s"]=1
    done
fi

# ============================================================================
# Build job list from txt file
# ============================================================================
declare -a JOB_LABELS=()
declare -a JOB_CMDS=()
declare -a GAUSS_OUT_PATHS=()
SKIPPED=0
SKIPPED_CACHED=0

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

    # Skip if cache already exists and --force not set
    cache_npz="$gauss_out/geodesic_distance/embedded_mesh/geodesic_mesh_data.npz"
    if [ -f "$cache_npz" ] && [ "$FORCE" = false ]; then
        SKIPPED_CACHED=$(( SKIPPED_CACHED + 1 ))
        continue
    fi

    # Build Python command
    FORCE_ARG=""
    [ "$FORCE" = true ] && FORCE_ARG="--force_mesh"

    OPTIMIZE_ARGS=""
    if [ "$OPTIMIZE_MESH" = true ]; then
        OPTIMIZE_ARGS="--optimize_mesh"
        [ -n "$OPTIMIZE_TARGET_EDGE" ]    && OPTIMIZE_ARGS="$OPTIMIZE_ARGS --optimize_target_edge_length $OPTIMIZE_TARGET_EDGE"
        [ -n "$OPTIMIZE_MAX_HAUSDORFF" ]  && OPTIMIZE_ARGS="$OPTIMIZE_ARGS --optimize_max_hausdorff $OPTIMIZE_MAX_HAUSDORFF"
        [ "$FORCE_OPTIMIZE_MESH" = true ] && OPTIMIZE_ARGS="$OPTIMIZE_ARGS --force_optimize_mesh"
    fi

    CMD="$PYTHON $COMPUTE_SCRIPT \
        --gaussian_output $gauss_out \
        --shape $shape \
        --data_root $DATA_ROOT \
        --mesh_type gt \
        --embed_gaussians \
        --mesh_only \
        $FORCE_ARG $OPTIMIZE_ARGS"

    # Use relative path as label (strip project root prefix)
    label="${gauss_out#$PROJECT_ROOT/}"
    JOB_LABELS+=("$label")
    JOB_CMDS+=("$CMD")
    GAUSS_OUT_PATHS+=("$gauss_out")
done < "$SOURCES_TXT"

TOTAL=${#JOB_LABELS[@]}

if [ "$TOTAL" -eq 0 ]; then
    echo "Nothing to do — all outputs skipped or already cached."
    echo "  Skipped (filter/missing): $SKIPPED"
    echo "  Skipped (cache exists):   $SKIPPED_CACHED"
    echo "  Use --force to rebuild existing caches."
    exit 0
fi

# ============================================================================
# Print configuration
# ============================================================================
echo "============================================================"
echo "TOSCA Embedded Mesh Builder — sources-txt launcher"
echo "============================================================"
echo "  Sources txt:             $SOURCES_TXT"
echo "  Shape filter:            ${SHAPES_FILTER:-all}"
echo "  Parallel outputs:        $NUM_PARALLEL_OUTPUTS"
echo "  Force rebuild:           $FORCE"
echo "  Sequential:              $SEQUENTIAL"
echo "  Dry run:                 $DRY_RUN"
echo "  Optimize mesh:           $OPTIMIZE_MESH"
if [ "$OPTIMIZE_MESH" = true ]; then
    echo "  Optimize target edge:    ${OPTIMIZE_TARGET_EDGE:-auto (0.85 * mean_edge)}"
    echo "  Optimize max hausdorff:  ${OPTIMIZE_MAX_HAUSDORFF:-auto (2% of target edge)}"
    echo "  Force optimize:          $FORCE_OPTIMIZE_MESH"
fi
echo "  Total to build:          $TOTAL"
echo "  Skipped (filter/miss):   $SKIPPED"
echo "  Skipped (cached):        $SKIPPED_CACHED"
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
# Serialized remesh pre-pass (race-free).  When --optimize_mesh is set, build
# one cached *_remeshed_*.ply per unique (shape, subdivide_steps, butterfly)
# tuple before any parallel embedded-mesh dispatch.  Otherwise multiple sweeps
# of the same shape would race on the same cache file.
# ============================================================================
if [ "$OPTIMIZE_MESH" = true ]; then
    echo "============================================================"
    echo "Remesh pre-pass (serialized, one entry per unique shape/steps)"
    echo "============================================================"
    PREPASS_ARGS=(--sources_txt "$SOURCES_TXT" --data_root "$DATA_ROOT")
    [ -n "$OPTIMIZE_TARGET_EDGE" ]   && PREPASS_ARGS+=(--target_edge_length "$OPTIMIZE_TARGET_EDGE")
    [ -n "$OPTIMIZE_MAX_HAUSDORFF" ] && PREPASS_ARGS+=(--max_hausdorff      "$OPTIMIZE_MAX_HAUSDORFF")
    [ "$FORCE_OPTIMIZE_MESH" = true ] && PREPASS_ARGS+=(--force)
    if ! $PYTHON "$PROJECT_ROOT/GenerateData/tools/prepare_remeshed_cache.py" "${PREPASS_ARGS[@]}"; then
        echo "ERROR: remesh pre-pass failed; aborting before parallel dispatch." >&2
        exit 1
    fi
    echo ""
fi

# ============================================================================
# Parallel dispatch — batch-based (race-condition-free for bash 5.1)
# ============================================================================
FAILED_OUTPUTS=()
START_TIME=$(date +%s)

echo "============================================================"
echo "Dispatching $TOTAL outputs ($NUM_PARALLEL_OUTPUTS concurrent)"
echo "============================================================"
echo ""

_cleanup_pids=()
_cleanup() {
    for pid in "${_cleanup_pids[@]+"${_cleanup_pids[@]}"}"; do
        kill "$pid" 2>/dev/null || true
    done
}
trap _cleanup EXIT INT TERM

i=0
while [ "$i" -lt "$TOTAL" ]; do
    # Fill a batch up to NUM_PARALLEL_OUTPUTS
    batch_pids=()
    batch_labels=()
    batch_end=$(( i + NUM_PARALLEL_OUTPUTS ))
    [ "$batch_end" -gt "$TOTAL" ] && batch_end=$TOTAL

    for (( j=i; j<batch_end; j++ )); do
        label="${JOB_LABELS[$j]}"
        cmd="${JOB_CMDS[$j]}"
        echo "  → [$(( j + 1 ))/$TOTAL] $label"
        if [ "$SEQUENTIAL" = true ]; then
            if eval "$cmd"; then
                echo "  ✓ $label"
            else
                echo "  ✗ $label — FAILED"
                FAILED_OUTPUTS+=("$label")
            fi
        else
            eval "$cmd" &
            pid=$!
            batch_pids+=("$pid")
            batch_labels+=("$label")
            _cleanup_pids+=("$pid")
        fi
    done

    # Wait for all jobs in this batch
    if [ "$SEQUENTIAL" = false ]; then
        for k in "${!batch_pids[@]}"; do
            pid="${batch_pids[$k]}"
            label="${batch_labels[$k]}"
            rc=0
            wait "$pid" || rc=$?
            if [ "$rc" -eq 0 ]; then
                echo "  ✓ $label"
            else
                echo "  ✗ $label — FAILED (exit $rc)"
                FAILED_OUTPUTS+=("$label")
            fi
        done
    fi

    i=$batch_end
done

# ============================================================================
# Post-run validation
# ============================================================================
echo ""
echo "============================================================"
echo "Validating mesh statistics"
echo "============================================================"
echo ""

PASS_COUNT=0
FAIL_COUNT=0
MISSING_COUNT=0

# Python one-liner to extract topology fields from JSON
_read_json() {
    local json_path="$1"
    local field="$2"
    $PYTHON -c "
import json, sys
d = json.load(open('$json_path'))
keys = '$field'.split('.')
v = d
for k in keys:
    v = v[k]
print(v)
" 2>/dev/null
}

declare -a FAILED_VALIDATION=()

for i in "${!GAUSS_OUT_PATHS[@]}"; do
    gauss_out="${GAUSS_OUT_PATHS[$i]}"
    label="${JOB_LABELS[$i]}"
    stats_json="$gauss_out/geodesic_distance/embedded_mesh/mesh_statistics.json"

    if [ ! -f "$stats_json" ]; then
        echo "  MISSING  $label  (no mesh_statistics.json)"
        MISSING_COUNT=$(( MISSING_COUNT + 1 ))
        continue
    fi

    n_holes="$(_read_json "$stats_json" "topology.n_holes")"
    n_nm="$(_read_json "$stats_json" "topology.n_non_manifold_edges")"
    n_cc="$(_read_json "$stats_json" "topology.n_connected_components")"
    n_holes_gt="$(_read_json "$stats_json" "topology.n_holes_gt")"
    n_cc_gt="$(_read_json "$stats_json" "topology.n_connected_components_gt")"

    # Use GT topology for comparison; fall back to strict 0/1 if GT not present
    if [ "$n_holes_gt" = "null" ] || [ -z "$n_holes_gt" ]; then n_holes_gt="0"; fi
    if [ "$n_cc_gt" = "null" ] || [ -z "$n_cc_gt" ]; then n_cc_gt="1"; fi

    issues=""
    [ "$n_holes" != "$n_holes_gt" ] && issues="${issues} holes=${n_holes}(GT=${n_holes_gt})"
    [ "$n_nm"    != "0" ]           && issues="${issues} non_manifold=${n_nm}"
    [ "$n_cc"    != "$n_cc_gt" ]    && issues="${issues} components=${n_cc}(GT=${n_cc_gt})"

    if [ -z "$issues" ]; then
        echo "  PASS     $label"
        PASS_COUNT=$(( PASS_COUNT + 1 ))
    else
        echo "  FAIL     $label  [$issues ]"
        FAIL_COUNT=$(( FAIL_COUNT + 1 ))
        FAILED_VALIDATION+=("$label [$issues ]")
    fi
done

# ============================================================================
# Summary
# ============================================================================
END_TIME=$(date +%s)
ELAPSED=$(( END_TIME - START_TIME ))

echo ""
echo "============================================================"
echo "Done"
echo "============================================================"
echo "  Total time:              ${ELAPSED}s ($(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s)"
echo "  Built:                   $TOTAL  (skipped: $(( SKIPPED + SKIPPED_CACHED )))"
echo "  Failed (build):          ${#FAILED_OUTPUTS[@]}"
echo "  Validation PASS:         $PASS_COUNT"
echo "  Validation FAIL:         $FAIL_COUNT"
echo "  Validation MISSING:      $MISSING_COUNT"

if [ "${#FAILED_OUTPUTS[@]}" -gt 0 ]; then
    echo ""
    echo "Failed builds:"
    for f in "${FAILED_OUTPUTS[@]}"; do
        echo "  - $f"
    done
fi

if [ "${#FAILED_VALIDATION[@]}" -gt 0 ]; then
    echo ""
    echo "Failed validation:"
    for f in "${FAILED_VALIDATION[@]}"; do
        echo "  - $f"
    done
fi

TOTAL_FAILED=$(( ${#FAILED_OUTPUTS[@]} + FAIL_COUNT + MISSING_COUNT ))
[ "$TOTAL_FAILED" -gt 0 ] && exit 1

echo ""
echo "All outputs built and validated successfully."
