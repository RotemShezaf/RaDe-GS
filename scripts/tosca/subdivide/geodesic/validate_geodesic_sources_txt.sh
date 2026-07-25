#!/bin/bash
#
# validate_geodesic_sources_txt.sh — Validate geodesic distances for TOSCA
# Gaussian outputs listed in a plain-text file.
#
# Each non-comment, non-blank line in the txt file is treated as an absolute
# path to a Gaussian splatting output directory.  For each path the script
# checks that geodesic_distance/gt_geodesic.npz exists and then runs
# GenerateData/verify_geodesic_distances.py to validate its contents.
#
# USAGE:
#   bash scripts/tosca/subdivide/geodesic/validate_geodesic_sources_txt.sh \
#       --sources_txt DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt
#
# OPTIONS:
#   --sources_txt FILE             Path to txt file with Gaussian output paths (required)
#   --shapes LIST                  Comma-separated shapes to process (default: all in txt)
#   --animals LIST                 Comma-separated animal names to expand (e.g. cat,dog)
#   --num_parallel_outputs N       Number of outputs to validate concurrently (default: 8)
#   --verbose                      Pass --verbose to verify_geodesic_distances.py
#   --dry_run                      Print commands without executing
#   --sequential                   Run validations one at a time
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
NUM_PARALLEL_OUTPUTS=8
VERBOSE=""
DRY_RUN=false
SEQUENTIAL=false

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
        --verbose)                   VERBOSE="--verbose";             shift   ;;
        --dry_run)                   DRY_RUN=true;                    shift   ;;
        --sequential)                SEQUENTIAL=true;                 shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ============================================================================
# Validate inputs
# ============================================================================
if [ -z "$SOURCES_TXT" ]; then
    echo "Error: --sources_txt is required." >&2
    exit 1
fi

PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
cd "$PROJECT_ROOT"

[[ "$SOURCES_TXT" = /* ]] || SOURCES_TXT="$PROJECT_ROOT/$SOURCES_TXT"

if [ ! -f "$SOURCES_TXT" ]; then
    echo "Error: sources_txt not found: $SOURCES_TXT" >&2
    exit 1
fi

VERIFY_SCRIPT="$PROJECT_ROOT/GenerateData/verify_geodesic_distances.py"
if [ ! -f "$VERIFY_SCRIPT" ]; then
    echo "Error: verify script not found: $VERIFY_SCRIPT" >&2
    exit 1
fi

# ============================================================================
# Expand --animals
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

declare -A _SHAPE_ALLOWED=()
if [ -n "$SHAPES_FILTER" ]; then
    IFS=',' read -ra _sa <<< "$SHAPES_FILTER"
    for s in "${_sa[@]}"; do _SHAPE_ALLOWED["$s"]=1; done
fi

# ============================================================================
# Build job list
# ============================================================================
declare -a JOB_LABELS=()
declare -a JOB_CMDS=()
SKIPPED=0

while IFS= read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue

    gauss_out="$line"

    # Extract shape name from path (e.g. ncc_3d_texture/cat0/)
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

    GT="$gauss_out/geodesic_distance/gt_geodesic.npz"
    if [ ! -f "$GT" ]; then
        echo "  SKIP  $shape  — no gt_geodesic.npz: $gauss_out"
        SKIPPED=$(( SKIPPED + 1 ))
        continue
    fi

    CMD="PYTHONPATH=$PROJECT_ROOT python $VERIFY_SCRIPT --gaussian_output $gauss_out $VERBOSE"
    label="${gauss_out#$PROJECT_ROOT/}"
    JOB_LABELS+=("$label")
    JOB_CMDS+=("$CMD")
done < "$SOURCES_TXT"

TOTAL=${#JOB_LABELS[@]}

if [ "$TOTAL" -eq 0 ]; then
    echo "Nothing to validate — all outputs skipped or missing gt_geodesic.npz (skipped: $SKIPPED)."
    exit 0
fi

# ============================================================================
# Print configuration
# ============================================================================
echo "============================================================"
echo "TOSCA Geodesic Validation — sources-txt"
echo "============================================================"
echo "  Sources txt:         $SOURCES_TXT"
echo "  Shape filter:        ${SHAPES_FILTER:-all}"
echo "  Parallel outputs:    $NUM_PARALLEL_OUTPUTS"
echo "  Verbose:             ${VERBOSE:-no}"
echo "  Sequential:          $SEQUENTIAL"
echo "  Dry run:             $DRY_RUN"
echo "  Total to validate:   $TOTAL  (skipped: $SKIPPED)"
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
# Parallel pool
# ============================================================================
PASSED=0
FAILED=0
declare -a FAIL_LIST=()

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
                PASSED=$(( PASSED + 1 ))
            else
                echo "  ✗ $label — FAILED (exit $rc)"
                FAILED=$(( FAILED + 1 ))
                FAIL_LIST+=("$label")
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
            PASSED=$(( PASSED + 1 ))
        else
            echo "  ✗ $label — FAILED"
            FAILED=$(( FAILED + 1 ))
            FAIL_LIST+=("$label")
        fi
    else
        eval "$cmd" &
        _PIDS+=("$!")
        _LABELS+=("$label")
    fi
done

[ "$SEQUENTIAL" = false ] && _drain

# ============================================================================
# Summary
# ============================================================================
END_TIME=$(date +%s)
ELAPSED=$(( END_TIME - START_TIME ))

echo ""
echo "============================================================"
echo "  VALIDATION SUMMARY"
echo "============================================================"
echo "  Total time:   ${ELAPSED}s ($(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s)"
echo "  Validated:    $TOTAL  (skipped: $SKIPPED)"
echo "  Passed:       $PASSED"
echo "  Failed:       $FAILED"

if [ "${#FAIL_LIST[@]}" -gt 0 ]; then
    echo ""
    echo "  Failed outputs:"
    for f in "${FAIL_LIST[@]}"; do
        echo "    - $f"
    done
    echo "============================================================"
    exit 1
fi

echo "============================================================"
echo ""
echo "All validations passed."
