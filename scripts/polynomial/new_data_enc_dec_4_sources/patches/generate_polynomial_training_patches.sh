#!/bin/bash
#
# Generate polynomial training patches (new_data_enc_dec_4_sources) for all surfaces.
#
# Uses the new_data_enc_dec_4_sources configs which include:
#   - Encoder-decoder architecture (SplitEmbeddingEncoderDecoderTransformer)
#   - normalize_all_neighbors: true
#   - add_reverse_ring1_neighbors: false
#   - source_threshold: 0.08, gaussian_threshold: 0.08
#   - n_neighbors=10 (non-adaptive), ring_size_mapping ring3=72
#
# Dataset configs used:
#   DataSets/configs/polynomial/new_data_enc_dec_4_sources/paraboloid_all.yaml
#   DataSets/configs/polynomial/new_data_enc_dec_4_sources/saddle_all.yaml
#   DataSets/configs/polynomial/new_data_enc_dec_4_sources/hyperbolic_paraboloid_all.yaml
#
# USAGE:
#   ./scripts/polynomial/new_data_enc_dec_4_sources/patches/generate_polynomial_training_patches.sh [options]
#
# OPTIONS:
#   --surfaces LIST       Comma-separated surfaces (default: all three)
#   --num_iterations N    Number of training iterations per surface (default: from config)
#   --num_sources N       Override geodesic sources per iteration (default: from config)
#   --num_train_points N  Training points per iteration (default: from config)
#   --seed N              Random seed (default: from config)
#   --num_output_workers N Parallel workers per surface for KNN (default: 5)
#   --dry_run             Print commands without executing
#   --sequential          Run surfaces one at a time (default: parallel)
#
# EXAMPLES:
#   # Generate all polynomial datasets (parallel)
#   ./scripts/polynomial/new_data_enc_dec_4_sources/patches/generate_polynomial_training_patches.sh
#
#   # Dry run
#   ./scripts/polynomial/new_data_enc_dec_4_sources/patches/generate_polynomial_training_patches.sh --dry_run

set -e

# ============================================================================
# Default values
# ============================================================================
SURFACES="Paraboloid,Saddle,HyperbolicParaboloid"
NUM_ITERATIONS=""
NUM_SOURCES=""
NUM_TRAIN_POINTS=""
SEED=""
NUM_OUTPUT_WORKERS=""
DRY_RUN=false
SEQUENTIAL=false

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --surfaces)            SURFACES="$2";            shift 2 ;;
        --num_iterations)      NUM_ITERATIONS="$2";       shift 2 ;;
        --num_sources)         NUM_SOURCES="$2";          shift 2 ;;
        --num_train_points)    NUM_TRAIN_POINTS="$2";     shift 2 ;;
        --seed)                SEED="$2";                 shift 2 ;;
        --num_output_workers)  NUM_OUTPUT_WORKERS="$2";   shift 2 ;;
        --dry_run)             DRY_RUN=true;              shift   ;;
        --sequential)          SEQUENTIAL=true;           shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ============================================================================
# Resolve paths
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
CONFIG_DIR="$SCRIPT_DIR/DataSets/configs/polynomial/new_data_enc_dec_4_sources"

# ============================================================================
# Map surface names to config files
# ============================================================================
declare -A SURFACE_CONFIG
SURFACE_CONFIG["Paraboloid"]="$CONFIG_DIR/paraboloid_all.yaml"
SURFACE_CONFIG["Saddle"]="$CONFIG_DIR/saddle_all.yaml"
SURFACE_CONFIG["HyperbolicParaboloid"]="$CONFIG_DIR/hyperbolic_paraboloid_all.yaml"

# ============================================================================
# Build override arguments
# ============================================================================
OVERRIDE_ARGS=""
[ -n "$NUM_ITERATIONS" ]     && OVERRIDE_ARGS="$OVERRIDE_ARGS --num_iterations $NUM_ITERATIONS"
[ -n "$NUM_SOURCES" ]        && OVERRIDE_ARGS="$OVERRIDE_ARGS --num_sources $NUM_SOURCES"
[ -n "$NUM_TRAIN_POINTS" ]   && OVERRIDE_ARGS="$OVERRIDE_ARGS --num_train_points $NUM_TRAIN_POINTS"
[ -n "$SEED" ]               && OVERRIDE_ARGS="$OVERRIDE_ARGS --seed $SEED"
[ -n "$NUM_OUTPUT_WORKERS" ] && OVERRIDE_ARGS="$OVERRIDE_ARGS --num_output_workers $NUM_OUTPUT_WORKERS"

# ============================================================================
# Generate patches
# ============================================================================
echo "============================================================"
echo "Generate Polynomial Patches (new_data_enc_dec_4_sources)"
echo "============================================================"
echo "  Surfaces:  $SURFACES"
echo "  Overrides: ${OVERRIDE_ARGS:-<none>}"
echo ""

IFS=',' read -ra SURFACE_LIST <<< "$SURFACES"
PIDS=()

for surface in "${SURFACE_LIST[@]}"; do
    config="${SURFACE_CONFIG[$surface]}"
    if [ -z "$config" ]; then
        echo "ERROR: Unknown surface '$surface'"
        exit 1
    fi

    CMD="cd $SCRIPT_DIR && python DataSets/create_gaussian_training_patches.py --config $config $OVERRIDE_ARGS"

    echo "[$surface] Config: $config"
    echo "[$surface] Command: $CMD"
    echo ""

    if [ "$DRY_RUN" = true ]; then
        continue
    fi

    if [ "$SEQUENTIAL" = true ]; then
        eval "$CMD"
    else
        eval "$CMD" &
        PIDS+=($!)
    fi
done

if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] – nothing executed."
    exit 0
fi

# Wait for parallel jobs
if [ "$SEQUENTIAL" = false ]; then
    echo "Waiting for all surfaces to finish..."
    FAILED=0
    for pid in "${PIDS[@]}"; do
        if ! wait "$pid"; then
            FAILED=$((FAILED + 1))
        fi
    done
    if [ "$FAILED" -gt 0 ]; then
        echo "WARNING: $FAILED surface(s) failed."
        exit 1
    fi
fi

echo ""
echo "All polynomial patches (new_data_enc_dec_4_sources) generated successfully."
