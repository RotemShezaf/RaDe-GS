#!/bin/bash
#
# Generate training patches (new_dataset_1_source) for all polynomial surfaces
#
# Uses the new_dataset_1_source configs which include:
#   - num_sources=1 (single geodesic source)
#   - No FPS downsampling
#   - normalize_per_patch=false
#   - disable_outlier_filtering: true

set -e

SURFACES="Paraboloid,Saddle,HyperbolicParaboloid"
NUM_ITERATIONS=""
NUM_SOURCES=""
NUM_TRAIN_POINTS=""
SEED=""
NUM_OUTPUT_WORKERS=""
DRY_RUN=false
SEQUENTIAL=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --surfaces)           SURFACES="$2";           shift 2 ;;
        --num_iterations)     NUM_ITERATIONS="$2";     shift 2 ;;
        --num_sources)        NUM_SOURCES="$2";        shift 2 ;;
        --num_train_points)   NUM_TRAIN_POINTS="$2";   shift 2 ;;
        --seed)               SEED="$2";               shift 2 ;;
        --num_output_workers) NUM_OUTPUT_WORKERS="$2"; shift 2 ;;
        --dry_run)            DRY_RUN=true;            shift   ;;
        --sequential)         SEQUENTIAL=true;         shift   ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo "Generate training patches (new_dataset_1_source) for polynomial surfaces."
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$SCRIPT_DIR"

CONFIG_DIR="DataSets/configs/polynomial/new_dataset_1_source"
GENERATE_SCRIPT="DataSets/create_gaussian_training_patches.py"

export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
echo "  PYTHONPATH:    $PYTHONPATH"
echo "  Working dir:   $(pwd)"

if [ ! -f "$GENERATE_SCRIPT" ]; then
    echo "Error: Generation script not found: $GENERATE_SCRIPT"
    exit 1
fi

declare -A SURFACE_CONFIGS
SURFACE_CONFIGS["Paraboloid"]="$CONFIG_DIR/paraboloid_all.yaml"
SURFACE_CONFIGS["Saddle"]="$CONFIG_DIR/saddle_all.yaml"
SURFACE_CONFIGS["HyperbolicParaboloid"]="$CONFIG_DIR/hyperbolic_paraboloid_all.yaml"

IFS=',' read -ra SURFACE_ARRAY <<< "$SURFACES"

OVERRIDES=""
[ -n "$NUM_ITERATIONS" ]     && OVERRIDES="$OVERRIDES --num_iterations $NUM_ITERATIONS"
[ -n "$NUM_SOURCES" ]        && OVERRIDES="$OVERRIDES --num_sources $NUM_SOURCES"
[ -n "$NUM_TRAIN_POINTS" ]   && OVERRIDES="$OVERRIDES --num_train_points $NUM_TRAIN_POINTS"
[ -n "$SEED" ]               && OVERRIDES="$OVERRIDES --seed $SEED"
[ -n "$NUM_OUTPUT_WORKERS" ] && OVERRIDES="$OVERRIDES --num_output_workers $NUM_OUTPUT_WORKERS"

echo "============================================================"
echo "Generate Polynomial Training Patches (new_dataset_1_source)"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  Surfaces:    ${SURFACE_ARRAY[*]}"
echo "  Config dir:  $CONFIG_DIR"
echo "  Sequential:  $SEQUENTIAL"
echo "  Dry run:     $DRY_RUN"
if [ -n "$OVERRIDES" ]; then
    echo "  Overrides:  $OVERRIDES"
fi
echo ""

START_TIME=$(date +%s)
PIDS=()
FAILED=()

for surface in "${SURFACE_ARRAY[@]}"; do
    config_file="${SURFACE_CONFIGS[$surface]}"

    if [ -z "$config_file" ]; then
        echo "Error: Unknown surface '$surface'. Valid: Paraboloid, Saddle, HyperbolicParaboloid"
        FAILED+=("$surface (unknown)")
        continue
    fi

    if [ ! -f "$config_file" ]; then
        echo "Error: Config file not found: $config_file"
        FAILED+=("$surface (config missing)")
        continue
    fi

    echo "------------------------------------------------------------"
    echo "Processing: $surface"
    echo "  Config: $config_file"
    echo "------------------------------------------------------------"

    CMD="python $GENERATE_SCRIPT --config $config_file $OVERRIDES"

    if [ "$DRY_RUN" = true ]; then
        echo "  [DRY RUN] $CMD"
    elif [ "$SEQUENTIAL" = true ]; then
        echo "  Running sequentially..."
        if ! $CMD; then
            echo "  Warning: $surface generation failed"
            FAILED+=("$surface")
        fi
    else
        echo "  Running in background..."
        $CMD &
        PIDS+=("$!:$surface")
    fi

    echo ""
done

if [ "$DRY_RUN" = false ] && [ "$SEQUENTIAL" = false ] && [ ${#PIDS[@]} -gt 0 ]; then
    echo "Waiting for all surfaces to complete..."
    echo ""

    for entry in "${PIDS[@]}"; do
        pid="${entry%%:*}"
        surface="${entry##*:}"
        if ! wait "$pid"; then
            echo "  Warning: $surface generation failed"
            FAILED+=("$surface")
        else
            echo "  $surface completed successfully"
        fi
    done
fi

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo ""
echo "============================================================"
echo "Generation Complete"
echo "============================================================"
echo "  Total time: ${ELAPSED}s ($(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s)"
echo "  Surfaces processed: ${#SURFACE_ARRAY[@]}"
echo "  Failed: ${#FAILED[@]}"

if [ ${#FAILED[@]} -gt 0 ]; then
    echo ""
    echo "Failed surfaces:"
    for f in "${FAILED[@]}"; do
        echo "  - $f"
    done
fi

echo ""
echo "Output directories:"
for surface in "${SURFACE_ARRAY[@]}"; do
    config_file="${SURFACE_CONFIGS[$surface]}"
    if [ -n "$config_file" ] && [ -f "$config_file" ]; then
        output_dir=$(grep "^output_dir:" "$config_file" | awk '{print $2}' | tr -d '"')
        echo "  $surface: $output_dir"
    fi
done

echo ""
echo "Done!"
