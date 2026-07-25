#!/bin/bash
#
# Train Gaussian Splatting for all TOSCA shapes
#
# This script iterates over:
#   - Multiple animals (each expanded to their individual poses via tosca_animal_map.sh)
#   - Multiple textures (e.g. blue)
#   - Multiple resolutions (e.g. high_res, low_res)
#   - Multiple output names
#
# It assumes the directory structure created by the TOSCA rendering pipeline:
#   {synth_data_base}/{texture}_texture/{shape}/{resolution}/decoupled_appearance/
#
# USAGE:
#   bash scripts/tosca/train_gaussians/train_tosca_gaussian_all.sh [options]
#
# OPTIONS:
#   --synth_data_base DIR    Synthetic COLMAP data base (default: TrainData/TOSCA/SyntheticColmapData)
#   --animals LIST           Comma-separated animal names (default: all 9 high-res animals)
#   --shapes LIST            Comma-separated explicit shape names (e.g. cat0,cat2,dog0).
#                            Overrides --animals when provided.
#   --textures LIST          Comma-separated texture names (default: blue)
#   --resolutions LIST       Comma-separated resolutions (default: high_res)
#   --outputs LIST           Comma-separated output folder names (default: output)
#   --iterations N           Training iterations (default: 30000)
#   --max_parallel N         Maximum parallel training jobs (default: 2)
#   --extract_mesh           Run mesh extraction (mesh_extract_tetrahedra.py) after training
#   --no_extract_mesh        Disable mesh extraction (overrides default)
#   --dry_run                Print commands without executing
#   --skip_existing          Skip if output already has a point_cloud directory
#   --extra_args "ARGS"      Extra arguments forwarded to train.py
#
# EXAMPLES:
#   # Train all default shapes with blue texture and mesh extraction
#   bash scripts/tosca/train_gaussians/train_tosca_gaussian_all.sh
#
#   # Train only cat and dog shapes
#   bash scripts/tosca/train_gaussians/train_tosca_gaussian_all.sh --animals "cat,dog"
#
#   # Train specific shapes directly
#   bash scripts/tosca/train_gaussians/train_tosca_gaussian_all.sh --shapes "cat0,cat2,gorilla5"
#
#   # Train both resolutions in parallel
#   bash scripts/tosca/train_gaussians/train_tosca_gaussian_all.sh --resolutions "high_res,low_res" --max_parallel 4
#
#   # Dry run to see what would be executed
#   bash scripts/tosca/train_gaussians/train_tosca_gaussian_all.sh --dry_run

set -e

# ============================================================================
# Resolve project root (two levels up from scripts/tosca/)
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

# Source animal map for expand_animals()
source "$(dirname "${BASH_SOURCE[0]}")/../tosca_animal_map.sh"

# ============================================================================
# Default values
# ============================================================================
SYNTH_DATA_BASE="TrainData/TOSCA/SyntheticColmapData"
ANIMALS="cat,centaur,david,dog,gorilla,horse,michael,victoria,wolf"
SHAPES=""          # If set, overrides ANIMALS expansion
TEXTURES="blue"
RESOLUTIONS="high_res"
OUTPUTS="output"
ITERATIONS=30000
MAX_PARALLEL=2
EXTRACT_MESH=true
DRY_RUN=false
SKIP_EXISTING=false
EXTRA_ARGS=""

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --synth_data_base)
            SYNTH_DATA_BASE="$2"
            shift 2
            ;;
        --animals)
            ANIMALS="$2"
            shift 2
            ;;
        --shapes)
            SHAPES="$2"
            shift 2
            ;;
        --textures)
            TEXTURES="$2"
            shift 2
            ;;
        --resolutions)
            RESOLUTIONS="$2"
            shift 2
            ;;
        --outputs)
            OUTPUTS="$2"
            shift 2
            ;;
        --iterations)
            ITERATIONS="$2"
            shift 2
            ;;
        --max_parallel)
            MAX_PARALLEL="$2"
            shift 2
            ;;
        --extract_mesh)
            EXTRACT_MESH=true
            shift
            ;;
        --no_extract_mesh)
            EXTRACT_MESH=false
            shift
            ;;
        --dry_run)
            DRY_RUN=true
            shift
            ;;
        --skip_existing)
            SKIP_EXISTING=true
            shift
            ;;
        --extra_args)
            EXTRA_ARGS="$2"
            shift 2
            ;;
        --help|-h)
            sed -n '2,/^$/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# ============================================================================
# Resolve shape list
# ============================================================================
if [ -n "$SHAPES" ]; then
    # Explicit shape list provided
    SHAPE_LIST="$SHAPES"
else
    # Expand animal names to shape names using tosca_animal_map.sh
    SHAPE_LIST=$(expand_animals "$ANIMALS")
fi

# Convert comma-separated lists to arrays
IFS=',' read -ra SHAPE_ARRAY   <<< "$SHAPE_LIST"
IFS=',' read -ra TEXTURE_ARRAY <<< "$TEXTURES"
IFS=',' read -ra RES_ARRAY     <<< "$RESOLUTIONS"
IFS=',' read -ra OUTPUT_ARRAY  <<< "$OUTPUTS"

# ============================================================================
# Path to scripts
# ============================================================================
TRAIN_SCRIPT="$SCRIPT_DIR/train.py"
MESH_EXTRACT_SCRIPT="$SCRIPT_DIR/mesh_extract_tetrahedra.py"

if [ ! -f "$TRAIN_SCRIPT" ]; then
    echo "Error: Train script not found: $TRAIN_SCRIPT"
    exit 1
fi

if [ "$EXTRACT_MESH" = true ] && [ ! -f "$MESH_EXTRACT_SCRIPT" ]; then
    echo "Error: Mesh extraction script not found: $MESH_EXTRACT_SCRIPT"
    exit 1
fi

# Use geo_splat conda Python explicitly to avoid .venv taking precedence
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/geo_splat/bin/python3"
if [ ! -x "$PYTHON3" ]; then
    PYTHON3=python3  # fallback
fi

# ============================================================================
# Print configuration
# ============================================================================
echo "============================================================"
echo "Gaussian Splatting Training – All TOSCA Shapes"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  Synth data base:   $SYNTH_DATA_BASE"
echo "  Animals:           $ANIMALS"
echo "  Shapes:            ${SHAPE_ARRAY[*]}"
echo "  Textures:          ${TEXTURE_ARRAY[*]}"
echo "  Resolutions:       ${RES_ARRAY[*]}"
echo "  Outputs:           ${OUTPUT_ARRAY[*]}"
echo "  Iterations:        $ITERATIONS"
echo "  Max parallel jobs: $MAX_PARALLEL"
echo "  Extract mesh:      $EXTRACT_MESH"
echo "  Skip existing:     $SKIP_EXISTING"
echo "  Dry run:           $DRY_RUN"
echo "  Extra args:        $EXTRA_ARGS"
echo ""

# ============================================================================
# Count total work
# ============================================================================
TOTAL_JOBS=0
for shape in "${SHAPE_ARRAY[@]}"; do
    for texture in "${TEXTURE_ARRAY[@]}"; do
        for resolution in "${RES_ARRAY[@]}"; do
            for output_name in "${OUTPUT_ARRAY[@]}"; do
                TOTAL_JOBS=$((TOTAL_JOBS + 1))
            done
        done
    done
done

echo "Total training jobs: $TOTAL_JOBS"
echo ""

# ============================================================================
# Main processing loop
# Loop order: shape -> texture -> resolution -> output_name
# ============================================================================
START_TIME=$(date +%s)
CURRENT_JOB=0
COMPLETED_JOBS=0
SKIPPED_JOBS=0
FAILED_JOBS=()
RUNNING_PIDS=()
RUNNING_JOBS=()
RUNNING_SOURCE_PATHS=()
RUNNING_MODEL_PATHS=()

# Function to wait for a slot to become available
wait_for_slot() {
    while [ ${#RUNNING_PIDS[@]} -ge $MAX_PARALLEL ]; do
        NEW_PIDS=()
        NEW_JOBS=()
        NEW_SOURCE_PATHS=()
        NEW_MODEL_PATHS=()
        for i in "${!RUNNING_PIDS[@]}"; do
            pid="${RUNNING_PIDS[$i]}"
            job="${RUNNING_JOBS[$i]}"
            source_path="${RUNNING_SOURCE_PATHS[$i]}"
            model_path="${RUNNING_MODEL_PATHS[$i]}"
            if kill -0 "$pid" 2>/dev/null; then
                # Still running
                NEW_PIDS+=("$pid")
                NEW_JOBS+=("$job")
                NEW_SOURCE_PATHS+=("$source_path")
                NEW_MODEL_PATHS+=("$model_path")
            else
                # Finished – check exit status
                if wait "$pid"; then
                    echo "  [TRAINING COMPLETED] $job"
                    if [ "$EXTRACT_MESH" = true ]; then
                        echo "  Starting mesh extraction for $job..."
                        MESH_CMD="$PYTHON3 $MESH_EXTRACT_SCRIPT -s $source_path -m $model_path --eval"
                        $MESH_CMD > "$model_path.mesh.log" 2>&1 &
                        MESH_PID=$!
                        echo "  Mesh extraction running in background (PID: $MESH_PID)"
                        if wait "$MESH_PID"; then
                            echo "  [MESH EXTRACTED] $job"
                            COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
                        else
                            echo "  [MESH EXTRACTION FAILED] $job"
                            FAILED_JOBS+=("$job (mesh extraction failed)")
                        fi
                    else
                        COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
                    fi
                else
                    echo "  [TRAINING FAILED] $job"
                    FAILED_JOBS+=("$job (training failed)")
                fi
            fi
        done
        RUNNING_PIDS=("${NEW_PIDS[@]}")
        RUNNING_JOBS=("${NEW_JOBS[@]}")
        RUNNING_SOURCE_PATHS=("${NEW_SOURCE_PATHS[@]}")
        RUNNING_MODEL_PATHS=("${NEW_MODEL_PATHS[@]}")

        if [ ${#RUNNING_PIDS[@]} -ge $MAX_PARALLEL ]; then
            sleep 5
        fi
    done
}

# Function to wait for all running jobs to complete
wait_for_all() {
    for i in "${!RUNNING_PIDS[@]}"; do
        pid="${RUNNING_PIDS[$i]}"
        job="${RUNNING_JOBS[$i]}"
        source_path="${RUNNING_SOURCE_PATHS[$i]}"
        model_path="${RUNNING_MODEL_PATHS[$i]}"
        if wait "$pid"; then
            echo "  [TRAINING COMPLETED] $job"
            if [ "$EXTRACT_MESH" = true ]; then
                echo "  Starting mesh extraction for $job..."
                MESH_CMD="$PYTHON3 $MESH_EXTRACT_SCRIPT -s $source_path -m $model_path --eval"
                if $MESH_CMD > "$model_path.mesh.log" 2>&1; then
                    echo "  [MESH EXTRACTED] $job"
                    COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
                else
                    echo "  [MESH EXTRACTION FAILED] $job"
                    FAILED_JOBS+=("$job (mesh extraction failed)")
                fi
            else
                COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
            fi
        else
            echo "  [TRAINING FAILED] $job"
            FAILED_JOBS+=("$job (training failed)")
        fi
    done
    RUNNING_PIDS=()
    RUNNING_JOBS=()
    RUNNING_SOURCE_PATHS=()
    RUNNING_MODEL_PATHS=()
}

for shape in "${SHAPE_ARRAY[@]}"; do
    for texture in "${TEXTURE_ARRAY[@]}"; do
        for resolution in "${RES_ARRAY[@]}"; do
            for output_name in "${OUTPUT_ARRAY[@]}"; do
                CURRENT_JOB=$((CURRENT_JOB + 1))

                # Construct paths:
                #   Source: {synth_data_base}/{texture}_texture/{shape}/{resolution}/decoupled_appearance
                #   Model:  {source}/{output_name}
                SOURCE_PATH="$SYNTH_DATA_BASE/${texture}_texture/$shape/$resolution/decoupled_appearance"
                MODEL_PATH="$SOURCE_PATH/$output_name"
                JOB_NAME="$texture/$shape/$resolution/$output_name"

                echo "============================================================"
                echo "[$CURRENT_JOB/$TOTAL_JOBS] $JOB_NAME"
                echo "  Source: $SOURCE_PATH"
                echo "  Output: $MODEL_PATH"
                echo "============================================================"

                # Check if source exists
                if [ ! -d "$SOURCE_PATH" ]; then
                    echo "  Warning: Source not found, skipping..."
                    echo "           Expected: $SOURCE_PATH"
                    FAILED_JOBS+=("$JOB_NAME (missing source)")
                    echo ""
                    continue
                fi

                # Check if output already exists
                if [ "$SKIP_EXISTING" = true ] && [ -d "$MODEL_PATH/point_cloud" ]; then
                    echo "  Skipping: Output already exists"
                    SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
                    echo ""
                    continue
                fi

                # Build train command
                # Source path is hard-coded to 'decoupled_appearance' so we
                # always pass --use_decoupled_appearance 3 (PGSR mode) to train.py.
                CMD="$PYTHON3 $TRAIN_SCRIPT \
                    -s $SOURCE_PATH \
                    -m $MODEL_PATH \
                    --eval \
                    --use_decoupled_appearance 3 \
                    $EXTRA_ARGS"

                if [ "$DRY_RUN" = true ]; then
                    echo "  [DRY RUN] $CMD"
                    if [ "$EXTRACT_MESH" = true ]; then
                        MESH_CMD="$PYTHON3 $MESH_EXTRACT_SCRIPT -s $SOURCE_PATH -m $MODEL_PATH --eval"
                        echo "  [DRY RUN] $MESH_CMD"
                    fi
                else
                    if [ $MAX_PARALLEL -gt 1 ]; then
                        wait_for_slot
                    fi

                    echo "  Starting training..."

                    if [ $MAX_PARALLEL -gt 1 ]; then
                        # Run in background
                        $CMD > "$MODEL_PATH.train.log" 2>&1 &
                        RUNNING_PIDS+=($!)
                        RUNNING_JOBS+=("$JOB_NAME")
                        RUNNING_SOURCE_PATHS+=("$SOURCE_PATH")
                        RUNNING_MODEL_PATHS+=("$MODEL_PATH")
                        echo "  Running in background (PID: $!)"
                        if [ "$EXTRACT_MESH" = true ]; then
                            echo "  Note: Mesh extraction will run automatically after training completes"
                        fi
                    else
                        # Run in foreground
                        if $CMD; then
                            echo "  [TRAINING COMPLETED] $JOB_NAME"

                            if [ "$EXTRACT_MESH" = true ]; then
                                echo "  Starting mesh extraction..."
                                MESH_CMD="$PYTHON3 $MESH_EXTRACT_SCRIPT -s $SOURCE_PATH -m $MODEL_PATH --eval"
                                if $MESH_CMD; then
                                    echo "  [MESH EXTRACTED] $JOB_NAME"
                                    COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
                                else
                                    echo "  [MESH EXTRACTION FAILED] $JOB_NAME"
                                    FAILED_JOBS+=("$JOB_NAME (mesh extraction failed)")
                                fi
                            else
                                COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
                            fi
                        else
                            echo "  [FAILED] $JOB_NAME"
                            FAILED_JOBS+=("$JOB_NAME")
                        fi
                    fi
                fi

                echo ""
            done
        done
    done
done

# Wait for remaining background jobs
if [ "$DRY_RUN" = false ] && [ $MAX_PARALLEL -gt 1 ]; then
    echo "Waiting for remaining jobs to complete..."
    wait_for_all
fi

# ============================================================================
# Summary
# ============================================================================
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "============================================================"
echo "All Training Complete"
echo "============================================================"
echo "  Total time: ${ELAPSED}s ($(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s)"
echo "  Total jobs:     $TOTAL_JOBS"
echo "  Completed:      $COMPLETED_JOBS"
echo "  Skipped:        $SKIPPED_JOBS"
echo "  Failed:         ${#FAILED_JOBS[@]}"

if [ ${#FAILED_JOBS[@]} -gt 0 ]; then
    echo ""
    echo "Failed jobs:"
    for failed in "${FAILED_JOBS[@]}"; do
        echo "  - $failed"
    done
fi

echo ""
echo "Done!"
