#!/bin/bash
#
# Train Gaussian Splatting on level 05 polynomial surfaces for evaluation.
#
# Trains Gaussian splatting models on level 05 data, which was NOT used
# for training the geodesic prediction model (trained on levels 02, 03, 04).
# This produces Gaussians that can be used to evaluate geodesic predictions
# on unseen data.
#
# USAGE:
#   bash scripts/polynomial/down_sample_dataset/eval_data/train_eval_gaussians.sh [options]
#
# OPTIONS:
#   --synth_data_base DIR  Synthetic COLMAP data base (default: TrainData/Polynomial/SyntheticColmapData)
#   --surfaces LIST        Comma-separated surface types (default: Paraboloid,Saddle,HyperbolicParaboloid)
#   --textures LIST        Comma-separated texture names (default: blue)
#   --levels LIST          Comma-separated colmap levels (default: 05)
#   --outputs LIST         Comma-separated output names (default: output)
#   --light_ids LIST       Comma-separated light IDs (default: 0,1,2,3,4)
#   --iterations N         Training iterations (default: 30000)
#   --max_parallel N       Maximum parallel training jobs (default: 2)
#   --extract_mesh         Run mesh extraction after training (default: enabled)
#   --dry_run              Print commands without executing
#   --skip_existing        Skip if output already exists
#   --extra_args ARGS      Extra arguments to pass to train.py
#
# EXAMPLES:
#   # Train level 05 evaluation Gaussians (all surfaces, all lights)
#   bash scripts/polynomial/down_sample_dataset/eval_data/train_eval_gaussians.sh
#
#   # Train only Paraboloid
#   bash scripts/polynomial/down_sample_dataset/eval_data/train_eval_gaussians.sh --surfaces Paraboloid
#
#   # Dry run
#   bash scripts/polynomial/down_sample_dataset/eval_data/train_eval_gaussians.sh --dry_run

set -e

# ============================================================================
# Default values
# ============================================================================
SYNTH_DATA_BASE="TrainData/Polynomial/SyntheticColmapData"
SURFACES="Paraboloid,Saddle,HyperbolicParaboloid"
TEXTURES="blue"
LEVELS="05"
OUTPUTS="output"
LIGHT_IDS="0,1,2,3,4"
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
        --synth_data_base) SYNTH_DATA_BASE="$2"; shift 2 ;;
        --surfaces)        SURFACES="$2";        shift 2 ;;
        --textures)        TEXTURES="$2";        shift 2 ;;
        --levels)          LEVELS="$2";          shift 2 ;;
        --outputs)         OUTPUTS="$2";         shift 2 ;;
        --light_ids)       LIGHT_IDS="$2";       shift 2 ;;
        --iterations)      ITERATIONS="$2";      shift 2 ;;
        --max_parallel)    MAX_PARALLEL="$2";    shift 2 ;;
        --extract_mesh)    EXTRACT_MESH=true;    shift   ;;
        --dry_run)         DRY_RUN=true;         shift   ;;
        --skip_existing)   SKIP_EXISTING=true;   shift   ;;
        --extra_args)      EXTRA_ARGS="$2";      shift 2 ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ============================================================================
# Convert comma-separated lists to arrays
# ============================================================================
IFS=',' read -ra SURFACE_ARRAY <<< "$SURFACES"
IFS=',' read -ra TEXTURE_ARRAY <<< "$TEXTURES"
IFS=',' read -ra LEVEL_ARRAY <<< "$LEVELS"
IFS=',' read -ra OUTPUT_ARRAY <<< "$OUTPUTS"

if [ -z "$LIGHT_IDS" ]; then
    LIGHT_ID_ARRAY=("")
else
    IFS=',' read -ra LIGHT_ID_ARRAY <<< "$LIGHT_IDS"
fi

# ============================================================================
# Path to scripts
# ============================================================================
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
TRAIN_SCRIPT="$PROJECT_ROOT/train.py"
MESH_EXTRACT_SCRIPT="$PROJECT_ROOT/mesh_extract_tetrahedra.py"

cd "$PROJECT_ROOT" || exit 1

if [ ! -f "$TRAIN_SCRIPT" ]; then
    echo "Error: Train script not found: $TRAIN_SCRIPT"
    exit 1
fi

if [ "$EXTRACT_MESH" = true ] && [ ! -f "$MESH_EXTRACT_SCRIPT" ]; then
    echo "Error: Mesh extraction script not found: $MESH_EXTRACT_SCRIPT"
    exit 1
fi

# ============================================================================
# Count total work
# ============================================================================
TOTAL_JOBS=0
for surface in "${SURFACE_ARRAY[@]}"; do
    for texture in "${TEXTURE_ARRAY[@]}"; do
        for level in "${LEVEL_ARRAY[@]}"; do
            for light_id in "${LIGHT_ID_ARRAY[@]}"; do
                for output_name in "${OUTPUT_ARRAY[@]}"; do
                    TOTAL_JOBS=$((TOTAL_JOBS + 1))
                done
            done
        done
    done
done

# ============================================================================
# Print configuration
# ============================================================================
echo "============================================================"
echo "Train Evaluation Gaussians (Level 05) – down_sample_dataset"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  Synth data base:   $SYNTH_DATA_BASE"
echo "  Surfaces:          ${SURFACE_ARRAY[*]}"
echo "  Textures:          ${TEXTURE_ARRAY[*]}"
echo "  Levels:            ${LEVEL_ARRAY[*]}"
echo "  Light IDs:         ${LIGHT_ID_ARRAY[*]:-<standard lighting>}"
echo "  Outputs:           ${OUTPUT_ARRAY[*]}"
echo "  Iterations:        $ITERATIONS"
echo "  Max parallel jobs: $MAX_PARALLEL"
echo "  Extract mesh:      $EXTRACT_MESH"
echo "  Skip existing:     $SKIP_EXISTING"
echo "  Dry run:           $DRY_RUN"
echo "  Extra args:        $EXTRA_ARGS"
echo ""
echo "Total training jobs: $TOTAL_JOBS"
echo ""

# ============================================================================
# Main processing loop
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
                NEW_PIDS+=("$pid")
                NEW_JOBS+=("$job")
                NEW_SOURCE_PATHS+=("$source_path")
                NEW_MODEL_PATHS+=("$model_path")
            else
                if wait "$pid"; then
                    echo "  [TRAINING COMPLETED] $job"
                    if [ "$EXTRACT_MESH" = true ]; then
                        echo "  Starting mesh extraction for $job..."
                        MESH_CMD="python $MESH_EXTRACT_SCRIPT -s $source_path -m $model_path --eval"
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
                MESH_CMD="python $MESH_EXTRACT_SCRIPT -s $source_path -m $model_path --eval"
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

for surface in "${SURFACE_ARRAY[@]}"; do
    for texture in "${TEXTURE_ARRAY[@]}"; do
        for level in "${LEVEL_ARRAY[@]}"; do
            for light_id in "${LIGHT_ID_ARRAY[@]}"; do
                for output_name in "${OUTPUT_ARRAY[@]}"; do
                    CURRENT_JOB=$((CURRENT_JOB + 1))

                    if [ -n "$light_id" ]; then
                        SOURCE_PATH="$SYNTH_DATA_BASE/${texture}_texture/$surface/level_${level}/light_${light_id}"
                        JOB_NAME="$texture/$surface/level_${level}/light_${light_id}/$output_name"
                    else
                        SOURCE_PATH="$SYNTH_DATA_BASE/${texture}_texture/$surface/level_${level}/default_light"
                        JOB_NAME="$texture/$surface/level_${level}/default_light/$output_name"
                    fi
                    MODEL_PATH="$SOURCE_PATH/$output_name"

                    echo "============================================================"
                    echo "[$CURRENT_JOB/$TOTAL_JOBS] $JOB_NAME"
                    echo "  Source: $SOURCE_PATH"
                    echo "  Output: $MODEL_PATH"
                    echo "============================================================"

                    if [ ! -d "$SOURCE_PATH" ]; then
                        echo "  Warning: Source not found, skipping..."
                        echo "           Expected: $SOURCE_PATH"
                        FAILED_JOBS+=("$JOB_NAME (missing source)")
                        continue
                    fi

                    if [ "$SKIP_EXISTING" = true ] && [ -d "$MODEL_PATH/point_cloud" ]; then
                        echo "  Skipping: Output already exists"
                        SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
                        continue
                    fi

                    CMD="python $TRAIN_SCRIPT \
                        -s $SOURCE_PATH \
                        -m $MODEL_PATH \
                        --eval \
                        $EXTRA_ARGS"

                    if [ "$DRY_RUN" = true ]; then
                        echo "  [DRY RUN] $CMD"
                        if [ "$EXTRACT_MESH" = true ]; then
                            MESH_CMD="python $MESH_EXTRACT_SCRIPT -s $SOURCE_PATH -m $MODEL_PATH --eval"
                            echo "  [DRY RUN] $MESH_CMD"
                        fi
                    else
                        if [ $MAX_PARALLEL -gt 1 ]; then
                            wait_for_slot
                        fi

                        echo "  Starting training..."

                        if [ $MAX_PARALLEL -gt 1 ]; then
                            $CMD > "$MODEL_PATH.train.log" 2>&1 &
                            RUNNING_PIDS+=($!)
                            RUNNING_JOBS+=("$JOB_NAME")
                            RUNNING_SOURCE_PATHS+=("$SOURCE_PATH")
                            RUNNING_MODEL_PATHS+=("$MODEL_PATH")
                            echo "  Running in background (PID: $!)"
                        else
                            if $CMD; then
                                echo "  [TRAINING COMPLETED] $JOB_NAME"
                                if [ "$EXTRACT_MESH" = true ]; then
                                    echo "  Starting mesh extraction..."
                                    MESH_CMD="python $MESH_EXTRACT_SCRIPT -s $SOURCE_PATH -m $MODEL_PATH --eval"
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
done

# Wait for remaining jobs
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
echo "All Evaluation Gaussian Training Complete"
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
