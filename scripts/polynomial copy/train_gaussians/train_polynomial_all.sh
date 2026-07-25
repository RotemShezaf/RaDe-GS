#!/bin/bash
#
# Train Gaussian Splatting for all polynomial surfaces
#
# This script iterates over:
#   - Multiple textures
#   - Multiple colmap levels
#   - Multiple output names (e.g., different training runs)
#   - Multiple surface types (Paraboloid, Saddle, HyperbolicParaboloid)
#
# It assumes the directory structure created by create_synthetic_colmap_dataset_from_mesh.py
#
# USAGE:
#   ./train_polynomial_all.sh [options]
#
# OPTIONS:
#   --synth_data_base DIR  Synthetic COLMAP data base (default: TrainData/Polynomial/SyntheticColmapData)
#   --surfaces LIST        Comma-separated surface types (default: all)
#   --textures LIST        Comma-separated texture names (default: blue)
#   --levels LIST          Comma-separated colmap levels (default: 02)
#   --outputs LIST         Comma-separated output names (default: output)
#   --surface_textures MAP Per-surface textures (format: "Surface1:tex1,tex2;Surface2:tex3")
#   --surface_outputs MAP  Per-surface outputs (format: "Surface1:out1,out2;Surface2:out3")
#   --iterations N         Training iterations (default: 30000)
#   --max_parallel N       Maximum parallel training jobs (default: 1)
#   --extract_mesh         Run mesh extraction (mesh_extract_tetrahedra.py) after training
#   --dry_run              Print commands without executing
#   --skip_existing        Skip if output already exists
#
# EXAMPLE:
#   # Train all surfaces with default settings
#   ./train_polynomial_all.sh
#
#   # Train only Paraboloid with specific textures and multiple outputs
#   ./train_polynomial_all.sh \
#       --surfaces Paraboloid \
#       --textures "colors,wood,marble" \
#       --levels "01,02,03" \
#       --outputs "run1,run2"
#
#   # Train with different textures/outputs per surface
#   ./train_polynomial_all.sh \
#       --surfaces "Paraboloid,Saddle" \
#       --surface_textures "Paraboloid:blue,red;Saddle:green" \
#       --surface_outputs "Paraboloid:run1,run2;Saddle:baseline"
#
#   # Train and extract mesh for each output
#   ./train_polynomial_all.sh --extract_mesh
#
#   # Dry run to see what would be executed
#   ./train_polynomial_all.sh --dry_run

set -e

# ============================================================================
# Default values
# ============================================================================
SYNTH_DATA_BASE="TrainData/Polynomial/SyntheticColmapData"
SURFACES="HyperbolicParaboloid" # "Paraboloid,Saddle,HyperbolicParaboloid"
TEXTURES="blue"
LEVELS="02,03,04"
OUTPUTS="output"
SURFACE_TEXTURES=""  # Per-surface textures: "Surface1:tex1,tex2;Surface2:tex3"
SURFACE_OUTPUTS=""   # Per-surface outputs: "Surface1:out1,out2;Surface2:out3"
ITERATIONS=30000
MAX_PARALLEL=2
EXTRACT_MESH=true
DRY_RUN=false
SKIP_EXISTING=false
EXTRA_ARGS=""
LIGHT_IDS="0,1,2,3,4"

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --synth_data_base)
            SYNTH_DATA_BASE="$2"
            shift 2
            ;;
        --surfaces)
            SURFACES="$2"
            shift 2
            ;;
        --textures)
            TEXTURES="$2"
            shift 2
            ;;
        --levels)
            LEVELS="$2"
            shift 2
            ;;
        --outputs)
            OUTPUTS="$2"
            shift 2
            ;;
        --surface_textures)
            SURFACE_TEXTURES="$2"
            shift 2
            ;;
        --surface_outputs)
            SURFACE_OUTPUTS="$2"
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
        --light_ids)
            LIGHT_IDS="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --synth_data_base DIR  Synthetic COLMAP data (default: TrainData/Polynomial/SyntheticColmapData)"
            echo "  --surfaces LIST        Comma-separated surfaces (default: all polynomial surfaces)"
            echo "  --textures LIST        Comma-separated textures (default: blue)"
            echo "  --levels LIST          Comma-separated levels (default: 02)"
            echo "  --outputs LIST         Comma-separated output folder names (default: output)"
            echo "  --surface_textures MAP Per-surface textures (format: \"Surface1:tex1,tex2;Surface2:tex3\")"
            echo "  --surface_outputs MAP  Per-surface outputs (format: \"Surface1:out1,out2;Surface2:out3\")"
            echo "  --iterations N         Training iterations (default: 30000)"
            echo "  --max_parallel N       Max parallel training jobs (default: 1)"
            echo "  --extract_mesh         Run mesh extraction after training"
            echo "  --dry_run              Print commands without executing"
            echo "  --skip_existing        Skip if output directory exists"
            echo "  --extra_args ARGS      Extra arguments to pass to train.py"
            echo "  --light_ids LIST       Comma-separated light IDs to process (default: 0,1,2,3,4)"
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
# Convert comma-separated lists to arrays
# ============================================================================
IFS=',' read -ra SURFACE_ARRAY <<< "$SURFACES"
IFS=',' read -ra TEXTURE_ARRAY <<< "$TEXTURES"
IFS=',' read -ra LEVEL_ARRAY <<< "$LEVELS"
IFS=',' read -ra OUTPUT_ARRAY <<< "$OUTPUTS"

# Handle light IDs: empty string means single iteration without light_id
if [ -z "$LIGHT_IDS" ]; then
    LIGHT_ID_ARRAY=("")
else
    IFS=',' read -ra LIGHT_ID_ARRAY <<< "$LIGHT_IDS"
fi

# Parse per-surface textures into associative array
declare -A SURFACE_TEXTURE_MAP
if [ -n "$SURFACE_TEXTURES" ]; then
    IFS=';' read -ra SURFACE_TEX_PAIRS <<< "$SURFACE_TEXTURES"
    for pair in "${SURFACE_TEX_PAIRS[@]}"; do
        surface_name="${pair%%:*}"
        textures="${pair#*:}"
        SURFACE_TEXTURE_MAP["$surface_name"]="$textures"
    done
fi

# Parse per-surface outputs into associative array
declare -A SURFACE_OUTPUT_MAP
if [ -n "$SURFACE_OUTPUTS" ]; then
    IFS=';' read -ra SURFACE_OUT_PAIRS <<< "$SURFACE_OUTPUTS"
    for pair in "${SURFACE_OUT_PAIRS[@]}"; do
        surface_name="${pair%%:*}"
        outputs="${pair#*:}"
        SURFACE_OUTPUT_MAP["$surface_name"]="$outputs"
    done
fi

# Function to get textures for a surface
get_textures_for_surface() {
    local surface="$1"
    if [ -n "${SURFACE_TEXTURE_MAP[$surface]}" ]; then
        echo "${SURFACE_TEXTURE_MAP[$surface]}"
    else
        echo "$TEXTURES"
    fi
}

# Function to get outputs for a surface
get_outputs_for_surface() {
    local surface="$1"
    if [ -n "${SURFACE_OUTPUT_MAP[$surface]}" ]; then
        echo "${SURFACE_OUTPUT_MAP[$surface]}"
    else
        echo "$OUTPUTS"
    fi
}

# ============================================================================
# Path to scripts
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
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

# ============================================================================
# Print configuration
# ============================================================================
echo "============================================================"
echo "Gaussian Splatting Training - All Polynomial Surfaces"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  Synth data base:   $SYNTH_DATA_BASE"
echo "  Textures:          ${TEXTURE_ARRAY[*]}"
echo "  Levels:            ${LEVEL_ARRAY[*]}"
echo "  Outputs:           ${OUTPUT_ARRAY[*]}"
echo "  Light IDs:         ${LIGHT_ID_ARRAY[*]:-<standard lighting>}"
echo "  Surface textures:  ${SURFACE_TEXTURES:-<use global>}"
echo "  Surface outputs:   ${SURFACE_OUTPUTS:-<use global>}"
echo "  Surfaces:          ${SURFACE_ARRAY[*]}"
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
for surface in "${SURFACE_ARRAY[@]}"; do
    # Get textures and outputs for this surface
    surface_textures=$(get_textures_for_surface "$surface")
    surface_outputs=$(get_outputs_for_surface "$surface")
    IFS=',' read -ra tex_array <<< "$surface_textures"
    IFS=',' read -ra out_array <<< "$surface_outputs"
    
    for texture in "${tex_array[@]}"; do
        for level in "${LEVEL_ARRAY[@]}"; do
            for light_id in "${LIGHT_ID_ARRAY[@]}"; do
                for output_name in "${out_array[@]}"; do
                    TOTAL_JOBS=$((TOTAL_JOBS + 1))
                done
            done
        done
    done
done

echo "Total training jobs: $TOTAL_JOBS"
echo ""

# ============================================================================
# Main processing loop
# Loop order: texture -> level -> output_name -> surface (surface is innermost)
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
        # Check each running PID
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
                # Finished - check exit status
                if wait "$pid"; then
                    echo "  [TRAINING COMPLETED] $job"
                    # Run mesh extraction if enabled
                    if [ "$EXTRACT_MESH" = true ]; then
                        echo "  Starting mesh extraction for $job..."
                        MESH_CMD="python $MESH_EXTRACT_SCRIPT -s $source_path -m $model_path --eval"
                        $MESH_CMD > "$model_path.mesh.log" 2>&1 &
                        MESH_PID=$!
                        echo "  Mesh extraction running in background (PID: $MESH_PID)"
                        # Wait for mesh extraction to complete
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

# Function to wait for all jobs to complete
wait_for_all() {
    for i in "${!RUNNING_PIDS[@]}"; do
        pid="${RUNNING_PIDS[$i]}"
        job="${RUNNING_JOBS[$i]}"
        source_path="${RUNNING_SOURCE_PATHS[$i]}"
        model_path="${RUNNING_MODEL_PATHS[$i]}"
        if wait "$pid"; then
            echo "  [TRAINING COMPLETED] $job"
            # Run mesh extraction if enabled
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
    # Get textures and outputs for this surface
    surface_textures=$(get_textures_for_surface "$surface")
    surface_outputs=$(get_outputs_for_surface "$surface")
    IFS=',' read -ra tex_array <<< "$surface_textures"
    IFS=',' read -ra out_array <<< "$surface_outputs"
    
    for texture in "${tex_array[@]}"; do
        for level in "${LEVEL_ARRAY[@]}"; do
            for light_id in "${LIGHT_ID_ARRAY[@]}"; do
                for output_name in "${out_array[@]}"; do
                    CURRENT_JOB=$((CURRENT_JOB + 1))
                    
                    # Construct paths
                    # Source: {synth_data_base}/{texture}_texture/{surface}/level_{level}/light_{light_id}
                    #      or {synth_data_base}/{texture}_texture/{surface}/level_{level}/default_light if no light_id
                    # Model output: {source}/{output_name}
                    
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
                
                # Check if source exists
                if [ ! -d "$SOURCE_PATH" ]; then
                    echo "  Warning: Source not found, skipping..."
                    echo "           Expected: $SOURCE_PATH"
                    FAILED_JOBS+=("$JOB_NAME (missing source)")
                    continue
                fi
                
                # Check if output already exists
                if [ "$SKIP_EXISTING" = true ] && [ -d "$MODEL_PATH/point_cloud" ]; then
                    echo "  Skipping: Output already exists"
                    SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
                    continue
                fi
                
                # Build command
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
                    # Wait for a slot if running parallel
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
                            
                            # Run mesh extraction if enabled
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
