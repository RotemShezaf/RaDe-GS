#!/bin/bash
#
# Train Gaussian Splatting for all TOSCA shapes
#
# This script iterates over:
#   - Multiple textures
#   - Multiple colmap resolutions (high_res, low_res)
#   - Multiple output names (e.g., different training runs)
#   - Multiple TOSCA shapes (auto-detected or explicitly specified)
#
# It assumes the directory structure created by create_synthetic_colmap_dataset_from_mesh_tosca.py:
#   TrainData/TOSCA/SyntheticColmapData/{texture}_texture/{shape}/{colmap_resolution}/light_{light_id}/
#
# USAGE:
#   ./scripts/train_tosca_all.sh [options]
#
# OPTIONS:
#   --synth_data_base DIR      Synthetic COLMAP data base (default: TrainData/TOSCA/SyntheticColmapData)
#   --shapes LIST              Comma-separated shape names with index (default: auto-detect from synth_data_base)
#   --animals LIST             Animal names WITHOUT index (e.g. "cat,dog"); expands to all indexed shapes
#   --textures LIST            Comma-separated texture names (default: colors)
#   --colmap_resolutions LIST  Comma-separated resolution levels (default: high_res)
#   --outputs LIST             Comma-separated output names (default: output)
#   --light_ids LIST           Comma-separated light IDs (default: 0,1,2,3,4)
#   --use_decoupled_appearance  Use 'decoupled_appearance' subdirs instead of 'light_{id}'
#   --iterations N             Training iterations (default: 30000)
#   --max_parallel N           Maximum parallel training jobs (default: 1)
#   --extract_mesh             Run mesh extraction after training
#   --dry_run                  Print commands without executing
#   --skip_existing            Skip if output already exists
#
# EXAMPLES:
#   # Train all auto-detected TOSCA shapes (parallel)
#   ./scripts/train_tosca_all.sh
#
#   # Train specific shapes
#   ./scripts/train_tosca_all.sh --shapes "cat0,cat1,centaur1"
#
#   # Dry run
#   ./scripts/train_tosca_all.sh --dry_run

set -e

# Load animal→index map and expand_animals() helper
# Edit scripts/tosca/tosca_animal_map.sh to control which shapes are processed.
source "$(dirname "${BASH_SOURCE[0]}")/../tosca_animal_map.sh"

# ============================================================================
# Default values
# ============================================================================
SYNTH_DATA_BASE="TrainData/TOSCA/SyntheticColmapData"
SHAPES=""           # Empty = auto-detect from synth_data_base
ANIMALS="cat,centaur,david,dog,gorilla,horse,lioness,michael,seahorse,shark,victoria,wolf"          # Animal names without index; takes priority over --shapes when set
TEXTURES="blue"
COLMAP_RESOLUTIONS="high_res"
OUTPUTS="output"
LIGHT_IDS="0,1,2,3,4"
USE_DECOUPLED_APPEARANCE=true  # When true, use 'decoupled_appearance' subdir instead of 'light_{id}'
SUBDIVIDE=false  # When true, swap each <resolution> for <resolution>_subdivide_<N> auto-detected per shape
ITERATIONS=30000
MAX_PARALLEL=3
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
        --shapes)
            SHAPES="$2"
            shift 2
            ;;
        --animals)
            ANIMALS="$2"
            shift 2
            ;;
        --textures)
            TEXTURES="$2"
            shift 2
            ;;
        --colmap_resolutions)
            COLMAP_RESOLUTIONS="$2"
            shift 2
            ;;
        --outputs)
            OUTPUTS="$2"
            shift 2
            ;;
        --light_ids)
            LIGHT_IDS="$2"
            shift 2
            ;;
        --use_decoupled_appearance)
            USE_DECOUPLED_APPEARANCE=true
            shift
            ;;
        --subdivide)
            SUBDIVIDE=true
            shift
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
        --help|-h)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --synth_data_base DIR      Synthetic COLMAP data (default: TrainData/TOSCA/SyntheticColmapData)"
            echo "  --shapes LIST              Comma-separated TOSCA shape names with index (default: auto-detect)"
            echo "  --animals LIST             Animal names without index (e.g. \"cat,dog\"); expands to all indexed shapes"
            echo "  --textures LIST            Comma-separated textures (default: colors)"
            echo "  --colmap_resolutions LIST  Comma-separated resolutions (default: high_res)"
            echo "  --outputs LIST             Comma-separated output folder names (default: output)"
            echo "  --light_ids LIST           Comma-separated light IDs (default: 0,1,2,3,4)"
            echo "  --use_decoupled_appearance Use 'decoupled_appearance' subdirs (overrides light_ids)"
            echo "  --iterations N             Training iterations (default: 30000)"
            echo "  --max_parallel N           Max parallel training jobs (default: 1)"
            echo "  --extract_mesh             Run mesh extraction after training"
            echo "  --dry_run                  Print commands without executing"
            echo "  --skip_existing            Skip if output directory exists"
            echo "  --extra_args ARGS          Extra arguments to pass to train.py"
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
# Setup
# ============================================================================
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

TRAIN_SCRIPT="$PROJECT_ROOT/train.py"
MESH_EXTRACT_SCRIPT="$PROJECT_ROOT/mesh_extract_tetrahedra.py"

if [ ! -f "$TRAIN_SCRIPT" ]; then
    echo "Error: Train script not found: $TRAIN_SCRIPT"
    exit 1
fi

if [ "$EXTRACT_MESH" = true ] && [ ! -f "$MESH_EXTRACT_SCRIPT" ]; then
    echo "Error: Mesh extraction script not found: $MESH_EXTRACT_SCRIPT"
    exit 1
fi

# Resolve geo_splat Python interpreter (same pattern as render_all_tosca.sh)
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/geo_splat/bin/python3"
if [ ! -x "$PYTHON3" ]; then PYTHON3=python3; fi

# ============================================================================
# Expand --animals to indexed shape names using ANIMAL_INDEX_MAP
# (edit scripts/tosca/tosca_animal_map.sh to add/remove indices per animal)
# ============================================================================
if [ -n "$ANIMALS" ]; then
    SHAPES="$(expand_animals "$ANIMALS")"
    if [ -z "$SHAPES" ]; then
        echo "Error: No shapes found for animals: $ANIMALS"
        exit 1
    fi
    echo "Expanded animals '$ANIMALS' -> shapes: $SHAPES"
fi
# ============================================================================
# Auto-detect shapes if not specified
# ============================================================================
if [ -z "$SHAPES" ]; then
    echo "Auto-detecting TOSCA shapes from $SYNTH_DATA_BASE ..."
    detected_shapes=()
    # Look inside the first texture directory for shape folders
    first_texture=$(echo "$TEXTURES" | cut -d',' -f1)
    texture_dir="$SYNTH_DATA_BASE/${first_texture}_texture"
    if [ -d "$texture_dir" ]; then
        for shape_dir in "$texture_dir"/*/; do
            shape_name="$(basename "$shape_dir")"
            detected_shapes+=("$shape_name")
        done
    fi
    if [ ${#detected_shapes[@]} -eq 0 ]; then
        echo "Error: No shapes found in $texture_dir"
        echo "       Please specify shapes with --shapes or run create_synthetic_colmap_dataset_from_mesh_tosca.py first."
        exit 1
    fi
    SHAPES=$(IFS=','; echo "${detected_shapes[*]}")
    echo "  Found shapes: $SHAPES"
fi

# ============================================================================
# Convert comma-separated lists to arrays
# ============================================================================
IFS=',' read -ra SHAPE_ARRAY <<< "$SHAPES"
IFS=',' read -ra TEXTURE_ARRAY <<< "$TEXTURES"
IFS=',' read -ra RESOLUTION_ARRAY <<< "$COLMAP_RESOLUTIONS"
IFS=',' read -ra OUTPUT_ARRAY <<< "$OUTPUTS"

# Handle light IDs: empty string means single iteration without light_id
if [ "$USE_DECOUPLED_APPEARANCE" = true ]; then
    LIGHT_ID_ARRAY=("__decoupled__")
elif [ -z "$LIGHT_IDS" ]; then
    LIGHT_ID_ARRAY=("")
else
    IFS=',' read -ra LIGHT_ID_ARRAY <<< "$LIGHT_IDS"
fi

# ============================================================================
# Print configuration
# ============================================================================
echo "============================================================"
echo "Gaussian Splatting Training - All TOSCA Shapes"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  Synth data base:     $SYNTH_DATA_BASE"
echo "  Shapes:              ${SHAPE_ARRAY[*]}"
echo "  Textures:            ${TEXTURE_ARRAY[*]}"
echo "  COLMAP resolutions:  ${RESOLUTION_ARRAY[*]}"
echo "  Outputs:             ${OUTPUT_ARRAY[*]}"
echo "  Light IDs:           ${LIGHT_ID_ARRAY[*]:-<standard lighting>}"
echo "  Iterations:          $ITERATIONS"
echo "  Max parallel jobs:   $MAX_PARALLEL"
echo "  Extract mesh:        $EXTRACT_MESH"
echo "  Skip existing:       $SKIP_EXISTING"
echo "  Dry run:             $DRY_RUN"
if [ -n "$EXTRA_ARGS" ]; then
    echo "  Extra args:          $EXTRA_ARGS"
fi
echo ""

# ============================================================================
# Count total work
# ============================================================================
TOTAL_JOBS=0
for shape in "${SHAPE_ARRAY[@]}"; do
    for texture in "${TEXTURE_ARRAY[@]}"; do
        for resolution in "${RESOLUTION_ARRAY[@]}"; do
            for light_id in "${LIGHT_ID_ARRAY[@]}"; do
                for output_name in "${OUTPUT_ARRAY[@]}"; do
                    TOTAL_JOBS=$((TOTAL_JOBS + 1))
                done
            done
        done
    done
done

echo "Total training jobs: $TOTAL_JOBS"
echo ""

# ============================================================================
# Helper: wait for a slot to become available
# ============================================================================
RUNNING_PIDS=()
RUNNING_JOBS=()
RUNNING_SOURCE_PATHS=()
RUNNING_MODEL_PATHS=()
RUNNING_GPU_SLOTS=()
COMPLETED_JOBS=0
SKIPPED_JOBS=0
FAILED_JOBS=()

wait_for_slot() {
    while [ ${#RUNNING_PIDS[@]} -ge $MAX_PARALLEL ]; do
        NEW_PIDS=()
        NEW_JOBS=()
        NEW_SOURCE_PATHS=()
        NEW_MODEL_PATHS=()
        NEW_GPU_SLOTS=()
        for i in "${!RUNNING_PIDS[@]}"; do
            pid="${RUNNING_PIDS[$i]}"
            job="${RUNNING_JOBS[$i]}"
            source_path="${RUNNING_SOURCE_PATHS[$i]}"
            model_path="${RUNNING_MODEL_PATHS[$i]}"
            gpu_slot="${RUNNING_GPU_SLOTS[$i]}"
            if kill -0 "$pid" 2>/dev/null; then
                NEW_PIDS+=("$pid")
                NEW_JOBS+=("$job")
                NEW_SOURCE_PATHS+=("$source_path")
                NEW_MODEL_PATHS+=("$model_path")
                NEW_GPU_SLOTS+=("$gpu_slot")
            else
                if wait "$pid"; then
                    echo "  [TRAINING COMPLETED] $job"
                    if [ "$EXTRACT_MESH" = true ]; then
                        echo "  Starting mesh extraction for $job (GPU $gpu_slot)..."
                        MESH_CMD="CUDA_VISIBLE_DEVICES=$gpu_slot $PYTHON3 $MESH_EXTRACT_SCRIPT -s $source_path -m $model_path --eval"
                        if eval $MESH_CMD > "$model_path.mesh.log" 2>&1; then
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
        RUNNING_GPU_SLOTS=("${NEW_GPU_SLOTS[@]}")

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
        gpu_slot="${RUNNING_GPU_SLOTS[$i]}"
        if wait "$pid"; then
            echo "  [TRAINING COMPLETED] $job"
            if [ "$EXTRACT_MESH" = true ]; then
                echo "  Starting mesh extraction for $job (GPU $gpu_slot)..."
                MESH_CMD="CUDA_VISIBLE_DEVICES=$gpu_slot $PYTHON3 $MESH_EXTRACT_SCRIPT -s $source_path -m $model_path --eval"
                if eval $MESH_CMD > "$model_path.mesh.log" 2>&1; then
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
    RUNNING_GPU_SLOTS=()
}

# ============================================================================
# Main processing loop
# Loop order: shape -> texture -> resolution -> light_id -> output_name
# ============================================================================
START_TIME=$(date +%s)
CURRENT_JOB=0
GPU_SLOT=0
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
[ "$NUM_GPUS" -lt 1 ] && NUM_GPUS=1
echo "Detected $NUM_GPUS GPU(s) for round-robin assignment"

for shape in "${SHAPE_ARRAY[@]}"; do
    for texture in "${TEXTURE_ARRAY[@]}"; do
        for resolution in "${RESOLUTION_ARRAY[@]}"; do
            for light_id in "${LIGHT_ID_ARRAY[@]}"; do
                for output_name in "${OUTPUT_ARRAY[@]}"; do
                    CURRENT_JOB=$((CURRENT_JOB + 1))

                    # When --subdivide is set, swap '<res>' for the actual
                    # '<res>_subdivide_<N>' directory present on disk for this
                    # (texture, shape). Step count varies per shape.
                    effective_resolution="$resolution"
                    if [ "$SUBDIVIDE" = true ]; then
                        sub_dir=$(ls -d "$SYNTH_DATA_BASE/${texture}_texture/$shape/${resolution}_subdivide_"* 2>/dev/null | head -n 1)
                        if [ -z "$sub_dir" ]; then
                            echo "  [skip] No subdivide dir for $texture/$shape/$resolution"
                            continue
                        fi
                        effective_resolution=$(basename "$sub_dir")
                    fi

                    # Construct paths
                    # Source: {synth_data_base}/{texture}_texture/{shape}/{resolution}/light_{light_id}
                    #      or {synth_data_base}/{texture}_texture/{shape}/{resolution}/decoupled_appearance
                    #      or {synth_data_base}/{texture}_texture/{shape}/{resolution}/default_light
                    if [ "$USE_DECOUPLED_APPEARANCE" = true ]; then
                        SOURCE_PATH="$SYNTH_DATA_BASE/${texture}_texture/$shape/$effective_resolution/decoupled_appearance"
                        JOB_NAME="$texture/$shape/$effective_resolution/decoupled_appearance/$output_name"
                    elif [ -n "$light_id" ]; then
                        SOURCE_PATH="$SYNTH_DATA_BASE/${texture}_texture/$shape/$effective_resolution/light_${light_id}"
                        JOB_NAME="$texture/$shape/$effective_resolution/light_${light_id}/$output_name"
                    else
                        SOURCE_PATH="$SYNTH_DATA_BASE/${texture}_texture/$shape/$effective_resolution/default_light"
                        JOB_NAME="$texture/$shape/$effective_resolution/default_light/$output_name"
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

                    # Build command. Auto-add --use_decoupled_appearance 3 (PGSR mode)
                    # when the source path is a 'decoupled_appearance/' subdir.
                    DECOUPLED_FLAG=""
                    if [ "$USE_DECOUPLED_APPEARANCE" = true ]; then
                        DECOUPLED_FLAG="--use_decoupled_appearance 3"
                    fi
                    CMD="$PYTHON3 $TRAIN_SCRIPT \
                        -s $SOURCE_PATH \
                        -m $MODEL_PATH \
                        --eval \
                        $DECOUPLED_FLAG \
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
                        mkdir -p "$MODEL_PATH"

                        if [ $MAX_PARALLEL -gt 1 ]; then
                            ASSIGNED_GPU=$((GPU_SLOT % NUM_GPUS))
                            CUDA_VISIBLE_DEVICES=$ASSIGNED_GPU $CMD > "$MODEL_PATH.train.log" 2>&1 &
                            GPU_SLOT=$((GPU_SLOT + 1))
                            RUNNING_PIDS+=($!)
                            RUNNING_JOBS+=("$JOB_NAME")
                            RUNNING_SOURCE_PATHS+=("$SOURCE_PATH")
                            RUNNING_MODEL_PATHS+=("$MODEL_PATH")
                            RUNNING_GPU_SLOTS+=("$ASSIGNED_GPU")
                            echo "  Running in background (PID: $!, GPU: $ASSIGNED_GPU)"
                            if [ "$EXTRACT_MESH" = true ]; then
                                echo "  Note: Mesh extraction will run automatically after training completes"
                            fi
                        else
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
echo "  Total time:   ${ELAPSED}s ($(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s)"
echo "  Total jobs:   $TOTAL_JOBS"
echo "  Completed:    $COMPLETED_JOBS"
echo "  Skipped:      $SKIPPED_JOBS"
echo "  Failed:       ${#FAILED_JOBS[@]}"

if [ ${#FAILED_JOBS[@]} -gt 0 ]; then
    echo ""
    echo "Failed jobs:"
    for failed in "${FAILED_JOBS[@]}"; do
        echo "  - $failed"
    done
fi

echo ""
echo "Done!"
