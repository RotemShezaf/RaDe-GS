#!/bin/bash
#
# Smart Train + Mesh Extraction for all TOSCA shapes
#
# Compared to train_tosca_all.sh, this script adds three smart behaviours:
#   1. Skips any shape+resolution combination that has no mesh in
#      TrainData/TOSCA/processed/<shape>/mesh_<resolution>_*.ply
#   2. Resumes training from the latest .pth checkpoint when training is
#      incomplete; skips training entirely when chkpnt<ITERATIONS>.txt exists.
#   3. Runs mesh extraction only when:
#        a) training was just performed in this run, OR
#        b) recon_clean.ply does not yet exist in the model directory.
#
# USAGE:
#   bash scripts/tosca/train_gaussians/train_tosca_smart.sh [options]
#
# OPTIONS:
#   --processed_base DIR       Processed TOSCA root (default: TrainData/TOSCA/processed)
#   --synth_data_base DIR      Synthetic COLMAP data base (default: TrainData/TOSCA/SyntheticColmapData)
#   --shapes LIST              Comma-separated shape names (default: auto from tosca_animal_map.sh)
#   --animals LIST             Animal names WITHOUT index; expands to all indexed shapes
#   --textures LIST            Comma-separated texture names (default: blue)
#   --colmap_resolutions LIST  Comma-separated resolution levels (default: high_res,low_res)
#   --outputs LIST             Comma-separated output names (default: output)
#   --light_ids LIST           Comma-separated light IDs
#   --use_decoupled_appearance Use 'decoupled_appearance' subdirs (default: true)
#   --iterations N             Training iterations (default: 30000)
#   --max_parallel N           Maximum parallel jobs (default: 3)
#   --dry_run                  Print commands without executing
#   --extra_args ARGS          Extra arguments forwarded to train.py
#
# EXAMPLES:
#   bash scripts/tosca/train_gaussians/train_tosca_smart.sh
#   bash scripts/tosca/train_gaussians/train_tosca_smart.sh --dry_run
#   bash scripts/tosca/train_gaussians/train_tosca_smart.sh --shapes cat0,cat2 --textures blue

# set -e removed: complex parallel scripts can have deliberate non-zero exits
# (e.g. wait returning 127 for already-reaped PIDs, kill -0 on finished jobs).
# All critical paths have explicit if/else error checking instead.
set -u

# Load animal→index map and expand_animals() helper
source "$(dirname "${BASH_SOURCE[0]}")/../tosca_animal_map.sh"

# ============================================================================
# Default values
# ============================================================================
PROCESSED_BASE="TrainData/TOSCA/processed"
SYNTH_DATA_BASE="TrainData/TOSCA/SyntheticColmapData"
SHAPES=""
ANIMALS="cat,centaur,david,dog,gorilla,horse,lioness,michael,seahorse,shark,victoria,wolf"
TEXTURES="blue"
COLMAP_RESOLUTIONS="high_res,low_res"
OUTPUTS="output"
LIGHT_IDS="0,1,2,3,4"
USE_DECOUPLED_APPEARANCE=true
ITERATIONS=30000
MAX_PARALLEL=3
DRY_RUN=false
EXTRA_ARGS=""

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --processed_base)       PROCESSED_BASE="$2";              shift 2 ;;
        --synth_data_base)      SYNTH_DATA_BASE="$2";             shift 2 ;;
        --shapes)               SHAPES="$2";                      shift 2 ;;
        --animals)              ANIMALS="$2";                     shift 2 ;;
        --textures)             TEXTURES="$2";                    shift 2 ;;
        --colmap_resolutions)   COLMAP_RESOLUTIONS="$2";          shift 2 ;;
        --outputs)              OUTPUTS="$2";                     shift 2 ;;
        --light_ids)            LIGHT_IDS="$2";                   shift 2 ;;
        --use_decoupled_appearance) USE_DECOUPLED_APPEARANCE=true; shift ;;
        --no_decoupled_appearance)  USE_DECOUPLED_APPEARANCE=false; shift ;;
        --iterations)           ITERATIONS="$2";                  shift 2 ;;
        --max_parallel)         MAX_PARALLEL="$2";                shift 2 ;;
        --dry_run)              DRY_RUN=true;                     shift   ;;
        --extra_args)           EXTRA_ARGS="$2";                  shift 2 ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ============================================================================
# Setup paths and Python interpreter
# ============================================================================
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

TRAIN_SCRIPT="$PROJECT_ROOT/train.py"
MESH_EXTRACT_SCRIPT="$PROJECT_ROOT/mesh_extract_tetrahedra.py"
EVAL_QUALITY_SCRIPT="$PROJECT_ROOT/scripts/evaluate_gaussian_mesh_quality.py"

for f in "$TRAIN_SCRIPT" "$MESH_EXTRACT_SCRIPT" "$EVAL_QUALITY_SCRIPT"; do
    [ -f "$f" ] || { echo "Error: script not found: $f"; exit 1; }
done

CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/geo_splat/bin/python3"
[ -x "$PYTHON3" ] || PYTHON3=python3

# ============================================================================
# Expand animals → shape list
# ============================================================================
if [ -n "$ANIMALS" ]; then
    SHAPES="$(expand_animals "$ANIMALS")"
    [ -n "$SHAPES" ] || { echo "Error: No shapes found for animals: $ANIMALS"; exit 1; }
    echo "Expanded animals '$ANIMALS' -> shapes: $SHAPES"
fi

# ============================================================================
# Convert comma-separated lists to arrays
# ============================================================================
IFS=',' read -ra SHAPE_ARRAY        <<< "$SHAPES"
IFS=',' read -ra TEXTURE_ARRAY      <<< "$TEXTURES"
IFS=',' read -ra RESOLUTION_ARRAY   <<< "$COLMAP_RESOLUTIONS"
IFS=',' read -ra OUTPUT_ARRAY       <<< "$OUTPUTS"

if [ "$USE_DECOUPLED_APPEARANCE" = true ]; then
    LIGHT_ID_ARRAY=("__decoupled__")
elif [ -z "$LIGHT_IDS" ]; then
    LIGHT_ID_ARRAY=("")
else
    IFS=',' read -ra LIGHT_ID_ARRAY <<< "$LIGHT_IDS"
fi

# ============================================================================
# GPU detection
# ============================================================================
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
[ "$NUM_GPUS" -lt 1 ] && NUM_GPUS=1

# Never schedule more parallel jobs than available GPUs (prevents CUDA OOM)
if [ "$MAX_PARALLEL" -gt "$NUM_GPUS" ]; then
    echo "  [INFO] Clamping MAX_PARALLEL from $MAX_PARALLEL → $NUM_GPUS (NUM_GPUS)"
    MAX_PARALLEL=$NUM_GPUS
fi

# ============================================================================
# Print configuration
# ============================================================================
echo "============================================================"
echo "Smart TOSCA Training + Mesh Extraction"
echo "============================================================"
echo "  Processed base:      $PROCESSED_BASE"
echo "  Synth data base:     $SYNTH_DATA_BASE"
echo "  Textures:            ${TEXTURE_ARRAY[*]}"
echo "  Resolutions:         ${RESOLUTION_ARRAY[*]}"
echo "  Shapes:              ${SHAPE_ARRAY[*]}"
echo "  Outputs:             ${OUTPUT_ARRAY[*]}"
echo "  Iterations:          $ITERATIONS"
echo "  Max parallel:        $MAX_PARALLEL"
echo "  GPUs detected:       $NUM_GPUS"
echo "  Dry run:             $DRY_RUN"
echo ""

# ============================================================================
# Core per-job function
# Handles: processed-mesh check, smart train (skip/resume/fresh), smart mesh
# All output is written to stdout/stderr of this subprocess.
# Returns 0 on success (including deliberate skips), 1 on failure.
# ============================================================================
run_single_job() {
    local shape="$1"
    local texture="$2"
    local resolution="$3"
    local light_id="$4"
    local output_name="$5"
    local gpu_id="$6"

    export CUDA_VISIBLE_DEVICES="$gpu_id"

    # --- Construct paths ---
    if [ "$USE_DECOUPLED_APPEARANCE" = true ]; then
        SOURCE_PATH="$SYNTH_DATA_BASE/${texture}_texture/$shape/$resolution/decoupled_appearance"
        JOB_NAME="$texture/$shape/$resolution/decoupled_appearance/$output_name"
    elif [ -n "$light_id" ]; then
        SOURCE_PATH="$SYNTH_DATA_BASE/${texture}_texture/$shape/$resolution/light_${light_id}"
        JOB_NAME="$texture/$shape/$resolution/light_${light_id}/$output_name"
    else
        SOURCE_PATH="$SYNTH_DATA_BASE/${texture}_texture/$shape/$resolution/default_light"
        JOB_NAME="$texture/$shape/$resolution/default_light/$output_name"
    fi
    MODEL_PATH="$SOURCE_PATH/$output_name"

    echo "------------------------------------------------------------"
    echo "JOB: $JOB_NAME  [GPU $gpu_id]"

    # --- 1. Check processed mesh exists for this shape+resolution ---
    if ! ls "$PROCESSED_BASE/$shape/mesh_${resolution}_"*.ply > /dev/null 2>&1; then
        echo "  [SKIP] No ${resolution} mesh in $PROCESSED_BASE/$shape/ — skipping"
        return 0
    fi

    # --- 2. Check source (rendered COLMAP) data exists and has images ---
    local img_count
    img_count=$(ls "$SOURCE_PATH/images/" 2>/dev/null | wc -l)
    if [ ! -d "$SOURCE_PATH" ] || [ "$img_count" -eq 0 ]; then
        echo "  [SKIP] Source not rendered yet (images: ${img_count:-0}): $SOURCE_PATH"
        return 0
    fi

    mkdir -p "$MODEL_PATH"

    # --- 3. Training: skip / resume / fresh ---
    local training_ran=false
    local train_done_marker="$MODEL_PATH/chkpnt${ITERATIONS}.txt"

    if [ -f "$train_done_marker" ]; then
        echo "  [TRAIN] Already done (found chkpnt${ITERATIONS}.txt) — skipping"
    else
        # Find latest .pth checkpoint for potential resume
        local latest_ckpt
        latest_ckpt=$(ls -t "$MODEL_PATH"/chkpnt*.pth 2>/dev/null | head -1 || true)

        local train_cmd="$PYTHON3 $TRAIN_SCRIPT \
            -s $SOURCE_PATH \
            -m $MODEL_PATH \
            --eval \
            --iterations $ITERATIONS"

        # Pass --use_decoupled_appearance 3 (PGSR mode) when training on a
        # 'decoupled_appearance/' rendered dataset. The training-side flag
        # is INT (0=NO, 1=GS, 2=GOF, 3=PGSR) - see arguments/__init__.py.
        if [ "$USE_DECOUPLED_APPEARANCE" = true ]; then
            train_cmd="$train_cmd --use_decoupled_appearance 3"
        fi

        if [ -n "$latest_ckpt" ]; then
            echo "  [TRAIN] Resuming from checkpoint: $(basename "$latest_ckpt")"
            train_cmd="$train_cmd --start_checkpoint $latest_ckpt"
        else
            echo "  [TRAIN] Starting fresh"
        fi

        if [ "$DRY_RUN" = true ]; then
            echo "  [DRY RUN] $train_cmd $EXTRA_ARGS"
            training_ran=true
        else
            if eval "$train_cmd $EXTRA_ARGS"; then
                echo "  [TRAIN] Done: $JOB_NAME"
                training_ran=true
            else
                echo "  [TRAIN FAILED] $JOB_NAME"
                return 1
            fi
        fi
    fi

    # --- 4. Mesh extraction: run if training just ran OR mesh missing ---
    local mesh_done="$MODEL_PATH/recon_clean.ply"

    if [ -f "$mesh_done" ] && [ "$training_ran" = false ]; then
        echo "  [MESH] Already done (recon_clean.ply exists) — skipping"
    else
        if [ -f "$mesh_done" ]; then
            echo "  [MESH] Re-extracting because training was re-run"
        else
            echo "  [MESH] Extracting (recon_clean.ply missing)"
        fi

        local mesh_cmd="$PYTHON3 $MESH_EXTRACT_SCRIPT \
            -s $SOURCE_PATH \
            -m $MODEL_PATH \
            --eval"

        if [ "$DRY_RUN" = true ]; then
            echo "  [DRY RUN] $mesh_cmd"
        else
            if eval "$mesh_cmd"; then
                echo "  [MESH] Done: $JOB_NAME"
            else
                echo "  [MESH FAILED] $JOB_NAME"
                return 1
            fi
        fi
    fi

    # --- 5. Quality evaluation: generate quality_report.json ---
    local report_file="$MODEL_PATH/quality_report.json"
    if [ -f "$MODEL_PATH/recon.ply" ] || [ -f "$MODEL_PATH/recon_clean.ply" ]; then
        echo "  [EVAL] Running Gaussian-mesh quality evaluation"
        local eval_cmd="$PYTHON3 $EVAL_QUALITY_SCRIPT \
            --output_dir $MODEL_PATH \
            --iteration $ITERATIONS"
        if [ "$DRY_RUN" = true ]; then
            echo "  [DRY RUN] $eval_cmd"
        else
            if eval "$eval_cmd"; then
                echo "  [EVAL] Report saved: $report_file"
            else
                echo "  [EVAL WARN] Quality evaluation failed (non-fatal): $JOB_NAME"
            fi
        fi
    else
        echo "  [EVAL] No reconstructed mesh found — skipping quality evaluation"
    fi

    return 0
}

export -f run_single_job
export PROCESSED_BASE SYNTH_DATA_BASE PYTHON3 TRAIN_SCRIPT MESH_EXTRACT_SCRIPT EVAL_QUALITY_SCRIPT
export ITERATIONS EXTRA_ARGS DRY_RUN USE_DECOUPLED_APPEARANCE

# ============================================================================
# Parallel job manager
# ============================================================================
RUNNING_PIDS=()
RUNNING_JOBS=()
RUNNING_GPU_SLOTS=()
COMPLETED=0
SKIPPED=0
FAILED_JOBS=()

# Initialize free GPU queue: [0, 1, 2, ...]
FREE_GPU_SLOTS=()
for ((g=0; g<NUM_GPUS; g++)); do FREE_GPU_SLOTS+=($g); done

# Sets ASSIGNED_GPU and removes it from FREE_GPU_SLOTS (no subshell)
_pop_gpu_slot() {
    ASSIGNED_GPU="${FREE_GPU_SLOTS[0]}"
    FREE_GPU_SLOTS=("${FREE_GPU_SLOTS[@]:1}")
}

# Release a GPU slot back to the pool
_release_gpu_slot() {
    FREE_GPU_SLOTS+=("$1")
}

wait_for_slot() {
    while [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ] || [ ${#FREE_GPU_SLOTS[@]} -eq 0 ]; do
        local NEW_PIDS=() NEW_JOBS=() NEW_GPU_SLOTS=()
        for i in "${!RUNNING_PIDS[@]}"; do
            local pid="${RUNNING_PIDS[$i]}" job="${RUNNING_JOBS[$i]}" gpu_slot="${RUNNING_GPU_SLOTS[$i]}"
            if kill -0 "$pid" 2>/dev/null; then
                NEW_PIDS+=("$pid"); NEW_JOBS+=("$job"); NEW_GPU_SLOTS+=("$gpu_slot")
            else
                _release_gpu_slot "$gpu_slot"
                if wait "$pid"; then
                    echo "  [DONE] $job"
                    COMPLETED=$((COMPLETED + 1))
                else
                    echo "  [FAILED] $job"
                    FAILED_JOBS+=("$job")
                fi
            fi
        done
        RUNNING_PIDS=("${NEW_PIDS[@]}")
        RUNNING_JOBS=("${NEW_JOBS[@]}")
        RUNNING_GPU_SLOTS=("${NEW_GPU_SLOTS[@]}")
        if [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ] || [ ${#FREE_GPU_SLOTS[@]} -eq 0 ]; then
            sleep 5
        fi
    done
    return 0
}

wait_for_all() {
    for i in "${!RUNNING_PIDS[@]}"; do
        local pid="${RUNNING_PIDS[$i]}" job="${RUNNING_JOBS[$i]}"
        if wait "$pid"; then
            echo "  [DONE] $job"
            COMPLETED=$((COMPLETED + 1))
        else
            echo "  [FAILED] $job"
            FAILED_JOBS+=("$job")
        fi
    done
    RUNNING_PIDS=(); RUNNING_JOBS=(); RUNNING_GPU_SLOTS=()
}

# ============================================================================
# Main loop
# ============================================================================
START_TIME=$(date +%s)
CURRENT_JOB=0

for shape in "${SHAPE_ARRAY[@]}"; do
    for texture in "${TEXTURE_ARRAY[@]}"; do
        for resolution in "${RESOLUTION_ARRAY[@]}"; do
            for light_id in "${LIGHT_ID_ARRAY[@]}"; do
                for output_name in "${OUTPUT_ARRAY[@]}"; do
                    CURRENT_JOB=$((CURRENT_JOB + 1))

                    # Build job name for display (mirrors run_single_job logic)
                    if [ "$USE_DECOUPLED_APPEARANCE" = true ]; then
                        JOB_NAME="$texture/$shape/$resolution/decoupled_appearance/$output_name"
                    elif [ -n "$light_id" ]; then
                        JOB_NAME="$texture/$shape/$resolution/light_${light_id}/$output_name"
                    else
                        JOB_NAME="$texture/$shape/$resolution/default_light/$output_name"
                    fi

                    LOG_DIR="$PROJECT_ROOT/logs/train_tosca_smart"
                    mkdir -p "$LOG_DIR"
                    LOG_FILE="$LOG_DIR/${texture}_${shape}_${resolution}_${output_name}.log"

                    if [ "$MAX_PARALLEL" -gt 1 ]; then
                        wait_for_slot
                        _pop_gpu_slot  # sets ASSIGNED_GPU
                        # Run entire job (train + mesh) in background subshell
                        (run_single_job "$shape" "$texture" "$resolution" \
                            "$light_id" "$output_name" "$ASSIGNED_GPU") \
                            >> "$LOG_FILE" 2>&1 &
                        RUNNING_PIDS+=($!)
                        RUNNING_JOBS+=("$JOB_NAME")
                        RUNNING_GPU_SLOTS+=("$ASSIGNED_GPU")
                        echo "[$CURRENT_JOB] Launched: $JOB_NAME  (PID $!  GPU $ASSIGNED_GPU  log: $LOG_FILE)"
                    else
                        _pop_gpu_slot  # sets ASSIGNED_GPU
                        echo "============================================================"
                        echo "[$CURRENT_JOB] $JOB_NAME  [GPU $ASSIGNED_GPU]"
                        echo "============================================================"
                        if run_single_job "$shape" "$texture" "$resolution" \
                                "$light_id" "$output_name" "$ASSIGNED_GPU"; then
                            COMPLETED=$((COMPLETED + 1))
                        else
                            FAILED_JOBS+=("$JOB_NAME")
                        fi
                        _release_gpu_slot "$ASSIGNED_GPU"
                    fi

                done
            done
        done
    done
done

# Wait for remaining parallel jobs
if [ "$MAX_PARALLEL" -gt 1 ]; then
    wait_for_all
fi

# ============================================================================
# Summary
# ============================================================================
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo ""
echo "============================================================"
echo "All jobs complete"
echo "============================================================"
echo "  Total time:   ${ELAPSED}s ($(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s)"
echo "  Total jobs:   $CURRENT_JOB"
echo "  Completed:    $COMPLETED"
echo "  Failed:       ${#FAILED_JOBS[@]}"

if [ ${#FAILED_JOBS[@]} -gt 0 ]; then
    echo ""
    echo "Failed jobs:"
    for j in "${FAILED_JOBS[@]}"; do echo "  - $j"; done
fi

echo ""
echo "Done!"
