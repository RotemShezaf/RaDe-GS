#!/bin/bash
#
# FM propagation evaluation sweep across FPS target counts.
# (1-source polynomial variant — uses new_dataset_1_source/combined_polynomial_ring3 config.)
#
# For each (surface, texture, level, light) combination, runs
# geodesic_propagation/run_eval_propagation.py once per FPS_TARGET in the sweep
# list. Up to --max_parallel jobs run in parallel.
#
# USAGE:
#   bash scripts/polynomial/new_dataset_1_source/evaluate_scripts/run_eval_propagation_fps_sweep_all.sh [options]
#
# OPTIONS:
#   --synth_data_base DIR  Gaussian data base dir (default: TrainData/Polynomial/SyntheticColmapData)
#   --surfaces LIST        Comma-separated surfaces (default: HyperbolicParaboloid,Paraboloid,Saddle)
#   --textures LIST        Comma-separated textures (default: blue)
#   --levels LIST          Comma-separated levels (default: 02)
#   --light_ids LIST       Comma-separated light IDs (default: 0,1,2,3)
#   --outputs LIST         Comma-separated output names (default: output)
#   --fps_targets LIST     Comma-separated absolute FPS Gaussian counts to sweep
#                          (default: 5000,10000,20000,40000)
#   --node NAME            SLURM node (default: gipdeep14)
#   --time HH:MM:SS        SLURM time limit per job (default: 4:00:00)
#   --gpus N               GPUs per job (default: 1)
#   --train_config PATH    Training config YAML
#                          (default: new_dataset_1_source/combined_polynomial_ring3.yaml)
#   --model_path PATH      Model checkpoint path (optional)
#   --max_visited N        Stop propagation after N visited points (default: empty = all)
#   --refine_passes N      Post-FM refinement passes (default: 1)
#   --refine_ring1         Refine ring-1 source neighbors (default: off)
#   --max_parallel N       Max parallel jobs (default: 4)
#   --output_dir DIR       Base output dir (default: run_eval_propagation.py built-in)
#   --dry_run              Print commands without executing
#   --skip_existing        Skip if log file already exists

set -e

# ============================================================================
# Default values
# ============================================================================
SYNTH_DATA_BASE="TrainData/Polynomial/SyntheticColmapData"
SURFACES="HyperbolicParaboloid,Paraboloid,Saddle"
TEXTURES="blue"
LEVELS="02"
LIGHT_IDS="1,2"
OUTPUTS="output"
FPS_TARGETS="5000,10000,20000,40000"
TRAIN_CONFIG="/home/rotem.shezaf/RaDe-GS/models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml"
MODEL_PATH=""
MAX_VISITED=""
REFINE_PASSES="0"
REFINE_RING1=false
MAX_PARALLEL=4
OUTPUT_DIR=""
DRY_RUN=false
SKIP_EXISTING=false
CONDA_ENV="geo_splat"

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --synth_data_base)  SYNTH_DATA_BASE="$2"; shift 2 ;;
        --surfaces)         SURFACES="$2";        shift 2 ;;
        --textures)         TEXTURES="$2";        shift 2 ;;
        --levels)           LEVELS="$2";          shift 2 ;;
        --light_ids)        LIGHT_IDS="$2";       shift 2 ;;
        --outputs)          OUTPUTS="$2";         shift 2 ;;
        --fps_targets)      FPS_TARGETS="$2";     shift 2 ;;
        --train_config)     TRAIN_CONFIG="$2";    shift 2 ;;
        --model_path)       MODEL_PATH="$2";      shift 2 ;;
        --max_visited)      MAX_VISITED="$2";     shift 2 ;;
        --refine_passes)    REFINE_PASSES="$2";   shift 2 ;;
        --refine_ring1)     REFINE_RING1=true;    shift   ;;
        --max_parallel)     MAX_PARALLEL="$2";    shift 2 ;;
        --output_dir)       OUTPUT_DIR="$2";      shift 2 ;;
        --dry_run)          DRY_RUN=true;         shift   ;;
        --skip_existing)    SKIP_EXISTING=true;   shift   ;;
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
IFS=',' read -ra SURFACE_ARRAY    <<< "$SURFACES"
IFS=',' read -ra TEXTURE_ARRAY    <<< "$TEXTURES"
IFS=',' read -ra LEVEL_ARRAY      <<< "$LEVELS"
IFS=',' read -ra OUTPUT_ARRAY     <<< "$OUTPUTS"
IFS=',' read -ra FPS_TARGET_ARRAY <<< "$FPS_TARGETS"
if [ -z "$LIGHT_IDS" ]; then
    LIGHT_ID_ARRAY=("")
else
    IFS=',' read -ra LIGHT_ID_ARRAY <<< "$LIGHT_IDS"
fi

# ============================================================================
# Resolve paths
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../" && pwd)"
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/$CONDA_ENV/bin/python3"
if [ ! -x "$PYTHON3" ]; then PYTHON3=python3; fi

# ============================================================================
# Print configuration
# ============================================================================
echo "============================================================"
echo "Evaluate FM Propagation FPS Sweep (1-source polynomial)"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  Synth data base:   $SYNTH_DATA_BASE"
echo "  Surfaces:          ${SURFACE_ARRAY[*]}"
echo "  Textures:          ${TEXTURE_ARRAY[*]}"
echo "  Levels:            ${LEVEL_ARRAY[*]}"
echo "  Light IDs:         ${LIGHT_ID_ARRAY[*]:-<default_light>}"
echo "  Outputs:           ${OUTPUT_ARRAY[*]}"
echo "  FPS targets:       ${FPS_TARGET_ARRAY[*]}"
echo "  Node:              $NODE"
echo "  GPUs per job:      $GPUS"
echo "  Time limit:        $TIME"
echo "  Train config:      $TRAIN_CONFIG"
echo "  Model path:        ${MODEL_PATH:-<auto-resolve from train_config>}"
echo "  Max visited:       ${MAX_VISITED:-<all Gaussians>}"
echo "  Refine passes:     $REFINE_PASSES"
echo "  Refine ring-1:     $REFINE_RING1"
echo "  Max parallel jobs: $MAX_PARALLEL"
echo "  Output dir:        ${OUTPUT_DIR:-<run_eval_propagation.py default>}"
echo "  Skip existing:     $SKIP_EXISTING"
echo "  Dry run:           $DRY_RUN"
echo ""

# ============================================================================
# Count total jobs
# ============================================================================
TOTAL_JOBS=0
for surface in "${SURFACE_ARRAY[@]}"; do
    for texture in "${TEXTURE_ARRAY[@]}"; do
        for level in "${LEVEL_ARRAY[@]}"; do
            for light_id in "${LIGHT_ID_ARRAY[@]}"; do
                for output_name in "${OUTPUT_ARRAY[@]}"; do
                    for fps_target in "${FPS_TARGET_ARRAY[@]}"; do
                        TOTAL_JOBS=$((TOTAL_JOBS + 1))
                    done
                done
            done
        done
    done
done
echo "Total evaluation jobs: $TOTAL_JOBS"
echo ""

# ============================================================================
# Parallel execution helpers
# ============================================================================
START_TIME=$(date +%s)
CURRENT_JOB=0
COMPLETED_JOBS=0
SKIPPED_JOBS=0
FAILED_JOBS=()
RUNNING_PIDS=()
RUNNING_JOBS=()

wait_for_slot() {
    while [ ${#RUNNING_PIDS[@]} -ge $MAX_PARALLEL ]; do
        NEW_PIDS=(); NEW_JOBS=()
        for i in "${!RUNNING_PIDS[@]}"; do
            pid="${RUNNING_PIDS[$i]}"; job="${RUNNING_JOBS[$i]}"
            if kill -0 "$pid" 2>/dev/null; then
                NEW_PIDS+=("$pid"); NEW_JOBS+=("$job")
            else
                if wait "$pid"; then
                    echo "  [COMPLETED] $job"; COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
                else
                    echo "  [FAILED] $job"; FAILED_JOBS+=("$job")
                fi
            fi
        done
        RUNNING_PIDS=("${NEW_PIDS[@]}"); RUNNING_JOBS=("${NEW_JOBS[@]}")
        if [ ${#RUNNING_PIDS[@]} -ge $MAX_PARALLEL ]; then sleep 5; fi
    done
}

wait_for_all() {
    for i in "${!RUNNING_PIDS[@]}"; do
        pid="${RUNNING_PIDS[$i]}"; job="${RUNNING_JOBS[$i]}"
        if wait "$pid"; then
            echo "  [COMPLETED] $job"; COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
        else
            echo "  [FAILED] $job"; FAILED_JOBS+=("$job")
        fi
    done
    RUNNING_PIDS=(); RUNNING_JOBS=()
}

# ============================================================================
# Main loop: surfaces × textures × levels × lights × outputs × fps_targets
# ============================================================================
for surface in "${SURFACE_ARRAY[@]}"; do
    for texture in "${TEXTURE_ARRAY[@]}"; do
        for level in "${LEVEL_ARRAY[@]}"; do
            for light_id in "${LIGHT_ID_ARRAY[@]}"; do
                for output_name in "${OUTPUT_ARRAY[@]}"; do
                    for fps_target in "${FPS_TARGET_ARRAY[@]}"; do
                        CURRENT_JOB=$((CURRENT_JOB + 1))

                        if [ -n "$light_id" ]; then
                            GAUSSIAN_DIR="$SYNTH_DATA_BASE/${texture}_texture/$surface/level_${level}/light_${light_id}/$output_name"
                            JOB_NAME="$texture/$surface/level_${level}/light_${light_id}/fps_${fps_target}"
                        else
                            GAUSSIAN_DIR="$SYNTH_DATA_BASE/${texture}_texture/$surface/level_${level}/default_light/$output_name"
                            JOB_NAME="$texture/$surface/level_${level}/default_light/fps_${fps_target}"
                        fi

                        LOG_FILE="${GAUSSIAN_DIR}.eval_propagation_fps${fps_target}.log"

                        echo "============================================================"
                        echo "[$CURRENT_JOB/$TOTAL_JOBS] $JOB_NAME"
                        echo "  Gaussian dir: $GAUSSIAN_DIR"
                        echo "  FPS target:   $fps_target"
                        echo "  Log file:     $LOG_FILE"
                        echo "============================================================"

                        if [ ! -d "$GAUSSIAN_DIR" ]; then
                            echo "  Warning: Gaussian dir not found, skipping..."
                            echo "           Expected: $GAUSSIAN_DIR"
                            FAILED_JOBS+=("$JOB_NAME (missing gaussian dir)")
                            echo ""; continue
                        fi

                        if [ "$SKIP_EXISTING" = true ] && [ -f "$LOG_FILE" ]; then
                            echo "  Skipping: Log already exists"
                            SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
                            echo ""; continue
                        fi

                        PYTHON_CMD="cd $SCRIPT_DIR && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
$PYTHON3 geodesic_propagation/run_eval_propagation.py \
  --gaussian_dir $GAUSSIAN_DIR \
  --train_config $TRAIN_CONFIG \
  --fps_target $fps_target"
                        [ -n "$MODEL_PATH" ]        && PYTHON_CMD="$PYTHON_CMD --model_path $MODEL_PATH"
                        [ -n "$MAX_VISITED" ]       && PYTHON_CMD="$PYTHON_CMD --max_visited $MAX_VISITED"
                        [ "$REFINE_PASSES" != "0" ] && PYTHON_CMD="$PYTHON_CMD --refine_passes $REFINE_PASSES"
                        [ "$REFINE_RING1" = true ]  && PYTHON_CMD="$PYTHON_CMD --refine_ring1"
                        [ -n "$OUTPUT_DIR" ]        && PYTHON_CMD="$PYTHON_CMD --output_dir $OUTPUT_DIR"

                        if [ "$DRY_RUN" = true ]; then
                            echo "  [DRY RUN] bash -c \"... run_eval_propagation.py --gaussian_dir $GAUSSIAN_DIR --fps_target $fps_target ...\""
                            echo "  [DRY RUN] Log: $LOG_FILE"
                        else
                            if [ $MAX_PARALLEL -gt 1 ]; then wait_for_slot; fi
                            echo "  Starting evaluation..."
                            bash -c "$PYTHON_CMD" > "$LOG_FILE" 2>&1 &
                            local_pid=$!
                            RUNNING_PIDS+=($local_pid); RUNNING_JOBS+=("$JOB_NAME")
                            echo "  Running in background (PID: $local_pid)"
                        fi

                        echo ""
                    done
                done
            done
        done
    done
done

# ============================================================================
# Wait for remaining jobs + summary
# ============================================================================
if [ "$DRY_RUN" = false ] && [ ${#RUNNING_PIDS[@]} -gt 0 ]; then
    echo "Waiting for remaining jobs to complete..."
    wait_for_all
fi

END_TIME=$(date +%s); ELAPSED=$((END_TIME - START_TIME))
echo "============================================================"
echo "Evaluate FM Propagation FPS Sweep – Complete (1-source polynomial)"
echo "============================================================"
echo "  Total time: ${ELAPSED}s ($(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s)"
echo "  Total jobs:  $TOTAL_JOBS"
echo "  Completed:   $COMPLETED_JOBS"
echo "  Skipped:     $SKIPPED_JOBS"
echo "  Failed:      ${#FAILED_JOBS[@]}"
if [ ${#FAILED_JOBS[@]} -gt 0 ]; then
    echo ""; echo "Failed jobs:"
    for failed in "${FAILED_JOBS[@]}"; do echo "  - $failed"; done
fi
echo ""; echo "Done!"
