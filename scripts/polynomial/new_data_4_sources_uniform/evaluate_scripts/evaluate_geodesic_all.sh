#!/bin/bash
#
# Evaluate geodesic distance propagation (Fast Marching) for all scene combinations.
# (new_data_4_sources_uniform variant)
#
# Iterates over surfaces × textures × levels × light_ids × outputs, derives the
# Gaussian output directory per combination, and runs
# geodesic_propagation/evaluate_geodesic.py in parallel (up to --max_parallel jobs).
#
# USAGE:
#   bash scripts/polynomial/new_data_4_sources_uniform/evaluate_scripts/evaluate_geodesic_all.sh [options]
#
# OPTIONS:
#   --synth_data_base DIR  Gaussian data base dir (default: TrainData/Polynomial/SyntheticColmapData)
#   --surfaces LIST        Comma-separated surface types (default: HyperbolicParaboloid)
#   --textures LIST        Comma-separated texture names (default: blue)
#   --levels LIST          Comma-separated colmap levels (default: 02,03,04)
#   --light_ids LIST       Comma-separated light IDs (default: 0,1,2,3)
#   --outputs LIST         Comma-separated output names (default: output)
#   --surface_textures MAP Per-surface textures (format: "Surface1:tex1,tex2;Surface2:tex3")
#   --surface_outputs MAP  Per-surface outputs (format: "Surface1:out1,out2;Surface2:out3")
#   --node NAME            SLURM node (default: gipdeep10)
#   --time HH:MM:SS        SLURM time limit (default: 4:00:00)
#   --gpus N               Number of GPUs per job (default: 1)
#   --train_config PATH    Training config YAML (default: combined_polynomial_ring3.yaml)
#   --model_path PATH      Model checkpoint path (optional)
#   --source_indices IDX   Comma-separated source indices (optional)
#   --refine_passes N      Post-FM refinement passes (default: 2)
#   --max_parallel N       Max parallel jobs (default: 4)
#   --dry_run              Print commands without executing
#   --skip_existing        Skip if log file already exists

set -e

# ============================================================================
# Default values
# ============================================================================
SYNTH_DATA_BASE="TrainData/Polynomial/SyntheticColmapData"
SURFACES="HyperbolicParaboloid"
TEXTURES="blue"
LEVELS="02,03,04"
LIGHT_IDS="0,1,2,3"
OUTPUTS="output"
SURFACE_TEXTURES=""
SURFACE_OUTPUTS=""
NODE="gipdeep10"
TIME="4:00:00"
GPUS=1
TRAIN_CONFIG="/home/rotem.shezaf/RaDe-GS/models/configs/new_data_4_sources_uniform/combined_polynomial_ring3.yaml"
MODEL_PATH=""
SOURCE_INDICES=""
REFINE_PASSES="2"
MAX_PARALLEL=4
DRY_RUN=false
SKIP_EXISTING=false
CONDA_ENV="geo_splat"
CPUS_PER_GPU=6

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
        --surface_textures) SURFACE_TEXTURES="$2"; shift 2 ;;
        --surface_outputs)  SURFACE_OUTPUTS="$2"; shift 2 ;;
        --node)             NODE="$2";            shift 2 ;;
        --time)             TIME="$2";            shift 2 ;;
        --gpus)             GPUS="$2";            shift 2 ;;
        --train_config)     TRAIN_CONFIG="$2";    shift 2 ;;
        --model_path)       MODEL_PATH="$2";      shift 2 ;;
        --source_indices)   SOURCE_INDICES="$2";  shift 2 ;;
        --refine_passes)    REFINE_PASSES="$2";   shift 2 ;;
        --max_parallel)     MAX_PARALLEL="$2";    shift 2 ;;
        --dry_run)          DRY_RUN=true;         shift   ;;
        --skip_existing)    SKIP_EXISTING=true;   shift   ;;
        --help|-h)
            sed -n '2,/^$/p' "$0" | grep '^#' | sed 's/^# \?//'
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
IFS=',' read -ra LEVEL_ARRAY   <<< "$LEVELS"
IFS=',' read -ra OUTPUT_ARRAY  <<< "$OUTPUTS"

if [ -z "$LIGHT_IDS" ]; then
    LIGHT_ID_ARRAY=("")
else
    IFS=',' read -ra LIGHT_ID_ARRAY <<< "$LIGHT_IDS"
fi

# Parse per-surface textures
declare -A SURFACE_TEXTURE_MAP
if [ -n "$SURFACE_TEXTURES" ]; then
    IFS=';' read -ra SURFACE_TEX_PAIRS <<< "$SURFACE_TEXTURES"
    for pair in "${SURFACE_TEX_PAIRS[@]}"; do
        SURFACE_TEXTURE_MAP["${pair%%:*}"]="${pair#*:}"
    done
fi

# Parse per-surface outputs
declare -A SURFACE_OUTPUT_MAP
if [ -n "$SURFACE_OUTPUTS" ]; then
    IFS=';' read -ra SURFACE_OUT_PAIRS <<< "$SURFACE_OUTPUTS"
    for pair in "${SURFACE_OUT_PAIRS[@]}"; do
        SURFACE_OUTPUT_MAP["${pair%%:*}"]="${pair#*:}"
    done
fi

get_textures_for_surface() {
    local surface="$1"
    echo "${SURFACE_TEXTURE_MAP[$surface]:-$TEXTURES}"
}

get_outputs_for_surface() {
    local surface="$1"
    echo "${SURFACE_OUTPUT_MAP[$surface]:-$OUTPUTS}"
}

# ============================================================================
# Resolve paths
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../" && pwd)"
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/$CONDA_ENV/bin/python3"
if [ ! -x "$PYTHON3" ]; then PYTHON3=python3; fi

# GPU gres flag (empty when GPUS=0)
GRES_FLAG=""
if [ "$GPUS" -gt 0 ]; then GRES_FLAG="--gres=gpu:$GPUS"; fi

# ============================================================================
# Print configuration
# ============================================================================
echo "============================================================"
echo "Evaluate Geodesic (All Combinations) – new_data_4_sources_uniform"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  Synth data base:   $SYNTH_DATA_BASE"
echo "  Surfaces:          ${SURFACE_ARRAY[*]}"
echo "  Textures:          ${TEXTURE_ARRAY[*]}"
echo "  Levels:            ${LEVEL_ARRAY[*]}"
echo "  Light IDs:         ${LIGHT_ID_ARRAY[*]:-<default_light>}"
echo "  Outputs:           ${OUTPUT_ARRAY[*]}"
echo "  Node:              $NODE"
echo "  GPUs:              $GPUS"
echo "  Time limit:        $TIME"
echo "  Train config:      $TRAIN_CONFIG"
echo "  Model path:        ${MODEL_PATH:-<default>}"
echo "  Source indices:    ${SOURCE_INDICES:-<default>}"
echo "  Refine passes:     $REFINE_PASSES"
echo "  Max parallel jobs: $MAX_PARALLEL"
echo "  Skip existing:     $SKIP_EXISTING"
echo "  Dry run:           $DRY_RUN"
echo ""

# ============================================================================
# Count total jobs
# ============================================================================
TOTAL_JOBS=0
for surface in "${SURFACE_ARRAY[@]}"; do
    IFS=',' read -ra tex_array <<< "$(get_textures_for_surface "$surface")"
    IFS=',' read -ra out_array <<< "$(get_outputs_for_surface "$surface")"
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
        NEW_PIDS=()
        NEW_JOBS=()
        for i in "${!RUNNING_PIDS[@]}"; do
            pid="${RUNNING_PIDS[$i]}"
            job="${RUNNING_JOBS[$i]}"
            if kill -0 "$pid" 2>/dev/null; then
                NEW_PIDS+=("$pid")
                NEW_JOBS+=("$job")
            else
                if wait "$pid"; then
                    echo "  [COMPLETED] $job"
                    COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
                else
                    echo "  [FAILED] $job"
                    FAILED_JOBS+=("$job")
                fi
            fi
        done
        RUNNING_PIDS=("${NEW_PIDS[@]}")
        RUNNING_JOBS=("${NEW_JOBS[@]}")
        if [ ${#RUNNING_PIDS[@]} -ge $MAX_PARALLEL ]; then
            sleep 5
        fi
    done
}

wait_for_all() {
    for i in "${!RUNNING_PIDS[@]}"; do
        pid="${RUNNING_PIDS[$i]}"
        job="${RUNNING_JOBS[$i]}"
        if wait "$pid"; then
            echo "  [COMPLETED] $job"
            COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
        else
            echo "  [FAILED] $job"
            FAILED_JOBS+=("$job")
        fi
    done
    RUNNING_PIDS=()
    RUNNING_JOBS=()
}

# ============================================================================
# Main loop
# ============================================================================
for surface in "${SURFACE_ARRAY[@]}"; do
    IFS=',' read -ra tex_array <<< "$(get_textures_for_surface "$surface")"
    IFS=',' read -ra out_array <<< "$(get_outputs_for_surface "$surface")"

    for texture in "${tex_array[@]}"; do
        for level in "${LEVEL_ARRAY[@]}"; do
            for light_id in "${LIGHT_ID_ARRAY[@]}"; do
                for output_name in "${out_array[@]}"; do
                    CURRENT_JOB=$((CURRENT_JOB + 1))

                    if [ -n "$light_id" ]; then
                        GAUSSIAN_DIR="$SYNTH_DATA_BASE/${texture}_texture/$surface/level_${level}/light_${light_id}/$output_name"
                        JOB_NAME="$texture/$surface/level_${level}/light_${light_id}/$output_name"
                    else
                        GAUSSIAN_DIR="$SYNTH_DATA_BASE/${texture}_texture/$surface/level_${level}/default_light/$output_name"
                        JOB_NAME="$texture/$surface/level_${level}/default_light/$output_name"
                    fi

                    LOG_FILE="${GAUSSIAN_DIR}.eval_geodesic.log"

                    echo "============================================================"
                    echo "[$CURRENT_JOB/$TOTAL_JOBS] $JOB_NAME"
                    echo "  Gaussian dir: $GAUSSIAN_DIR"
                    echo "  Log file:     $LOG_FILE"
                    echo "============================================================"

                    if [ ! -d "$GAUSSIAN_DIR" ]; then
                        echo "  Warning: Gaussian dir not found, skipping..."
                        echo "           Expected: $GAUSSIAN_DIR"
                        FAILED_JOBS+=("$JOB_NAME (missing gaussian dir)")
                        echo ""
                        continue
                    fi

                    if [ "$SKIP_EXISTING" = true ] && [ -f "$LOG_FILE" ]; then
                        echo "  Skipping: Log already exists"
                        SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
                        echo ""
                        continue
                    fi

                    # Build Python command
                    PYTHON_CMD="cd $SCRIPT_DIR && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
$PYTHON3 geodesic_propagation/evaluate_geodesic.py \
  --gaussian_output $GAUSSIAN_DIR"
                    if [[ -n "$TRAIN_CONFIG" ]];    then PYTHON_CMD="$PYTHON_CMD --train_config $TRAIN_CONFIG"; fi
                    if [[ -n "$MODEL_PATH" ]];      then PYTHON_CMD="$PYTHON_CMD --model_path $MODEL_PATH"; fi
                    if [[ -n "$SOURCE_INDICES" ]];  then PYTHON_CMD="$PYTHON_CMD --source_indices $SOURCE_INDICES"; fi
                    if [[ "$REFINE_PASSES" != "0" ]]; then PYTHON_CMD="$PYTHON_CMD --refine_passes $REFINE_PASSES"; fi

                    if [ "$DRY_RUN" = true ]; then
                        echo "  [DRY RUN] srun --nodelist=$NODE $GRES_FLAG --cpus-per-task=$CPUS_PER_GPU --time=$TIME \\"
                        echo "              bash -c \"... evaluate_geodesic.py --gaussian_output $GAUSSIAN_DIR ...\""
                        echo "  [DRY RUN] Log: $LOG_FILE"
                    else
                        if [ $MAX_PARALLEL -gt 1 ]; then
                            wait_for_slot
                        fi
                        echo "  Starting evaluation..."
                        # shellcheck disable=SC2086
                        srun --nodelist="$NODE" $GRES_FLAG \
                            --cpus-per-task="$CPUS_PER_GPU" \
                            --time="$TIME" \
                            bash -c "$PYTHON_CMD" > "$LOG_FILE" 2>&1 &
                        local_pid=$!
                        RUNNING_PIDS+=($local_pid)
                        RUNNING_JOBS+=("$JOB_NAME")
                        echo "  Running in background (PID: $local_pid)"
                    fi

                    echo ""
                done
            done
        done
    done
done

# ============================================================================
# Wait for remaining jobs
# ============================================================================
if [ "$DRY_RUN" = false ] && [ ${#RUNNING_PIDS[@]} -gt 0 ]; then
    echo "Waiting for remaining jobs to complete..."
    wait_for_all
fi

# ============================================================================
# Summary
# ============================================================================
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo "============================================================"
echo "Evaluate Geodesic – All Combinations Complete"
echo "============================================================"
echo "  Total time: ${ELAPSED}s ($(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s)"
echo "  Total jobs:  $TOTAL_JOBS"
echo "  Completed:   $COMPLETED_JOBS"
echo "  Skipped:     $SKIPPED_JOBS"
echo "  Failed:      ${#FAILED_JOBS[@]}"

if [ ${#FAILED_JOBS[@]} -gt 0 ]; then
    echo ""
    echo "Failed jobs:"
    for failed in "${FAILED_JOBS[@]}"; do
        echo "  - $failed"
    done
fi

echo ""
echo "Done!"
