#!/bin/bash
#
# FM propagation evaluation for all scene combinations — new_dataset_1_source.
# (polynomial variant, 1-source model)
#
# Iterates over surfaces × textures × levels × light_ids × outputs, derives the
# Gaussian output directory per combination, and runs
# geodesic_propagation/run_eval_propagation.py in parallel (up to --max_parallel jobs).
#
# USAGE:
#   bash scripts/polynomial/new_dataset_1_source/evaluate_scripts/run_eval_propagation_all.sh [options]
#
# OPTIONS:
#   --synth_data_base DIR  Gaussian data base dir (default: TrainData/Polynomial/SyntheticColmapData)
#   --surfaces LIST        Comma-separated surface types (default: HyperbolicParaboloid,Paraboloid,Saddle)
#   --textures LIST        Comma-separated texture names (default: blue)
#   --levels LIST          Comma-separated colmap levels (default: 02,03,04)
#   --light_ids LIST       Comma-separated light IDs (default: 0,1,2,3)
#   --outputs LIST         Comma-separated output names (default: output)
#   --surface_textures MAP Per-surface textures (format: "Surface1:tex1,tex2;Surface2:tex3")
#   --surface_outputs MAP  Per-surface outputs (format: "Surface1:out1,out2;Surface2:out3")
#   --node NAME            SLURM node (default: gipdeep14)
#   --time HH:MM:SS        SLURM time limit (default: 4:00:00)
#   --gpus N               Number of GPUs per job (default: 1)
#   --train_config PATH    Training config YAML (default: new_dataset_1_source/combined_polynomial_ring3.yaml)
#   --model_path PATH      Model checkpoint path (optional)
#   --max_visited N        Stop propagation after N visited points (default: all)
#   --fps_target N         FPS downsample Gaussians to this absolute count before propagation (default: none)
#   --refine_passes N      Post-FM refinement passes (default: 1)
#   --refine_ring1         Run model refinement on ring-1 source neighbors after Euclidean seeding
#   --max_parallel N       Max parallel jobs (default: 4)
#   --dry_run              Print commands without executing
#   --skip_existing        Skip if log file already exists

set -e

# Preserve the original CLI args so we can re-exec ourselves inside ONE srun.
_ORIG_ARGS=("$@")

# ============================================================================
# Default values
# ============================================================================
SYNTH_DATA_BASE="TrainData/Polynomial/SyntheticColmapData"
SURFACES="HyperbolicParaboloid,Paraboloid,Saddle"
TEXTURES="blue"
LEVELS="02,03,04"
LIGHT_IDS="0,1,2,3"
OUTPUTS="output"
SURFACE_TEXTURES=""
SURFACE_OUTPUTS=""
NODE="gipdeep14"
TIME="4:00:00"
GPUS=1
TRAIN_CONFIG="/home/rotem.shezaf/RaDe-GS/models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml"
MODEL_PATH=""
MAX_VISITED=""
FPS_TARGET=""
REFINE_PASSES="1"
REFINE_RING1=false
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
        --max_visited)      MAX_VISITED="$2";     shift 2 ;;
        --fps_target)       FPS_TARGET="$2";      shift 2 ;;
        --refine_passes)    REFINE_PASSES="$2";   shift 2 ;;
        --refine_ring1)     REFINE_RING1=true;    shift   ;;
        --max_parallel)     MAX_PARALLEL="$2";    shift 2 ;;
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
IFS=',' read -ra SURFACE_ARRAY <<< "$SURFACES"
IFS=',' read -ra TEXTURE_ARRAY <<< "$TEXTURES"
IFS=',' read -ra LEVEL_ARRAY   <<< "$LEVELS"
IFS=',' read -ra OUTPUT_ARRAY  <<< "$OUTPUTS"

if [ -z "$LIGHT_IDS" ]; then
    LIGHT_ID_ARRAY=("")
else
    IFS=',' read -ra LIGHT_ID_ARRAY <<< "$LIGHT_IDS"
fi

declare -A SURFACE_TEXTURE_MAP
if [ -n "$SURFACE_TEXTURES" ]; then
    IFS=';' read -ra SURFACE_TEX_PAIRS <<< "$SURFACE_TEXTURES"
    for pair in "${SURFACE_TEX_PAIRS[@]}"; do
        SURFACE_TEXTURE_MAP["${pair%%:*}"]="${pair#*:}"
    done
fi

declare -A SURFACE_OUTPUT_MAP
if [ -n "$SURFACE_OUTPUTS" ]; then
    IFS=';' read -ra SURFACE_OUT_PAIRS <<< "$SURFACE_OUTPUTS"
    for pair in "${SURFACE_OUT_PAIRS[@]}"; do
        SURFACE_OUTPUT_MAP["${pair%%:*}"]="${pair#*:}"
    done
fi

get_textures_for_surface() { echo "${SURFACE_TEXTURE_MAP[$1]:-$TEXTURES}"; }
get_outputs_for_surface()  { echo "${SURFACE_OUTPUT_MAP[$1]:-$OUTPUTS}";   }

# ============================================================================
# Resolve paths
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/$CONDA_ENV/bin/python3"
if [ ! -x "$PYTHON3" ]; then PYTHON3=python3; fi

# ============================================================================
# One srun, split across GPUs (see
# scripts/tosca/subdivide/evaluate_scripts/SRUN_GPU_SPLIT.md)
#
# Re-exec the WHOLE script inside a SINGLE srun allocation, then split the
# per-combination jobs across the allocated GPUs via CUDA_VISIBLE_DEVICES —
# instead of launching one `srun --gres=gpu:$GPUS` per job (which requested
# GPUS × MAX_PARALLEL GPUs even though each job uses one).
# ============================================================================
_SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
if [ -z "${_EVAL_INSIDE_ALLOC:-}" ] && [ "$DRY_RUN" != true ]; then
    _gres=""; [ "$GPUS" -gt 0 ] && _gres="--gres=gpu:$GPUS"
    _lanes=$GPUS; [ "$_lanes" -lt 1 ] && _lanes=1
    _cpus=$(( _lanes * CPUS_PER_GPU ))
    echo "Allocating ONE srun ($_gres, ${_cpus} cpus) on $NODE; jobs split across GPUs inside it..."
    # shellcheck disable=SC2086
    exec srun --nodelist="$NODE" $_gres --cpus-per-task="$_cpus" --time="$TIME" \
        --chdir="$SCRIPT_DIR" --pty \
        env _EVAL_INSIDE_ALLOC=1 bash "$_SELF" "${_ORIG_ARGS[@]}"
fi

# Inside the allocation (or a dry run): decide how many GPUs to split across.
NUM_GPUS_VISIBLE=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$NUM_GPUS_VISIBLE" -lt 1 ] && NUM_GPUS_VISIBLE=1
if [ -n "${_EVAL_INSIDE_ALLOC:-}" ]; then
    # Inside the real allocation, nvidia-smi exposes exactly the allocated GPUs.
    if [ "$GPUS" -le 0 ] || [ "$GPUS" -gt "$NUM_GPUS_VISIBLE" ]; then GPUS=$NUM_GPUS_VISIBLE; fi
fi
[ "$GPUS" -lt 1 ] && GPUS=1
if [ "$MAX_PARALLEL" -le 0 ] || [ "$MAX_PARALLEL" -gt "$GPUS" ]; then MAX_PARALLEL=$GPUS; fi

# ============================================================================
# Print configuration
# ============================================================================
echo "============================================================"
echo "Evaluate FM Propagation (All Combinations) – new_dataset_1_source"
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
echo "  Max visited:       ${MAX_VISITED:-<all>}"
echo "  FPS target:        ${FPS_TARGET:-<none>}"
echo "  Refine passes:     $REFINE_PASSES"
echo "  Refine ring1:      $REFINE_RING1"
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
RUNNING_GPU_SLOTS=()
RUNNING_LOGS=()

# GPU-slot pool: one job per GPU at a time (GPU ids 0..MAX_PARALLEL-1).
FREE_GPU_SLOTS=()
for ((g=0; g<MAX_PARALLEL; g++)); do FREE_GPU_SLOTS+=("$g"); done
_pop_gpu_slot()     { ASSIGNED_GPU="${FREE_GPU_SLOTS[0]}"; FREE_GPU_SLOTS=("${FREE_GPU_SLOTS[@]:1}"); }
_release_gpu_slot() { FREE_GPU_SLOTS+=("$1"); }

# Classify a job that exited 0: SKIPPED if run_eval_propagation.py found a
# complete result (propagation_debug.npz) and bailed early, else COMPLETED.
_tally_success() {
    local job="$1" log="$2"
    if [ -n "$log" ] && grep -q "\[skip_existing\] complete result already exists" "$log" 2>/dev/null; then
        echo "  [SKIPPED] $job (complete result already exists)"; SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
    else
        echo "  [COMPLETED] $job"; COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
    fi
}

wait_for_slot() {
    while [ ${#RUNNING_PIDS[@]} -ge $MAX_PARALLEL ] || [ ${#FREE_GPU_SLOTS[@]} -eq 0 ]; do
        NEW_PIDS=(); NEW_JOBS=(); NEW_SLOTS=(); NEW_LOGS=()
        for i in "${!RUNNING_PIDS[@]}"; do
            pid="${RUNNING_PIDS[$i]}"; job="${RUNNING_JOBS[$i]}"; slot="${RUNNING_GPU_SLOTS[$i]}"; log="${RUNNING_LOGS[$i]}"
            if kill -0 "$pid" 2>/dev/null; then
                NEW_PIDS+=("$pid"); NEW_JOBS+=("$job"); NEW_SLOTS+=("$slot"); NEW_LOGS+=("$log")
            else
                _release_gpu_slot "$slot"
                if wait "$pid"; then _tally_success "$job" "$log"
                else echo "  [FAILED] $job"; FAILED_JOBS+=("$job"); fi
            fi
        done
        RUNNING_PIDS=("${NEW_PIDS[@]}"); RUNNING_JOBS=("${NEW_JOBS[@]}"); RUNNING_GPU_SLOTS=("${NEW_SLOTS[@]}"); RUNNING_LOGS=("${NEW_LOGS[@]}")
        if [ ${#RUNNING_PIDS[@]} -ge $MAX_PARALLEL ] || [ ${#FREE_GPU_SLOTS[@]} -eq 0 ]; then sleep 5; fi
    done
}

wait_for_all() {
    for i in "${!RUNNING_PIDS[@]}"; do
        pid="${RUNNING_PIDS[$i]}"; job="${RUNNING_JOBS[$i]}"; log="${RUNNING_LOGS[$i]}"
        if wait "$pid"; then _tally_success "$job" "$log"
        else echo "  [FAILED] $job"; FAILED_JOBS+=("$job"); fi
    done
    RUNNING_PIDS=(); RUNNING_JOBS=(); RUNNING_GPU_SLOTS=(); RUNNING_LOGS=()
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

                    LOG_FILE="${GAUSSIAN_DIR}.eval_propagation_1src.log"

                    echo "============================================================"
                    echo "[$CURRENT_JOB/$TOTAL_JOBS] $JOB_NAME"
                    echo "  Gaussian dir: $GAUSSIAN_DIR"
                    echo "  Log file:     $LOG_FILE"
                    echo "============================================================"

                    if [ ! -d "$GAUSSIAN_DIR" ]; then
                        echo "  Warning: Gaussian dir not found, skipping..."
                        echo "           Expected: $GAUSSIAN_DIR"
                        FAILED_JOBS+=("$JOB_NAME (missing gaussian dir)")
                        echo ""; continue
                    fi

                    # skip-existing is decided by run_eval_propagation.py (it checks the
                    # COMPLETE result propagation_debug.npz, NOT the log file, so an
                    # interrupted run with no result is correctly re-run).

                    PYTHON_CMD="cd $SCRIPT_DIR && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
$PYTHON3 geodesic_propagation/run_eval_propagation.py \
  --gaussian_dir $GAUSSIAN_DIR \
  --train_config $TRAIN_CONFIG"
                    if [[ -n "$MODEL_PATH" ]];                 then PYTHON_CMD="$PYTHON_CMD --model_path $MODEL_PATH"; fi
                    if [[ -n "$MAX_VISITED" ]];                then PYTHON_CMD="$PYTHON_CMD --max_visited $MAX_VISITED"; fi
                    if [[ -n "$FPS_TARGET" ]];                 then PYTHON_CMD="$PYTHON_CMD --fps_target $FPS_TARGET"; fi
                    if [[ "$REFINE_PASSES" != "0" ]];          then PYTHON_CMD="$PYTHON_CMD --refine_passes $REFINE_PASSES"; fi
                    if [[ "$REFINE_RING1" = true ]];           then PYTHON_CMD="$PYTHON_CMD --refine_ring1"; fi
                    if [[ "$SKIP_EXISTING" = true ]];          then PYTHON_CMD="$PYTHON_CMD --skip_existing"; fi

                    if [ "$DRY_RUN" = true ]; then
                        echo "  [DRY RUN] (inside one srun --gres=gpu:$GPUS) CUDA_VISIBLE_DEVICES=<gpu> bash -c \\"
                        echo "              \"... run_eval_propagation.py --gaussian_dir $GAUSSIAN_DIR ...\""
                        echo "  [DRY RUN] Log: $LOG_FILE"
                    else
                        wait_for_slot
                        _pop_gpu_slot
                        echo "  Starting evaluation on GPU $ASSIGNED_GPU..."
                        CUDA_VISIBLE_DEVICES="$ASSIGNED_GPU" bash -c "$PYTHON_CMD" > "$LOG_FILE" 2>&1 &
                        local_pid=$!
                        RUNNING_PIDS+=($local_pid); RUNNING_JOBS+=("$JOB_NAME")
                        RUNNING_GPU_SLOTS+=("$ASSIGNED_GPU"); RUNNING_LOGS+=("$LOG_FILE")
                        echo "  Running in background (PID: $local_pid, GPU: $ASSIGNED_GPU)"
                    fi

                    echo ""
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
echo "Evaluate FM Propagation – All Combinations Complete (new_dataset_1_source)"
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
