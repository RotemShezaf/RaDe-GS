#!/bin/bash
#
# FM propagation evaluation for the best sweep of each TOSCA shape.
# (TOSCA √3-subdivide SDF variant — uses combined_tosca_subdivide_sdf_ring3
#  config & checkpoint.)
#
# Runs FULL propagation (no --max_visited cap → every Gaussian is visited),
# with --seed_mode none and the built-in visited-max floor (propagate_batch
# clamps each prediction to >= max geodesic across all visited points).
#
# Best sweep per SHAPE is fixed here, chosen by lowest model-vs-GT MAE from the
# eval_output/tosca_subdivide_sdf/combined_tosca_subdivide_sdf_ring3 analysis.
#
# ┌─────────────────────────────────────────────────────────────────────────┐
# │ GPU MODEL (one srun, split across GPUs)                                  │
# │                                                                          │
# │ This script is the WORKER. It runs INSIDE a single SLURM allocation      │
# │ (created by run_eval_propagation_tmux.sh with `srun --gres=gpu:N`) and   │
# │ distributes the per-shape jobs across the N allocated GPUs via           │
# │ CUDA_VISIBLE_DEVICES — at most one job per GPU at a time.                 │
# │                                                                          │
# │ It does NOT call srun itself. The OLD design launched one background     │
# │ `srun --gres=gpu:$GPUS` PER shape inside a max_parallel loop, which      │
# │ requested GPUS × max_parallel GPUs total even though each job uses 1.    │
# │ See SRUN_GPU_SPLIT.md in this directory.                                 │
# └─────────────────────────────────────────────────────────────────────────┘
#
# USAGE (normally launched via run_eval_propagation_tmux.sh, but can be run
#        directly from inside a GPU allocation / on a GPU node):
#   bash scripts/tosca/subdivide/evaluate_scripts/run_eval_propagation_all.sh [options]
#
# OPTIONS:
#   --shapes LIST       Comma-separated shape names to run (default: all 11 shapes)
#                       Valid: cat0,cat2,centaur0,centaur5,david0,dog0,horse0,
#                              horse10,michael2,victoria0,wolf0
#   --gpus N            Number of GPUs to split the work across (default: auto =
#                       all GPUs visible via nvidia-smi). Clamped to the number
#                       of GPUs actually visible inside the allocation.
#   --max_parallel N    Max concurrent jobs (default: = --gpus). Clamped to --gpus
#                       so we never run more jobs than we have GPUs.
#   --train_config PATH Training config YAML (default: combined_tosca_subdivide_sdf_ring3.yaml)
#   --model_path PATH   Model checkpoint path (optional)
#   --seed_mode MODE    Ring-1 source seeding: none|1nn|all_visited (default: none)
#   --max_visited N     Cap propagation after N visited points (default: empty = all)
#   --refine_passes N   Post-FM refinement passes (default: 0)
#   --dry_run           Print commands without executing
#   --skip_existing     Skip a shape only if its COMPLETE result already exists
#                       (propagation_debug.npz in the eval output dir). This is
#                       decided by run_eval_propagation.py itself — an interrupted
#                       run (log present but no .npz) is re-run, not skipped.
#   --node NAME         [ignored] kept for backwards-compat; the srun allocation
#                       is now done by run_eval_propagation_tmux.sh
#   --time HH:MM:SS     [ignored] kept for backwards-compat (see --node)

set -e

# ============================================================================
# Best sweep per shape (chosen by lowest model-vs-GT MAE from eval_output)
# Format: "shape:gaussian_dir_relative_to_project_root"
# ============================================================================
declare -a BEST_SHAPES=(
    "cat0:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u16"
    "cat2:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat2/high_res_subdivide_butterfly_3/light_0/sweep_u20"
    "centaur0:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/centaur0/high_res_subdivide_butterfly_3/light_0/sweep_u8"
    "centaur5:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/centaur5/high_res_subdivide_butterfly_3/light_0/sweep_u14"
    "david0:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/david0/high_res_subdivide_butterfly_3/light_0/sweep_u17"
    "dog0:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/dog0/high_res_subdivide_butterfly_3/light_0/sweep_u17"
    "horse0:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/horse0/high_res_subdivide_butterfly_3/light_0/sweep_u8"
    "horse10:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/horse10/high_res_subdivide_butterfly_3/light_0/sweep_u14"
    "michael2:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/michael2/high_res_subdivide_butterfly_3/light_0/sweep_u14"
    "victoria0:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/victoria0/high_res_subdivide_butterfly_3/light_0/sweep_u15"
    "wolf0:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/wolf0/high_res_subdivide_butterfly_4/light_0/sweep_u8"
    # --- cat ---
    "cat0:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17"
    "centaur0:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/centaur0/high_res_subdivide_butterfly_3/light_0/sweep_u17"

    "centaur5:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/centaur5/high_res_subdivide_butterfly_3/light_0/sweep_u19"

    # --- dog ---
    "dog0:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/dog0/high_res_subdivide_butterfly_3/light_0/sweep_u15"




    "michael2:TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/michael2/high_res_subdivide_butterfly_3/light_0/sweep_u17"


)

# ============================================================================
# Default values
# ============================================================================
SHAPES=""
GPUS=0                  # 0 = auto-detect (use all GPUs visible via nvidia-smi)
TRAIN_CONFIG="/home/rotem.shezaf/RaDe-GS/models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml"
MODEL_PATH=""
SEED_MODE="none"
MAX_VISITED=""          # empty = propagate ALL Gaussians (full propagation)
REFINE_PASSES="0"
MAX_PARALLEL=0          # 0 = auto (= number of GPUs)
DRY_RUN=false
SKIP_EXISTING=false
CONDA_ENV="geo_splat"
CPUS_PER_GPU=6
NODE=""                 # ignored (kept for backwards-compat)
TIME=""                 # ignored (kept for backwards-compat)

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --shapes)          SHAPES="$2";        shift 2 ;;
        --gpus)            GPUS="$2";          shift 2 ;;
        --train_config)    TRAIN_CONFIG="$2";  shift 2 ;;
        --model_path)      MODEL_PATH="$2";    shift 2 ;;
        --seed_mode)       SEED_MODE="$2";     shift 2 ;;
        --max_visited)     MAX_VISITED="$2";   shift 2 ;;
        --refine_passes)   REFINE_PASSES="$2"; shift 2 ;;
        --max_parallel)    MAX_PARALLEL="$2";  shift 2 ;;
        --dry_run)         DRY_RUN=true;       shift   ;;
        --skip_existing)   SKIP_EXISTING=true; shift   ;;
        --node)            NODE="$2";          shift 2 ;;   # ignored
        --time)            TIME="$2";          shift 2 ;;   # ignored
        --help|-h)
            sed -n '2,/^$/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ============================================================================
# Build shape filter (empty = run all)
# ============================================================================
declare -A SHAPE_FILTER
if [ -n "$SHAPES" ]; then
    IFS=',' read -ra _shape_list <<< "$SHAPES"
    for _s in "${_shape_list[@]}"; do
        SHAPE_FILTER["$_s"]=1
    done
fi

should_run() {
    [ ${#SHAPE_FILTER[@]} -eq 0 ] && return 0
    [ "${SHAPE_FILTER[$1]+_}" ] && return 0 || return 1
}

# ============================================================================
# Resolve paths
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../" && pwd)"
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/$CONDA_ENV/bin/python3"
if [ ! -x "$PYTHON3" ]; then PYTHON3=python3; fi

# ============================================================================
# GPU detection — how many GPUs can we split the work across?
# Inside an `srun --gres=gpu:N` allocation, nvidia-smi exposes exactly the N
# allocated GPUs as indices 0..N-1, so CUDA_VISIBLE_DEVICES=<idx> maps correctly.
# ============================================================================
NUM_GPUS_VISIBLE=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$NUM_GPUS_VISIBLE" -lt 1 ] && NUM_GPUS_VISIBLE=1

# Requested GPU count (0 = auto = all visible)
if [ "$GPUS" -le 0 ]; then GPUS=$NUM_GPUS_VISIBLE; fi
if [ "$GPUS" -gt "$NUM_GPUS_VISIBLE" ]; then
    echo "  [INFO] Requested --gpus $GPUS but only $NUM_GPUS_VISIBLE visible → using $NUM_GPUS_VISIBLE"
    GPUS=$NUM_GPUS_VISIBLE
fi

# Concurrency = number of GPUs (one job per GPU). max_parallel may only lower it.
if [ "$MAX_PARALLEL" -le 0 ] || [ "$MAX_PARALLEL" -gt "$GPUS" ]; then
    MAX_PARALLEL=$GPUS
fi

# ============================================================================
# Print configuration
# ============================================================================
echo "============================================================"
echo "Evaluate FM Propagation (Best Sweep Per Shape, FULL) – TOSCA SDF"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  Shapes filter:     ${SHAPES:-all shapes}"
echo "  GPUs visible:      $NUM_GPUS_VISIBLE"
echo "  GPUs used:         $GPUS  (work split across GPU 0..$((GPUS-1)))"
echo "  Max parallel jobs: $MAX_PARALLEL"
echo "  Train config:      $TRAIN_CONFIG"
echo "  Model path:        ${MODEL_PATH:-<default>}"
echo "  Seed mode:         $SEED_MODE"
echo "  Max visited:       ${MAX_VISITED:-<all Gaussians>}"
echo "  Refine passes:     $REFINE_PASSES"
echo "  Skip existing:     $SKIP_EXISTING"
echo "  Dry run:           $DRY_RUN"
echo ""
echo "Best sweeps (MAE-selected from eval_output analysis):"
for entry in "${BEST_SHAPES[@]}"; do
    shape="${entry%%:*}"
    if should_run "$shape"; then
        echo "  $shape: ${entry#*:}"
    fi
done
echo ""

# ============================================================================
# Build the selected job list (shape + gaussian dir), in array order
# ============================================================================
declare -a SEL_SHAPES=()
declare -a SEL_DIRS=()
for entry in "${BEST_SHAPES[@]}"; do
    shape="${entry%%:*}"
    should_run "$shape" || continue
    SEL_SHAPES+=("$shape")
    SEL_DIRS+=("${entry#*:}")
done
TOTAL_JOBS=${#SEL_SHAPES[@]}
echo "Total evaluation jobs: $TOTAL_JOBS"
echo ""

# ============================================================================
# GPU-slot pool + parallel execution helpers
# (mirrors scripts/tosca/benchmark/benchmark_sweep_ncc3d.sh — one job per GPU)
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

FREE_GPU_SLOTS=()
for ((g=0; g<GPUS; g++)); do FREE_GPU_SLOTS+=("$g"); done

_pop_gpu_slot() {
    ASSIGNED_GPU="${FREE_GPU_SLOTS[0]}"
    FREE_GPU_SLOTS=("${FREE_GPU_SLOTS[@]:1}")
}
_release_gpu_slot() { FREE_GPU_SLOTS+=("$1"); }

# Classify a job that exited 0: SKIPPED if run_eval_propagation.py found a complete
# result (propagation_debug.npz) and bailed early, otherwise genuinely COMPLETED.
_tally_success() {
    local job="$1" log="$2"
    if [ -n "$log" ] && grep -q "\[skip_existing\] complete result already exists" "$log" 2>/dev/null; then
        echo "  [SKIPPED] $job (complete result already exists)"
        SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
    else
        echo "  [COMPLETED] $job"
        COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
    fi
}

# Reap finished jobs, freeing their GPU slot; tally completed/failed.
_reap_finished() {
    local NEW_PIDS=() NEW_JOBS=() NEW_SLOTS=() NEW_LOGS=()
    local i pid job slot log
    for i in "${!RUNNING_PIDS[@]}"; do
        pid="${RUNNING_PIDS[$i]}"; job="${RUNNING_JOBS[$i]}"; slot="${RUNNING_GPU_SLOTS[$i]}"; log="${RUNNING_LOGS[$i]}"
        if kill -0 "$pid" 2>/dev/null; then
            NEW_PIDS+=("$pid"); NEW_JOBS+=("$job"); NEW_SLOTS+=("$slot"); NEW_LOGS+=("$log")
        else
            _release_gpu_slot "$slot"
            if wait "$pid"; then
                _tally_success "$job" "$log"
            else
                echo "  [FAILED] $job"; FAILED_JOBS+=("$job")
            fi
        fi
    done
    RUNNING_PIDS=("${NEW_PIDS[@]}"); RUNNING_JOBS=("${NEW_JOBS[@]}"); RUNNING_GPU_SLOTS=("${NEW_SLOTS[@]}"); RUNNING_LOGS=("${NEW_LOGS[@]}")
}

wait_for_slot() {
    while [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ] || [ ${#FREE_GPU_SLOTS[@]} -eq 0 ]; do
        _reap_finished
        if [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ] || [ ${#FREE_GPU_SLOTS[@]} -eq 0 ]; then
            sleep 5
        fi
    done
}

wait_for_all() {
    for i in "${!RUNNING_PIDS[@]}"; do
        pid="${RUNNING_PIDS[$i]}"; job="${RUNNING_JOBS[$i]}"; log="${RUNNING_LOGS[$i]}"
        if wait "$pid"; then
            _tally_success "$job" "$log"
        else
            echo "  [FAILED] $job"; FAILED_JOBS+=("$job")
        fi
    done
    RUNNING_PIDS=(); RUNNING_JOBS=(); RUNNING_GPU_SLOTS=(); RUNNING_LOGS=()
}

# ============================================================================
# Main loop — split selected shapes across the GPU slots
# ============================================================================
for idx in "${!SEL_SHAPES[@]}"; do
    shape="${SEL_SHAPES[$idx]}"
    GAUSSIAN_DIR="${SEL_DIRS[$idx]}"

    CURRENT_JOB=$((CURRENT_JOB + 1))
    LOG_FILE="${GAUSSIAN_DIR}.eval_propagation_full.log"

    echo "============================================================"
    echo "[$CURRENT_JOB/$TOTAL_JOBS] $shape"
    echo "  Gaussian dir: $GAUSSIAN_DIR"
    echo "  Log file:     $LOG_FILE"
    echo "============================================================"

    if [ ! -d "$GAUSSIAN_DIR" ]; then
        echo "  Warning: Gaussian dir not found, skipping..."
        echo "           Expected: $GAUSSIAN_DIR"
        FAILED_JOBS+=("$shape ($GAUSSIAN_DIR) — missing dir")
        echo ""; continue
    fi

    # NOTE: skip-existing is NOT decided here on the log file (which is created the
    # instant a run starts, so an interrupted run would be wrongly skipped). When
    # --skip_existing is set we pass it to run_eval_propagation.py, which checks the
    # COMPLETE result artifact (propagation_debug.npz) in its own output dir.

    PYTHON_CMD="cd $SCRIPT_DIR && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
$PYTHON3 geodesic_propagation/run_eval_propagation.py \
  --train_config $TRAIN_CONFIG \
  --gaussian_dir $GAUSSIAN_DIR \
  --seed_mode $SEED_MODE"
    [ -n "$MODEL_PATH" ]        && PYTHON_CMD="$PYTHON_CMD --model_path $MODEL_PATH"
    [ -n "$MAX_VISITED" ]       && PYTHON_CMD="$PYTHON_CMD --max_visited $MAX_VISITED"
    [ "$REFINE_PASSES" != "0" ] && PYTHON_CMD="$PYTHON_CMD --refine_passes $REFINE_PASSES"
    [ "$SKIP_EXISTING" = true ] && PYTHON_CMD="$PYTHON_CMD --skip_existing"

    # Wait for a free GPU slot, then launch this shape pinned to that GPU.
    wait_for_slot
    _pop_gpu_slot

    if [ "$DRY_RUN" = true ]; then
        echo "  [DRY RUN] CUDA_VISIBLE_DEVICES=$ASSIGNED_GPU bash -c \\"
        echo "              \"... run_eval_propagation.py --gaussian_dir $GAUSSIAN_DIR --seed_mode $SEED_MODE ...\""
        echo "  [DRY RUN] Log: $LOG_FILE"
        _release_gpu_slot "$ASSIGNED_GPU"
    else
        echo "  Starting evaluation on GPU $ASSIGNED_GPU..."
        CUDA_VISIBLE_DEVICES="$ASSIGNED_GPU" bash -c "$PYTHON_CMD" > "$LOG_FILE" 2>&1 &
        local_pid=$!
        RUNNING_PIDS+=("$local_pid")
        RUNNING_JOBS+=("$shape")
        RUNNING_GPU_SLOTS+=("$ASSIGNED_GPU")
        RUNNING_LOGS+=("$LOG_FILE")
        echo "  Running in background (PID: $local_pid, GPU: $ASSIGNED_GPU)"
    fi

    echo ""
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
echo "Evaluate FM Propagation – TOSCA Best Sweep Per Shape Complete"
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
