#!/bin/bash
#
# Sweep kNN k-values for all surfaces in parallel.
# (new_data_4_sources_uniform variant)
#
# Iterates over surfaces, running one sweep_knn_for_polynomial.py job per surface.
# The Python script handles levels/lights/k-value iteration internally.
# No GPU required.
#
# USAGE:
#   bash scripts/polynomial/new_data_4_sources_uniform/evaluate_scripts/sweep_knn_all.sh [options]
#
# OPTIONS:
#   --surfaces LIST    Comma-separated surface types (default: HyperbolicParaboloid)
#   --node NAME        SLURM node (default: gipdeep10)
#   --time HH:MM:SS    SLURM time limit (default: 4:00:00)
#   --k_values LIST    Comma-separated k values (default: 8,10,11,12,13,14,15,16,18,20)
#   --ring N           Ring level (default: 3)
#   --levels LIST      Comma-separated levels for the sweep (default: level_03)
#   --lights LIST      Comma-separated lights for the sweep (default: light_0,light_1,light_2,light_3)
#   --num_sources N    Number of sources (default: 4)
#   --max_parallel N   Max parallel jobs (default: 4)
#   --dry_run          Print commands without executing
#   --skip_existing    Skip if log file already exists

set -e

# ============================================================================
# Default values
# ============================================================================
SURFACES="HyperbolicParaboloid"
NODE="gipdeep10"
TIME="4:00:00"
K_VALUES="8,10,11,12,13,14,15,16,18,20"
RING="3"
LEVELS="level_03"
LIGHTS="light_0,light_1,light_2,light_3"
NUM_SOURCES="4"
MAX_PARALLEL=4
DRY_RUN=false
SKIP_EXISTING=false
CONDA_ENV="geo_splat"
CPUS_PER_TASK=6

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --surfaces)      SURFACES="$2";     shift 2 ;;
        --node)          NODE="$2";         shift 2 ;;
        --time)          TIME="$2";         shift 2 ;;
        --k_values)      K_VALUES="$2";     shift 2 ;;
        --ring)          RING="$2";         shift 2 ;;
        --levels)        LEVELS="$2";       shift 2 ;;
        --lights)        LIGHTS="$2";       shift 2 ;;
        --num_sources)   NUM_SOURCES="$2";  shift 2 ;;
        --max_parallel)  MAX_PARALLEL="$2"; shift 2 ;;
        --dry_run)       DRY_RUN=true;      shift   ;;
        --skip_existing) SKIP_EXISTING=true; shift  ;;
        --help|-h)
            sed -n '2,/^$/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ============================================================================
# Convert comma-separated surfaces to array
# ============================================================================
IFS=',' read -ra SURFACE_ARRAY <<< "$SURFACES"

# ============================================================================
# Resolve paths
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../" && pwd)"
LOG_DIR="$SCRIPT_DIR/geodesic_propagation/sweep_knn_logs"
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/$CONDA_ENV/bin/python3"
if [ ! -x "$PYTHON3" ]; then PYTHON3=python3; fi

# No GPU for sweep_knn

# ============================================================================
# Print configuration
# ============================================================================
echo "============================================================"
echo "Sweep kNN (All Surfaces) – new_data_4_sources_uniform"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  Surfaces:          ${SURFACE_ARRAY[*]}"
echo "  Node:              $NODE"
echo "  GPUs:              0 (CPU-only)"
echo "  Time limit:        $TIME"
echo "  k values:          $K_VALUES"
echo "  Ring:              $RING"
echo "  Levels:            $LEVELS"
echo "  Lights:            $LIGHTS"
echo "  Num sources:       $NUM_SOURCES"
echo "  Max parallel jobs: $MAX_PARALLEL"
echo "  Log dir:           $LOG_DIR"
echo "  Skip existing:     $SKIP_EXISTING"
echo "  Dry run:           $DRY_RUN"
echo ""

TOTAL_JOBS=${#SURFACE_ARRAY[@]}
echo "Total jobs: $TOTAL_JOBS  (one per surface)"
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
# Main loop – one job per surface
# ============================================================================
for surface in "${SURFACE_ARRAY[@]}"; do
    CURRENT_JOB=$((CURRENT_JOB + 1))
    JOB_NAME="sweep_knn/$surface/ring${RING}"
    LOG_FILE="$LOG_DIR/sweep_knn_${surface}_ring${RING}.log"

    echo "============================================================"
    echo "[$CURRENT_JOB/$TOTAL_JOBS] $JOB_NAME"
    echo "  Surface:  $surface"
    echo "  Log file: $LOG_FILE"
    echo "============================================================"

    if [ "$SKIP_EXISTING" = true ] && [ -f "$LOG_FILE" ]; then
        echo "  Skipping: Log already exists"
        SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
        echo ""; continue
    fi

    PYTHON_CMD="cd $SCRIPT_DIR && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
$PYTHON3 geodesic_propagation/sweep_knn_for_polynomial.py \
  --surfaces $surface \
  --k_values $K_VALUES \
  --ring $RING \
  --levels $LEVELS \
  --lights $LIGHTS \
  --num_sources $NUM_SOURCES"

    if [ "$DRY_RUN" = true ]; then
        echo "  [DRY RUN] srun --nodelist=$NODE --cpus-per-task=$CPUS_PER_TASK --time=$TIME \\"
        echo "              bash -c \"... sweep_knn_for_polynomial.py --surfaces $surface ...\""
        echo "  [DRY RUN] Log: $LOG_FILE"
    else
        if [ $MAX_PARALLEL -gt 1 ]; then wait_for_slot; fi
        echo "  Starting sweep..."
        mkdir -p "$LOG_DIR"
        srun --nodelist="$NODE" \
            --cpus-per-task="$CPUS_PER_TASK" \
            --time="$TIME" \
            bash -c "$PYTHON_CMD" > "$LOG_FILE" 2>&1 &
        local_pid=$!
        RUNNING_PIDS+=($local_pid); RUNNING_JOBS+=("$JOB_NAME")
        echo "  Running in background (PID: $local_pid)"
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
echo "Sweep kNN – All Surfaces Complete"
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
