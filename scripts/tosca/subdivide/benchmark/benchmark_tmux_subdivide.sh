#!/bin/bash
#
# benchmark_tmux_subdivide.sh — Launch the √3-subdivide single-shape
# parameter benchmark inside a tmux session on a SLURM GPU node.
#
# Wraps benchmark_round5_subdivide.sh by default (matching the base
# benchmark_tmux.sh which targets benchmark_round5.sh).
#
# USAGE:
#   bash scripts/tosca/subdivide/benchmark/benchmark_tmux_subdivide.sh [options]

set -e

NODE="gipdeep10"
GPUS=2
CPUS=32
CPUS_EVAL=32
TIME="48:00:00"
SESSION_NAME="tosca_benchmark_subdivide"
CONDA_ENV="geo_splat"
SHAPE="cat0"
MAX_PARALLEL=2
MAX_PARALLEL_CPU=31
ROUND_SCRIPT="benchmark_round5_subdivide.sh"
EXTRA=""
SOURCES_TXT=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --node)             NODE="$2";              shift 2 ;;
        --gpus)             GPUS="$2";              shift 2 ;;
        --cpus)             CPUS="$2";              shift 2 ;;
        --cpus_eval)        CPUS_EVAL="$2";         shift 2 ;;
        --time)             TIME="$2";              shift 2 ;;
        --session)          SESSION_NAME="$2";      shift 2 ;;
        --conda_env)        CONDA_ENV="$2";         shift 2 ;;
        --shape)            SHAPE="$2";             shift 2 ;;
        --max_parallel)     MAX_PARALLEL="$2";      shift 2 ;;
        --max_parallel_cpu) MAX_PARALLEL_CPU="$2";  shift 2 ;;
        --no_wandb)         EXTRA="$EXTRA --no_wandb"; shift ;;
        --skip_existing)    EXTRA="$EXTRA --skip_existing"; shift ;;
        --round)            ROUND_SCRIPT="$2";      shift 2 ;;
        --sources_txt)      SOURCES_TXT="$2";       shift 2 ;;
        --extra)            EXTRA="$EXTRA $2";      shift 2 ;;
        --dry_run)          DRY_RUN=true;           shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

SOURCES_ARG=""
[ -n "$SOURCES_TXT" ] && SOURCES_ARG="--sources_txt $SOURCES_TXT"

INNER_CMD="cd $PROJECT_ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/tosca/subdivide/benchmark/$ROUND_SCRIPT \
    --shape $SHAPE \
    --max_parallel $MAX_PARALLEL \
    --max_parallel_cpu $MAX_PARALLEL_CPU $SOURCES_ARG $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "TOSCA Parameter Benchmark (subdivide) – tmux launcher"
echo "============================================================"
echo "  tmux session:    $SESSION_NAME"
echo "  Round wrapper:   $ROUND_SCRIPT"
echo "  Node:            $NODE"
echo "  GPUs:            $GPUS"
echo "  Shape:           $SHAPE"
echo "  Extra:           ${EXTRA:-<none>}"
echo ""
echo "  srun command:"
echo "    $SRUN_CMD"
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] – nothing executed."
    exit 0
fi

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "tmux session '$SESSION_NAME' exists – sending command..."
    tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter
else
    tmux new-session -d -s "$SESSION_NAME"
    sleep 0.5
    tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter
fi

echo ""
echo "Attach with:  tmux attach -t $SESSION_NAME"
