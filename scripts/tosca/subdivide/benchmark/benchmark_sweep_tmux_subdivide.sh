#!/bin/bash
#
# benchmark_sweep_tmux_subdivide.sh — Launch the √3-subdivide TOSCA
# benchmark sweep (R12 by default) inside a tmux session on a SLURM
# GPU node.
#
# This is a thin wrapper around scripts/tosca/benchmark/benchmark_sweep_tmux.sh
# that swaps the inner command to run benchmark_sweep_r12_subdivide.sh
# (per-shape resolution auto-resolution) and uses a distinct tmux
# session name suffixed with `_subdivide`.
#
# USAGE:
#   bash scripts/tosca/subdivide/benchmark/benchmark_sweep_tmux_subdivide.sh [options]

set -e

NODE="gipdeep10"
GPUS=2
CPUS=30
CPUS_EVAL=31
TIME="48:00:00"
SESSION_NAME="tosca_sweep_subdivide"
CONDA_ENV="geo_splat"
SHAPES=""
ANIMALS=""
MAX_PARALLEL=3
MAX_PARALLEL_CPU=37
SKIP_EXISTING=""
EVALUATE_ONLY=""
NO_WANDB="--no_wandb"
ROUND_SCRIPT="benchmark_sweep_r12_subdivide.sh"
EXTRA=""
SOURCES_TXT=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --node)             NODE="$2";                      shift 2 ;;
        --gpus)             GPUS="$2";                      shift 2 ;;
        --cpus)             CPUS="$2";                      shift 2 ;;
        --cpus_eval)        CPUS_EVAL="$2";                 shift 2 ;;
        --time)             TIME="$2";                      shift 2 ;;
        --session)          SESSION_NAME="$2";              shift 2 ;;
        --conda_env)        CONDA_ENV="$2";                 shift 2 ;;
        --shapes)           SHAPES="$2";                    shift 2 ;;
        --animals)          ANIMALS="$2";                   shift 2 ;;
        --max_parallel)     MAX_PARALLEL="$2";              shift 2 ;;
        --max_parallel_cpu) MAX_PARALLEL_CPU="$2";          shift 2 ;;
        --skip_existing)    SKIP_EXISTING="--skip_existing"; shift   ;;
        --evaluate_only)    EVALUATE_ONLY="--evaluate_only"; shift   ;;
        --no_wandb)         NO_WANDB="--no_wandb";          shift   ;;
        --round)            ROUND_SCRIPT="$2";              shift 2 ;;
        --sources_txt)      SOURCES_TXT="$2";               shift 2 ;;
        --extra)            EXTRA="$2";                     shift 2 ;;
        --dry_run)          DRY_RUN=true;                   shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

SHAPE_ARG=""
[ -n "$SHAPES" ] && SHAPE_ARG="--shapes $SHAPES"
ANIMAL_ARG=""
[ -n "$ANIMALS" ] && ANIMAL_ARG="--animals $ANIMALS"
SOURCES_ARG=""
[ -n "$SOURCES_TXT" ] && SOURCES_ARG="--sources_txt $SOURCES_TXT"

INNER_CMD="cd $PROJECT_ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/tosca/subdivide/benchmark/$ROUND_SCRIPT \
    $SHAPE_ARG $ANIMAL_ARG $SOURCES_ARG \
    --max_parallel $MAX_PARALLEL \
    --max_parallel_cpu $MAX_PARALLEL_CPU \
    $SKIP_EXISTING $EVALUATE_ONLY $NO_WANDB $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "TOSCA Benchmark Sweep (subdivide) – tmux launcher"
echo "============================================================"
echo "  tmux session:    $SESSION_NAME"
echo "  Round wrapper:   $ROUND_SCRIPT"
echo "  Node:            $NODE"
echo "  GPUs:            $GPUS"
echo "  CPUs:            $CPUS"
echo "  Time:            $TIME"
echo "  Conda env:       $CONDA_ENV"
echo "  Shapes:          ${SHAPES:-all}"
echo "  Animals:         ${ANIMALS:-all}"
echo "  Max parallel:    $MAX_PARALLEL  (cpu: $MAX_PARALLEL_CPU)"
echo "  Skip existing:   ${SKIP_EXISTING:-no}"
echo "  Evaluate only:   ${EVALUATE_ONLY:-no}"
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
    tmux send-keys -t "$SESSION_NAME" "" C-c; sleep 0.2
    tmux send-keys -t "$SESSION_NAME" "" C-u; sleep 0.2
    tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter
else
    echo "Creating tmux session '$SESSION_NAME'..."
    tmux new-session -d -s "$SESSION_NAME"
    sleep 0.5
    tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter
fi

echo ""
echo "Attach with:  tmux attach -t $SESSION_NAME"
echo "Detach with:  Ctrl+b d"
