#!/bin/bash
#
# Launch TOSCA training inside a tmux session on a SLURM GPU node.
#
# USAGE:
#   bash scripts/tosca/train_gaussians/train_tmux.sh [options]
#
# OPTIONS:
#   --node NAME        SLURM node (default: gipdeep7)
#   --gpus N           GPUs to request (default: 1)
#   --cpus N           CPUs to request (default: 10)
#   --time HH:MM:SS    SLURM time limit (default: 48:00:00)
#   --session NAME     tmux session name (default: tosca_train)
#   --conda_env NAME   Conda environment (default: geo_splat)
#   --script NAME      Training script (default: train_tosca_smart.sh)
#   --shapes LIST      Comma-separated shapes (default: all)
#   --skip_existing    Skip shapes that already have output
#   --extra "ARGS"     Extra args forwarded to the training script
#   --dry_run          Print commands without executing
#
# EXAMPLES:
#   bash scripts/tosca/train_gaussians/train_tmux.sh
#   bash scripts/tosca/train_gaussians/train_tmux.sh --node gipdeep7 --shapes "cat0,cat1"
#   bash scripts/tosca/train_gaussians/train_tmux.sh --skip_existing

set -e

NODE="gipdeep10"
GPUS=2
CPUS=6
TIME="48:00:00"
SESSION_NAME="tosca_train"
CONDA_ENV="geo_splat"
TRAIN_SCRIPT="train_tosca_smart.sh"
SHAPES=""
SKIP_EXISTING=""
EXTRA=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --node)          NODE="$2";                     shift 2 ;;
        --gpus)          GPUS="$2";                     shift 2 ;;
        --cpus)          CPUS="$2";                     shift 2 ;;
        --time)          TIME="$2";                     shift 2 ;;
        --session)       SESSION_NAME="$2";             shift 2 ;;
        --conda_env)     CONDA_ENV="$2";                shift 2 ;;
        --script)        TRAIN_SCRIPT="$2";             shift 2 ;;
        --shapes)        SHAPES="$2";                   shift 2 ;;
        --skip_existing) SKIP_EXISTING="--skip_existing"; shift ;;
        --extra)         EXTRA="$2";                    shift 2 ;;
        --dry_run)       DRY_RUN=true;                  shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

SHAPE_ARG=""
[ -n "$SHAPES" ] && SHAPE_ARG="--shapes $SHAPES"

INNER_CMD="cd $SCRIPT_DIR && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/tosca/train_gaussians/$TRAIN_SCRIPT $SHAPE_ARG $SKIP_EXISTING $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "TOSCA Training – tmux launcher"
echo "============================================================"
echo "  tmux session:    $SESSION_NAME"
echo "  Node:            $NODE"
echo "  GPUs:            $GPUS"
echo "  CPUs:            $CPUS"
echo "  Time limit:      $TIME"
echo "  Conda env:       $CONDA_ENV"
echo "  Script:          $TRAIN_SCRIPT"
echo "  Shapes:          ${SHAPES:-all}"
echo "  Skip existing:   ${SKIP_EXISTING:-no}"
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
    echo "Creating tmux session '$SESSION_NAME'..."
    tmux new-session -d -s "$SESSION_NAME"
    sleep 1
    tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter
fi

echo ""
echo "Launched in tmux session '$SESSION_NAME'."
echo "Attach with:  tmux attach -t $SESSION_NAME"
