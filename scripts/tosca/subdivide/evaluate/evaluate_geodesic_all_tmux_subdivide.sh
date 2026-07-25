#!/bin/bash
#
# evaluate_geodesic_all_tmux_subdivide.sh — Launch √3-subdivide TOSCA
# geodesic evaluation across the test set inside a tmux session.
#
# Wraps scripts/tosca/subdivide/evaluate/evaluate_geodesic_all_subdivide.sh.
#
# USAGE:
#   bash scripts/tosca/subdivide/evaluate/evaluate_geodesic_all_tmux_subdivide.sh [options]

set -e

NODE="gipdeep10"
GPUS=1
CPUS=8
TIME="24:00:00"
SESSION_NAME="tosca_eval_geodesic_subdivide"
CONDA_ENV="geo_splat"
EXTRA=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --node)      NODE="$2";         shift 2 ;;
        --gpus)      GPUS="$2";         shift 2 ;;
        --cpus)      CPUS="$2";         shift 2 ;;
        --time)      TIME="$2";         shift 2 ;;
        --session)   SESSION_NAME="$2"; shift 2 ;;
        --conda_env) CONDA_ENV="$2";    shift 2 ;;
        --extra)     EXTRA="$2";        shift 2 ;;
        --dry_run)   DRY_RUN=true;      shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

INNER_CMD="cd $PROJECT_ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/tosca/subdivide/evaluate/evaluate_geodesic_all_subdivide.sh $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "TOSCA Geodesic Eval (subdivide) – tmux launcher"
echo "============================================================"
echo "  tmux session:    $SESSION_NAME"
echo "  Node:            $NODE  GPUs:$GPUS  CPUs:$CPUS  Time:$TIME"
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
    tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter
else
    tmux new-session -d -s "$SESSION_NAME"
    sleep 0.5
    tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter
fi

echo ""
echo "Attach with:  tmux attach -t $SESSION_NAME"
