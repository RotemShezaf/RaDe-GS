#!/bin/bash
#
# Train GaussianPatchTransformer – Ring 2 (down_sample_dataset).
#
# USAGE:
#   bash scripts/polynomial/down_sample_dataset/train/train_combined_polynomial_ring2.sh [options]
#
# OPTIONS:
#   --node NAME       SLURM node (default: gipdeep10)
#   --gpus N          Number of GPUs (default: 1)
#   --time HH:MM:SS   SLURM time limit (default: 24:00:00)
#   --config PATH     Training config (default: models/configs/down_sample_dataset/combined_polynomial_ring2.yaml)
#   --extra "ARGS"    Extra CLI overrides forwarded to the training script
#   --dry_run         Print the commands without executing

set -e

NODE="gipdeep10"
GPUS=1
TIME="24:00:00"
RING=2
TRAIN_CONFIG="/home/rotem.shezaf/RaDe-GS/models/configs/down_sample_dataset/combined_polynomial_ring2.yaml"
EXTRA=""
DRY_RUN=false
SESSION_NAME="train_nd_r2"
CONDA_ENV="geo_splat"
CPUS_PER_GPU=6

while [[ $# -gt 0 ]]; do
    case $1 in
        --node)       NODE="$2";         shift 2 ;;
        --gpus)       GPUS="$2";         shift 2 ;;
        --cpus)       CPUS_PER_GPU="$2"; shift 2 ;;
        --time)       TIME="$2";         shift 2 ;;
        --config)     TRAIN_CONFIG="$2"; shift 2 ;;
        --extra)      EXTRA="$2";        shift 2 ;;
        --dry_run)    DRY_RUN=true;      shift   ;;
        --help|-h)
            sed -n '2,/^$/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/geo_splat/bin/python3"
if [ ! -x "$PYTHON3" ]; then PYTHON3=python3; fi

TRAIN_CMD="cd $SCRIPT_DIR && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
$PYTHON3 models/train_gaussian_patch_transformer.py \
    --train_config $TRAIN_CONFIG \
    --ring $RING \
    $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS_PER_GPU --time=$TIME --pty bash -c '$TRAIN_CMD'"

echo "============================================================"
echo "Train GaussianPatchTransformer – Ring 2 (down_sample_dataset)"
echo "============================================================"
echo "  tmux session:  $SESSION_NAME"
echo "  Node:          $NODE   |  GPUs: $GPUS"
echo "  Ring:          $RING"
echo "  Train config:  $TRAIN_CONFIG"
echo "  Extra args:    ${EXTRA:-<none>}"
echo ""
echo "  srun command:"
echo "    $SRUN_CMD"
echo ""

if [ "$DRY_RUN" = true ]; then echo "[DRY RUN]"; exit 0; fi

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "tmux session '$SESSION_NAME' exists – sending command..."
    tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter
else
    echo "Creating tmux session '$SESSION_NAME'..."
    tmux new-session -d -s "$SESSION_NAME"
    sleep 1
    tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter
fi

echo "Attach with:  tmux attach -t $SESSION_NAME"
