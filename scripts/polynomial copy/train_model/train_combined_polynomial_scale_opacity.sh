#!/bin/bash
#
# Train GaussianPatchTransformer on the combined polynomial dataset
# with scale + opacity attributes and high dropout (0.99).
#
# What this script does:
#   1. Creates (or attaches to) a tmux session called "train_gpt_so"
#   2. Inside that session, allocates a GPU node via srun
#   3. Activates the conda environment and launches training
#
# USAGE:
#   bash scripts/train_combined_polynomial_scale_opacity.sh [options]
#
# OPTIONS:
#   --node NAME       SLURM node (default: gipdeep7)
#   --gpus N          Number of GPUs (default: 1)
#   --time HH:MM:SS   SLURM time limit (default: 24:00:00)
#   --ring N          Ring to train on (default: 3)
#   --config PATH     Training config (default: models/configs/combined_polynomial_ring3_dropout99_scale_opacity.yaml)
#   --extra "ARGS"    Extra CLI overrides forwarded to the training script
#   --dry_run         Print the commands without executing
#
# EXAMPLES:
#   # Default – ring 3, scale+opacity, on gipdeep7
#   bash scripts/train_combined_polynomial_scale_opacity.sh
#
#   # Override batch size on the fly
#   bash scripts/train_combined_polynomial_scale_opacity.sh --extra "--batch_size 128 --no_wandb"

set -e

# ============================================================================
# Defaults
# ============================================================================
NODE="gipdeep8"
GPUS=1
TIME="24:00:00"
RING=3
TRAIN_CONFIG="/home/rotem.shezaf/RaDe-GS/models/configs/combined_polynomial_ring3_dropout99_scale_opacity.yaml"
EXTRA=""
DRY_RUN=false
SESSION_NAME="train_gpt_so"
CONDA_ENV="geo_splat"
CPUS_PER_GPU=6

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --node)       NODE="$2";         shift 2 ;;
        --gpus)       GPUS="$2";         shift 2 ;;
        --time)       TIME="$2";         shift 2 ;;
        --ring)       RING="$2";         shift 2 ;;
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

# ============================================================================
# Resolve project root (parent of scripts/)
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

# ============================================================================
# Build the training command
# ============================================================================
TRAIN_CMD="cd $SCRIPT_DIR && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
python models/train_gaussian_patch_transformer.py \
    --train_config $TRAIN_CONFIG \
    --ring $RING \
    $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS_PER_GPU --time=$TIME --pty bash -c '$TRAIN_CMD'"

# ============================================================================
# Print plan
# ============================================================================
echo "============================================================"
echo "Train GaussianPatchTransformer – Scale+Opacity, Dropout 0.99"
echo "============================================================"
echo "  tmux session:  $SESSION_NAME"
echo "  Node:          $NODE"
echo "  GPUs:          $GPUS"
echo "  Time limit:    $TIME"
echo "  Ring:          $RING"
echo "  Train config:  $TRAIN_CONFIG"
echo "  Conda env:     $CONDA_ENV"
echo "  Extra args:    ${EXTRA:-<none>}"
echo ""
echo "  srun command:"
echo "    $SRUN_CMD"
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] – nothing executed."
    exit 0
fi

# ============================================================================
# Create / attach tmux session and launch
# ============================================================================
if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "tmux session '$SESSION_NAME' already exists – sending command..."
    tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter
else
    echo "Creating tmux session '$SESSION_NAME'..."
    tmux new-session -d -s "$SESSION_NAME"
    sleep 1
    tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter
fi

echo ""
echo "Training launched in tmux session '$SESSION_NAME'."
echo "Attach with:  tmux attach -t $SESSION_NAME"
echo ""
