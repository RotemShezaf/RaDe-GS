#!/bin/bash
#
# Train GaussianPatchTransformer on the combined TOSCA dataset (testing config).
#
# What this script does:
#   1. Creates (or attaches to) a tmux session called "train_gpt_tosca_testing"
#   2. Inside that session, allocates a GPU node via srun
#   3. Activates the conda environment and launches training
#
# USAGE:
#   bash scripts/tosca/train_model/train_combined_tosca_test.sh [options]
#
# OPTIONS:
#   --node NAME       SLURM node (default: gipdeep6)
#   --gpus N          Number of GPUs (default: 1)
#   --time HH:MM:SS   SLURM time limit (default: 24:00:00)
#   --ring N          Ring to train on (default: 3)
#   --config PATH     Training config (default: models/configs/tosca/combined_tosca_ring3.yaml)
#   --extra "ARGS"    Extra CLI overrides forwarded to the training script
#   --dry_run         Print the commands without executing
#
# EXAMPLES:
#   # Default – ring 3 on gipdeep6
#   bash scripts/tosca/train_model/train_combined_tosca_test.sh
#
#   # Ring 2 with a custom config
#   bash scripts/tosca/train_model/train_combined_tosca_test.sh --ring 2 --config models/configs/tosca/combined_tosca_ring2.yaml
#
#   # Override batch size and disable wandb
#   bash scripts/tosca/train_model/train_combined_tosca_test.sh --extra "--batch_size 64 --no_wandb"

set -e

# ============================================================================
# Defaults
# ============================================================================
NODE="gipdeep6"
GPUS=1
TIME="24:00:00"
RING=3
TRAIN_CONFIG="/home/rotem.shezaf/RaDe-GS/models/configs/tosca/combined_tosca_ring3.yaml"
EXTRA=""
DRY_RUN=false
SESSION_NAME="train_gpt_tosca_testing"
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
# Resolve project root (two levels up from scripts/tosca/)
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

# ============================================================================
# Build the training command
# ============================================================================
# Use geo_splat conda Python explicitly to avoid .venv taking precedence
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/geo_splat/bin/python3"
if [ ! -x "$PYTHON3" ]; then
    PYTHON3=python3  # fallback
fi
# Source conda init and activate environment, then run training
TRAIN_CMD="cd $SCRIPT_DIR && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
$PYTHON3 models/train_gaussian_patch_transformer.py \
    --train_config $TRAIN_CONFIG \
    --ring $RING \
    $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS_PER_GPU --time=$TIME --pty bash -c '$TRAIN_CMD'"

# ============================================================================
# Print plan
# ============================================================================
echo "============================================================"
echo "Train GaussianPatchTransformer – Combined TOSCA (Testing)"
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
    # Give it a moment to start
    sleep 1
    tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter
fi

echo ""
echo "Training launched in tmux session '$SESSION_NAME'."
echo "Attach with:  tmux attach -t $SESSION_NAME"
echo ""
