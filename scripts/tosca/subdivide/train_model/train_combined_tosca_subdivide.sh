#!/bin/bash
#
# Train GaussianPatchTransformer on the COMBINED TOSCA √3-subdivide dataset.
#
# Identical to scripts/tosca/train_model/train_combined_tosca.sh except it
# defaults to:
#   - models/configs/tosca/combined_tosca_subdivide_ring{N}.yaml
#   - tmux session name "train_gpt_tosca_subdivide"
#
# USAGE:
#   bash scripts/tosca/subdivide/train_model/train_combined_tosca_subdivide.sh [options]
#
# OPTIONS:
#   --node NAME       SLURM node (default: gipdeep10)
#   --gpus N          Number of GPUs (default: 1)
#   --time HH:MM:SS   SLURM time limit (default: 24:00:00)
#   --ring N          Ring to train on (default: 3)
#   --config PATH     Training config (default: models/configs/tosca/combined_tosca_subdivide_ring{ring}.yaml)
#   --extra "ARGS"    Extra CLI overrides forwarded to the training script
#   --session NAME    tmux session name (default: train_gpt_tosca_subdivide)
#   --dry_run         Print the commands without executing

set -e

NODE="gipdeep9"
GPUS=1
TIME="24:00:00"
RING=3
TRAIN_CONFIG=""
EXTRA="--resume"
DRY_RUN=false
SESSION_NAME="train_gpt_tosca_subdivide"
CONDA_ENV="geo_splat"
CPUS_PER_GPU=6

while [[ $# -gt 0 ]]; do
    case $1 in
        --node)       NODE="$2";         shift 2 ;;
        --gpus)       GPUS="$2";         shift 2 ;;
        --time)       TIME="$2";         shift 2 ;;
        --ring)       RING="$2";         shift 2 ;;
        --config)     TRAIN_CONFIG="$2"; shift 2 ;;
        --extra)      EXTRA="$2";        shift 2 ;;
        --session)    SESSION_NAME="$2"; shift 2 ;;
        --dry_run)    DRY_RUN=true;      shift   ;;
        --help|-h)
            sed -n '2,/^$/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

if [ -z "$TRAIN_CONFIG" ]; then
    TRAIN_CONFIG="$PROJECT_ROOT/models/configs/tosca/combined_tosca_subdivide_ring${RING}.yaml"
fi

CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/geo_splat/bin/python3"
if [ ! -x "$PYTHON3" ]; then
    PYTHON3=python3
fi

TRAIN_CMD="cd $PROJECT_ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
$PYTHON3 models/train_gaussian_patch_transformer.py \
    --train_config $TRAIN_CONFIG \
    --ring $RING \
    $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS_PER_GPU --time=$TIME --pty bash -c '$TRAIN_CMD'"

echo "============================================================"
echo "Train GaussianPatchTransformer – Combined TOSCA (√3-subdivide)"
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

if [ ! -f "$TRAIN_CONFIG" ]; then
    echo "WARNING: Training config not found: $TRAIN_CONFIG"
fi

if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] – nothing executed."
    exit 0
fi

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
