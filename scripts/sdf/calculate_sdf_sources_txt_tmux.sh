#!/bin/bash
#
# calculate_sdf_sources_txt_tmux.sh — Launch calculate_sdf_sources_txt.sh
# (Mode-C Laplacian SDF) inside a tmux session on a SLURM GPU node.
#
# USAGE:
#   bash scripts/sdf/calculate_sdf_sources_txt_tmux.sh [options]
#
# OPTIONS:
#   --node NAME          SLURM node (default: gipdeep10)
#   --gpus N             GPUs to request (default: 1)
#   --cpus N             CPUs to request (default: 10)
#   --time HH:MM:SS      SLURM time limit (default: 12:00:00)
#   --session NAME       tmux session name (default: tosca_sdf_mode_c)
#   --conda_env NAME     Conda environment (default: geo_splat)
#   --sources_txt FILE   Path to txt sources file
#                        (default: DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt)
#   --shapes LIST        Comma-separated shapes to process (default: all)
#   --animals LIST       Comma-separated animals to expand (e.g. cat,dog)
#   --extra "ARGS"       Extra args forwarded to calculate_sdf_sources_txt.sh
#   --dry_run            Print commands without executing
#
# EXAMPLES:
#   bash scripts/sdf/calculate_sdf_sources_txt_tmux.sh
#   bash scripts/sdf/calculate_sdf_sources_txt_tmux.sh --shapes cat0,cat2
#   bash scripts/sdf/calculate_sdf_sources_txt_tmux.sh --animals cat --session tosca_sdf_cat

set -e

NODE="gipdeep10"
GPUS=1
CPUS=10
TIME="12:00:00"
SESSION_NAME="tosca_sdf_mode_c"
CONDA_ENV="geo_splat"
DEFAULT_SOURCES_TXT="DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"
SOURCES_TXT="$DEFAULT_SOURCES_TXT"
SHAPES=""
ANIMALS=""
EXTRA=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --node)         NODE="$2";         shift 2 ;;
        --gpus)         GPUS="$2";         shift 2 ;;
        --cpus)         CPUS="$2";         shift 2 ;;
        --time)         TIME="$2";         shift 2 ;;
        --session)      SESSION_NAME="$2"; shift 2 ;;
        --conda_env)    CONDA_ENV="$2";    shift 2 ;;
        --sources_txt)  SOURCES_TXT="$2";  shift 2 ;;
        --shapes)       SHAPES="$2";       shift 2 ;;
        --animals)      ANIMALS="$2";      shift 2 ;;
        --extra)        EXTRA="$2";        shift 2 ;;
        --dry_run)      DRY_RUN=true;      shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

SHAPE_ARG=""
[ -n "$ANIMALS" ] && SHAPE_ARG="--animals $ANIMALS"
[ -z "$SHAPE_ARG" ] && [ -n "$SHAPES" ] && SHAPE_ARG="--shapes $SHAPES"

INNER_CMD="cd $PROJECT_ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/sdf/calculate_sdf_sources_txt.sh \
  --sources_txt $SOURCES_TXT $SHAPE_ARG $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "Calculate SDF (Mode C) — tmux launcher"
echo "============================================================"
echo "  tmux session:  $SESSION_NAME"
echo "  Node:          $NODE"
echo "  GPUs:          $GPUS"
echo "  CPUs:          $CPUS"
echo "  Time limit:    $TIME"
echo "  Conda env:     $CONDA_ENV"
echo "  Sources txt:   $SOURCES_TXT"
echo "  Shapes:        ${SHAPES:-${ANIMALS:-all}}"
echo "  Extra:         ${EXTRA:-<none>}"
echo ""
echo "  srun command:"
echo "    $SRUN_CMD"
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] — nothing executed."
    exit 0
fi

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "tmux session '$SESSION_NAME' exists — sending command..."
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
