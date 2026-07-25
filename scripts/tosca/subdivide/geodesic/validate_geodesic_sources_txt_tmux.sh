#!/bin/bash
#
# validate_geodesic_sources_txt_tmux.sh — Launch TOSCA geodesic validation
# for Gaussian outputs listed in a txt file, inside a tmux session on a
# SLURM node.
#
# Wraps scripts/tosca/subdivide/geodesic/validate_geodesic_sources_txt.sh.
#
# USAGE:
#   bash scripts/tosca/subdivide/geodesic/validate_geodesic_sources_txt_tmux.sh \
#       --sources_txt DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt
#
# OPTIONS:
#   --sources_txt FILE             Txt file with Gaussian output paths (required)
#   --node NODE                    SLURM node to run on (default: gipdeep8)
#   --cpus N                       CPUs per task (default: 8)
#   --time TIME                    SLURM time limit (default: 02:00:00)
#   --session SESSION              tmux session name (default: tosca_validate_geodesic)
#   --conda_env ENV                Conda environment (default: geo_splat)
#   --shapes LIST                  Comma-separated shapes to process (default: all)
#   --extra ARGS                   Extra arguments forwarded to validate_geodesic_sources_txt.sh
#   --dry_run                      Print commands without executing
#   --help|-h                      Show this help text

set -e

NODE="gipdeep8"
CPUS=50
TIME="02:00:00"
SESSION_NAME="tosca_validate_geodesic"
CONDA_ENV="geo_splat"
SOURCES_TXT=""
SHAPES=""
EXTRA=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --sources_txt)  SOURCES_TXT="$2";    shift 2 ;;
        --node)         NODE="$2";           shift 2 ;;
        --cpus)         CPUS="$2";           shift 2 ;;
        --time)         TIME="$2";           shift 2 ;;
        --session)      SESSION_NAME="$2";   shift 2 ;;
        --conda_env)    CONDA_ENV="$2";      shift 2 ;;
        --shapes)       SHAPES="$2";         shift 2 ;;
        --extra)        EXTRA="$2";          shift 2 ;;
        --dry_run)      DRY_RUN=true;        shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [ -z "$SOURCES_TXT" ]; then
    echo "Error: --sources_txt is required." >&2
    exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

SHAPE_ARG=""
[ -n "$SHAPES" ] && SHAPE_ARG="--shapes $SHAPES"

INNER_CMD="cd $PROJECT_ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/tosca/subdivide/geodesic/validate_geodesic_sources_txt.sh \
    --sources_txt $SOURCES_TXT \
    $SHAPE_ARG \
    $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "TOSCA Geodesic Validation – tmux launcher"
echo "============================================================"
echo "  tmux session:    $SESSION_NAME"
echo "  Node:            $NODE  CPUs:$CPUS  Time:$TIME"
echo "  Sources txt:     $SOURCES_TXT"
echo "  Shapes filter:   ${SHAPES:-all}"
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
