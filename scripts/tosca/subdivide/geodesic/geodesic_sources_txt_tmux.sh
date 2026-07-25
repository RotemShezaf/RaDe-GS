#!/bin/bash
#
# geodesic_sources_txt_tmux.sh — Launch TOSCA geodesic computation for
# Gaussian outputs listed in a txt file, inside a tmux session on a SLURM
# node.
#
# Wraps scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt.sh.
#
# USAGE:
#   bash scripts/tosca/subdivide/geodesic/geodesic_sources_txt_tmux.sh \
#       --sources_txt DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt
#
# OPTIONS:
#   --sources_txt FILE             Txt file with Gaussian output paths (required)
#   --node NODE                    SLURM node to run on (default: gipdeep8)
#   --cpus N                       CPUs per task (default: 70)
#   --time TIME                    SLURM time limit (default: 24:00:00)
#   --session SESSION              tmux session name (default: tosca_geodesic_sources)
#   --conda_env ENV                Conda environment (default: geo_splat)
#   --shapes LIST                  Comma-separated shapes to process (default: all)
#   --extra ARGS                   Extra arguments forwarded to compute_geodesic_sources_txt.sh
#   --dry_run                      Print commands without executing
#   --help|-h                      Show this help text
#
# NOTES:
#   By default this script passes --max_gauss_mesh_dist_for_source 0.8 to the
#   inner script.  Override via --extra "--max_gauss_mesh_dist_for_source 0.5".

set -e

NODE="gipdeep8"
CPUS=70
TIME="24:00:00"
SESSION_NAME="tosca_geodesic_sources"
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

# Default: filter sources by surface distance to exclude floating Gaussians
DEFAULT_DIST_ARG="--max_gauss_mesh_dist_for_source 0.8"

INNER_CMD="cd $PROJECT_ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt.sh \
    --sources_txt $SOURCES_TXT \
    $DEFAULT_DIST_ARG \
    $SHAPE_ARG \
    $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "TOSCA Geodesic sources-txt – tmux launcher"
echo "============================================================"
echo "  tmux session:    $SESSION_NAME"
echo "  Node:            $NODE  CPUs:$CPUS  Time:$TIME"
echo "  Sources txt:     $SOURCES_TXT"
echo "  Shapes filter:   ${SHAPES:-all}"
echo "  Dist filter:     $DEFAULT_DIST_ARG"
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
