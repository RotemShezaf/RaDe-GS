#!/bin/bash
#
# render_tmux_subdivide.sh — Launch MBASS-butterfly TOSCA rendering inside a
# tmux session on a SLURM node (default ω = 0.4, the smallest C² value
# from Theorem 4.1 of Jeong et al. 2024). Pass --sqrt3 to fall back to the
# legacy √3 (Kobbelt 2000) scheme.
#
# Wraps scripts/tosca/subdivide/render/render_all_blue_subdivide.sh.
#
# USAGE:
#   bash scripts/tosca/subdivide/render/render_tmux_subdivide.sh [options]

set -e

NODE="gipdeep10"
CPUS=2
GPUS=1
TIME="24:00:00"
SESSION_NAME="tosca_render_subdivide"
CONDA_ENV="geo_splat"
SHAPES=""
ANIMALS=""
TARGET_VERTEX_COUNT=""
NUM_SUBDIVIDE_STEPS=""
BUTTERFLY_OMEGA=""
USE_SQRT3=false
# Default: enable per-view minimal-radius adjustment so the silhouette
# fills each frame tightly. The auto_camera_radius alone uses the
# worst-case bounding-sphere radius, which leaves large margins for
# elongated meshes (cats, horses) on their narrow axis.
ADJUST=true
ADJUST_MARGIN=""
EXTRA=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --node)                 NODE="$2";                shift 2 ;;
        --cpus)                 CPUS="$2";                shift 2 ;;
        --gpus)                 GPUS="$2";                shift 2 ;;
        --time)                 TIME="$2";                shift 2 ;;
        --session)              SESSION_NAME="$2";        shift 2 ;;
        --conda_env)            CONDA_ENV="$2";           shift 2 ;;
        --shapes)               SHAPES="$2";              shift 2 ;;
        --animals)              ANIMALS="$2";             shift 2 ;;
        --target_vertex_count)  TARGET_VERTEX_COUNT="$2"; shift 2 ;;
        --num_subdivide_steps)  NUM_SUBDIVIDE_STEPS="$2"; shift 2 ;;
        --butterfly_omega)      BUTTERFLY_OMEGA="$2";     shift 2 ;;
        --sqrt3)                USE_SQRT3=true;            shift   ;;
        --adjust)               ADJUST=true;              shift   ;;
        --no_adjust)            ADJUST=false;             shift   ;;
        --adjust_margin)        ADJUST_MARGIN="$2";       shift 2 ;;
        --extra)                EXTRA="$2";               shift 2 ;;
        --dry_run)              DRY_RUN=true;             shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

SHAPE_ARG=""
[ -n "$ANIMALS" ] && SHAPE_ARG="--animals $ANIMALS"
[ -z "$SHAPE_ARG" ] && [ -n "$SHAPES" ] && SHAPE_ARG="--shapes $SHAPES"
SUB_ARG=""
[ -n "$NUM_SUBDIVIDE_STEPS" ] && SUB_ARG="--num_subdivide_steps $NUM_SUBDIVIDE_STEPS"
[ -z "$SUB_ARG" ] && [ -n "$TARGET_VERTEX_COUNT" ] && SUB_ARG="--target_vertex_count $TARGET_VERTEX_COUNT"
SCHEME_ARG=""
if [ "$USE_SQRT3" = true ]; then
    SCHEME_ARG="--sqrt3"
elif [ -n "$BUTTERFLY_OMEGA" ]; then
    SCHEME_ARG="--butterfly_omega $BUTTERFLY_OMEGA"
fi
ADJUST_ARG=""
if [ "$ADJUST" = true ]; then
    ADJUST_ARG="--adjust"
    [ -n "$ADJUST_MARGIN" ] && ADJUST_ARG="$ADJUST_ARG --adjust_margin $ADJUST_MARGIN"
fi

INNER_CMD="cd $PROJECT_ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/tosca/subdivide/render/render_all_blue_subdivide.sh $SHAPE_ARG $SUB_ARG $SCHEME_ARG $ADJUST_ARG $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --cpus-per-task=$CPUS --gres=gpu:$GPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "TOSCA Rendering (subdivide) – tmux launcher"
echo "============================================================"
echo "  tmux session:    $SESSION_NAME"
echo "  Node:            $NODE  GPUs:$GPUS  CPUs:$CPUS  Time:$TIME"
echo "  Shapes:          ${SHAPES:-${ANIMALS:-all}}"
echo "  Subdivide:       ${SUB_ARG:-<defaults from wrapper>}"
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
