#!/bin/bash
#
# render_tmux_ncc3d_subdivide.sh — Launch the gorilla8-recipe TOSCA render
# (3D fBm vertex coloring + surface_bubble cameras + butterfly subdivision)
# inside a tmux session on a SLURM node. Wraps
# scripts/tosca/subdivide/render/render_all_ncc3d_subdivide.sh.
#
# USAGE:
#   bash scripts/tosca/subdivide/render/render_tmux_ncc3d_subdivide.sh [options]

set -e

NODE="gipdeep6"
CPUS=4
GPUS=4
TIME="24:00:00"
SESSION_NAME="tosca_render_ncc3d"
CONDA_ENV="geo_splat"
SHAPES=""
ANIMALS=""
NUM_VIEWS=""
NUM_SUBDIVIDE_STEPS=""
BUTTERFLY_OMEGA=""
USE_SQRT3=false
LIGHT_ID="0"
USE_DECOUPLED_APPEARANCE=true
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
        --num_views)            NUM_VIEWS="$2";           shift 2 ;;
        --num_subdivide_steps)  NUM_SUBDIVIDE_STEPS="$2"; shift 2 ;;
        --butterfly_omega)      BUTTERFLY_OMEGA="$2";     shift 2 ;;
        --sqrt3)                USE_SQRT3=true;            shift   ;;
        --light_id)             LIGHT_ID="$2"; USE_DECOUPLED_APPEARANCE=false; shift 2 ;;
        --use_decoupled_appearance) USE_DECOUPLED_APPEARANCE=true; shift ;;
        --no_decoupled_appearance)  USE_DECOUPLED_APPEARANCE=false; shift ;;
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
NUM_VIEWS_ARG=""
[ -n "$NUM_VIEWS" ] && NUM_VIEWS_ARG="--num_views $NUM_VIEWS"
SUB_ARG=""
[ -n "$NUM_SUBDIVIDE_STEPS" ] && SUB_ARG="--num_subdivide_steps $NUM_SUBDIVIDE_STEPS"
SCHEME_ARG=""
if [ "$USE_SQRT3" = true ]; then
    SCHEME_ARG="--sqrt3"
elif [ -n "$BUTTERFLY_OMEGA" ]; then
    SCHEME_ARG="--butterfly_omega $BUTTERFLY_OMEGA"
fi
if [ "$USE_DECOUPLED_APPEARANCE" = true ]; then
    LIGHT_ARG="--use_decoupled_appearance"
else
    LIGHT_ARG="--light_id $LIGHT_ID"
fi

INNER_CMD="cd $PROJECT_ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/tosca/subdivide/render/render_all_ncc3d_subdivide.sh $SHAPE_ARG $NUM_VIEWS_ARG $SUB_ARG $SCHEME_ARG $LIGHT_ARG $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --cpus-per-task=$CPUS --gres=gpu:$GPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "TOSCA Rendering (subdivide, ncc_3d) – tmux launcher"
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
