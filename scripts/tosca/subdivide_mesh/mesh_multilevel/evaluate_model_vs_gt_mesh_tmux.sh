#!/bin/bash
# ============================================================================
# Run evaluate_model_vs_gt.py (input_type=mesh) on all TOSCA mesh-multilevel
# shapes x levels via tmux, with up to MAX_PARALLEL srun jobs concurrent
# (each gets its own GPU).
#
# Defaults to the INDEX-PE mesh-multilevel model:
#   models/configs/subdivide_mesh/combined_tosca_mesh_multilevel_index_ring3.yaml
#
# A/B twin of scripts/tosca/subdivide/evaluate_scripts/evaluate_model_vs_gt_all_ncc3d_tmux.sh,
# but for the xyz-only mesh-vertex track (mesh.ply faces + gt_geodesic.npz dvert).
#
# USAGE:
#   bash scripts/tosca/subdivide_mesh/mesh_multilevel/evaluate_model_vs_gt_mesh_tmux.sh
#   bash scripts/tosca/subdivide_mesh/mesh_multilevel/evaluate_model_vs_gt_mesh_tmux.sh \
#       --node gipdeep9 --max_parallel 3 --skip_existing
#   bash scripts/tosca/subdivide_mesh/mesh_multilevel/evaluate_model_vs_gt_mesh_tmux.sh --dry_run
#
# OPTIONS:
#   --train_config PATH   Training config YAML (default: index ring3)
#   --mesh_root PATH      Dataset root (default: TrainData/TOSCA/mesh_multilevel)
#   --levels "3 4 5 6"    Levels to evaluate (default: "3 4 5 6")
#   --shapes "cat0 ..."   Subset of shapes (default: all)
#   --node NAME           SLURM node      (default: gipdeep9)
#   --gpus N              GPUs per job    (default: 1)
#   --cpus N              CPUs per job    (default: 6)
#   --time HH:MM:SS       SLURM time      (default: 2:00:00)
#   --max_parallel N      Concurrent jobs (default: 3)
#   --session NAME        tmux session    (default: eval_mvg_mm_index)
#   --conda_env NAME      conda env       (default: geo_splat)
#   --device cuda|cpu     (default: cuda)
#   --skip_existing       Skip (shape,level) whose model_vs_gt.csv exists
#   --dry_run             Print the inner command without executing
# ============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"

# --- Defaults ---
NODE="gipdeep9"
GPUS=1
CPUS=6
TIME="2:00:00"
MAX_PARALLEL=3
SESSION="eval_mvg_mm_index"
CONDA_ENV="geo_splat"
DRY_RUN=false
SKIP_EXISTING=""
DEVICE="cuda"
LEVELS="3 4 5 6"
SHAPES=""
MESH_ROOT="TrainData/TOSCA/mesh_multilevel"

TRAIN_CONFIG="$PROJECT_ROOT/models/configs/subdivide_mesh/combined_tosca_mesh_multilevel_index_ring3.yaml"

while [[ $# -gt 0 ]]; do
    case $1 in
        --train_config) TRAIN_CONFIG="$2"; shift 2 ;;
        --mesh_root)    MESH_ROOT="$2";    shift 2 ;;
        --levels)       LEVELS="$2";       shift 2 ;;
        --shapes)       SHAPES="$2";       shift 2 ;;
        --node)         NODE="$2";         shift 2 ;;
        --gpus)         GPUS="$2";         shift 2 ;;
        --cpus)         CPUS="$2";         shift 2 ;;
        --time)         TIME="$2";         shift 2 ;;
        --max_parallel) MAX_PARALLEL="$2"; shift 2 ;;
        --session)      SESSION="$2";      shift 2 ;;
        --conda_env)    CONDA_ENV="$2";    shift 2 ;;
        --device)       DEVICE="$2";       shift 2 ;;
        --skip_existing) SKIP_EXISTING="--skip_existing"; shift ;;
        --dry_run)      DRY_RUN=true;      shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

RUNNER="$SCRIPT_DIR/_run_eval_model_vs_gt_mesh.py"
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/$CONDA_ENV/bin/python3"
if [ ! -x "$PYTHON3" ]; then PYTHON3=python3; fi

INNER_CMD="source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate ${CONDA_ENV} && \
cd ${PROJECT_ROOT} && \
${PYTHON3} ${RUNNER} \
    --project_root ${PROJECT_ROOT} \
    --train_config ${TRAIN_CONFIG} \
    --mesh_root ${MESH_ROOT} \
    --levels '${LEVELS}' \
    --shapes '${SHAPES}' \
    --node ${NODE} \
    --gpus ${GPUS} \
    --cpus ${CPUS} \
    --time ${TIME} \
    --max_parallel ${MAX_PARALLEL} \
    --conda_env ${CONDA_ENV} \
    --device ${DEVICE} \
    ${SKIP_EXISTING}"

echo "============================================================"
echo "TOSCA mesh-multilevel evaluate_model_vs_gt — parallel tmux launcher"
echo "============================================================"
echo "  Train config:   $TRAIN_CONFIG"
echo "  Mesh root:      $MESH_ROOT"
echo "  Levels:         $LEVELS"
echo "  Shapes:         ${SHAPES:-<all>}"
echo "  Node:           $NODE  GPUs/job:$GPUS  CPUs:$CPUS  Time:$TIME"
echo "  Max parallel:   $MAX_PARALLEL"
echo "  Skip existing:  ${SKIP_EXISTING:-no}"
echo "  Session:        $SESSION"
echo "  Logs:           ${PROJECT_ROOT}/geodesic_propagation/eval_output/_logs_mesh_multilevel_mvg/"
echo ""

if $DRY_RUN; then
    echo "[DRY RUN] inner cmd would be:"
    echo "$INNER_CMD"
    exit 0
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux send-keys -t "$SESSION" "$INNER_CMD" Enter
else
    tmux new-session -d -s "$SESSION"
    sleep 0.3
    tmux send-keys -t "$SESSION" "$INNER_CMD" Enter
fi

echo "Attach with:  tmux attach -t $SESSION"
