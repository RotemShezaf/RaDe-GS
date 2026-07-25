#!/bin/bash
# ============================================================================
# Run evaluate_model_vs_gt.py on all ncc_3d_texture TOSCA shapes via tmux,
# with up to MAX_PARALLEL srun jobs concurrent (each gets its own GPU).
#
# Defaults to the SDF model:
#   models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml
#
# USAGE:
#   bash scripts/tosca/subdivide/evaluate_scripts/evaluate_model_vs_gt_all_ncc3d_tmux.sh
#   bash scripts/tosca/subdivide/evaluate_scripts/evaluate_model_vs_gt_all_ncc3d_tmux.sh \
#       --max_parallel 3 --node gipdeep9 --skip_existing
#   bash scripts/tosca/subdivide/evaluate_scripts/evaluate_model_vs_gt_all_ncc3d_tmux.sh --dry_run
# ============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"

# --- Defaults ---
NODE="gipdeep9"
GPUS=1
CPUS=6
TIME="2:00:00"
MAX_PARALLEL=1
SESSION="eval_mvg_ncc3d"
CONDA_ENV="geo_splat"
DRY_RUN=false
SKIP_EXISTING=""
DEVICE="cuda"

TRAIN_CONFIG="$PROJECT_ROOT/models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml"
SOURCES_TXT="$PROJECT_ROOT/DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"

while [[ $# -gt 0 ]]; do
    case $1 in
        --train_config)  TRAIN_CONFIG="$2"; shift 2 ;;
        --sources_txt)   SOURCES_TXT="$2";  shift 2 ;;
        --node)          NODE="$2";         shift 2 ;;
        --gpus)          GPUS="$2";         shift 2 ;;
        --cpus)          CPUS="$2";         shift 2 ;;
        --time)          TIME="$2";         shift 2 ;;
        --max_parallel)  MAX_PARALLEL="$2"; shift 2 ;;
        --session)       SESSION="$2";      shift 2 ;;
        --conda_env)     CONDA_ENV="$2";    shift 2 ;;
        --device)        DEVICE="$2";       shift 2 ;;
        --skip_existing) SKIP_EXISTING="--skip_existing"; shift ;;
        --dry_run)       DRY_RUN=true;      shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

RUNNER="$SCRIPT_DIR/_run_eval_model_vs_gt_ncc3d.py"
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/$CONDA_ENV/bin/python3"
if [ ! -x "$PYTHON3" ]; then PYTHON3=python3; fi

INNER_CMD="source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate ${CONDA_ENV} && \
cd ${PROJECT_ROOT} && \
${PYTHON3} ${RUNNER} \
    --project_root ${PROJECT_ROOT} \
    --sources_txt ${SOURCES_TXT} \
    --train_config ${TRAIN_CONFIG} \
    --node ${NODE} \
    --gpus ${GPUS} \
    --cpus ${CPUS} \
    --time ${TIME} \
    --max_parallel ${MAX_PARALLEL} \
    --conda_env ${CONDA_ENV} \
    --device ${DEVICE} \
    ${SKIP_EXISTING}"

echo "============================================================"
echo "TOSCA ncc_3d evaluate_model_vs_gt — parallel tmux launcher"
echo "============================================================"
echo "  Train config:   $TRAIN_CONFIG"
echo "  Sources:        $SOURCES_TXT"
echo "  Node:           $NODE  GPUs:$GPUS  CPUs:$CPUS  Time:$TIME"
echo "  Max parallel:   $MAX_PARALLEL"
echo "  Skip existing:  ${SKIP_EXISTING:-no}"
echo "  Session:        $SESSION"
echo "  Logs:           ${PROJECT_ROOT}/geodesic_propagation/eval_output/_logs_ncc3d_mvg/"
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
