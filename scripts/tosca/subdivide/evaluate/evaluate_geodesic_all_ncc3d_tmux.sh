#!/bin/bash
# ============================================================================
# Evaluate geodesic model on all ncc_3d_texture TOSCA shapes via srun + tmux.
#
# Reads gaussian_output paths from tosca_all_ncc_3d.txt (one absolute path per
# line, ignoring comment lines).  Each path already IS the gaussian output dir
# (contains point_cloud/ and geodesic_distance/).
#
# Uses the SDF model by default:
#   checkpoints/tosca_subdivide_sdf/combined_tosca_subdivide_sdf_ring3/best_model.pth
#
# USAGE:
#   bash scripts/tosca/subdivide/evaluate/evaluate_geodesic_all_ncc3d_tmux.sh
#   bash scripts/tosca/subdivide/evaluate/evaluate_geodesic_all_ncc3d_tmux.sh \
#       --model_path checkpoints/my_model/best_model.pth \
#       --node gipdeep10 --num_sources 5
#   bash scripts/tosca/subdivide/evaluate/evaluate_geodesic_all_ncc3d_tmux.sh --dry_run
# ============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"

# --- Defaults ---
NODE="gipdeep10"
GPUS=1
CPUS=8
TIME="12:00:00"
SESSION="eval_ncc3d"
CONDA_ENV="geo_splat"
DRY_RUN=false

MODEL_PATH="$PROJECT_ROOT/checkpoints/tosca_subdivide_sdf/combined_tosca_subdivide_sdf_ring3/best_model.pth"
SOURCES_TXT="$PROJECT_ROOT/DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"
OUTPUT_BASE="$PROJECT_ROOT/geodesic_eval_results/tosca_ncc3d_sdf"
NUM_SOURCES=5
SEED=42
BATCH_SIZE=32
RING=3
DEVICE="cuda"
NO_PLY=""
SKIP_EXISTING=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --model_path)    MODEL_PATH="$2";          shift 2 ;;
        --sources_txt)   SOURCES_TXT="$2";          shift 2 ;;
        --output_base)   OUTPUT_BASE="$2";          shift 2 ;;
        --num_sources)   NUM_SOURCES="$2";          shift 2 ;;
        --seed)          SEED="$2";                 shift 2 ;;
        --batch_size)    BATCH_SIZE="$2";           shift 2 ;;
        --ring)          RING="$2";                 shift 2 ;;
        --node)          NODE="$2";                 shift 2 ;;
        --gpus)          GPUS="$2";                 shift 2 ;;
        --cpus)          CPUS="$2";                 shift 2 ;;
        --time)          TIME="$2";                 shift 2 ;;
        --session)       SESSION="$2";              shift 2 ;;
        --conda_env)     CONDA_ENV="$2";            shift 2 ;;
        --no_ply)        NO_PLY="--no_ply";         shift   ;;
        --skip_existing) SKIP_EXISTING="--skip_existing"; shift ;;
        --dry_run)       DRY_RUN=true;              shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

RUNNER="$SCRIPT_DIR/_run_eval_ncc3d.py"

INNER_CMD="source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate ${CONDA_ENV} && \
cd ${PROJECT_ROOT} && \
python ${RUNNER} \
    --project_root ${PROJECT_ROOT} \
    --sources_txt ${SOURCES_TXT} \
    --output_base ${OUTPUT_BASE} \
    --model_path ${MODEL_PATH} \
    --num_sources ${NUM_SOURCES} \
    --seed ${SEED} \
    --batch_size ${BATCH_SIZE} \
    --ring ${RING} \
    --device ${DEVICE} \
    ${NO_PLY} ${SKIP_EXISTING}"

FULL_CMD="srun --nodelist=${NODE} --gres=gpu:${GPUS} --cpus-per-task=${CPUS} --time=${TIME} --pty bash -c '${INNER_CMD}'"

echo "============================================================"
echo "TOSCA ncc_3d Geodesic Eval — tmux launcher"
echo "============================================================"
echo "  Model:    $MODEL_PATH"
echo "  Sources:  $SOURCES_TXT"
echo "  Output:   $OUTPUT_BASE"
echo "  Node:     $NODE  GPUs:$GPUS  CPUs:$CPUS  Time:$TIME"
echo "  Session:  $SESSION"
echo ""

if $DRY_RUN; then
    echo "[DRY RUN] srun cmd:"
    echo "$FULL_CMD"
    exit 0
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux send-keys -t "$SESSION" "$FULL_CMD" Enter
else
    tmux new-session -d -s "$SESSION"
    sleep 0.3
    tmux send-keys -t "$SESSION" "$FULL_CMD" Enter
fi

echo "Attach with:  tmux attach -t $SESSION"
