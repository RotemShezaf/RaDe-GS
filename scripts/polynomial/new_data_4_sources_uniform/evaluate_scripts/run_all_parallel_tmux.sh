#!/bin/bash
#
# Launch all parallel evaluation scripts in a single tmux session.
# (new_data_4_sources_uniform variant)
#
# Creates a tmux session with 6 named windows, one per *_all.sh script.
# Each window runs the corresponding parallel eval script independently.
#
# USAGE:
#   bash scripts/polynomial/new_data_4_sources_uniform/evaluate_scripts/run_all_parallel_tmux.sh [options]
#
# OPTIONS:
#   --session NAME         tmux session name (default: eval_all_parallel)
#   --synth_data_base DIR  Gaussian data base dir (default: TrainData/Polynomial/SyntheticColmapData)
#   --surfaces LIST        Comma-separated surface types (default: HyperbolicParaboloid)
#   --textures LIST        Comma-separated texture names (default: blue)
#   --levels LIST          Comma-separated colmap levels (default: 02,03,04)
#   --light_ids LIST       Comma-separated light IDs (default: 0,1,2,3)
#   --outputs LIST         Comma-separated output names (default: output)
#   --node NAME            SLURM node (default: gipdeep10)
#   --time HH:MM:SS        SLURM time limit (default: 4:00:00)
#   --gpus N               GPUs per job for GPU-needing scripts (default: 1)
#   --train_config PATH    Training config YAML (default: combined_polynomial_ring3.yaml)
#   --model_path PATH      Model checkpoint path (optional)
#   --dataset_config PATH  Dataset config YAML (optional)
#   --max_parallel N       Max parallel jobs per script (default: 4)
#   --k_values LIST        k values for sweep_knn (default: 8,10,11,12,13,14,15,16,18,20)
#   --ring N               Ring level for sweep_knn (default: 3)
#   --sweep_levels LIST    Levels for sweep_knn (default: level_03)
#   --sweep_lights LIST    Lights for sweep_knn (default: light_0,light_1,light_2,light_3)
#   --dry_run              Print window commands without creating tmux session
#   --skip_existing        Pass --skip_existing to all child scripts

set -e

# ============================================================================
# Default values
# ============================================================================
SESSION_NAME="eval_all_parallel"
SYNTH_DATA_BASE="TrainData/Polynomial/SyntheticColmapData"
SURFACES="HyperbolicParaboloid"
TEXTURES="blue"
LEVELS="02,03,04"
LIGHT_IDS="0,1,2,3"
OUTPUTS="output"
NODE="gipdeep10"
TIME="4:00:00"
GPUS=1
TRAIN_CONFIG="/home/rotem.shezaf/RaDe-GS/models/configs/new_data_4_sources_uniform/combined_polynomial_ring3.yaml"
MODEL_PATH=""
DATASET_CONFIG=""
MAX_PARALLEL=4
K_VALUES="8,10,11,12,13,14,15,16,18,20"
RING="3"
SWEEP_LEVELS="level_03"
SWEEP_LIGHTS="light_0,light_1,light_2,light_3"
DRY_RUN=false
SKIP_EXISTING=false

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --session)          SESSION_NAME="$2";    shift 2 ;;
        --synth_data_base)  SYNTH_DATA_BASE="$2"; shift 2 ;;
        --surfaces)         SURFACES="$2";        shift 2 ;;
        --textures)         TEXTURES="$2";        shift 2 ;;
        --levels)           LEVELS="$2";          shift 2 ;;
        --light_ids)        LIGHT_IDS="$2";       shift 2 ;;
        --outputs)          OUTPUTS="$2";         shift 2 ;;
        --node)             NODE="$2";            shift 2 ;;
        --time)             TIME="$2";            shift 2 ;;
        --gpus)             GPUS="$2";            shift 2 ;;
        --train_config)     TRAIN_CONFIG="$2";    shift 2 ;;
        --model_path)       MODEL_PATH="$2";      shift 2 ;;
        --dataset_config)   DATASET_CONFIG="$2";  shift 2 ;;
        --max_parallel)     MAX_PARALLEL="$2";    shift 2 ;;
        --k_values)         K_VALUES="$2";        shift 2 ;;
        --ring)             RING="$2";            shift 2 ;;
        --sweep_levels)     SWEEP_LEVELS="$2";    shift 2 ;;
        --sweep_lights)     SWEEP_LIGHTS="$2";    shift 2 ;;
        --dry_run)          DRY_RUN=true;         shift   ;;
        --skip_existing)    SKIP_EXISTING=true;   shift   ;;
        --help|-h)
            sed -n '2,/^$/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ============================================================================
# Resolve script directory
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ============================================================================
# Build common flags
# ============================================================================
COMMON_FLAGS="--synth_data_base $SYNTH_DATA_BASE \
  --surfaces $SURFACES \
  --textures $TEXTURES \
  --levels $LEVELS \
  --light_ids $LIGHT_IDS \
  --outputs $OUTPUTS \
  --node $NODE \
  --time $TIME \
  --max_parallel $MAX_PARALLEL"

if [[ "$SKIP_EXISTING" = true ]]; then COMMON_FLAGS="$COMMON_FLAGS --skip_existing"; fi
if [[ "$DRY_RUN" = true ]];        then COMMON_FLAGS="$COMMON_FLAGS --dry_run"; fi

GPU_FLAGS="--gpus $GPUS"
CONFIG_FLAGS=""
if [[ -n "$TRAIN_CONFIG" ]];   then CONFIG_FLAGS="$CONFIG_FLAGS --train_config $TRAIN_CONFIG"; fi
if [[ -n "$MODEL_PATH" ]];     then CONFIG_FLAGS="$CONFIG_FLAGS --model_path $MODEL_PATH"; fi
if [[ -n "$DATASET_CONFIG" ]]; then CONFIG_FLAGS="$CONFIG_FLAGS --dataset_config $DATASET_CONFIG"; fi

# Per-window commands
CMD_GEODESIC="bash $SCRIPT_DIR/evaluate_geodesic_all.sh $COMMON_FLAGS $GPU_FLAGS $CONFIG_FLAGS"
CMD_MODEL_VS_GT="bash $SCRIPT_DIR/evaluate_model_vs_gt_all.sh $COMMON_FLAGS $GPU_FLAGS $CONFIG_FLAGS"
CMD_NN_STATS="bash $SCRIPT_DIR/analyze_nn_stats_all.sh $COMMON_FLAGS"
CMD_PROPAGATION="bash $SCRIPT_DIR/run_eval_propagation_all.sh $COMMON_FLAGS $GPU_FLAGS $CONFIG_FLAGS"
CMD_SWEEP_KNN="bash $SCRIPT_DIR/sweep_knn_all.sh \
  --surfaces $SURFACES \
  --node $NODE \
  --time $TIME \
  --k_values $K_VALUES \
  --ring $RING \
  --levels $SWEEP_LEVELS \
  --lights $SWEEP_LIGHTS \
  --max_parallel $MAX_PARALLEL"
if [[ "$SKIP_EXISTING" = true ]]; then CMD_SWEEP_KNN="$CMD_SWEEP_KNN --skip_existing"; fi
if [[ "$DRY_RUN" = true ]];        then CMD_SWEEP_KNN="$CMD_SWEEP_KNN --dry_run"; fi

# ============================================================================
# Print plan
# ============================================================================
echo "============================================================"
echo "Launch All Parallel Evaluations via tmux – new_data_4_sources_uniform"
echo "============================================================"
echo ""
echo "  tmux session:     $SESSION_NAME"
echo "  Node:             $NODE"
echo "  GPUs:             $GPUS"
echo "  Surfaces:         $SURFACES"
echo "  Levels:           $LEVELS"
echo "  Light IDs:        $LIGHT_IDS"
echo "  Max parallel:     $MAX_PARALLEL"
echo "  Dry run:          $DRY_RUN"
echo ""
echo "  Windows to create:"
echo "    [1] geodesic    → evaluate_geodesic_all.sh"
echo "    [2] model_vs_gt → evaluate_model_vs_gt_all.sh"
echo "    [3] nn_stats    → analyze_nn_stats_all.sh"
echo "    [5] propagation → run_eval_propagation_all.sh"
echo "    [6] sweep_knn   → sweep_knn_all.sh"
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] Commands that would be sent to each tmux window:"
    echo ""
    echo "  Window [geodesic]:"
    echo "    $CMD_GEODESIC"
    echo ""
    echo "  Window [model_vs_gt]:"
    echo "    $CMD_MODEL_VS_GT"
    echo ""
    echo "  Window [nn_stats]:"
    echo "    $CMD_NN_STATS"
    echo ""
    echo ""
    echo "  Window [propagation]:"
    echo "    $CMD_PROPAGATION"
    echo ""
    echo "  Window [sweep_knn]:"
    echo "    $CMD_SWEEP_KNN"
    echo ""
    echo "[DRY RUN] Nothing executed."
    exit 0
fi

# ============================================================================
# Create / recreate tmux session
# ============================================================================
if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "tmux session '$SESSION_NAME' already exists – killing and recreating..."
    tmux kill-session -t "$SESSION_NAME"
fi

echo "Creating tmux session '$SESSION_NAME'..."

# Window 1: geodesic (created with the session)
tmux new-session -d -s "$SESSION_NAME" -n "geodesic"
sleep 0.5
tmux send-keys -t "$SESSION_NAME:geodesic" "$CMD_GEODESIC" Enter

# Window 2: model_vs_gt
tmux new-window -t "$SESSION_NAME" -n "model_vs_gt"
sleep 0.3
tmux send-keys -t "$SESSION_NAME:model_vs_gt" "$CMD_MODEL_VS_GT" Enter

# Window 3: nn_stats
tmux new-window -t "$SESSION_NAME" -n "nn_stats"
sleep 0.3
tmux send-keys -t "$SESSION_NAME:nn_stats" "$CMD_NN_STATS" Enter
sleep 0.3

# Window 5: propagation
tmux new-window -t "$SESSION_NAME" -n "propagation"
sleep 0.3
tmux send-keys -t "$SESSION_NAME:propagation" "$CMD_PROPAGATION" Enter

# Window 6: sweep_knn
tmux new-window -t "$SESSION_NAME" -n "sweep_knn"
sleep 0.3
tmux send-keys -t "$SESSION_NAME:sweep_knn" "$CMD_SWEEP_KNN" Enter

# Switch focus back to first window
tmux select-window -t "$SESSION_NAME:geodesic"

# ============================================================================
# Done
# ============================================================================
echo ""
echo "All 6 evaluation scripts launched."
echo ""
echo "Attach with:  tmux attach -t $SESSION_NAME"
echo ""
echo "Windows:"
echo "  Ctrl+b 1  geodesic    – evaluate_geodesic_all.sh"
echo "  Ctrl+b 2  model_vs_gt – evaluate_model_vs_gt_all.sh"
echo "  Ctrl+b 3  nn_stats    – analyze_nn_stats_all.sh"
echo "  Ctrl+b 5  propagation – run_eval_propagation_all.sh"
echo "  Ctrl+b 6  sweep_knn   – sweep_knn_all.sh"
echo ""
