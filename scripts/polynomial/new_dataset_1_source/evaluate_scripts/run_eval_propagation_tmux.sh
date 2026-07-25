#!/bin/bash
#
# Launch run_eval_propagation_all.sh inside a dedicated tmux session.
# (new_dataset_1_source polynomial variant – GPU required)
#
# USAGE:
#   bash scripts/polynomial/new_dataset_1_source/evaluate_scripts/run_eval_propagation_tmux.sh [options]
#
# OPTIONS:
#   --session NAME         tmux session name (default: eval_propagation_1src)
#   --synth_data_base DIR  Gaussian data base dir (default: TrainData/Polynomial/SyntheticColmapData)
#   --surfaces LIST        Comma-separated surface types (default: HyperbolicParaboloid,Paraboloid,Saddle)
#   --textures LIST        Comma-separated texture names (default: blue)
#   --levels LIST          Comma-separated colmap levels (default: 02,03,04)
#   --light_ids LIST       Comma-separated light IDs (default: 0,1,2,3)
#   --outputs LIST         Comma-separated output names (default: output)
#   --node NAME            SLURM node (default: gipdeep14)
#   --time HH:MM:SS        SLURM time limit per job (default: 4:00:00)
#   --gpus N               GPUs per job (default: 1)
#   --train_config PATH    Training config YAML
#   --model_path PATH      Model checkpoint path (optional)
#   --max_visited N        Stop propagation after N visited points (default: all)
#   --fps_target N         FPS downsample Gaussians to this absolute count before propagation (default: none)
#   --refine_passes N      Post-FM refinement passes (default: 1)
#   --refine_ring1         Run model refinement on ring-1 source neighbors after Euclidean seeding
#   --max_parallel N       Max parallel jobs (default: 4)
#   --skip_existing        Skip if log file already exists
#   --dry_run              Print command without executing

set -e

SESSION_NAME="eval_propagation_1src"
SYNTH_DATA_BASE="TrainData/Polynomial/SyntheticColmapData"
SURFACES="HyperbolicParaboloid,Paraboloid,Saddle"
TEXTURES="blue"
LEVELS="02,03,04"
LIGHT_IDS="0,1,2,3"
OUTPUTS="output"
NODE="gipdeep14"
TIME="4:00:00"
GPUS=1
TRAIN_CONFIG="/home/rotem.shezaf/RaDe-GS/models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml"
MODEL_PATH=""
MAX_VISITED=""
FPS_TARGET=""
REFINE_PASSES="1"
REFINE_RING1=false
MAX_PARALLEL=4
SKIP_EXISTING=false
DRY_RUN=false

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
        --max_visited)      MAX_VISITED="$2";     shift 2 ;;
        --fps_target)       FPS_TARGET="$2";      shift 2 ;;
        --refine_passes)    REFINE_PASSES="$2";   shift 2 ;;
        --refine_ring1)     REFINE_RING1=true;    shift   ;;
        --max_parallel)     MAX_PARALLEL="$2";    shift 2 ;;
        --skip_existing)    SKIP_EXISTING=true;   shift   ;;
        --dry_run)          DRY_RUN=true;         shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CMD="bash $SCRIPT_DIR/run_eval_propagation_all.sh \
  --synth_data_base $SYNTH_DATA_BASE \
  --surfaces $SURFACES \
  --textures $TEXTURES \
  --levels $LEVELS \
  --light_ids $LIGHT_IDS \
  --outputs $OUTPUTS \
  --node $NODE \
  --time $TIME \
  --gpus $GPUS \
  --train_config $TRAIN_CONFIG \
  --refine_passes $REFINE_PASSES \
  --max_parallel $MAX_PARALLEL"
[ -n "$MODEL_PATH" ]        && CMD="$CMD --model_path $MODEL_PATH"
[ -n "$MAX_VISITED" ]       && CMD="$CMD --max_visited $MAX_VISITED"
[ -n "$FPS_TARGET" ]        && CMD="$CMD --fps_target $FPS_TARGET"
[ "$REFINE_RING1" = true ]  && CMD="$CMD --refine_ring1"
[ "$SKIP_EXISTING" = true ] && CMD="$CMD --skip_existing"

echo "============================================================"
echo "Evaluate FM Propagation – tmux launcher  (new_dataset_1_source / GPU)"
echo "============================================================"
echo "  tmux session:  $SESSION_NAME"
echo "  Node:          $NODE"
echo "  GPUs per job:  $GPUS"
echo "  Time limit:    $TIME"
echo "  Surfaces:      $SURFACES"
echo "  Levels:        $LEVELS"
echo "  Light IDs:     $LIGHT_IDS"
echo "  Max visited:   ${MAX_VISITED:-<all>}"
echo "  FPS target:    ${FPS_TARGET:-<none>}"
echo "  Refine passes: $REFINE_PASSES"
echo "  Refine ring1:  $REFINE_RING1"
echo "  Max parallel:  $MAX_PARALLEL"
echo "  Skip existing: $SKIP_EXISTING"
echo ""
echo "  Command:"
echo "    $CMD"
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] – nothing executed."
    exit 0
fi

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "tmux session '$SESSION_NAME' exists – sending command..."
    tmux send-keys -t "$SESSION_NAME" "$CMD" Enter
else
    echo "Creating tmux session '$SESSION_NAME'..."
    tmux new-session -d -s "$SESSION_NAME"
    sleep 1
    tmux send-keys -t "$SESSION_NAME" "$CMD" Enter
fi

echo ""
echo "Launched in tmux session '$SESSION_NAME'."
echo "Attach with:  tmux attach -t $SESSION_NAME"
