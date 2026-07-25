#!/bin/bash
#
# Launch run_eval_propagation_fps_sweep_all.sh inside a dedicated tmux session.
# (1-source polynomial variant – FPS sweep across 5k/10k/20k/40k targets)
#
# USAGE:
#   bash scripts/polynomial/new_dataset_1_source/evaluate_scripts/run_eval_propagation_fps_sweep_tmux.sh [options]
#
# OPTIONS:
#   --session NAME         tmux session name (default: eval_fps_sweep_1src)
#   --synth_data_base DIR  Gaussian data base dir (default: TrainData/Polynomial/SyntheticColmapData)
#   --surfaces LIST        Comma-separated surfaces (default: HyperbolicParaboloid,Paraboloid,Saddle)
#   --textures LIST        Comma-separated textures (default: blue)
#   --levels LIST          Comma-separated levels (default: 02)
#   --light_ids LIST       Comma-separated light IDs (default: 0,1,2,3)
#   --fps_targets LIST     Comma-separated FPS targets (default: 5000,10000,20000,40000)
#   --node NAME            SLURM node (default: gipdeep14)
#   --time HH:MM:SS        SLURM time limit per job (default: 4:00:00)
#   --gpus N               GPUs per job (default: 1)
#   --train_config PATH    Training config YAML
#   --model_path PATH      Model checkpoint path (optional)
#   --max_visited N        Stop propagation after N visited points (default: all)
#   --refine_passes N      Post-FM refinement passes (default: 1)
#   --refine_ring1         Refine ring-1 source neighbors (default: off)
#   --max_parallel N       Max parallel jobs (default: 3)
#   --output_dir DIR       Base output dir (default: run_eval_propagation.py built-in)
#   --skip_existing        Skip if log file already exists
#   --dry_run              Print commands without executing

set -e

SESSION_NAME="eval_fps_sweep_1src"
SYNTH_DATA_BASE="TrainData/Polynomial/SyntheticColmapData"
SURFACES="HyperbolicParaboloid,Paraboloid,Saddle"
TEXTURES="blue"
LEVELS="04"
LIGHT_IDS="1,2,3,4"
FPS_TARGETS="5000,10000,15000,30000"
NODE="gipdeep9"
TIME="4:00:00"
GPUS=3
TRAIN_CONFIG="/home/rotem.shezaf/RaDe-GS/models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml"
MODEL_PATH=""
MAX_VISITED=""
REFINE_PASSES="0"
REFINE_RING1=false
MAX_PARALLEL=3
OUTPUT_DIR=""
SKIP_EXISTING=true
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --session)          SESSION_NAME="$2";    shift 2 ;;
        --synth_data_base)  SYNTH_DATA_BASE="$2"; shift 2 ;;
        --surfaces)         SURFACES="$2";        shift 2 ;;
        --textures)         TEXTURES="$2";        shift 2 ;;
        --levels)           LEVELS="$2";          shift 2 ;;
        --light_ids)        LIGHT_IDS="$2";       shift 2 ;;
        --fps_targets)      FPS_TARGETS="$2";     shift 2 ;;
        --node)             NODE="$2";            shift 2 ;;
        --time)             TIME="$2";            shift 2 ;;
        --gpus)             GPUS="$2";            shift 2 ;;
        --train_config)     TRAIN_CONFIG="$2";    shift 2 ;;
        --model_path)       MODEL_PATH="$2";      shift 2 ;;
        --max_visited)      MAX_VISITED="$2";     shift 2 ;;
        --refine_passes)    REFINE_PASSES="$2";   shift 2 ;;
        --refine_ring1)     REFINE_RING1=true;    shift   ;;
        --max_parallel)     MAX_PARALLEL="$2";    shift 2 ;;
        --output_dir)       OUTPUT_DIR="$2";      shift 2 ;;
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
CPUS=$(( MAX_PARALLEL * 6 ))

INNER_CMD="bash $SCRIPT_DIR/run_eval_propagation_fps_sweep_all.sh \
  --synth_data_base $SYNTH_DATA_BASE \
  --surfaces $SURFACES \
  --textures $TEXTURES \
  --levels $LEVELS \
  --light_ids $LIGHT_IDS \
  --fps_targets $FPS_TARGETS \
  --train_config $TRAIN_CONFIG \
  --refine_passes $REFINE_PASSES \
  --max_parallel $MAX_PARALLEL"
[ -n "$MODEL_PATH" ]        && INNER_CMD="$INNER_CMD --model_path $MODEL_PATH"
[ -n "$MAX_VISITED" ]       && INNER_CMD="$INNER_CMD --max_visited $MAX_VISITED"
[ "$REFINE_RING1" = true ]  && INNER_CMD="$INNER_CMD --refine_ring1"
[ -n "$OUTPUT_DIR" ]        && INNER_CMD="$INNER_CMD --output_dir $OUTPUT_DIR"
[ "$SKIP_EXISTING" = true ] && INNER_CMD="$INNER_CMD --skip_existing"
[ "$DRY_RUN" = true ]       && INNER_CMD="$INNER_CMD --dry_run"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "Evaluate FM Propagation FPS Sweep – tmux launcher  (new_dataset_1_source)"
echo "============================================================"
echo "  tmux session:  $SESSION_NAME"
echo "  Node:          $NODE"
echo "  Total GPUs:    $GPUS"
echo "  Total CPUs:    $CPUS"
echo "  Time limit:    $TIME"
echo "  Surfaces:      $SURFACES"
echo "  Levels:        $LEVELS"
echo "  Light IDs:     $LIGHT_IDS"
echo "  FPS targets:   $FPS_TARGETS"
echo "  Max visited:   ${MAX_VISITED:-<all>}"
echo "  Refine passes: $REFINE_PASSES"
echo "  Refine ring1:  $REFINE_RING1"
echo "  Max parallel:  $MAX_PARALLEL"
echo "  Skip existing: $SKIP_EXISTING"
echo ""
echo "  srun command:"
echo "    $SRUN_CMD"
echo ""

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "tmux session '$SESSION_NAME' exists – sending command..."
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
