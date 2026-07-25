#!/bin/bash
#
# Launch analyze_nn_stats_all.sh inside a dedicated tmux session.
# (new_data_4_sources_uniform variant – CPU only, no GPU)
#
# USAGE:
#   bash scripts/polynomial/new_data_4_sources_uniform/evaluate_scripts/analyze_nn_stats_tmux.sh [options]
#
# OPTIONS:
#   --session NAME         tmux session name (default: eval_nn_stats)
#   --synth_data_base DIR  Gaussian data base dir (default: TrainData/Polynomial/SyntheticColmapData)
#   --surfaces LIST        Comma-separated surface types (default: HyperbolicParaboloid)
#   --textures LIST        Comma-separated texture names (default: blue)
#   --levels LIST          Comma-separated colmap levels (default: 02,03,04)
#   --light_ids LIST       Comma-separated light IDs (default: 0,1,2,3)
#   --outputs LIST         Comma-separated output names (default: output)
#   --node NAME            SLURM node (default: gipdeep10)
#   --time HH:MM:SS        SLURM time limit per job (default: 4:00:00)
#   --max_parallel N       Max parallel jobs (default: 4)
#   --skip_existing        Skip if log file already exists
#   --dry_run              Print command without executing

set -e

SESSION_NAME="eval_nn_stats"
SYNTH_DATA_BASE="TrainData/Polynomial/SyntheticColmapData"
SURFACES="HyperbolicParaboloid"
TEXTURES="blue"
LEVELS="02,03,04"
LIGHT_IDS="0,1,2,3"
OUTPUTS="output"
NODE="gipdeep10"
TIME="4:00:00"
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

CMD="bash $SCRIPT_DIR/analyze_nn_stats_all.sh \
  --synth_data_base $SYNTH_DATA_BASE \
  --surfaces $SURFACES \
  --textures $TEXTURES \
  --levels $LEVELS \
  --light_ids $LIGHT_IDS \
  --outputs $OUTPUTS \
  --node $NODE \
  --time $TIME \
  --max_parallel $MAX_PARALLEL"
[ "$SKIP_EXISTING" = true ] && CMD="$CMD --skip_existing"

echo "============================================================"
echo "Analyze NN Stats – tmux launcher  (CPU only)"
echo "============================================================"
echo "  tmux session:  $SESSION_NAME"
echo "  Node:          $NODE"
echo "  GPUs per job:  0 (CPU only)"
echo "  Time limit:    $TIME"
echo "  Surfaces:      $SURFACES"
echo "  Levels:        $LEVELS"
echo "  Light IDs:     $LIGHT_IDS"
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
