#!/bin/bash
#
# Launch sweep_knn_all.sh inside a dedicated tmux session.
# (new_data_4_sources_uniform variant – CPU only, no GPU)
#
# USAGE:
#   bash scripts/polynomial/new_data_4_sources_uniform/evaluate_scripts/sweep_knn_tmux.sh [options]
#
# OPTIONS:
#   --session NAME     tmux session name (default: sweep_knn)
#   --surfaces LIST    Comma-separated surface types (default: HyperbolicParaboloid)
#   --node NAME        SLURM node (default: gipdeep10)
#   --time HH:MM:SS    SLURM time limit per job (default: 4:00:00)
#   --k_values LIST    k values to sweep (default: 8,10,11,12,13,14,15,16,18,20)
#   --ring N           Ring level (default: 3)
#   --levels LIST      Levels for the sweep (default: level_03)
#   --lights LIST      Lights for the sweep (default: light_0,light_1,light_2,light_3)
#   --num_sources N    Number of sources (default: 4)
#   --max_parallel N   Max parallel jobs (default: 4)
#   --skip_existing    Skip if log file already exists
#   --dry_run          Print command without executing

set -e

SESSION_NAME="sweep_knn"
SURFACES="HyperbolicParaboloid"
NODE="gipdeep10"
TIME="4:00:00"
K_VALUES="8,10,11,12,13,14,15,16,18,20"
RING="3"
LEVELS="level_03"
LIGHTS="light_0,light_1,light_2,light_3"
NUM_SOURCES="4"
MAX_PARALLEL=4
SKIP_EXISTING=false
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --session)       SESSION_NAME="$2";  shift 2 ;;
        --surfaces)      SURFACES="$2";      shift 2 ;;
        --node)          NODE="$2";          shift 2 ;;
        --time)          TIME="$2";          shift 2 ;;
        --k_values)      K_VALUES="$2";      shift 2 ;;
        --ring)          RING="$2";          shift 2 ;;
        --levels)        LEVELS="$2";        shift 2 ;;
        --lights)        LIGHTS="$2";        shift 2 ;;
        --num_sources)   NUM_SOURCES="$2";   shift 2 ;;
        --max_parallel)  MAX_PARALLEL="$2";  shift 2 ;;
        --skip_existing) SKIP_EXISTING=true; shift   ;;
        --dry_run)       DRY_RUN=true;       shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CMD="bash $SCRIPT_DIR/sweep_knn_all.sh \
  --surfaces $SURFACES \
  --node $NODE \
  --time $TIME \
  --k_values $K_VALUES \
  --ring $RING \
  --levels $LEVELS \
  --lights $LIGHTS \
  --num_sources $NUM_SOURCES \
  --max_parallel $MAX_PARALLEL"
[ "$SKIP_EXISTING" = true ] && CMD="$CMD --skip_existing"

echo "============================================================"
echo "Sweep kNN – tmux launcher  (CPU only)"
echo "============================================================"
echo "  tmux session:  $SESSION_NAME"
echo "  Node:          $NODE"
echo "  GPUs per job:  0 (CPU only)"
echo "  Time limit:    $TIME"
echo "  Surfaces:      $SURFACES"
echo "  k values:      $K_VALUES"
echo "  Ring:          $RING"
echo "  Levels:        $LEVELS"
echo "  Lights:        $LIGHTS"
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
