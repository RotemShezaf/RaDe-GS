#!/bin/bash
#
# Launch evaluate_model_vs_gt_all.sh inside a dedicated tmux session.
# (polynomial variant – GPU required)
#
# USAGE:
#   bash scripts/polynomial/evaluate_scripts/evaluate_model_vs_gt_tmux.sh [options]
#
# OPTIONS:
#   --session NAME         tmux session name (default: eval_model_vs_gt)
#   --synth_data_base DIR  Gaussian data base dir (default: TrainData/Polynomial/SyntheticColmapData)
#   --surfaces LIST        Comma-separated surface types (default: HyperbolicParaboloid)
#   --textures LIST        Comma-separated texture names (default: blue)
#   --levels LIST          Comma-separated colmap levels (default: 02,03,04)
#   --light_ids LIST       Comma-separated light IDs (default: 0,1,2,3)
#   --outputs LIST         Comma-separated output names (default: output)
#   --node NAME            SLURM node (default: gipdeep10)
#   --time HH:MM:SS        SLURM time limit per job (default: 4:00:00)
#   --gpus N               GPUs per job (default: 1)
#   --train_config PATH    Training config YAML
#   --model_path PATH      Model checkpoint path (optional)
#   --dataset_config PATH  Dataset config YAML (optional)
#   --max_parallel N       Max parallel jobs (default: 4)
#   --skip_existing        Skip if log file already exists
#   --dry_run              Print command without executing
#   --wait                 After launch, poll the tmux pane and rerun failed jobs
#   --retry N              Max rerun attempts when --wait is set (default: 3)
#   --poll_interval N      Seconds between pane polls when --wait is set (default: 30)

set -e

SESSION_NAME="eval_model_vs_gt"
SYNTH_DATA_BASE="TrainData/Polynomial/SyntheticColmapData"
SURFACES="HyperbolicParaboloid"
TEXTURES="blue"
LEVELS="02,03,04"
LIGHT_IDS="0,1,2,3"
OUTPUTS="output"
NODE="gipdeep10"
TIME="4:00:00"
GPUS=3
TRAIN_CONFIG="/home/rotem.shezaf/RaDe-GS/models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml"
MODEL_PATH=""
DATASET_CONFIG=""
MAX_PARALLEL=3
SKIP_EXISTING=false
DRY_RUN=false
WAIT=false
RETRY=3
POLL_INTERVAL=30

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
        --skip_existing)    SKIP_EXISTING=true;   shift   ;;
        --dry_run)          DRY_RUN=true;         shift   ;;
        --wait)             WAIT=true;            shift   ;;
        --retry)            RETRY="$2";           shift 2 ;;
        --poll_interval)    POLL_INTERVAL="$2";   shift 2 ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CMD="bash $SCRIPT_DIR/evaluate_model_vs_gt_all.sh \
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
  --max_parallel $MAX_PARALLEL"
[ -n "$MODEL_PATH" ]      && CMD="$CMD --model_path $MODEL_PATH"
[ -n "$DATASET_CONFIG" ]  && CMD="$CMD --dataset_config $DATASET_CONFIG"
[ "$SKIP_EXISTING" = true ] && CMD="$CMD --skip_existing"

echo "============================================================"
echo "Evaluate Model vs GT – tmux launcher  (GPU)"
echo "============================================================"
echo "  tmux session:  $SESSION_NAME"
echo "  Node:          $NODE"
echo "  GPUs per job:  $GPUS"
echo "  Time limit:    $TIME"
echo "  Surfaces:      $SURFACES"
echo "  Levels:        $LEVELS"
echo "  Light IDs:     $LIGHT_IDS"
echo "  Max parallel:  $MAX_PARALLEL"
echo "  Skip existing: $SKIP_EXISTING"
echo "  Wait mode:     $WAIT"
[ "$WAIT" = true ] && echo "  Retry limit:   $RETRY  Poll: ${POLL_INTERVAL}s"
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

if [ "$WAIT" = false ]; then
    exit 0
fi

# ──────────────────────────────────────────────────────────────────────────────
# Wait mode: poll the tmux pane, rerun failed jobs up to $RETRY times.
# ──────────────────────────────────────────────────────────────────────────────
echo ""
echo "Monitoring pane (poll every ${POLL_INTERVAL}s, retry up to ${RETRY}x)..."

ATTEMPT=0
RERUN_CMD="$CMD"

while true; do
    sleep "$POLL_INTERVAL"

    PANE=$(tmux capture-pane -t "$SESSION_NAME" -p -S -500 2>/dev/null) || {
        echo "[monitor] tmux session '$SESSION_NAME' gone – stopping."
        break
    }

    if echo "$PANE" | grep -q "^Done!"; then
        FAILED_COUNT=$(echo "$PANE" | grep -c "^\s*\[FAILED\]" 2>/dev/null || true)
        echo ""
        echo "=== Pane captured ==="
        echo "$PANE" | grep -E "(COMPLETED|FAILED|Failed jobs:|Done!|Total time)" || true
        echo "====================="

        if [ "$FAILED_COUNT" -gt 0 ] && [ "$ATTEMPT" -lt "$RETRY" ]; then
            ATTEMPT=$((ATTEMPT + 1))
            echo ""
            echo "[monitor] $FAILED_COUNT failed job(s). Retry $ATTEMPT/$RETRY with --skip_existing..."
            RERUN_CMD="$RERUN_CMD --skip_existing"
            tmux send-keys -t "$SESSION_NAME" "" Enter
            sleep 1
            tmux send-keys -t "$SESSION_NAME" "$RERUN_CMD" Enter
        else
            if [ "$FAILED_COUNT" -gt 0 ]; then
                echo "[monitor] $FAILED_COUNT failed job(s) remain after $RETRY retries."
            else
                echo "[monitor] All jobs completed successfully."
            fi
            break
        fi
    fi
done
