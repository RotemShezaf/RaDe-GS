#!/bin/bash
#
# Launch run_eval_propagation_all.sh inside a dedicated tmux session, on ONE
# SLURM allocation. (TOSCA √3-subdivide SDF variant — best sweep per shape,
# FULL propagation, seed_mode none, visited-max floor.)
#
# GPU MODEL (one srun, split across GPUs):
#   This launcher creates a SINGLE `srun --gres=gpu:N` allocation and runs the
#   worker (run_eval_propagation_all.sh) inside it. The worker splits the
#   per-shape jobs across the N allocated GPUs via CUDA_VISIBLE_DEVICES — at
#   most one job per GPU at a time.
#
#   This replaces the OLD design, where the worker launched one background
#   `srun --gres=gpu:N` PER shape inside a max_parallel loop, requesting
#   N × max_parallel GPUs total even though each job uses a single GPU.
#   See SRUN_GPU_SPLIT.md in this directory.
#
# USAGE:
#   bash scripts/tosca/subdivide/evaluate_scripts/run_eval_propagation_tmux.sh [options]
#
# OPTIONS:
#   --session NAME      tmux session name (default: eval_prop_tosca)
#   --shapes LIST       Comma-separated shape names to run (default: all 11)
#                       Valid: cat0,cat2,centaur0,centaur5,david0,dog0,horse0,
#                              horse10,michael2,victoria0,wolf0
#   --node NAME         SLURM node (default: gipdeep9)
#   --time HH:MM:SS     SLURM time limit for the allocation (default: 20:00:00)
#   --gpus N            GPUs in the allocation = parallel lanes (default: 3)
#   --cpus N            cpus-per-task for the allocation (default: 6 × gpus)
#   --conda_env NAME    Conda environment (default: geo_splat)
#   --train_config PATH Training config YAML
#   --model_path PATH   Model checkpoint path (optional)
#   --seed_mode MODE    Ring-1 source seeding: none|1nn|all_visited (default: none)
#   --max_visited N     Cap propagation after N visited points (default: all)
#   --refine_passes N   Post-FM refinement passes (default: 0)
#   --max_parallel N    Max concurrent jobs (default: = --gpus; clamped to --gpus)
#   --skip_existing     Skip a shape only if its COMPLETE result already exists
#                       (propagation_debug.npz). Off by default → nothing is skipped.
#   --dry_run           Print command without executing

set -e

SESSION_NAME="eval_prop_tosca"
SHAPES=""
NODE="gipdeep9"
TIME="20:00:00"
GPUS=3
CPUS=""                 # default: 6 × GPUS (set below)
CONDA_ENV="geo_splat"
TRAIN_CONFIG="/home/rotem.shezaf/RaDe-GS/models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml"
MODEL_PATH=""
SEED_MODE="none"
MAX_VISITED=""
REFINE_PASSES="0"
MAX_PARALLEL=0          # 0 = auto (= GPUS)
SKIP_EXISTING=false
DRY_RUN=false
CPUS_PER_GPU=6

while [[ $# -gt 0 ]]; do
    case $1 in
        --session)         SESSION_NAME="$2";   shift 2 ;;
        --shapes)          SHAPES="$2";         shift 2 ;;
        --node)            NODE="$2";           shift 2 ;;
        --time)            TIME="$2";           shift 2 ;;
        --gpus)            GPUS="$2";           shift 2 ;;
        --cpus)            CPUS="$2";           shift 2 ;;
        --conda_env)       CONDA_ENV="$2";      shift 2 ;;
        --train_config)    TRAIN_CONFIG="$2";   shift 2 ;;
        --model_path)      MODEL_PATH="$2";     shift 2 ;;
        --seed_mode)       SEED_MODE="$2";      shift 2 ;;
        --max_visited)     MAX_VISITED="$2";    shift 2 ;;
        --refine_passes)   REFINE_PASSES="$2";  shift 2 ;;
        --max_parallel)    MAX_PARALLEL="$2";   shift 2 ;;
        --skip_existing)   SKIP_EXISTING=true;  shift   ;;
        --dry_run)         DRY_RUN=true;        shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Defaults derived from --gpus
[ -z "$CPUS" ] && CPUS=$((GPUS * CPUS_PER_GPU))
[ "$MAX_PARALLEL" -le 0 ] && MAX_PARALLEL=$GPUS

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

# ----------------------------------------------------------------------------
# Worker args (the worker does NOT srun — it splits work across the allocated
# GPUs via CUDA_VISIBLE_DEVICES).
# ----------------------------------------------------------------------------
WORKER_ARGS="--gpus $GPUS \
  --train_config $TRAIN_CONFIG \
  --seed_mode $SEED_MODE \
  --refine_passes $REFINE_PASSES \
  --max_parallel $MAX_PARALLEL"
[ -n "$SHAPES" ]            && WORKER_ARGS="$WORKER_ARGS --shapes $SHAPES"
[ -n "$MODEL_PATH" ]        && WORKER_ARGS="$WORKER_ARGS --model_path $MODEL_PATH"
[ -n "$MAX_VISITED" ]       && WORKER_ARGS="$WORKER_ARGS --max_visited $MAX_VISITED"
[ "$SKIP_EXISTING" = true ] && WORKER_ARGS="$WORKER_ARGS --skip_existing"

INNER_CMD="cd $PROJECT_ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/tosca/subdivide/evaluate_scripts/run_eval_propagation_all.sh $WORKER_ARGS"

# ONE srun for the whole run; the worker fans out over GPU 0..GPUS-1 inside it.
SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "Evaluate FM Propagation – tmux launcher  (TOSCA SDF, FULL)"
echo "============================================================"
echo "  tmux session:  $SESSION_NAME"
echo "  Node:          $NODE"
echo "  GPUs:          $GPUS (one srun; work split across GPU 0..$((GPUS-1)))"
echo "  CPUs:          $CPUS (cpus-per-task)"
echo "  Time limit:    $TIME"
echo "  Conda env:     $CONDA_ENV"
echo "  Shapes:        ${SHAPES:-all shapes}"
echo "  Seed mode:     $SEED_MODE"
echo "  Max visited:   ${MAX_VISITED:-<all Gaussians>}"
echo "  Refine passes: $REFINE_PASSES"
echo "  Max parallel:  $MAX_PARALLEL (= jobs running at once, one per GPU)"
echo "  Skip existing: $SKIP_EXISTING"
echo ""
echo "  srun command:"
echo "    $SRUN_CMD"
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] – nothing executed."
    exit 0
fi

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
