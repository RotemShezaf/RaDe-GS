#!/bin/bash
#
# Launch run_eval_propagation_mesh_all.sh inside a dedicated tmux session, on ONE
# SLURM allocation. (TOSCA mesh-multilevel CASCADE_LADDER_RF / clrf-82, INDEX-PE
# model, FULL propagation, seed_mode none.) clrf twin of
# ../mesh_multilevel/run_eval_propagation_mesh_tmux.sh — selectable ring 3 OR 4
# via --ring, pointed at the clrf dataset + tosca_mm_clrf_82 checkpoints.
#
# GPU MODEL (one srun, split across GPUs):
#   Creates a SINGLE `srun --gres=gpu:N` allocation on ONE node and runs the
#   worker (run_eval_propagation_mesh_all.sh) inside it. The worker splits the
#   per-(shape,level) jobs across the N allocated GPUs via CUDA_VISIBLE_DEVICES
#   — at most one job per GPU at a time. See SRUN_GPU_SPLIT.md.
#
#   To span MULTIPLE nodes, invoke this launcher once per node with a DISJOINT
#   --shapes subset and a distinct --session, e.g.:
#     ... --node gipdeep9 --gpus 1 --session ev_clrf_r4_a --shapes "cat0,cat1,..."
#     ... --node gipdeep7 --gpus 2 --session ev_clrf_r4_b --shapes "dog0,dog1,..."
#
# USAGE:
#   bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/run_eval_propagation_mesh_tmux.sh
#   bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/run_eval_propagation_mesh_tmux.sh \
#       --ring 4 --node gipdeep9 --gpus 1 --levels "1 2 3" --skip_existing
#   bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/run_eval_propagation_mesh_tmux.sh --dry_run
#
# OPTIONS:
#   --ring {3,4}        Ring depth -> selects clrf index config (default: 3)
#   --session NAME      tmux session name (default: eval_prop_clrf_r<RING>)
#   --node NAME         SLURM node (default: gipdeep9)
#   --gpus N            GPUs in the allocation = parallel lanes (default: 1)
#   --cpus N            cpus-per-task (default: 6 × gpus)
#   --time HH:MM:SS     SLURM time limit (default: 20:00:00)
#   --conda_env NAME    Conda environment (default: geo_splat)
#   --train_config PATH Training config YAML (default: clrf index ring<RING>)
#   --model_path PATH   Model checkpoint path (optional)
#   --mesh_root PATH    Dataset root (default: TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf)
#   --levels "1 2 3"    Levels (default: "1 2 3")
#   --shapes "a b c"    Subset of shapes (default: all)
#   --seed_mode MODE    none|1nn|all_visited (default: none)
#   --max_visited N     Cap propagation after N visited (default: full)
#   --refine_passes N   Post-FM refinement passes (default: 0)
#   --max_parallel N    Max concurrent jobs (default: = --gpus)
#   --skip_existing     Skip (shape,level) whose propagation_debug.npz exists
#   --dry_run           Print command without executing

set -e

RING=3
SESSION_NAME=""
NODE="gipdeep9"
GPUS=1
CPUS=""
TIME="20:00:00"
CONDA_ENV="geo_splat"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
TRAIN_CONFIG=""         # empty = derive from --ring
MODEL_PATH=""
MESH_ROOT="TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf"
LEVELS="1,2,3"          # comma-separated: avoids nested-quote breakage in srun bash -c '...'
SHAPES=""               # comma-separated subset, e.g. "cat0,david0"
SEED_MODE="none"
MAX_VISITED=""
REFINE_PASSES="0"
MAX_PARALLEL=0
SKIP_EXISTING=false
DRY_RUN=false
CPUS_PER_GPU=6

while [[ $# -gt 0 ]]; do
    case $1 in
        --ring)          RING="$2";         shift 2 ;;
        --session)       SESSION_NAME="$2"; shift 2 ;;
        --node)          NODE="$2";         shift 2 ;;
        --gpus)          GPUS="$2";         shift 2 ;;
        --cpus)          CPUS="$2";         shift 2 ;;
        --time)          TIME="$2";         shift 2 ;;
        --conda_env)     CONDA_ENV="$2";    shift 2 ;;
        --train_config)  TRAIN_CONFIG="$2"; shift 2 ;;
        --model_path)    MODEL_PATH="$2";   shift 2 ;;
        --mesh_root)     MESH_ROOT="$2";    shift 2 ;;
        --levels)        LEVELS="$2";       shift 2 ;;
        --shapes)        SHAPES="$2";       shift 2 ;;
        --seed_mode)     SEED_MODE="$2";    shift 2 ;;
        --max_visited)   MAX_VISITED="$2";  shift 2 ;;
        --refine_passes) REFINE_PASSES="$2"; shift 2 ;;
        --max_parallel)  MAX_PARALLEL="$2"; shift 2 ;;
        --skip_existing) SKIP_EXISTING=true; shift  ;;
        --dry_run)       DRY_RUN=true;      shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Derive the clrf config + default session name from --ring.
if [ -z "$TRAIN_CONFIG" ]; then
    TRAIN_CONFIG="$PROJECT_ROOT/models/configs/subdivide_mesh/combined_tosca_mm_clrf_82_index_ring${RING}.yaml"
fi
[ -z "$SESSION_NAME" ] && SESSION_NAME="eval_prop_clrf_r${RING}"

[ -z "$CPUS" ] && CPUS=$((GPUS * CPUS_PER_GPU))
[ "$MAX_PARALLEL" -le 0 ] && MAX_PARALLEL=$GPUS

# NB: --levels/--shapes are comma-separated (no spaces) so they survive the
# nested `srun ... bash -c '...'` quoting; the worker converts commas to spaces.
WORKER_ARGS="--ring $RING \
  --gpus $GPUS \
  --train_config $TRAIN_CONFIG \
  --mesh_root $MESH_ROOT \
  --levels $LEVELS \
  --seed_mode $SEED_MODE \
  --refine_passes $REFINE_PASSES \
  --max_parallel $MAX_PARALLEL"
[ -n "$SHAPES" ]            && WORKER_ARGS="$WORKER_ARGS --shapes $SHAPES"
[ -n "$MODEL_PATH" ]        && WORKER_ARGS="$WORKER_ARGS --model_path $MODEL_PATH"
[ -n "$MAX_VISITED" ]       && WORKER_ARGS="$WORKER_ARGS --max_visited $MAX_VISITED"
[ "$SKIP_EXISTING" = true ] && WORKER_ARGS="$WORKER_ARGS --skip_existing"

# Resolve conda base on the LOGIN node and embed the absolute path: inside the
# srun `bash -c` (non-login shell) conda may not be on PATH, so `$(conda info
# --base)` would return empty and `source .../conda.sh` would fail (seen on
# gipdeep13).
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
INNER_CMD="cd $PROJECT_ROOT && \
source $CONDA_BASE/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/run_eval_propagation_mesh_all.sh $WORKER_ARGS"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "Evaluate FM Propagation – tmux launcher  (mesh-multilevel-clrf INDEX, FULL)"
echo "============================================================"
echo "  Ring:          $RING"
echo "  tmux session:  $SESSION_NAME"
echo "  Node:          $NODE"
echo "  GPUs:          $GPUS (one srun; work split across GPU 0..$((GPUS-1)))"
echo "  CPUs:          $CPUS (cpus-per-task)"
echo "  Time limit:    $TIME"
echo "  Train config:  $TRAIN_CONFIG"
echo "  Mesh root:     $MESH_ROOT"
echo "  Levels:        $LEVELS"
echo "  Shapes:        ${SHAPES:-all}"
echo "  Seed mode:     $SEED_MODE"
echo "  Max visited:   ${MAX_VISITED:-<all vertices>}"
echo "  Max parallel:  $MAX_PARALLEL (one per GPU)"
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
