#!/bin/bash
#
# Launch run_eval_propagation_mesh_all.sh (iso_log variant) inside a dedicated
# tmux session, on ONE SLURM allocation. (sphere_iso_log geometry: 100 iso spheres
# x 16 LOG levels, ANALYTIC GT; spheres 80..99 EVAL-ONLY.) Sibling of
# ../../iso/eval/run_eval_propagation_mesh_tmux.sh, selectable by --variant
# (dataset) and --model (architecture: transformer vs DeepAccurateSolver).
# Added 2026-09-18 (plan_deep_accurate_solver_2026-09-18.md D41).
#
# GPU MODEL (one srun, split across GPUs): a SINGLE `srun --gres=gpu:N`
# allocation on ONE node runs the worker, which splits the per-(sphere,level)
# jobs across the N GPUs via CUDA_VISIBLE_DEVICES (one job per GPU at a time).
# To span MULTIPLE nodes, invoke once per node with a DISJOINT --shapes subset
# and a distinct --session.
#
# USAGE:
#   bash scripts/sphere_mesh/iso_log/eval/run_eval_propagation_mesh_tmux.sh \
#       --variant k1 --model deep_ring4_f32c --eval_shapes --node gipdeep13 --gpus 4
#   bash scripts/sphere_mesh/iso_log/eval/run_eval_propagation_mesh_tmux.sh --dry_run
#
# OPTIONS:
#   --variant {uniform,k1,k2,k4}   Dataset the model was trained on (default: k1)
#   --model {geo_ring4,deep_ring4,deep_ring4_f32c}
#                       geo_ring4 = 2-layer geo-PE transformer; deep_ring4 = DeepAccurateSolver
#                       (full f64); deep_ring4_f32c = DeepAccurateSolver (boundary-cast f32).
#                       Default: geo_ring4.
#   --session NAME      tmux session name (default: eval_prop_sphere_iso_log_<variant>_<model>[_nofloor])
#   --node NAME         SLURM node (default: gipdeep13)
#   --gpus N            GPUs in the allocation = parallel lanes (default: 1)
#   --cpus N            cpus-per-task (default: 6 x gpus)
#   --time HH:MM:SS     SLURM time limit (default: 20:00:00)
#   --conda_env NAME    Conda environment (default: geo_splat)
#   --train_config PATH Training config YAML (default: derived from --variant/--model)
#   --ring N            Ring depth override (default: 4)
#   --model_path PATH   Model checkpoint path (optional)
#   --mesh_root PATH    Dataset root (default: TrainData/Sphere/mesh_multilevel_iso_log)
#   --levels "1,2,3"    Levels, COMMA-separated (default: all 16)
#   --shapes "a,b,c"    Subset of spheres, comma-separated (default: all)
#   --eval_shapes       Shortcut for the EVAL-ONLY spheres sphere80..sphere99
#   --exclude "a,b,c"   Spheres to drop (default: none)
#   --seed_mode MODE    none|1nn|all_visited (default: none)
#   --max_visited N     Cap propagation after N visited (default: full)
#   --refine_passes N   Post-FM refinement passes (default: 0)
#   --max_parallel N    Max concurrent jobs (default: = --gpus)
#   --no_floor          Paper-faithful FM (no floors on the model output); output + log
#                       dirs get a _nofloor suffix
#   --skip_existing     Skip (sphere,level) whose propagation_debug.npz exists
#   --level_major       LEVEL-major job order (pass --levels coarsest-first)
#   --boost             Forward --boost (model-predicted geo-center PE; _boost suffix)
#   --boost_batch_size N  Forwarded --boost_batch_size (default 1024)
#   --dry_run           Print the srun command without executing

set -e

VARIANT="k1"
MODEL="geo_ring4"
SESSION_NAME=""
NODE="gipdeep13"
GPUS=1
CPUS=""
TIME="20:00:00"
CONDA_ENV="geo_splat"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../" && pwd)"
TRAIN_CONFIG=""
RING=""
MODEL_PATH=""
MESH_ROOT="TrainData/Sphere/mesh_multilevel_iso_log"
LEVELS="1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16"
SHAPES=""
EVAL_SHAPES=false
EXCLUDE=""
SEED_MODE="none"
MAX_VISITED=""
REFINE_PASSES="0"
MAX_PARALLEL=0
SKIP_EXISTING=false
LEVEL_MAJOR=false
NO_FLOOR=false
BOOST=false
BOOST_BATCH_SIZE=""
DRY_RUN=false
CPUS_PER_GPU=6

while [[ $# -gt 0 ]]; do
    case $1 in
        --variant)       VARIANT="$2";      shift 2 ;;
        --model)         MODEL="$2";        shift 2 ;;
        --session)       SESSION_NAME="$2"; shift 2 ;;
        --node)          NODE="$2";         shift 2 ;;
        --gpus)          GPUS="$2";         shift 2 ;;
        --cpus)          CPUS="$2";         shift 2 ;;
        --time)          TIME="$2";         shift 2 ;;
        --conda_env)     CONDA_ENV="$2";    shift 2 ;;
        --train_config)  TRAIN_CONFIG="$2"; shift 2 ;;
        --ring)          RING="$2";         shift 2 ;;
        --model_path)    MODEL_PATH="$2";   shift 2 ;;
        --mesh_root)     MESH_ROOT="$2";    shift 2 ;;
        --levels)        LEVELS="$2";       shift 2 ;;
        --shapes)        SHAPES="$2";       shift 2 ;;
        --eval_shapes)   EVAL_SHAPES=true;  shift   ;;
        --exclude)       EXCLUDE="$2";      shift 2 ;;
        --seed_mode)     SEED_MODE="$2";    shift 2 ;;
        --max_visited)   MAX_VISITED="$2";  shift 2 ;;
        --refine_passes) REFINE_PASSES="$2"; shift 2 ;;
        --max_parallel)  MAX_PARALLEL="$2"; shift 2 ;;
        --skip_existing) SKIP_EXISTING=true; shift  ;;
        --level_major)   LEVEL_MAJOR=true;  shift   ;;
        --no_floor)      NO_FLOOR=true;     shift   ;;
        --boost)         BOOST=true;        shift   ;;
        --boost_batch_size) BOOST_BATCH_SIZE="$2"; shift 2 ;;
        --dry_run)       DRY_RUN=true;      shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

case "$VARIANT" in
    uniform|k1|k2|k4) ;;
    *) echo "Unknown --variant: $VARIANT (expected uniform|k1|k2|k4)"; exit 1 ;;
esac
case "$MODEL" in
    geo_ring4|deep_ring4|deep_ring4_f32c) MODEL_RING=4 ;;
    *) echo "Unknown --model: $MODEL (expected geo_ring4|deep_ring4|deep_ring4_f32c)"; exit 1 ;;
esac
if [ -z "$TRAIN_CONFIG" ]; then
    TRAIN_CONFIG="$PROJECT_ROOT/models/configs/sphere/mesh_multilevel_iso_log/combined_sphere_iso_log_mm_80_${VARIANT}_${MODEL}.yaml"
fi
[ -f "$TRAIN_CONFIG" ] || { echo "Train config not found: $TRAIN_CONFIG"; exit 1; }
[ -z "$RING" ] && RING="$MODEL_RING"
if [ -z "$SESSION_NAME" ]; then
    SESSION_NAME="eval_prop_sphere_iso_log_${VARIANT}_${MODEL}"
    [ "$NO_FLOOR" = true ] && SESSION_NAME="${SESSION_NAME}_nofloor"
fi

[ -z "$CPUS" ] && CPUS=$((GPUS * CPUS_PER_GPU))
[ "$MAX_PARALLEL" -le 0 ] && MAX_PARALLEL=$GPUS

# NB: --levels/--shapes/--exclude are comma-separated (no spaces) so they
# survive the nested `srun ... bash -c '...'` quoting; the worker converts
# commas to spaces.
WORKER_ARGS="--variant $VARIANT \
  --model $MODEL \
  --ring $RING \
  --gpus $GPUS \
  --train_config $TRAIN_CONFIG \
  --mesh_root $MESH_ROOT \
  --levels $LEVELS \
  --seed_mode $SEED_MODE \
  --refine_passes $REFINE_PASSES \
  --max_parallel $MAX_PARALLEL"
[ -n "$SHAPES" ]            && WORKER_ARGS="$WORKER_ARGS --shapes $SHAPES"
[ "$EVAL_SHAPES" = true ]   && WORKER_ARGS="$WORKER_ARGS --eval_shapes"
[ -n "$EXCLUDE" ]           && WORKER_ARGS="$WORKER_ARGS --exclude $EXCLUDE"
[ -n "$MODEL_PATH" ]        && WORKER_ARGS="$WORKER_ARGS --model_path $MODEL_PATH"
[ -n "$MAX_VISITED" ]       && WORKER_ARGS="$WORKER_ARGS --max_visited $MAX_VISITED"
[ "$SKIP_EXISTING" = true ] && WORKER_ARGS="$WORKER_ARGS --skip_existing"
[ "$LEVEL_MAJOR" = true ]   && WORKER_ARGS="$WORKER_ARGS --level_major"
[ "$NO_FLOOR" = true ]      && WORKER_ARGS="$WORKER_ARGS --no_floor"
[ "$BOOST" = true ]         && WORKER_ARGS="$WORKER_ARGS --boost"
[ -n "$BOOST_BATCH_SIZE" ]  && WORKER_ARGS="$WORKER_ARGS --boost_batch_size $BOOST_BATCH_SIZE"

# Resolve conda base on the LOGIN node and embed the absolute path (inside the
# srun `bash -c` conda may not be on PATH — seen on gipdeep13).
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
INNER_CMD="cd $PROJECT_ROOT && \
source $CONDA_BASE/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/sphere_mesh/iso_log/eval/run_eval_propagation_mesh_all.sh $WORKER_ARGS"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "Evaluate FM Propagation – tmux launcher  (sphere_iso_log mesh-multilevel, FULL)"
echo "============================================================"
echo "  Variant:       $VARIANT"
echo "  Model:         $MODEL"
echo "  Ring:          $RING"
echo "  tmux session:  $SESSION_NAME"
echo "  Node:          $NODE"
echo "  GPUs:          $GPUS (one srun; work split across GPU 0..$((GPUS-1)))"
echo "  CPUs:          $CPUS (cpus-per-task)"
echo "  Time limit:    $TIME"
echo "  Train config:  $TRAIN_CONFIG"
echo "  Mesh root:     $MESH_ROOT"
echo "  Levels:        $LEVELS"
echo "  Shapes:        $([ "$EVAL_SHAPES" = true ] && echo 'sphere80..sphere99 (--eval_shapes)' || echo "${SHAPES:-all}")"
echo "  Exclude:       ${EXCLUDE:-none}"
echo "  Seed mode:     $SEED_MODE"
echo "  No floor:      $NO_FLOOR"
echo "  Max visited:   ${MAX_VISITED:-<all vertices>}"
echo "  Max parallel:  $MAX_PARALLEL (one per GPU)"
echo "  Skip existing: $SKIP_EXISTING"
echo "  Job order:     $([ "$LEVEL_MAJOR" = true ] && echo 'LEVEL-major (levels as listed)' || echo 'sphere-major')"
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
echo "Launched. Attach: tmux attach -t $SESSION_NAME"
