#!/bin/bash
#
# Launch run_eval_propagation_mesh_all.sh (iso variant) inside a dedicated tmux
# session, on ONE SLURM allocation. (ISOTROPIC SPHERE mesh-multilevel geometry /
# sphere_iso_mm_80, EXACT-mmp geodesic-neighbor models, FULL propagation,
# seed_mode none.) Sibling of ../../eval/run_eval_propagation_mesh_tmux.sh
# (sphere_mm_80) — selectable model via --model (currently only geo_ring4),
# pointed at the sphere_iso_mm_80 checkpoints.
#
# GPU MODEL (one srun, split across GPUs):
#   Creates a SINGLE `srun --gres=gpu:N` allocation on ONE node and runs the
#   worker (run_eval_propagation_mesh_all.sh) inside it. The worker splits the
#   per-(sphere,level) jobs across the N allocated GPUs via CUDA_VISIBLE_DEVICES
#   — at most one job per GPU at a time. See SRUN_GPU_SPLIT.md.
#
#   To span MULTIPLE nodes, invoke this launcher once per node with a DISJOINT
#   --shapes subset and a distinct --session, e.g.:
#     ... --node gipdeep9  --gpus 2 --session ev_sph_gr4_a --shapes "sphere0,sphere1,..."
#     ... --node gipdeep10 --gpus 2 --session ev_sph_gr4_b --shapes "sphere40,sphere41,..."
#
# USAGE:
#   bash scripts/sphere_mesh/eval/run_eval_propagation_mesh_tmux.sh
#   bash scripts/sphere_mesh/eval/run_eval_propagation_mesh_tmux.sh \
#       --node gipdeep9 --gpus 2 --cpus 40 --levels "3,4,5,6,7,8,9,10" --skip_existing
#   bash scripts/sphere_mesh/eval/run_eval_propagation_mesh_tmux.sh --dry_run
#
# OPTIONS:
#   --model {geo_ring4}
#                       Selects the sphere_iso_mm_80 model (default: geo_ring4; the
#                       only model currently trained for this dataset)
#   --session NAME      tmux session name (default: eval_prop_sphere_iso_mm_80_<model>)
#   --node NAME         SLURM node (default: gipdeep9)
#   --gpus N            GPUs in the allocation = parallel lanes (default: 1)
#   --cpus N            cpus-per-task (default: 6 × gpus)
#   --time HH:MM:SS     SLURM time limit (default: 20:00:00)
#   --conda_env NAME    Conda environment (default: geo_splat)
#   --train_config PATH Training config YAML (default: sphere_mm_80 <model> config)
#   --ring N            Ring depth override (default: derived from --model)
#   --model_path PATH   Model checkpoint path (optional)
#   --mesh_root PATH    Dataset root (default: TrainData/Sphere/mesh_multilevel_iso)
#   --levels "1 2 3"    Levels (default: "1 2 3")
#   --shapes "a b c"    Subset of spheres (default: all)
#   --exclude "a b c"   Spheres to drop (default: none)
#   --seed_mode MODE    none|1nn|all_visited (default: none)
#   --max_visited N     Cap propagation after N visited (default: full)
#   --refine_passes N   Post-FM refinement passes (default: 0)
#   --max_parallel N    Max concurrent jobs (default: = --gpus)
#   --skip_existing     Skip (sphere,level) whose propagation_debug.npz exists
#   --level_major       LEVEL-major job order (all spheres at the 1st level in
#                       --levels, then the 2nd, ...); pass --levels coarsest-first
#   --boost             Forward --boost (model-predicted geo-center PE; output
#                       + log dirs get a _boost suffix)
#   --boost_batch_size N  Forwarded --boost_batch_size (default 1024)
#   --dry_run           Print command without executing

set -e

MODEL="geo_ring4"
SESSION_NAME=""
NODE="gipdeep9"
GPUS=1
CPUS=""
TIME="20:00:00"
CONDA_ENV="geo_splat"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../" && pwd)"
TRAIN_CONFIG=""         # empty = derive from --model
RING=""                 # empty = derive from --model
MODEL_PATH=""
MESH_ROOT="TrainData/Sphere/mesh_multilevel_iso"
LEVELS="1,2,3"          # comma-separated: avoids nested-quote breakage in srun bash -c '...'
SHAPES=""               # comma-separated subset, e.g. "sphere0,sphere1"
EXCLUDE=""              # comma-separated exclusions
SEED_MODE="none"
MAX_VISITED=""
REFINE_PASSES="0"
MAX_PARALLEL=0
SKIP_EXISTING=false
LEVEL_MAJOR=false
BOOST=false             # forward --boost to the worker (model-predicted geo-center PE)
BOOST_BATCH_SIZE=""
DRY_RUN=false
CPUS_PER_GPU=6

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)         MODEL="$2";         shift 2 ;;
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
        --exclude)       EXCLUDE="$2";      shift 2 ;;
        --seed_mode)     SEED_MODE="$2";    shift 2 ;;
        --max_visited)   MAX_VISITED="$2";  shift 2 ;;
        --refine_passes) REFINE_PASSES="$2"; shift 2 ;;
        --max_parallel)  MAX_PARALLEL="$2"; shift 2 ;;
        --skip_existing) SKIP_EXISTING=true; shift  ;;
        --level_major)   LEVEL_MAJOR=true;  shift   ;;
        --boost)         BOOST=true;        shift   ;;
        --boost_batch_size) BOOST_BATCH_SIZE="$2"; shift 2 ;;
        --dry_run)       DRY_RUN=true;      shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Derive the sphere_iso_mm_80 config + ring + default session name from --model.
case "$MODEL" in
    geo_ring4)         MODEL_RING=4 ;;
    *) echo "Unknown --model: $MODEL (expected geo_ring4 — the only model currently trained for sphere_iso_mm_80)"; exit 1 ;;
esac
if [ -z "$TRAIN_CONFIG" ]; then
    TRAIN_CONFIG="$PROJECT_ROOT/models/configs/sphere/mesh_multilevel_iso/combined_sphere_iso_mm_80_${MODEL}.yaml"
fi
[ -z "$RING" ] && RING="$MODEL_RING"
[ -z "$SESSION_NAME" ] && SESSION_NAME="eval_prop_sphere_iso_mm_80_${MODEL}"

[ -z "$CPUS" ] && CPUS=$((GPUS * CPUS_PER_GPU))
[ "$MAX_PARALLEL" -le 0 ] && MAX_PARALLEL=$GPUS

# NB: --levels/--shapes/--exclude are comma-separated (no spaces) so they
# survive the nested `srun ... bash -c '...'` quoting; the worker converts
# commas to spaces.
WORKER_ARGS="--model $MODEL \
  --ring $RING \
  --gpus $GPUS \
  --train_config $TRAIN_CONFIG \
  --mesh_root $MESH_ROOT \
  --levels $LEVELS \
  --seed_mode $SEED_MODE \
  --refine_passes $REFINE_PASSES \
  --max_parallel $MAX_PARALLEL"
[ -n "$SHAPES" ]            && WORKER_ARGS="$WORKER_ARGS --shapes $SHAPES"
[ -n "$EXCLUDE" ]           && WORKER_ARGS="$WORKER_ARGS --exclude $EXCLUDE"
[ -n "$MODEL_PATH" ]        && WORKER_ARGS="$WORKER_ARGS --model_path $MODEL_PATH"
[ -n "$MAX_VISITED" ]       && WORKER_ARGS="$WORKER_ARGS --max_visited $MAX_VISITED"
[ "$SKIP_EXISTING" = true ] && WORKER_ARGS="$WORKER_ARGS --skip_existing"
[ "$LEVEL_MAJOR" = true ]   && WORKER_ARGS="$WORKER_ARGS --level_major"
[ "$BOOST" = true ]         && WORKER_ARGS="$WORKER_ARGS --boost"
[ -n "$BOOST_BATCH_SIZE" ]  && WORKER_ARGS="$WORKER_ARGS --boost_batch_size $BOOST_BATCH_SIZE"

# Resolve conda base on the LOGIN node and embed the absolute path: inside the
# srun `bash -c` (non-login shell) conda may not be on PATH, so `$(conda info
# --base)` would return empty and `source .../conda.sh` would fail (seen on
# gipdeep13).
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
INNER_CMD="cd $PROJECT_ROOT && \
source $CONDA_BASE/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/sphere_mesh/iso/eval/run_eval_propagation_mesh_all.sh $WORKER_ARGS"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "Evaluate FM Propagation – tmux launcher  (sphere-iso-mesh-multilevel, FULL)"
echo "============================================================"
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
echo "  Shapes:        ${SHAPES:-all}"
echo "  Exclude:       ${EXCLUDE:-none}"
echo "  Seed mode:     $SEED_MODE"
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

echo ""
echo "Launched in tmux session '$SESSION_NAME'."
echo "Attach with:  tmux attach -t $SESSION_NAME"
