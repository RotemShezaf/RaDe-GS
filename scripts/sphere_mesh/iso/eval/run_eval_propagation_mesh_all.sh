#!/bin/bash
#
# FM propagation evaluation (FULL) for the ISOTROPIC SPHERE mesh-multilevel
# dataset (sphere_iso_mm_80, 80-sphere, 12-level, ANALYTIC great-circle GT).
# Sibling of ../../eval/run_eval_propagation_mesh_all.sh (sphere_mm_80) — same
# SRUN_GPU_SPLIT worker, pointed at the sphere_iso_mm_80 checkpoints/dataset
# layout, selectable via --model (currently only geo_ring4 exists for this dataset).
#
# WORKER: runs INSIDE a single SLURM allocation (created by
# run_eval_propagation_mesh_tmux.sh with `srun --gres=gpu:N`) and distributes
# the per-(sphere,level) jobs across the N allocated GPUs via CUDA_VISIBLE_DEVICES
# — at most one job per GPU at a time. It does NOT call srun itself.
# (SRUN_GPU_SPLIT convention — see scripts/tosca/subdivide/evaluate_scripts/.)
#
# Iterates every sphere under --mesh_root x every level in --levels, running
# geodesic_propagation/run_eval_propagation.py --input_type mesh (full
# propagation, no --max_visited cap, --seed_mode none).
#
# NB: each --model implies a --ring (geo_ring4=4) which is forwarded to
# run_eval_propagation.py's --ring flag — this MUST match the ring the model was
# trained on (it controls the BFS neighborhood depth built at inference;
# run_eval_propagation.py does not auto-detect it from the checkpoint).
#
# USAGE (normally via run_eval_propagation_mesh_tmux.sh, or directly inside a
#        GPU allocation):
#   bash scripts/sphere_mesh/eval/run_eval_propagation_mesh_all.sh [options]
#
# OPTIONS:
#   --model {geo_ring4}
#                       Selects the sphere_iso_mm_80 model (default: geo_ring4; the
#                       only model currently trained for this dataset).
#                       Overridden by an explicit --train_config / --ring.
#   --mesh_root PATH    Dataset root (default: TrainData/Sphere/mesh_multilevel_iso)
#   --levels "1 2 3"    Levels to evaluate (default: "1 2 3")
#   --shapes "a b c"    Space-separated subset of spheres, e.g. "sphere0 sphere3" (default: all)
#   --exclude "a b c"   Space-separated spheres to drop (default: none)
#   --gpus N            GPUs to split across (default: auto = all visible)
#   --max_parallel N    Max concurrent jobs (default: = --gpus; clamped to --gpus)
#   --train_config PATH Training config YAML (default: sphere_mm_80 <model> config)
#   --ring N            Ring depth override (default: derived from --model)
#   --model_path PATH   Model checkpoint path (optional; else resolved from config)
#   --seed_mode MODE    Ring-1 source seeding: none|1nn|all_visited (default: none)
#   --max_visited N     Cap propagation after N visited (default: empty = full)
#   --refine_passes N   Post-FM refinement passes (default: 0)
#   --skip_existing     Skip a (sphere,level) only if its COMPLETE result exists
#                       (propagation_debug.npz; decided by run_eval_propagation.py)
#   --level_major       Iterate LEVEL-major (all spheres at the 1st level in
#                       --levels, then the 2nd, ...) instead of sphere-major.
#                       Pass --levels coarsest-first (e.g. "15,14,...,3") to get
#                       complete per-level results early and the expensive fine
#                       levels last. Default: sphere-major (unchanged).
#   --boost             Forward --boost to run_eval_propagation.py: replace the
#                       MMP geodesic-from-center table (sort/cull/PE) with model
#                       predictions via lockstep mini propagations. Eval output
#                       dirs AND this script's log dir get a _boost suffix, so
#                       boost runs never clobber normal results.
#   --boost_batch_size N  Forwarded --boost_batch_size (default 1024).
#   --dry_run           Print commands without executing

set -e

# ============================================================================
# Defaults
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../" && pwd)"
MODEL="geo_ring4"
MESH_ROOT="TrainData/Sphere/mesh_multilevel_iso"
LEVELS="1 2 3"
SHAPES=""
EXCLUDE=""
GPUS=0                  # 0 = auto-detect
TRAIN_CONFIG=""         # empty = derive from --model
RING=""                 # empty = derive from --model
MODEL_PATH=""
SEED_MODE="none"
MAX_VISITED=""          # empty = full propagation
REFINE_PASSES="0"
MAX_PARALLEL=0
DRY_RUN=false
SKIP_EXISTING=false
LEVEL_MAJOR=false
BOOST=false             # --boost: model-predicted geodesic-from-center PE
BOOST_BATCH_SIZE=""     # empty = run_eval_propagation.py default (1024)
CONDA_ENV="geo_splat"

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)         MODEL="$2";         shift 2 ;;
        --mesh_root)     MESH_ROOT="$2";    shift 2 ;;
        --levels)        LEVELS="$2";       shift 2 ;;
        --shapes)        SHAPES="$2";       shift 2 ;;
        --exclude)       EXCLUDE="$2";      shift 2 ;;
        --gpus)          GPUS="$2";         shift 2 ;;
        --train_config)  TRAIN_CONFIG="$2"; shift 2 ;;
        --ring)          RING="$2";         shift 2 ;;
        --model_path)    MODEL_PATH="$2";   shift 2 ;;
        --seed_mode)     SEED_MODE="$2";    shift 2 ;;
        --max_visited)   MAX_VISITED="$2";  shift 2 ;;
        --refine_passes) REFINE_PASSES="$2"; shift 2 ;;
        --max_parallel)  MAX_PARALLEL="$2"; shift 2 ;;
        --dry_run)       DRY_RUN=true;      shift   ;;
        --skip_existing) SKIP_EXISTING=true; shift  ;;
        --level_major)   LEVEL_MAJOR=true;  shift   ;;
        --boost)         BOOST=true;        shift   ;;
        --boost_batch_size) BOOST_BATCH_SIZE="$2"; shift 2 ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Derive the sphere_iso_mm_80 config + ring from --model unless given explicitly.
case "$MODEL" in
    geo_ring4)         MODEL_RING=4 ;;
    *) echo "Unknown --model: $MODEL (expected geo_ring4 — the only model currently trained for sphere_iso_mm_80)"; exit 1 ;;
esac
if [ -z "$TRAIN_CONFIG" ]; then
    TRAIN_CONFIG="$SCRIPT_DIR/models/configs/sphere/mesh_multilevel_iso/combined_sphere_iso_mm_80_${MODEL}.yaml"
fi
[ -z "$RING" ] && RING="$MODEL_RING"

# Normalize comma-separated lists to space-separated (the tmux launcher passes
# commas to avoid nested-quote breakage inside `srun ... bash -c '...'`).
LEVELS="${LEVELS//,/ }"
SHAPES="${SHAPES//,/ }"
EXCLUDE="${EXCLUDE//,/ }"

CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/$CONDA_ENV/bin/python3"
if [ ! -x "$PYTHON3" ]; then PYTHON3=python3; fi

MESH_ROOT_ABS="$SCRIPT_DIR/$MESH_ROOT"
[ -d "$MESH_ROOT" ] && MESH_ROOT_ABS="$(cd "$MESH_ROOT" && pwd)"

# ============================================================================
# GPU detection
# ============================================================================
NUM_GPUS_VISIBLE=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$NUM_GPUS_VISIBLE" -lt 1 ] && NUM_GPUS_VISIBLE=1
if [ "$GPUS" -le 0 ]; then GPUS=$NUM_GPUS_VISIBLE; fi
if [ "$GPUS" -gt "$NUM_GPUS_VISIBLE" ]; then
    echo "  [INFO] Requested --gpus $GPUS but only $NUM_GPUS_VISIBLE visible → using $NUM_GPUS_VISIBLE"
    GPUS=$NUM_GPUS_VISIBLE
fi
if [ "$MAX_PARALLEL" -le 0 ] || [ "$MAX_PARALLEL" -gt "$GPUS" ]; then
    MAX_PARALLEL=$GPUS
fi

# ============================================================================
# Shape filter (allowlist --shapes, denylist --exclude)
# ============================================================================
declare -A SHAPE_FILTER
if [ -n "$SHAPES" ]; then
    for _s in $SHAPES; do SHAPE_FILTER["$_s"]=1; done
fi
declare -A EXCLUDE_FILTER
if [ -n "$EXCLUDE" ]; then
    for _s in $EXCLUDE; do EXCLUDE_FILTER["$_s"]=1; done
fi
should_run() {
    if [ ${#SHAPE_FILTER[@]} -gt 0 ] && [ -z "${SHAPE_FILTER[$1]+_}" ]; then return 1; fi
    [ "${EXCLUDE_FILTER[$1]+_}" ] && return 1
    return 0
}

# ============================================================================
# Build (sphere, level_dir) job list
# ============================================================================
declare -a SEL_TAGS=()
declare -a SEL_DIRS=()
ALL_SHAPES=$(cd "$MESH_ROOT_ABS" && ls -d */ 2>/dev/null | sed 's#/##' | sort)

_add_job() {  # $1 = shape, $2 = level
    local shape="$1" lvl="$2" level_dir rel_dir
    level_dir=$(ls -d "$MESH_ROOT_ABS/$shape/level_${lvl}_v"* 2>/dev/null | head -1)
    [ -z "$level_dir" ] && { echo "  [skip] $shape level_$lvl — no dir"; return; }
    [ -f "$level_dir/mesh.ply" ] || { echo "  [skip] ${shape}_level_${lvl} — no mesh.ply"; return; }
    [ -f "$level_dir/gt_geodesic.npz" ] || { echo "  [skip] ${shape}_level_${lvl} — no gt_geodesic.npz"; return; }
    # Pass dir relative to project root (run_eval_propagation.py cd's there;
    # an absolute path leaks /home/... into the eval_output tree).
    rel_dir="${level_dir#$SCRIPT_DIR/}"
    SEL_TAGS+=("${shape}_level_${lvl}")
    SEL_DIRS+=("$rel_dir")
}

if [ "$LEVEL_MAJOR" = true ]; then
    # LEVEL-major: every sphere at level A, then every sphere at level B, ...
    # (levels are taken in the order given, so pass them coarsest-first).
    for lvl in $LEVELS; do
        for shape in $ALL_SHAPES; do
            should_run "$shape" || continue
            _add_job "$shape" "$lvl"
        done
    done
else
    for shape in $ALL_SHAPES; do
        should_run "$shape" || continue
        for lvl in $LEVELS; do
            _add_job "$shape" "$lvl"
        done
    done
fi
TOTAL_JOBS=${#SEL_TAGS[@]}

echo "============================================================"
echo "Evaluate FM Propagation (sphere-mesh-multilevel, FULL)"
echo "============================================================"
echo "  Model:          $MODEL"
echo "  Ring:           $RING"
echo "  Mesh root:      $MESH_ROOT"
echo "  Levels:         $LEVELS"
echo "  Shapes filter:  ${SHAPES:-all}"
echo "  Exclude:        ${EXCLUDE:-none}"
echo "  GPUs visible:   $NUM_GPUS_VISIBLE"
echo "  GPUs used:      $GPUS  (work split across GPU 0..$((GPUS-1)))"
echo "  Max parallel:   $MAX_PARALLEL"
echo "  Train config:   $TRAIN_CONFIG"
echo "  Seed mode:      $SEED_MODE"
echo "  Max visited:    ${MAX_VISITED:-<all vertices>}"
echo "  Refine passes:  $REFINE_PASSES"
echo "  Skip existing:  $SKIP_EXISTING"
echo "  Job order:      $([ "$LEVEL_MAJOR" = true ] && echo 'LEVEL-major (levels as listed)' || echo 'sphere-major')"
echo "  Total jobs:     $TOTAL_JOBS"
echo "============================================================"
echo ""

LOG_ROOT="$SCRIPT_DIR/geodesic_propagation/eval_propagation_debug/_logs_sphere_iso_mm_80_${MODEL}_prop"
[ "$BOOST" = true ] && LOG_ROOT="${LOG_ROOT}_boost"
mkdir -p "$LOG_ROOT"

# ============================================================================
# GPU-slot pool + parallel execution (mirrors run_eval_propagation_all.sh)
# ============================================================================
START_TIME=$(date +%s)
CURRENT_JOB=0
COMPLETED_JOBS=0
SKIPPED_JOBS=0
FAILED_JOBS=()
RUNNING_PIDS=()
RUNNING_JOBS=()
RUNNING_GPU_SLOTS=()
RUNNING_LOGS=()
FREE_GPU_SLOTS=()
for ((g=0; g<GPUS; g++)); do FREE_GPU_SLOTS+=("$g"); done

_pop_gpu_slot()    { ASSIGNED_GPU="${FREE_GPU_SLOTS[0]}"; FREE_GPU_SLOTS=("${FREE_GPU_SLOTS[@]:1}"); }
_release_gpu_slot(){ FREE_GPU_SLOTS+=("$1"); }

_tally_success() {
    local job="$1" log="$2"
    if [ -n "$log" ] && grep -q "\[skip_existing\] complete result already exists" "$log" 2>/dev/null; then
        echo "  [SKIPPED] $job (complete result already exists)"
        SKIPPED_JOBS=$((SKIPPED_JOBS + 1))
    else
        echo "  [COMPLETED] $job"
        COMPLETED_JOBS=$((COMPLETED_JOBS + 1))
    fi
}

_reap_finished() {
    local NEW_PIDS=() NEW_JOBS=() NEW_SLOTS=() NEW_LOGS=()
    local i pid job slot log
    for i in "${!RUNNING_PIDS[@]}"; do
        pid="${RUNNING_PIDS[$i]}"; job="${RUNNING_JOBS[$i]}"; slot="${RUNNING_GPU_SLOTS[$i]}"; log="${RUNNING_LOGS[$i]}"
        if kill -0 "$pid" 2>/dev/null; then
            NEW_PIDS+=("$pid"); NEW_JOBS+=("$job"); NEW_SLOTS+=("$slot"); NEW_LOGS+=("$log")
        else
            _release_gpu_slot "$slot"
            if wait "$pid"; then _tally_success "$job" "$log"
            else echo "  [FAILED] $job"; FAILED_JOBS+=("$job"); fi
        fi
    done
    RUNNING_PIDS=("${NEW_PIDS[@]}"); RUNNING_JOBS=("${NEW_JOBS[@]}"); RUNNING_GPU_SLOTS=("${NEW_SLOTS[@]}"); RUNNING_LOGS=("${NEW_LOGS[@]}")
}

wait_for_slot() {
    while [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ] || [ ${#FREE_GPU_SLOTS[@]} -eq 0 ]; do
        _reap_finished
        if [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ] || [ ${#FREE_GPU_SLOTS[@]} -eq 0 ]; then sleep 5; fi
    done
}

wait_for_all() {
    for i in "${!RUNNING_PIDS[@]}"; do
        pid="${RUNNING_PIDS[$i]}"; job="${RUNNING_JOBS[$i]}"; log="${RUNNING_LOGS[$i]}"
        if wait "$pid"; then _tally_success "$job" "$log"
        else echo "  [FAILED] $job"; FAILED_JOBS+=("$job"); fi
    done
    RUNNING_PIDS=(); RUNNING_JOBS=(); RUNNING_GPU_SLOTS=(); RUNNING_LOGS=()
}

# ============================================================================
# Main loop
# ============================================================================
for idx in "${!SEL_TAGS[@]}"; do
    tag="${SEL_TAGS[$idx]}"
    REL_DIR="${SEL_DIRS[$idx]}"
    CURRENT_JOB=$((CURRENT_JOB + 1))
    LOG_FILE="$LOG_ROOT/${tag}.log"

    echo "------------------------------------------------------------"
    echo "[$CURRENT_JOB/$TOTAL_JOBS] $tag"
    echo "  dir: $REL_DIR"
    echo "  log: $LOG_FILE"

    PYTHON_CMD="cd $SCRIPT_DIR && \
source $CONDA_BASE/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
$PYTHON3 geodesic_propagation/run_eval_propagation.py \
  --train_config $TRAIN_CONFIG \
  --gaussian_dir $REL_DIR \
  --input_type mesh \
  --ring $RING \
  --seed_mode $SEED_MODE"
    [ -n "$MODEL_PATH" ]        && PYTHON_CMD="$PYTHON_CMD --model_path $MODEL_PATH"
    [ -n "$MAX_VISITED" ]       && PYTHON_CMD="$PYTHON_CMD --max_visited $MAX_VISITED"
    [ "$REFINE_PASSES" != "0" ] && PYTHON_CMD="$PYTHON_CMD --refine_passes $REFINE_PASSES"
    [ "$SKIP_EXISTING" = true ] && PYTHON_CMD="$PYTHON_CMD --skip_existing"
    [ "$BOOST" = true ]         && PYTHON_CMD="$PYTHON_CMD --boost"
    [ -n "$BOOST_BATCH_SIZE" ]  && PYTHON_CMD="$PYTHON_CMD --boost_batch_size $BOOST_BATCH_SIZE"

    wait_for_slot
    _pop_gpu_slot

    if [ "$DRY_RUN" = true ]; then
        echo "  [DRY RUN] CUDA_VISIBLE_DEVICES=$ASSIGNED_GPU ... --gaussian_dir $REL_DIR --input_type mesh --ring $RING ..."
        _release_gpu_slot "$ASSIGNED_GPU"
    else
        echo "  Starting on GPU $ASSIGNED_GPU..."
        CUDA_VISIBLE_DEVICES="$ASSIGNED_GPU" bash -c "$PYTHON_CMD" > "$LOG_FILE" 2>&1 &
        local_pid=$!
        RUNNING_PIDS+=("$local_pid"); RUNNING_JOBS+=("$tag"); RUNNING_GPU_SLOTS+=("$ASSIGNED_GPU"); RUNNING_LOGS+=("$LOG_FILE")
        echo "  Running (PID $local_pid, GPU $ASSIGNED_GPU)"
    fi
done

if [ "$DRY_RUN" = false ] && [ ${#RUNNING_PIDS[@]} -gt 0 ]; then
    echo ""; echo "Waiting for remaining jobs..."
    wait_for_all
fi

END_TIME=$(date +%s); ELAPSED=$((END_TIME - START_TIME))
echo "============================================================"
echo "Sphere-iso-mesh-multilevel FM propagation complete (model $MODEL, ring $RING)"
echo "  Total time: ${ELAPSED}s ($(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s)"
echo "  Total jobs: $TOTAL_JOBS  Completed: $COMPLETED_JOBS  Skipped: $SKIPPED_JOBS  Failed: ${#FAILED_JOBS[@]}"
if [ ${#FAILED_JOBS[@]} -gt 0 ]; then
    echo ""; echo "Failed jobs:"
    for f in "${FAILED_JOBS[@]}"; do echo "  - $f"; done
fi
echo "Done!"
