#!/bin/bash
#
# FM propagation evaluation (FULL) for the sphere_iso_log mesh-multilevel datasets
# (100 iso spheres x 16 LOG levels 6800->14, ANALYTIC great-circle GT; spheres
# 80..99 are EVAL-ONLY). Sibling of ../../iso/eval/run_eval_propagation_mesh_all.sh
# (sphere_iso_mm_80) — same SRUN_GPU_SPLIT worker, pointed at the iso_log root and
# the iso_log checkpoints, selectable by --variant (dataset) and --model
# (architecture). Added 2026-09-18 (plan_deep_accurate_solver_2026-09-18.md D41).
#
# WORKER: runs INSIDE a single SLURM allocation (created by
# run_eval_propagation_mesh_tmux.sh with `srun --gres=gpu:N`) and distributes
# the per-(sphere,level) jobs across the N allocated GPUs via CUDA_VISIBLE_DEVICES
# — at most one job per GPU at a time. It does NOT call srun itself.
#
# Iterates every sphere under --mesh_root x every level in --levels, running
# geodesic_propagation/run_eval_propagation.py --input_type mesh (full
# propagation, no --max_visited cap, --seed_mode none).
#
# USAGE (normally via run_eval_propagation_mesh_tmux.sh, or directly inside a
#        GPU allocation):
#   bash scripts/sphere_mesh/iso_log/eval/run_eval_propagation_mesh_all.sh --variant k1 --model deep_ring4 --eval_shapes
#
# OPTIONS:
#   --variant {uniform,k1,k2,k4}
#                       Dataset (allocation power V^0/V^1/V^2/V^4) the model was trained on (default: k1)
#   --model {geo_ring4,deep_ring4,deep_ring4_f32c}
#                       geo_ring4       = 2-layer geodesic_center-PE transformer (2026-08-05)
#                       deep_ring4      = DeepAccurateSolver, full-f64 model (arXiv:2602.22275v1)
#                       deep_ring4_f32c = DeepAccurateSolver, boundary-cast f32 model
#                       (default: geo_ring4). Config resolved to
#                       models/configs/sphere/mesh_multilevel_iso_log/combined_sphere_iso_log_mm_80_<variant>_<model>.yaml
#                       unless --train_config is given.
#   --mesh_root PATH    Dataset root (default: TrainData/Sphere/mesh_multilevel_iso_log)
#   --levels "1 2 3"    Levels to evaluate (default: all 16)
#   --shapes "a b c"    Space-separated subset of spheres, e.g. "sphere80 sphere81" (default: all)
#   --eval_shapes       Shortcut: --shapes = sphere80 .. sphere99 (the EVAL-ONLY spheres)
#   --exclude "a b c"   Space-separated spheres to drop (default: none)
#   --gpus N            GPUs to split across (default: auto = all visible)
#   --max_parallel N    Max concurrent jobs (default: = --gpus; clamped to --gpus)
#   --train_config PATH Training config YAML (default: derived from --variant/--model)
#   --ring N            Ring depth override (default: 4 for every model here)
#   --model_path PATH   Model checkpoint path (optional; else resolved from config)
#   --seed_mode MODE    Ring-1 source seeding: none|1nn|all_visited (default: none)
#   --max_visited N     Cap propagation after N visited (default: empty = full)
#   --refine_passes N   Post-FM refinement passes (default: 0)
#   --no_floor          Forward --no_floor (paper-faithful Algorithm 1: no Euclidean /
#                       max-visited / min_input floors). Eval output dirs AND this
#                       script's log dir get a _nofloor suffix.
#   --skip_existing     Skip a (sphere,level) only if its COMPLETE result exists
#   --level_major       Iterate LEVEL-major (pass --levels coarsest-first)
#   --boost             Forward --boost (model-predicted geo-center PE; _boost suffix)
#   --boost_batch_size N  Forwarded --boost_batch_size (default 1024).
#   --dry_run           Print commands without executing

set -e

# ============================================================================
# Defaults
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../" && pwd)"
VARIANT="k1"
MODEL="geo_ring4"
MESH_ROOT="TrainData/Sphere/mesh_multilevel_iso_log"
LEVELS="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16"
SHAPES=""
EVAL_SHAPES=false
EXCLUDE=""
GPUS=0                  # 0 = auto-detect
TRAIN_CONFIG=""         # empty = derive from --variant/--model
RING=""                 # empty = derive from --model
MODEL_PATH=""
SEED_MODE="none"
MAX_VISITED=""          # empty = full propagation
REFINE_PASSES="0"
MAX_PARALLEL=0
DRY_RUN=false
SKIP_EXISTING=false
LEVEL_MAJOR=false
NO_FLOOR=false
BOOST=false
BOOST_BATCH_SIZE=""
CONDA_ENV="geo_splat"

while [[ $# -gt 0 ]]; do
    case $1 in
        --variant)       VARIANT="$2";      shift 2 ;;
        --model)         MODEL="$2";        shift 2 ;;
        --mesh_root)     MESH_ROOT="$2";    shift 2 ;;
        --levels)        LEVELS="$2";       shift 2 ;;
        --shapes)        SHAPES="$2";       shift 2 ;;
        --eval_shapes)   EVAL_SHAPES=true;  shift   ;;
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
        --no_floor)      NO_FLOOR=true;     shift   ;;
        --boost)         BOOST=true;        shift   ;;
        --boost_batch_size) BOOST_BATCH_SIZE="$2"; shift 2 ;;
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
    TRAIN_CONFIG="$SCRIPT_DIR/models/configs/sphere/mesh_multilevel_iso_log/combined_sphere_iso_log_mm_80_${VARIANT}_${MODEL}.yaml"
fi
[ -f "$TRAIN_CONFIG" ] || { echo "Train config not found: $TRAIN_CONFIG"; exit 1; }
[ -z "$RING" ] && RING="$MODEL_RING"

if [ "$EVAL_SHAPES" = true ]; then
    SHAPES=""
    for i in $(seq 80 99); do SHAPES="$SHAPES sphere$i"; done
fi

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
ALL_SHAPES=$(cd "$MESH_ROOT_ABS" && ls -d sphere*/ 2>/dev/null | sed 's#/##' | sort -V)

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
echo "Evaluate FM Propagation (sphere_iso_log mesh-multilevel, FULL)"
echo "============================================================"
echo "  Variant:        $VARIANT"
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
echo "  No floor:       $NO_FLOOR"
echo "  Max visited:    ${MAX_VISITED:-<all vertices>}"
echo "  Refine passes:  $REFINE_PASSES"
echo "  Skip existing:  $SKIP_EXISTING"
echo "  Job order:      $([ "$LEVEL_MAJOR" = true ] && echo 'LEVEL-major (levels as listed)' || echo 'sphere-major')"
echo "  Total jobs:     $TOTAL_JOBS"
echo "============================================================"
echo ""

LOG_ROOT="$SCRIPT_DIR/geodesic_propagation/eval_propagation_debug/_logs_sphere_iso_log_mm_80_${VARIANT}_${MODEL}_prop"
[ "$BOOST" = true ]    && LOG_ROOT="${LOG_ROOT}_boost"
[ "$NO_FLOOR" = true ] && LOG_ROOT="${LOG_ROOT}_nofloor"
[ "$DRY_RUN" = true ] || mkdir -p "$LOG_ROOT"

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
    [ "$NO_FLOOR" = true ]      && PYTHON_CMD="$PYTHON_CMD --no_floor"
    [ "$BOOST" = true ]         && PYTHON_CMD="$PYTHON_CMD --boost"
    [ -n "$BOOST_BATCH_SIZE" ]  && PYTHON_CMD="$PYTHON_CMD --boost_batch_size $BOOST_BATCH_SIZE"

    wait_for_slot
    _pop_gpu_slot

    if [ "$DRY_RUN" = true ]; then
        echo "  [DRY RUN] CUDA_VISIBLE_DEVICES=$ASSIGNED_GPU $PYTHON3 geodesic_propagation/run_eval_propagation.py --train_config $TRAIN_CONFIG --gaussian_dir $REL_DIR --input_type mesh --ring $RING --seed_mode $SEED_MODE$([ "$NO_FLOOR" = true ] && echo ' --no_floor')"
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
echo "sphere_iso_log FM propagation complete (variant $VARIANT, model $MODEL, ring $RING)"
echo "  Total time: ${ELAPSED}s ($(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s)"
echo "  Total jobs: $TOTAL_JOBS  Completed: $COMPLETED_JOBS  Skipped: $SKIPPED_JOBS  Failed: ${#FAILED_JOBS[@]}"
if [ ${#FAILED_JOBS[@]} -gt 0 ]; then
    echo ""; echo "Failed jobs:"
    for f in "${FAILED_JOBS[@]}"; do echo "  - $f"; done
fi
echo "Done!"
