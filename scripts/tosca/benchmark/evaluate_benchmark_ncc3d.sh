#!/bin/bash
# evaluate_benchmark_ncc3d.sh
# ----------------------------------------------------------------------------
# Discover every sweep_* run produced by benchmark_sweep_ncc3d.sh and run
# scripts/tosca/benchmark/evaluate_benchmark.py on each in parallel (CPU only).
# Writes <run>/benchmark_report.json + <run>/eval.log per run, then prints a
# combined CSV summary at the end.
#
# USAGE:
#   bash scripts/tosca/benchmark/evaluate_benchmark_ncc3d.sh [options]
#
# OPTIONS:
#   --shapes LIST        Comma list of shape names (default: all 17 TOSCA)
#   --textures LIST      Comma list of textures   (default: ncc_3d)
#   --colmap_resolutions LIST                     (default: high_res_subdivide_butterfly_3)
#   --light_id ID                                 (default: 0; ignored when --use_decoupled_appearance)
#   --use_decoupled_appearance                    Use 'decoupled_appearance' subdir (default: true)
#   --no_decoupled_appearance                     Use 'light_<ID>' subdir instead
#   --iterations N       Iteration to evaluate    (default: 45000)
#   --max_parallel N     Parallel python procs    (default: 31)
#   --skip_existing      Skip runs that already have benchmark_report.json
#   --force              Re-evaluate even if report exists
#   --dry_run            Print commands only
#   --summary_csv PATH   Where to write aggregated CSV (default: logs/eval_<ts>.csv)
# ----------------------------------------------------------------------------
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

PYTHON3="${PYTHON3:-python3}"
EVAL_SCRIPT="$PROJECT_ROOT/scripts/tosca/benchmark/evaluate_benchmark.py"
SUMMARY_SCRIPT="$PROJECT_ROOT/scripts/tosca/benchmark/aggregate_eval_reports.py"

SYNTH_DATA_BASE="TrainData/TOSCA/SyntheticColmapData"
GT_DATA_ROOT="TrainData/TOSCA/processed"

SHAPES="cat0,cat2,centaur0,centaur1,centaur5,david0,dog0,gorilla5,gorilla8,horse0,horse10,michael0,michael2,michael16,victoria0,victoria2,wolf0"
TEXTURES="ncc_3d"
COLMAP_RESOLUTIONS="high_res_subdivide_butterfly_3"
LIGHT_ID="0"
USE_DECOUPLED_APPEARANCE=true
ITERATIONS=45000
MAX_PARALLEL=120
SKIP_EXISTING=true
FORCE=false
DRY_RUN=false
TS=$(date +%Y%m%d_%H%M%S)
SUMMARY_CSV="logs/benchmark_eval/eval_${TS}.csv"

while [[ $# -gt 0 ]]; do
    case $1 in
        --shapes)             SHAPES="$2";             shift 2 ;;
        --textures)           TEXTURES="$2";           shift 2 ;;
        --colmap_resolutions) COLMAP_RESOLUTIONS="$2"; shift 2 ;;
        --light_id)           LIGHT_ID="$2"; USE_DECOUPLED_APPEARANCE=false; shift 2 ;;
        --use_decoupled_appearance) USE_DECOUPLED_APPEARANCE=true;  shift ;;
        --no_decoupled_appearance)  USE_DECOUPLED_APPEARANCE=false; shift ;;
        --iterations)         ITERATIONS="$2";         shift 2 ;;
        --max_parallel)       MAX_PARALLEL="$2";       shift 2 ;;
        --skip_existing)      SKIP_EXISTING=true;      shift ;;
        --force)              FORCE=true;              shift ;;
        --dry_run)            DRY_RUN=true;            shift ;;
        --summary_csv)        SUMMARY_CSV="$2";        shift 2 ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

IFS=',' read -ra SHAPE_ARRAY      <<< "$SHAPES"
IFS=',' read -ra TEXTURE_ARRAY    <<< "$TEXTURES"
IFS=',' read -ra RESOLUTION_ARRAY <<< "$COLMAP_RESOLUTIONS"

mkdir -p "$(dirname "$SUMMARY_CSV")"

echo "============================================================"
echo "Evaluate ncc_3d benchmark sweeps"
echo "============================================================"
echo "  shapes       : ${SHAPE_ARRAY[*]}"
echo "  textures     : ${TEXTURE_ARRAY[*]}"
echo "  resolutions  : ${RESOLUTION_ARRAY[*]}"
echo "  iteration    : $ITERATIONS"
echo "  max_parallel : $MAX_PARALLEL"
echo "  skip_existing: $SKIP_EXISTING   force: $FORCE"
echo "  summary_csv  : $SUMMARY_CSV"
echo ""

# ----------------------------------------------------------------------------
# Discover sweep runs
# ----------------------------------------------------------------------------
PENDING_DIRS=()
PENDING_GT=()
PENDING_NAMES=()

for shape in "${SHAPE_ARRAY[@]}"; do
    for texture in "${TEXTURE_ARRAY[@]}"; do
        for resolution in "${RESOLUTION_ARRAY[@]}"; do
            base_res="${resolution%%_subdivide*}"
            tail_res="${resolution#${base_res}}"
            GT_MESH=$(find "$GT_DATA_ROOT/$shape" \
                -name "mesh_${base_res}_*${tail_res}*.ply" 2>/dev/null | sort | head -1)
            if [ "$USE_DECOUPLED_APPEARANCE" = true ]; then
                SOURCE="$SYNTH_DATA_BASE/${texture}_texture/$shape/$resolution/decoupled_appearance"
            else
                SOURCE="$SYNTH_DATA_BASE/${texture}_texture/$shape/$resolution/light_${LIGHT_ID}"
            fi
            [ -d "$SOURCE" ] || continue
            for sweep_dir in "$SOURCE"/sweep_*; do
                [ -d "$sweep_dir" ] || continue
                pc="$sweep_dir/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"
                recon="$sweep_dir/recon.ply"
                # need both gaussian point cloud and extracted mesh
                if [ ! -f "$pc" ] || [ ! -f "$recon" ]; then
                    continue
                fi
                if [ "$SKIP_EXISTING" = true ] && [ "$FORCE" = false ] \
                   && [ -f "$sweep_dir/benchmark_report.json" ]; then
                    continue
                fi
                cfg=$(basename "$sweep_dir")
                PENDING_DIRS+=("$sweep_dir")
                PENDING_GT+=("$GT_MESH")
                PENDING_NAMES+=("$shape/$resolution/$cfg")
            done
        done
    done
done

TOTAL=${#PENDING_DIRS[@]}
echo "Discovered $TOTAL sweep run(s) ready for evaluation."
echo ""

if [ "$DRY_RUN" = true ]; then
    for i in "${!PENDING_DIRS[@]}"; do
        echo "[DRY] ${PENDING_NAMES[$i]} -> ${PENDING_DIRS[$i]}  (gt=${PENDING_GT[$i]})"
    done
    exit 0
fi

# ----------------------------------------------------------------------------
# Parallel CPU dispatch
# ----------------------------------------------------------------------------
RUNNING_PIDS=()
RUNNING_NAMES=()
COMPLETED=0
FAILED_NAMES=()

_wait_for_slot() {
    while [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ]; do
        local NEW_PIDS=() NEW_NAMES=()
        for i in "${!RUNNING_PIDS[@]}"; do
            local pid="${RUNNING_PIDS[$i]}" name="${RUNNING_NAMES[$i]}"
            if kill -0 "$pid" 2>/dev/null; then
                NEW_PIDS+=("$pid"); NEW_NAMES+=("$name")
            else
                if wait "$pid"; then
                    echo "  [DONE] $name"
                    COMPLETED=$((COMPLETED + 1))
                else
                    echo "  [FAIL] $name"
                    FAILED_NAMES+=("$name")
                fi
            fi
        done
        RUNNING_PIDS=("${NEW_PIDS[@]}")
        RUNNING_NAMES=("${NEW_NAMES[@]}")
        if [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ]; then sleep 2; fi
    done
}

START=$(date +%s)
for i in "${!PENDING_DIRS[@]}"; do
    dir="${PENDING_DIRS[$i]}"
    gt="${PENDING_GT[$i]}"
    name="${PENDING_NAMES[$i]}"
    _wait_for_slot
    gt_arg=""
    [ -n "$gt" ] && gt_arg="--gt_mesh $gt"
    (
        CUDA_VISIBLE_DEVICES="" $PYTHON3 "$EVAL_SCRIPT" \
            --output_dir "$dir" $gt_arg \
            --iteration "$ITERATIONS" > "$dir/eval.log" 2>&1
    ) &
    RUNNING_PIDS+=($!)
    RUNNING_NAMES+=("$name")
    echo "[$((i+1))/$TOTAL] launched: $name (PID $!)"
done

# Drain
for i in "${!RUNNING_PIDS[@]}"; do
    pid="${RUNNING_PIDS[$i]}" name="${RUNNING_NAMES[$i]}"
    if wait "$pid"; then
        echo "  [DONE] $name"
        COMPLETED=$((COMPLETED + 1))
    else
        echo "  [FAIL] $name"
        FAILED_NAMES+=("$name")
    fi
done

ELAPSED=$(( $(date +%s) - START ))
echo ""
echo "============================================================"
echo "Evaluation complete"
echo "============================================================"
echo "  total runs:  $TOTAL"
echo "  completed :  $COMPLETED"
echo "  failed    :  ${#FAILED_NAMES[@]}"
echo "  elapsed   :  ${ELAPSED}s"
if [ ${#FAILED_NAMES[@]} -gt 0 ]; then
    echo "  failed runs:"; for n in "${FAILED_NAMES[@]}"; do echo "    - $n"; done
fi

# ----------------------------------------------------------------------------
# Aggregate
# ----------------------------------------------------------------------------
if [ -f "$SUMMARY_SCRIPT" ]; then
    echo ""
    echo "Writing aggregated CSV: $SUMMARY_CSV"
    AGGREGATE_LIGHT_ARGS=(--light_id "$LIGHT_ID")
    if [ "$USE_DECOUPLED_APPEARANCE" = true ]; then
        AGGREGATE_LIGHT_ARGS=(--use_decoupled_appearance)
    fi
    $PYTHON3 "$SUMMARY_SCRIPT" \
        --shapes "$SHAPES" \
        --textures "$TEXTURES" \
        --colmap_resolutions "$COLMAP_RESOLUTIONS" \
        "${AGGREGATE_LIGHT_ARGS[@]}" \
        --output_csv "$SUMMARY_CSV" || echo "  [WARN] aggregation script failed"
fi
