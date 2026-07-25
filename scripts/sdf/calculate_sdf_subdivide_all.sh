#!/bin/bash
#
# Compute per-Gaussian SDF values for all subdivided TOSCA shape trainings.
#
# Reads the per-shape subdivide step counts from
# DataSets/configs/tosca/subdivide/subdivide_steps.txt (the same source of
# truth used by train_all_blue_subdivide.sh) and runs calculate_sdf.py for
# every shape's high_res_subdivide{_butterfly}_<k> output directory.
#
# USAGE:
#   bash scripts/sdf/calculate_sdf_subdivide_all.sh [options]
#
# OPTIONS:
#   --shapes LIST            Comma-separated shapes (default: all in steps map)
#   --animals LIST           Animal names without index (cat, centaur, ...)
#   --textures LIST          Default: blue
#   --outputs LIST           Default: output
#   --light_dir NAME         Render directory under res (default: decoupled_appearance)
#   --max_parallel N         Parallel calculate_sdf.py jobs (default: 1)
#   --skip_existing          Skip if centers_sdf.ply already exists
#   --dry_run                Print commands without executing
#   --extra_args ARGS        Extra args forwarded to calculate_sdf.py
#   --steps_map PATH         Override path to subdivide_steps.txt
#   --sqrt3                  Use √3-subdivide dirs instead of butterfly

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
PROJECT_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"
DEFAULT_STEPS_MAP="$PROJECT_ROOT/DataSets/configs/tosca/subdivide/subdivide_steps.txt"
SDF_SCRIPT="$PROJECT_ROOT/calculate_sdf.py"
SYNTH_DATA_BASE="TrainData/TOSCA/SyntheticColmapData"

SHAPES_FILTER=""
ANIMALS_FILTER=""
TEXTURES="blue"
OUTPUTS="output"
LIGHT_DIR="decoupled_appearance"
MAX_PARALLEL=4
SKIP_EXISTING=false
DRY_RUN=false
EXTRA_ARGS=""
STEPS_MAP="$DEFAULT_STEPS_MAP"
USE_BUTTERFLY=true

while [[ $# -gt 0 ]]; do
    case $1 in
        --shapes)         SHAPES_FILTER="$2"; shift 2 ;;
        --animals)        ANIMALS_FILTER="$2"; shift 2 ;;
        --textures)       TEXTURES="$2";       shift 2 ;;
        --outputs)        OUTPUTS="$2";        shift 2 ;;
        --light_dir)      LIGHT_DIR="$2";      shift 2 ;;
        --max_parallel)   MAX_PARALLEL="$2";   shift 2 ;;
        --skip_existing)  SKIP_EXISTING=true;  shift   ;;
        --dry_run)        DRY_RUN=true;        shift   ;;
        --extra_args)     EXTRA_ARGS="$2";     shift 2 ;;
        --steps_map)      STEPS_MAP="$2";      shift 2 ;;
        --sqrt3)          USE_BUTTERFLY=false; shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

[ -f "$SDF_SCRIPT" ]   || { echo "Missing $SDF_SCRIPT"; exit 1; }
[ -f "$STEPS_MAP" ]    || { echo "Missing steps map: $STEPS_MAP"; exit 1; }

declare -A SHAPE_STEPS
ALL_SHAPES_IN_MAP=()
while IFS= read -r line; do
    line="${line%%#*}"
    [[ -z "${line// }" ]] && continue
    read -r s n <<< "$line"
    [[ -z "$s" || -z "$n" ]] && continue
    SHAPE_STEPS[$s]=$n
    ALL_SHAPES_IN_MAP+=("$s")
done < "$STEPS_MAP"

SHAPE_LIST=()
if [ -n "$SHAPES_FILTER" ]; then
    IFS=',' read -ra SHAPE_LIST <<< "$SHAPES_FILTER"
elif [ -n "$ANIMALS_FILTER" ]; then
    IFS=',' read -ra ANIM_ARR <<< "$ANIMALS_FILTER"
    for s in "${ALL_SHAPES_IN_MAP[@]}"; do
        for a in "${ANIM_ARR[@]}"; do
            if [[ "$s" =~ ^${a}[0-9]+$ ]]; then SHAPE_LIST+=("$s"); break; fi
        done
    done
else
    SHAPE_LIST=("${ALL_SHAPES_IN_MAP[@]}")
fi

if [ "$USE_BUTTERFLY" = true ]; then
    SCHEME_TAG="_butterfly"
    SCHEME_LABEL="butterfly"
else
    SCHEME_TAG=""
    SCHEME_LABEL="√3"
fi

IFS=',' read -ra TEXTURE_ARRAY <<< "$TEXTURES"
IFS=',' read -ra OUTPUT_ARRAY  <<< "$OUTPUTS"

echo "============================================================"
echo "Calculate SDF - TOSCA subdivide ($SCHEME_LABEL)"
echo "============================================================"
echo "  shapes (${#SHAPE_LIST[@]}): ${SHAPE_LIST[*]}"
echo "  textures: ${TEXTURE_ARRAY[*]}"
echo "  light_dir: $LIGHT_DIR"
echo "  outputs: ${OUTPUT_ARRAY[*]}"
echo "  max_parallel: $MAX_PARALLEL  skip_existing: $SKIP_EXISTING"
echo ""

RUNNING_PIDS=()
wait_slot() {
    while [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ]; do
        NEW=()
        for pid in "${RUNNING_PIDS[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then NEW+=("$pid"); else wait "$pid" || true; fi
        done
        RUNNING_PIDS=("${NEW[@]}")
        [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ] && sleep 2
    done
}

JOB=0
for shape in "${SHAPE_LIST[@]}"; do
    steps="${SHAPE_STEPS[$shape]:-}"
    if [ -z "$steps" ]; then echo "[skip] $shape: not in steps map"; continue; fi
    res="high_res_subdivide${SCHEME_TAG}_${steps}"
    for texture in "${TEXTURE_ARRAY[@]}"; do
        for output_name in "${OUTPUT_ARRAY[@]}"; do
            JOB=$((JOB+1))
            SOURCE_PATH="$SYNTH_DATA_BASE/${texture}_texture/$shape/$res/$LIGHT_DIR"
            MODEL_PATH="$SOURCE_PATH/$output_name"
            JOB_NAME="$shape/$res/$LIGHT_DIR/$output_name"

            if [ ! -d "$MODEL_PATH/point_cloud" ]; then
                echo "[$JOB] skip $JOB_NAME (no point_cloud/)"
                continue
            fi
            LATEST_ITER=$(ls "$MODEL_PATH/point_cloud" 2>/dev/null | sed -n 's/^iteration_//p' | sort -n | tail -1)
            SDF_PLY="$MODEL_PATH/point_cloud/iteration_${LATEST_ITER}/centers_sdf.ply"
            if [ "$SKIP_EXISTING" = true ] && [ -f "$SDF_PLY" ]; then
                echo "[$JOB] skip $JOB_NAME (centers_sdf.ply exists)"
                continue
            fi
            CMD="python $SDF_SCRIPT -s $SOURCE_PATH -m $MODEL_PATH --eval $EXTRA_ARGS"
            echo "[$JOB] $JOB_NAME"
            echo "      $CMD"
            if [ "$DRY_RUN" = true ]; then continue; fi
            wait_slot
            ($CMD > "$MODEL_PATH/calculate_sdf.log" 2>&1) &
            RUNNING_PIDS+=("$!")
        done
    done
done

for pid in "${RUNNING_PIDS[@]}"; do wait "$pid" || true; done
echo ""
echo "Done."
