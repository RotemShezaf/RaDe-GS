#!/bin/bash
#
# Compute per-Gaussian SDF values for all polynomial-surface trainings.
#
# Iterates over the same surface / texture / level / light / output_name grid
# as scripts/polynomial/train_gaussians/train_polynomial_all.sh and runs
# calculate_sdf.py for every trained Gaussian output that contains a
# point_cloud directory.  The SDF PLY is written next to point_cloud.ply
# (i.e. {model_path}/point_cloud/iteration_<N>/centers_sdf.ply).
#
# USAGE:
#   ./calculate_sdf_polynomial_all.sh [options]
#
# OPTIONS:
#   --synth_data_base DIR   Default: TrainData/Polynomial/SyntheticColmapData
#   --raw_data_base DIR     Default: TrainData/Polynomial/raw
#   --surfaces LIST         Default: HyperbolicParaboloid
#   --textures LIST         Default: blue
#   --levels LIST           Default: 02,03,04
#   --outputs LIST          Default: output
#   --light_ids LIST        Default: 0,1,2,3,4 (use "" for default lighting)
#   --max_parallel N        Parallel calculate_sdf.py jobs (default: 1)
#   --skip_existing         Skip if centers_sdf.ply already exists
#   --dry_run               Print commands without executing
#   --run_tag TAG           Tag appended to log/PLY filenames (e.g. above_tau05)
#   --extra_args ARGS       Extra args forwarded to calculate_sdf.py

set -e

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
SYNTH_DATA_BASE="TrainData/Polynomial/SyntheticColmapData"
RAW_DATA_BASE="TrainData/Polynomial/raw"
SURFACES="HyperbolicParaboloid"
TEXTURES="blue"
LEVELS="02,03,04"
OUTPUTS="output"
LIGHT_IDS="0,1,2,3,4"
MAX_PARALLEL=4
SKIP_EXISTING=false
DRY_RUN=false
RUN_TAG=""
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --synth_data_base) SYNTH_DATA_BASE="$2"; shift 2 ;;
        --raw_data_base)   RAW_DATA_BASE="$2";   shift 2 ;;
        --surfaces)        SURFACES="$2";        shift 2 ;;
        --textures)        TEXTURES="$2";        shift 2 ;;
        --levels)          LEVELS="$2";          shift 2 ;;
        --outputs)         OUTPUTS="$2";         shift 2 ;;
        --light_ids)       LIGHT_IDS="$2";       shift 2 ;;
        --max_parallel)    MAX_PARALLEL="$2";    shift 2 ;;
        --skip_existing)   SKIP_EXISTING=true;   shift   ;;
        --dry_run)         DRY_RUN=true;         shift   ;;
        --run_tag)         RUN_TAG="$2";         shift 2 ;;
        --extra_args)      EXTRA_ARGS="$2";      shift 2 ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

IFS=',' read -ra SURFACE_ARRAY <<< "$SURFACES"
IFS=',' read -ra TEXTURE_ARRAY <<< "$TEXTURES"
IFS=',' read -ra LEVEL_ARRAY  <<< "$LEVELS"
IFS=',' read -ra OUTPUT_ARRAY <<< "$OUTPUTS"
if [ -z "$LIGHT_IDS" ]; then
    LIGHT_ID_ARRAY=("")
else
    IFS=',' read -ra LIGHT_ID_ARRAY <<< "$LIGHT_IDS"
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SDF_SCRIPT="$PROJECT_ROOT/calculate_sdf.py"
[ -f "$SDF_SCRIPT" ] || { echo "Missing $SDF_SCRIPT"; exit 1; }

echo "============================================================"
echo "Calculate SDF - Polynomial surfaces"
echo "============================================================"
echo "  surfaces:   ${SURFACE_ARRAY[*]}"
echo "  textures:   ${TEXTURE_ARRAY[*]}"
echo "  levels:     ${LEVEL_ARRAY[*]}"
echo "  outputs:    ${OUTPUT_ARRAY[*]}"
echo "  lights:     ${LIGHT_ID_ARRAY[*]:-<default>}"
echo "  max_parallel: $MAX_PARALLEL  skip_existing: $SKIP_EXISTING"
echo "  raw_data_base: $RAW_DATA_BASE"
echo ""

RUNNING_PIDS=()
wait_slot() {
    while [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ]; do
        NEW=()
        for pid in "${RUNNING_PIDS[@]}"; do
            if kill -0 "$pid" 2>/dev/null; then NEW+=("$pid"); else wait "$pid" || true; fi
        done
        RUNNING_PIDS=("${NEW[@]}")
        if [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ]; then sleep 2; fi
    done
}

JOB=0
for surface in "${SURFACE_ARRAY[@]}"; do
    for texture in "${TEXTURE_ARRAY[@]}"; do
        for level in "${LEVEL_ARRAY[@]}"; do
            for light_id in "${LIGHT_ID_ARRAY[@]}"; do
                for output_name in "${OUTPUT_ARRAY[@]}"; do
                    JOB=$((JOB+1))
                    if [ -n "$light_id" ]; then
                        SOURCE_PATH="$SYNTH_DATA_BASE/${texture}_texture/$surface/level_${level}/light_${light_id}"
                    else
                        SOURCE_PATH="$SYNTH_DATA_BASE/${texture}_texture/$surface/level_${level}/default_light"
                    fi
                    MODEL_PATH="$SOURCE_PATH/$output_name"
                    JOB_NAME="$texture/$surface/level_${level}/${light_id:-default}/$output_name"

                    if [ ! -d "$MODEL_PATH/point_cloud" ]; then
                        echo "[$JOB] skip $JOB_NAME (no point_cloud/)"
                        continue
                    fi
                    LATEST_ITER=$(ls "$MODEL_PATH/point_cloud" 2>/dev/null | sed -n 's/^iteration_//p' | sort -n | tail -1)
                    SDF_PLY="$MODEL_PATH/point_cloud/iteration_${LATEST_ITER}/centers_sdf${RUN_TAG:+_$RUN_TAG}.ply"
                    if [ "$SKIP_EXISTING" = true ] && [ -f "$SDF_PLY" ]; then
                        echo "[$JOB] skip $JOB_NAME (centers_sdf.ply exists)"
                        continue
                    fi
                    # Make RAW_DATA_BASE absolute
                    if [[ "$RAW_DATA_BASE" != /* ]]; then
                        RAW_DATA_ABS="$PROJECT_ROOT/$RAW_DATA_BASE"
                    else
                        RAW_DATA_ABS="$RAW_DATA_BASE"
                    fi
                    CMD="python $SDF_SCRIPT -s $SOURCE_PATH -m $MODEL_PATH --eval \
--surface_type $surface \
--raw_data_path $RAW_DATA_ABS \
${RUN_TAG:+--output_suffix $RUN_TAG} \
$EXTRA_ARGS"
                    echo "[$JOB] $JOB_NAME"
                    echo "      $CMD"
                    if [ "$DRY_RUN" = true ]; then continue; fi
                    wait_slot
                    ($CMD > "$MODEL_PATH/calculate_sdf${RUN_TAG:+_$RUN_TAG}.log" 2>&1) &
                    RUNNING_PIDS+=("$!")
                done
            done
        done
    done
done

# Wait for any in-flight jobs
for pid in "${RUNNING_PIDS[@]}"; do wait "$pid" || true; done
echo ""
echo "Done."
