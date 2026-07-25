#!/bin/bash
# ============================================================================
# Evaluate geodesic distance propagation on TOSCA test shapes (√3-subdivide).
#
# Test set is restricted to high-res available shapes — last available pose
# per animal:
#   cat2, centaur5, david0, dog0, gorilla8, horse10, michael16, victoria2, wolf0
#
# For each shape, the resolution string is auto-resolved from disk to the
# actual '<resolution>_subdivide_<N>' directory present under
#   TrainData/TOSCA/SyntheticColmapData/blue_texture/<shape>/
#
# USAGE:
#   bash scripts/tosca/subdivide/evaluate/evaluate_geodesic_all_subdivide.sh \
#       --model_path checkpoints/combined_tosca_subdivide_ring3/best_model.pth
#
# All other options match scripts/tosca/evaluate/evaluate_geodesic_all.sh.
# ============================================================================
set -e

# --- Test set (high-res available shapes, last pose per animal) ---
ALL_TEST_SHAPES="cat2 centaur5 david0 dog0 gorilla8 horse10 michael16 victoria2 wolf0"

# --- Defaults ---
MODEL_PATH=""
SHAPES=""
TEXTURE="blue_texture"
RESOLUTION="high_res"   # base resolution; '_subdivide_<N>' is auto-appended per shape
APPEARANCE="decoupled_appearance"
NUM_SOURCES=5
SEED=42
N_NEIGHBORS=16
RING=2
BATCH_SIZE=32
DEVICE="cuda"
USE_MAHALANOBIS=""
NO_PLY=""
OUTPUT_BASE="geodesic_eval_results/tosca_subdivide"
ITERATION=""
EXTRA_ARGS=""
DRY_RUN=false
SKIP_EXISTING=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model_path)       MODEL_PATH="$2"; shift 2 ;;
        --shapes)           SHAPES="$2"; shift 2 ;;
        --texture)          TEXTURE="$2"; shift 2 ;;
        --resolution)       RESOLUTION="$2"; shift 2 ;;
        --appearance)       APPEARANCE="$2"; shift 2 ;;
        --num_sources)      NUM_SOURCES="$2"; shift 2 ;;
        --seed)             SEED="$2"; shift 2 ;;
        --n_neighbors)      N_NEIGHBORS="$2"; shift 2 ;;
        --ring)             RING="$2"; shift 2 ;;
        --batch_size)       BATCH_SIZE="$2"; shift 2 ;;
        --device)           DEVICE="$2"; shift 2 ;;
        --no_mahalanobis)   USE_MAHALANOBIS="--no_mahalanobis"; shift ;;
        --no_ply)           NO_PLY="--no_ply"; shift ;;
        --output_base)      OUTPUT_BASE="$2"; shift 2 ;;
        --iteration)        ITERATION="$2"; shift 2 ;;
        --extra)            EXTRA_ARGS="$2"; shift 2 ;;
        --dry_run)          DRY_RUN=true; shift ;;
        --skip_existing)    SKIP_EXISTING=true; shift ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [[ -z "$MODEL_PATH" ]]; then
    echo "ERROR: --model_path is required" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
SINGLE_SCRIPT="$PROJECT_ROOT/scripts/tosca/evaluate/evaluate_geodesic_single.sh"
SYNTH_BASE="$PROJECT_ROOT/TrainData/TOSCA/SyntheticColmapData/$TEXTURE"
cd "$PROJECT_ROOT"

if [[ -n "$SHAPES" ]]; then
    SHAPE_LIST=$(echo "$SHAPES" | tr ',' ' ')
else
    SHAPE_LIST="$ALL_TEST_SHAPES"
fi

TOTAL=$(echo $SHAPE_LIST | wc -w)
echo "=========================================="
echo "TOSCA Geodesic Evaluation (√3-subdivide)"
echo "=========================================="
echo "Model:       $MODEL_PATH"
echo "Shapes:      $SHAPE_LIST"
echo "Total:       $TOTAL shapes"
echo "Output base: $OUTPUT_BASE"
echo "Ring:        $RING"
echo "Device:      $DEVICE"
echo "=========================================="

PASS=0; FAIL=0; SKIP=0; SUMMARY=""

for SHAPE in $SHAPE_LIST; do
    SHAPE_OUTPUT_DIR="${OUTPUT_BASE}/${SHAPE}"

    # Resolve subdivided resolution name on disk
    sub_dir=$(ls -d "$SYNTH_BASE/$SHAPE/${RESOLUTION}_subdivide_"* 2>/dev/null | head -n 1)
    if [[ -z "$sub_dir" ]]; then
        echo "[SKIP] ${SHAPE} - no ${RESOLUTION}_subdivide_<N>/ dir under $SYNTH_BASE/$SHAPE"
        SKIP=$((SKIP + 1))
        continue
    fi
    EFFECTIVE_RESOLUTION=$(basename "$sub_dir")

    if $SKIP_EXISTING && [[ -d "$SHAPE_OUTPUT_DIR" ]] && \
       [[ -f "$SHAPE_OUTPUT_DIR/evaluation_results.npz" || -f "$SHAPE_OUTPUT_DIR/propagation_results.npz" ]]; then
        echo "[SKIP] ${SHAPE} - results already exist in ${SHAPE_OUTPUT_DIR}"
        SKIP=$((SKIP + 1))
        continue
    fi

    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "Evaluating: ${SHAPE} ($((PASS + FAIL + SKIP + 1))/${TOTAL})"
    echo "  Resolution: $EFFECTIVE_RESOLUTION"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    SINGLE_ARGS="--model_path $MODEL_PATH --shape $SHAPE"
    SINGLE_ARGS="$SINGLE_ARGS --texture $TEXTURE --resolution $EFFECTIVE_RESOLUTION --appearance $APPEARANCE"
    SINGLE_ARGS="$SINGLE_ARGS --num_sources $NUM_SOURCES --seed $SEED"
    SINGLE_ARGS="$SINGLE_ARGS --n_neighbors $N_NEIGHBORS --ring $RING --batch_size $BATCH_SIZE"
    SINGLE_ARGS="$SINGLE_ARGS --device $DEVICE --output_dir $SHAPE_OUTPUT_DIR"
    [[ -n "$USE_MAHALANOBIS" ]] && SINGLE_ARGS="$SINGLE_ARGS $USE_MAHALANOBIS"
    [[ -n "$NO_PLY" ]] && SINGLE_ARGS="$SINGLE_ARGS $NO_PLY"
    [[ -n "$ITERATION" ]] && SINGLE_ARGS="$SINGLE_ARGS --iteration $ITERATION"
    [[ -n "$EXTRA_ARGS" ]] && SINGLE_ARGS="$SINGLE_ARGS --extra \"$EXTRA_ARGS\""

    if $DRY_RUN; then
        echo "[DRY RUN] bash $SINGLE_SCRIPT $SINGLE_ARGS"
        PASS=$((PASS + 1))
        continue
    fi

    if eval "bash $SINGLE_SCRIPT $SINGLE_ARGS"; then
        PASS=$((PASS + 1))
        SUMMARY="${SUMMARY}\n  ✓ ${SHAPE}"
    else
        FAIL=$((FAIL + 1))
        SUMMARY="${SUMMARY}\n  ✗ ${SHAPE} (FAILED)"
        echo "WARNING: Evaluation failed for ${SHAPE}, continuing..."
    fi
done

echo ""
echo "=========================================="
echo "Evaluation Summary (√3-subdivide)"
echo "=========================================="
echo "Total:   ${TOTAL} shapes"
echo "Passed:  ${PASS}"
echo "Failed:  ${FAIL}"
echo "Skipped: ${SKIP}"
echo -e "Results:${SUMMARY}"
echo "Results saved to: ${OUTPUT_BASE}/"
