#!/bin/bash
#
# Render synthetic COLMAP datasets for ALL TOSCA shapes with the
# **gorilla8 recipe** (see render_tosca_gorilla8.sh):
#
#   --texture_name ncc_3d           # 3D fBm vertex coloring (no UV degeneracy)
#   --camera_distribution surface_bubble
#   --bubble_standoff_factor 0.0
#   --bubble_fill_fraction 0.9
#   --bubble_smoothing_iters 2
#   --num_views 700
#   --image_width 1024  --image_height 1024
#   --auto_camera_radius  --adjust  --use_decoupled_appearance
#   --butterfly --butterfly_omega 0.4
#   --num_subdivide_steps <from subdivide_steps.txt>
#
# Calls GenerateData/create_synthetic_colmap_dataset_from_mesh_tosca.py
# directly per shape (the legacy render_all_tosca.sh wrapper does not
# forward bubble-camera flags).
#
# Output dirs (per shape):
#   TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/<shape>/high_res_subdivide_butterfly_<k>/decoupled_appearance/
#
# USAGE:
#   bash scripts/tosca/subdivide/render/render_all_ncc3d_subdivide.sh
#   bash scripts/tosca/subdivide/render/render_all_ncc3d_subdivide.sh --shapes "cat0,gorilla8"
#   bash scripts/tosca/subdivide/render/render_all_ncc3d_subdivide.sh --max_parallel 2 --dry_run
#
# OPTIONS:
#   --shapes LIST             Comma-separated shapes (default: all in steps map)
#   --animals LIST            Animal names (e.g. "cat,gorilla")
#   --max_parallel N          Parallel rendering jobs (default: 1)
#   --num_views N             Override default 700
#   --num_subdivide_steps N   Force exactly N steps for ALL shapes
#   --steps_map PATH          Override path to subdivide_steps.txt
#   --butterfly_omega F       Tension parameter ω (default: 0.4)
#   --sqrt3                   Use legacy √3 scheme instead of butterfly
#   --light_id N              Light ID (default: 0; ignored when use_decoupled_appearance)
#   --use_decoupled_appearance Use varying lighting per view group (default: true)
#   --no_decoupled_appearance Disable decoupled appearance (use --light_id instead)
#   --bubble_second_ring     Add a second close-up bubble ring (default: true)
#   --no_bubble_second_ring  Disable the second bubble ring
#   --bubble_second_num_views N        Cameras in the second ring (default: 50)
#   --bubble_second_radius_scale F     Second-ring radius / main radius (default: 0.4)
#   --dry_run                 Print commands without executing
#   --sequential              Force sequential execution

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
DEFAULT_STEPS_MAP="$PROJECT_ROOT/DataSets/configs/tosca/subdivide/subdivide_steps.txt"

cd "$PROJECT_ROOT" || exit 1

USE_BUTTERFLY=true
BUTTERFLY_OMEGA=0.4
STEPS_MAP="$DEFAULT_STEPS_MAP"
FORCE_STEPS=0
SHAPES_FILTER=""
ANIMALS_FILTER=""
NUM_VIEWS=900
LIGHT_ID=0
USE_DECOUPLED_APPEARANCE=false
BUBBLE_SECOND_RING=false
BUBBLE_SECOND_NUM_VIEWS=0
BUBBLE_SECOND_RADIUS_SCALE=0.2
BUBBLE_ROUND_ITERS=0
BUBBLE_ROUND_PROXY_TRIS=100000
BUBBLE_NORMAL_FLOW_ITERS=1
BUBBLE_NORMAL_SMOOTHING_ITERS=1
BUBBLE_NORMAL_SMOOTHING_ALPHA=0.5
MAX_PARALLEL=1
SEQUENTIAL=false
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --butterfly_omega) BUTTERFLY_OMEGA="$2"; shift 2 ;;
        --sqrt3)           USE_BUTTERFLY=false;  shift   ;;
        --steps_map)       STEPS_MAP="$2";       shift 2 ;;
        --num_subdivide_steps) FORCE_STEPS="$2"; shift 2 ;;
        --shapes)          SHAPES_FILTER="$2";   shift 2 ;;
        --animals)         ANIMALS_FILTER="$2";  shift 2 ;;
        --num_views)       NUM_VIEWS="$2";       shift 2 ;;
        --light_id)        LIGHT_ID="$2"; USE_DECOUPLED_APPEARANCE=false; shift 2 ;;
        --use_decoupled_appearance) USE_DECOUPLED_APPEARANCE=true; shift ;;
        --no_decoupled_appearance)  USE_DECOUPLED_APPEARANCE=false; shift ;;
        --bubble_second_ring)        BUBBLE_SECOND_RING=true;  shift ;;
        --no_bubble_second_ring)     BUBBLE_SECOND_RING=false; shift ;;
        --bubble_second_num_views)   BUBBLE_SECOND_NUM_VIEWS="$2"; shift 2 ;;
        --bubble_second_radius_scale) BUBBLE_SECOND_RADIUS_SCALE="$2"; shift 2 ;;
        --bubble_round_iters) BUBBLE_ROUND_ITERS="$2"; shift 2 ;;
        --bubble_round_proxy_tris) BUBBLE_ROUND_PROXY_TRIS="$2"; shift 2 ;;
        --bubble_normal_flow_iters) BUBBLE_NORMAL_FLOW_ITERS="$2"; shift 2 ;;
        --bubble_normal_smoothing_iters) BUBBLE_NORMAL_SMOOTHING_ITERS="$2"; shift 2 ;;
        --bubble_normal_smoothing_alpha) BUBBLE_NORMAL_SMOOTHING_ALPHA="$2"; shift 2 ;;
        --max_parallel)    MAX_PARALLEL="$2";    shift 2 ;;
        --sequential)      SEQUENTIAL=true;      shift   ;;
        --dry_run)         DRY_RUN=true;         shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [ ! -f "$STEPS_MAP" ]; then
    echo "Error: steps map not found: $STEPS_MAP" >&2
    exit 1
fi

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

if [ ${#SHAPE_LIST[@]} -eq 0 ]; then
    echo "Error: no shapes selected." >&2
    exit 1
fi

SCHEME_FLAGS=()
if [ "$USE_BUTTERFLY" = true ]; then
    SCHEME_FLAGS+=(--butterfly --butterfly_omega "$BUTTERFLY_OMEGA")
fi

echo "============================================================"
echo "TOSCA Render All (subdivide, ncc_3d_texture, surface_bubble cameras)"
echo "  scheme:           $([ "$USE_BUTTERFLY" = true ] && echo "butterfly omega=$BUTTERFLY_OMEGA" || echo "sqrt3")"
echo "  num_views:        $NUM_VIEWS"
if [ "$USE_DECOUPLED_APPEARANCE" = true ]; then
    echo "  appearance:       decoupled (varies per view group)"
else
    echo "  light_id:         $LIGHT_ID"
fi
if [ "$BUBBLE_SECOND_RING" = true ]; then
    echo "  second bubble:    ON (n=$BUBBLE_SECOND_NUM_VIEWS, step=${BUBBLE_SECOND_RADIUS_SCALE}*R, round_iters=$BUBBLE_ROUND_ITERS, proxy_tris=$BUBBLE_ROUND_PROXY_TRIS, normal_flow_iters=$BUBBLE_NORMAL_FLOW_ITERS, normal_smoothing_iters=$BUBBLE_NORMAL_SMOOTHING_ITERS, normal_smoothing_alpha=$BUBBLE_NORMAL_SMOOTHING_ALPHA)"
else
    echo "  second bubble:    OFF"
fi
echo "  max_parallel:     $MAX_PARALLEL  (sequential=$SEQUENTIAL)"
echo "  steps map:        $STEPS_MAP"
echo "  shapes (${#SHAPE_LIST[@]}):       ${SHAPE_LIST[*]}"
echo "============================================================"

PIDS=()
FAILED=()
TOTAL=${#SHAPE_LIST[@]}
JOB=0

for shape in "${SHAPE_LIST[@]}"; do
    JOB=$((JOB + 1))
    if [ "$FORCE_STEPS" -gt 0 ] 2>/dev/null; then
        steps="$FORCE_STEPS"
    else
        steps="${SHAPE_STEPS[$shape]:-}"
        if [ -z "$steps" ]; then
            echo "[skip] $shape: not in steps map" >&2
            continue
        fi
    fi

    CMD=(python3 GenerateData/create_synthetic_colmap_dataset_from_mesh_tosca.py
        --shape "$shape"
        --colmap_resolution high_res
        --image_mesh_resolution high_res
        --num_views "$NUM_VIEWS"
        --image_width 1024
        --image_height 1024
        --auto_camera_radius
        --texture_name ncc_3d
        --adjust
        --camera_distribution surface_bubble
        --bubble_standoff_factor 0.0
        --bubble_fill_fraction 1.2
        --bubble_smoothing_iters 4
        #--bubble_second_ring --bubble_second_num_views "$BUBBLE_SECOND_NUM_VIEWS" --bubble_second_radius_scale "$BUBBLE_SECOND_RADIUS_SCALE" --bubble_round_iters "$BUBBLE_ROUND_ITERS" --bubble_round_proxy_tris "$BUBBLE_ROUND_PROXY_TRIS" --bubble_normal_flow_iters "$BUBBLE_NORMAL_FLOW_ITERS" --bubble_normal_smoothing_iters "$BUBBLE_NORMAL_SMOOTHING_ITERS" --bubble_normal_smoothing_alpha "$BUBBLE_NORMAL_SMOOTHING_ALPHA"
        --num_subdivide_steps "$steps"
        "${SCHEME_FLAGS[@]}")

    if [ "$USE_DECOUPLED_APPEARANCE" = true ]; then
        CMD+=(--use_decoupled_appearance)
    else
        CMD+=(--light_id "$LIGHT_ID")
    fi

    if [ "$BUBBLE_SECOND_RING" = true ]; then
        CMD+=(--bubble_second_ring
              --bubble_second_num_views "$BUBBLE_SECOND_NUM_VIEWS"
              --bubble_second_radius_scale "$BUBBLE_SECOND_RADIUS_SCALE"
              --bubble_round_iters "$BUBBLE_ROUND_ITERS"
              --bubble_round_proxy_tris "$BUBBLE_ROUND_PROXY_TRIS"
              --bubble_normal_flow_iters "$BUBBLE_NORMAL_FLOW_ITERS"
              --bubble_normal_smoothing_iters "$BUBBLE_NORMAL_SMOOTHING_ITERS"
              --bubble_normal_smoothing_alpha "$BUBBLE_NORMAL_SMOOTHING_ALPHA")
    fi

    echo ""
    echo "[$JOB/$TOTAL] >>> $shape  (steps = $steps)"
    if [ "$DRY_RUN" = true ]; then
        echo "  [DRY RUN] ${CMD[*]}"
        continue
    fi

    if [ "$SEQUENTIAL" = true ] || [ "$MAX_PARALLEL" -le 1 ]; then
        if ! "${CMD[@]}"; then
            echo "  Failed: $shape"
            FAILED+=("$shape")
        else
            echo "  Success: $shape"
        fi
    else
        sleep 15
        "${CMD[@]}" &
        PIDS+=($!)
        if [ ${#PIDS[@]} -ge "$MAX_PARALLEL" ]; then
            wait -n || true
            NEW_PIDS=()
            for p in "${PIDS[@]}"; do
                if kill -0 "$p" 2>/dev/null; then NEW_PIDS+=("$p"); fi
            done
            PIDS=("${NEW_PIDS[@]}")
        fi
    fi
done

for p in "${PIDS[@]}"; do
    wait "$p" || FAILED+=("pid $p")
done

echo ""
echo "============================================================"
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "All ${TOTAL} renders complete."
else
    echo "Completed with failures: ${FAILED[*]}"
    exit 1
fi
