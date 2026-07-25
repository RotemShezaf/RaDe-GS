#!/bin/bash
#
# Train Gaussian Splatting + extract mesh for ALL TOSCA shapes
# (blue_texture, high_res, decoupled_appearance by default).
#
# Wraps train_tosca_all.sh with blue_texture / decoupled_appearance defaults
# and adds mesh extraction.
#
# USAGE:
#   bash scripts/tosca/train_gaussians/train_all_blue.sh [options]
#
# OPTIONS:
#   --shapes LIST        Comma-separated shapes (default: auto-detect all from blue_texture)
#   --max_parallel N     Parallel training jobs — typically 1 per GPU (default: 1)
#   --iterations N       Training iterations (default: 30000)
#   --skip_existing      Skip shapes that already have output/point_cloud/
#   --extract_mesh       Also extract mesh after training (default: on)
#   --no_extract_mesh    Disable mesh extraction
#   --dry_run            Print commands without executing
#   --extra_args ARGS    Extra arguments to pass to train.py
#
# EXAMPLES:
#   # Train all available blue_texture shapes sequentially
#   bash scripts/tosca/train_gaussians/train_all_blue.sh
#
#   # Train specific shapes
#   bash scripts/tosca/train_gaussians/train_all_blue.sh --shapes "cat0,cat1,dog0"
#
#   # Skip already-trained shapes
#   bash scripts/tosca/train_gaussians/train_all_blue.sh --skip_existing
#
#   # Dry run
#   bash scripts/tosca/train_gaussians/train_all_blue.sh --dry_run

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SHAPES=""
ANIMALS=""
MAX_PARALLEL=1
ITERATIONS=30000
SKIP_EXISTING=""
EXTRACT_MESH="--extract_mesh"
DRY_RUN=""
EXTRA_ARGS="--use_decoupled_appearance 3"

while [[ $# -gt 0 ]]; do
    case $1 in
        --shapes)           SHAPES="$2";                     shift 2 ;;
        --animals)          ANIMALS="$2";                    shift 2 ;;
        --max_parallel)     MAX_PARALLEL="$2";               shift 2 ;;
        --iterations)       ITERATIONS="$2";                 shift 2 ;;
        --skip_existing)    SKIP_EXISTING="--skip_existing"; shift   ;;
        --extract_mesh)     EXTRACT_MESH="--extract_mesh";   shift   ;;
        --no_extract_mesh)  EXTRACT_MESH="";                 shift   ;;
        --dry_run)          DRY_RUN="--dry_run";             shift   ;;
        --extra_args)       EXTRA_ARGS="$EXTRA_ARGS $2";     shift 2 ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

CMD="bash $SCRIPT_DIR/train_tosca_all.sh \
    --textures blue \
    --colmap_resolutions high_res \
    --outputs output \
    --iterations $ITERATIONS \
    --max_parallel $MAX_PARALLEL \
    $EXTRACT_MESH $SKIP_EXISTING $DRY_RUN"

if [ -n "$ANIMALS" ]; then
    CMD="$CMD --animals $ANIMALS"
elif [ -n "$SHAPES" ]; then
    CMD="$CMD --shapes $SHAPES"
fi

if [ -n "$EXTRA_ARGS" ]; then
    CMD="$CMD --extra_args \"$EXTRA_ARGS\""
fi

echo "============================================================"
echo "TOSCA Train All (blue_texture, decoupled_appearance)"
echo "============================================================"
echo ""
eval "$CMD"
