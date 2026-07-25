#!/bin/bash
#
# Train Gaussian Splatting for a single TOSCA shape and extract mesh.
#
# USAGE:
#   bash scripts/tosca/train_gaussians/train_and_extract_mesh.sh <shape> [options]
#
# ARGUMENTS:
#   shape              TOSCA shape name (e.g., cat0, dog0, horse5)
#
# OPTIONS:
#   --texture NAME     Texture name (default: blue)
#   --resolution RES   COLMAP resolution (default: high_res)
#   --appearance NAME  Appearance mode: decoupled_appearance | light_N (default: decoupled_appearance)
#   --iterations N     Training iterations (default: 30000)
#   --output NAME      Output folder name (default: output)
#   --skip_train       Skip training, only extract mesh
#   --skip_mesh        Skip mesh extraction
#   --dry_run          Print commands without executing
#
# EXAMPLES:
#   bash scripts/tosca/train_gaussians/train_and_extract_mesh.sh cat0
#   bash scripts/tosca/train_gaussians/train_and_extract_mesh.sh dog3 --texture colors --iterations 15000
#   bash scripts/tosca/train_gaussians/train_and_extract_mesh.sh cat0 --skip_train  # mesh only

set -e

# ============================================================================
# Defaults
# ============================================================================
TEXTURE="blue"
RESOLUTION="high_res"
APPEARANCE="decoupled_appearance"
ITERATIONS=30000
OUTPUT_NAME="output"
SKIP_TRAIN=false
SKIP_MESH=false
DRY_RUN=false
SYNTH_DATA_BASE="TrainData/TOSCA/SyntheticColmapData"

# ============================================================================
# Parse arguments
# ============================================================================
if [ $# -lt 1 ]; then
    echo "Usage: $0 <shape> [options]"
    echo "  e.g.: $0 cat0"
    echo "  Use --help for all options."
    exit 1
fi

SHAPE="$1"; shift

while [[ $# -gt 0 ]]; do
    case $1 in
        --texture)      TEXTURE="$2";      shift 2 ;;
        --resolution)   RESOLUTION="$2";   shift 2 ;;
        --appearance)   APPEARANCE="$2";   shift 2 ;;
        --iterations)   ITERATIONS="$2";   shift 2 ;;
        --output)       OUTPUT_NAME="$2";  shift 2 ;;
        --skip_train)   SKIP_TRAIN=true;   shift   ;;
        --skip_mesh)    SKIP_MESH=true;    shift   ;;
        --dry_run)      DRY_RUN=true;      shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ============================================================================
# Resolve paths
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$SCRIPT_DIR"

DATASET_DIR="$SYNTH_DATA_BASE/${TEXTURE}_texture/$SHAPE/$RESOLUTION/$APPEARANCE"
MODEL_DIR="$DATASET_DIR/$OUTPUT_NAME"

TRAIN_EXTRA=""
if [ "$APPEARANCE" = "decoupled_appearance" ]; then
    TRAIN_EXTRA="--use_decoupled_appearance 3"
fi

echo "=========================================="
echo "TOSCA Train + Mesh Extract"
echo "=========================================="
echo "  Shape:        $SHAPE"
echo "  Texture:      $TEXTURE"
echo "  Resolution:   $RESOLUTION"
echo "  Appearance:   $APPEARANCE"
echo "  Iterations:   $ITERATIONS"
echo "  Dataset:      $DATASET_DIR"
echo "  Model:        $MODEL_DIR"
echo "  Skip train:   $SKIP_TRAIN"
echo "  Skip mesh:    $SKIP_MESH"
echo ""

if [ ! -d "$DATASET_DIR" ]; then
    echo "Error: Dataset not found: $DATASET_DIR"
    echo "       Run rendering first: bash scripts/tosca/render_all_tosca.sh --shapes $SHAPE --textures $TEXTURE"
    exit 1
fi

# ============================================================================
# Training
# ============================================================================
if [ "$SKIP_TRAIN" = false ]; then
    echo "=========================================="
    echo "Training Gaussian Splatting Model"
    echo "=========================================="

    CMD="python train.py -s $DATASET_DIR -m $MODEL_DIR --eval --iterations $ITERATIONS $TRAIN_EXTRA"
    echo "  $CMD"

    if [ "$DRY_RUN" = false ]; then
        eval "$CMD"
        echo ""
        echo "Training complete."
    else
        echo "  [DRY RUN]"
    fi
    echo ""
fi

# ============================================================================
# Mesh extraction
# ============================================================================
if [ "$SKIP_MESH" = false ]; then
    echo "=========================================="
    echo "Extracting Mesh with Tetrahedra"
    echo "=========================================="

    CMD="python mesh_extract_tetrahedra.py -s $DATASET_DIR -m $MODEL_DIR --eval"
    echo "  $CMD"

    if [ "$DRY_RUN" = false ]; then
        eval "$CMD"
        echo ""
        echo "Mesh extraction complete."
    else
        echo "  [DRY RUN]"
    fi
    echo ""
fi

echo "=========================================="
echo "Pipeline completed!"
echo "Results: $MODEL_DIR"
echo "=========================================="
