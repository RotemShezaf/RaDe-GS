#!/bin/bash
#
# Master script to run all evaluation scripts sequentially for the
# √3-subdivide TOSCA dataset.
#
# Defaults differ from scripts/tosca/evaluate_scripts/run_all_evaluations.sh:
#   --train_config   = models/configs/tosca/combined_tosca_subdivide_ring3.yaml
#   --dataset_config = DataSets/configs/tosca/subdivide/combined_tosca_all.yaml
#
# All other flags are forwarded.

set -e

NODE="gipdeep7"
GPUS=1
TIME="4:00:00"
CONFIG="/home/rotem.shezaf/RaDe-GS/models/configs/testing.yaml"
GAUSSIAN_DIR=""
MODEL_PATH=""
TRAIN_CONFIG="/home/rotem.shezaf/RaDe-GS/models/configs/tosca/combined_tosca_subdivide_ring3.yaml"
DATASET_CONFIG="/home/rotem.shezaf/RaDe-GS/DataSets/configs/tosca/subdivide/combined_tosca_all.yaml"
SEQUENTIAL=false
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --node)              NODE="$2";            shift 2 ;;
        --gpus)              GPUS="$2";            shift 2 ;;
        --time)              TIME="$2";            shift 2 ;;
        --config)            CONFIG="$2";          shift 2 ;;
        --gaussian_dir)      GAUSSIAN_DIR="$2";    shift 2 ;;
        --model_path)        MODEL_PATH="$2";      shift 2 ;;
        --train_config)      TRAIN_CONFIG="$2";    shift 2 ;;
        --dataset_config)    DATASET_CONFIG="$2";  shift 2 ;;
        --sequential)        SEQUENTIAL=true;      shift   ;;
        --dry_run)           DRY_RUN=true;         shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT_DIR="$SCRIPT_DIR/../../evaluate_scripts"

PARENT_ARGS=(
    --node "$NODE"
    --gpus "$GPUS"
    --time "$TIME"
    --config "$CONFIG"
    --train_config "$TRAIN_CONFIG"
    --dataset_config "$DATASET_CONFIG"
)
[[ -n "$GAUSSIAN_DIR" ]] && PARENT_ARGS+=(--gaussian_dir "$GAUSSIAN_DIR")
[[ -n "$MODEL_PATH" ]] && PARENT_ARGS+=(--model_path "$MODEL_PATH")
$SEQUENTIAL && PARENT_ARGS+=(--sequential)
$DRY_RUN && PARENT_ARGS+=(--dry_run)

echo "============================================================"
echo "Master Evaluation Pipeline – √3-subdivide TOSCA"
echo "============================================================"
echo "  Train config:    $TRAIN_CONFIG"
echo "  Dataset config:  $DATASET_CONFIG"
echo ""

exec bash "$PARENT_DIR/run_all_evaluations.sh" "${PARENT_ARGS[@]}"
