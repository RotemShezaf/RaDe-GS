#!/bin/bash
#
# Generate training patches for all TOSCA shapes from the √3-subdivided
# Gaussian outputs.
#
# Differences from scripts/tosca/patches/generate_tosca_training_patches.sh:
#   - --subdivide is forced on (per-shape resolution becomes
#     <res>_subdivide_<N>, auto-detected on disk)
#   - --config_dir defaults to DataSets/configs/tosca/subdivide
#
# All other options are forwarded.
#
# USAGE:
#   bash scripts/tosca/subdivide/patches/generate_tosca_training_patches_subdivide.sh [options]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT="$SCRIPT_DIR/../../patches/generate_tosca_training_patches.sh"

CONFIG_DIR_OVERRIDE="DataSets/configs/tosca/subdivide"
FORWARD_ARGS=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --config_dir)
            CONFIG_DIR_OVERRIDE="$2"
            shift 2
            ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            echo ""
            echo "------ Parent script options ------"
            bash "$PARENT" --help
            exit 0
            ;;
        *)
            FORWARD_ARGS+=("$1")
            shift
            ;;
    esac
done

exec bash "$PARENT" \
    --subdivide \
    --textures blue \
    --use_decoupled_appearance \
    --config_dir "$CONFIG_DIR_OVERRIDE" \
    "${FORWARD_ARGS[@]}"
