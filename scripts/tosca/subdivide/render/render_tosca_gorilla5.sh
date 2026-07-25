#!/bin/bash

# Script to render the TOSCA gorilla5 shape into a synthetic COLMAP dataset.
# Mirrors render_tosca_gorilla8.sh: 3D fBm vertex colour ("ncc_3d") +
# surface-bubble cameras + 3-step butterfly subdivision. See
# render_tosca_gorilla8.sh for the rationale behind these flags.
#
#   bash scripts/tosca/subdivide/render/render_tosca_gorilla5.sh
#   bash scripts/tosca/subdivide/render/render_tosca_gorilla5.sh --bubble_standoff_factor 0.20

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

cd "$PROJECT_ROOT" || exit 1

echo "Running from project root: $PROJECT_ROOT"
echo "Rendering TOSCA shape: gorilla5..."

USE_BUTTERFLY=true
BUTTERFLY_OMEGA=0.4

EXTRA_FLAGS=()
if [ "$USE_BUTTERFLY" = true ]; then
    EXTRA_FLAGS+=(--butterfly --butterfly_omega "$BUTTERFLY_OMEGA")
fi

python3 GenerateData/create_synthetic_colmap_dataset_from_mesh_tosca.py \
    --shape gorilla5 \
    --colmap_resolution high_res \
    --image_mesh_resolution high_res \
    --num_views 700 \
    --image_width 1024 \
    --image_height 1024 \
    --auto_camera_radius \
    --texture_name ncc_3d \
    --adjust \
    --use_decoupled_appearance \
    --camera_distribution surface_bubble \
    --bubble_standoff_factor 0.0 \
    --bubble_fill_fraction 0.9 \
    --bubble_smoothing_iters 2 \
    --bubble_second_ring \
    --bubble_second_num_views 50 \
    --bubble_second_radius_scale 0.4 \
    --num_subdivide_steps 3 \
    "${EXTRA_FLAGS[@]}" \
    "$@"

echo "gorilla5 rendering complete!"
