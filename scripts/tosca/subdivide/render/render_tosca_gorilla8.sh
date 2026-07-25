#!/bin/bash

# Script to render the TOSCA gorilla8 shape into a synthetic COLMAP dataset.
# Mirrors render_tosca_cat0.sh and forwards extra CLI arguments to the
# Python renderer:
#
#   bash scripts/tosca/subdivide/render/render_tosca_gorilla8.sh
#   bash scripts/tosca/subdivide/render/render_tosca_gorilla8.sh --bubble_standoff_factor 0.20
#
# Gorilla8 has chronic completeness issues (`gt_to_recon_completeness.p99`
# ~10-13 in every benchmarked sweep) caused by curled-pose cavities and
# grazing-angle limbs that a spherical orbit barely sees. We therefore use
# --camera_distribution surface_bubble: every camera sits at a constant
# standoff above a Taubin-smoothed copy of the mesh and looks back at the
# original surface, so cavities (between arm and torso, between fingers,
# etc.) get the same coverage as convex limbs and adjacent IMAGE_IDs share
# small NCC-friendly baselines. See the module docstring of
# create_synthetic_colmap_dataset_from_mesh_tosca.py for details.

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

cd "$PROJECT_ROOT" || exit 1

echo "Running from project root: $PROJECT_ROOT"
echo "Rendering TOSCA shape: gorilla8..."

USE_BUTTERFLY=true
BUTTERFLY_OMEGA=0.4

EXTRA_FLAGS=()
if [ "$USE_BUTTERFLY" = true ]; then
    EXTRA_FLAGS+=(--butterfly --butterfly_omega "$BUTTERFLY_OMEGA")
fi

python3 GenerateData/create_synthetic_colmap_dataset_from_mesh_tosca.py \
    --shape gorilla8 \
    --colmap_resolution high_res \
    --image_mesh_resolution high_res \
    --num_views 800 \
    --image_width 1024 \
    --image_height 1024 \
    --auto_camera_radius \
    --texture_name ncc_3d \
    --adjust \
    --light_id 0 \
    --camera_distribution surface_bubble \
    --bubble_standoff_factor 0.0 \
    --bubble_fill_fraction  1.0 \
    --bubble_smoothing_iters 2  \
    --num_subdivide_steps 3 \
    "${EXTRA_FLAGS[@]}" \
    "$@"

echo "gorilla8 rendering complete!"
