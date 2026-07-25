#!/bin/bash
# Generate mesh training patches for tosca_mesh90.
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
python DataSets/create_tosca_training_patches.py --config DataSets/configs/tosca/subdivide_mesh/dataset_90/combined_tosca_mesh90.yaml "$@"
