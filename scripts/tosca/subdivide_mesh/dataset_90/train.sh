#!/bin/bash
# Train the tosca_mesh90 mesh transformer.
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
python models/train_gaussian_patch_transformer.py --train_config models/configs/subdivide_mesh/combined_tosca_mesh90_ring3.yaml "$@"
