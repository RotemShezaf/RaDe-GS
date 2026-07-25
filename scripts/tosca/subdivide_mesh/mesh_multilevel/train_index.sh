#!/bin/bash
# train_index.sh — fitting script for the TOSCA mesh-multilevel (87-shape) INDEX-PE model.
#
# A/B twin of train.sh: identical pipeline, but pos_encoding_type: index (sinusoidal
# sorted-order PE) instead of none. Ring / save_dir / epochs / batch_size come from the
# model config; extra CLI overrides are forwarded ("$@").
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
CONFIG="models/configs/subdivide_mesh/combined_tosca_mesh_multilevel_index_ring3.yaml"
python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" "$@"
