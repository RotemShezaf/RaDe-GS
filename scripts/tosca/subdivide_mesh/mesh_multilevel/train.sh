#!/bin/bash
# train.sh — fitting script for the TOSCA mesh-multilevel (87-shape) NO-PE model.
#
# Trains GaussianPatchTransformer with pos_encoding_type: none on the
# tosca_mesh_multilevel_87 ring-3 patches. Ring / save_dir / epochs / batch_size all
# come from the model config; extra CLI overrides are forwarded ("$@").
#
# Run directly on a GPU (e.g. inside an srun shell), or via train_tmux.sh for a
# detached srun+tmux launch.
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
CONFIG="models/configs/subdivide_mesh/combined_tosca_mesh_multilevel_none_ring3.yaml"
python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" "$@"
