#!/bin/bash
# train_ring3.sh — fitting script for the TOSCA mesh-multilevel-clrf (82-shape) RING-3
# INDEX-PE model. Ring / save_dir / epochs / batch_size come from the model config;
# extra CLI overrides are forwarded ("$@"). Run on a GPU (srun shell) or via
# train_ring3_tmux.sh for a detached srun+tmux launch.
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
CONFIG="models/configs/subdivide_mesh/combined_tosca_mm_clrf_82_index_ring3.yaml"
python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" "$@"
