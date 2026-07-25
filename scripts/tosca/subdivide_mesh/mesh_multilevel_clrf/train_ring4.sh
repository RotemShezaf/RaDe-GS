#!/bin/bash
# train_ring4.sh — fitting script for the TOSCA mesh-multilevel-clrf (82-shape) RING-4
# INDEX-PE model. A/B twin of train_ring3.sh — identical pipeline, ring 4 instead of 3.
# Ring / save_dir / epochs / batch_size come from the model config; extra CLI overrides
# are forwarded ("$@").
set -eo pipefail
cd "$(git rev-parse --show-toplevel)"
CONFIG="models/configs/subdivide_mesh/combined_tosca_mm_clrf_82_index_ring4.yaml"
python models/train_gaussian_patch_transformer.py --train_config "$CONFIG" "$@"
