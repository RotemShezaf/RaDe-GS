#!/usr/bin/env bash
# Phase 6 — End-to-end comparison of search modes × side overrides.
#
# For each (search_mode, side_override) cell the script:
#   1. Runs calculate_sdf.py with the chosen mode → centers_sdf_<tag>.ply
#   2. Runs test_sdf_accuracy.py against GT      → sdf_accuracy_<tag>.json
#
# Then an aggregator (run_phase6_aggregate.py) collates the JSONs into a
# single Markdown / CSV summary.
#
# Runtime: GPU-only (`geo_splat` env, set CUDA_VISIBLE_DEVICES if needed).
#
# Usage:
#   bash run_phase6_endtoend.sh <source>  <model>  [poly|tosca]  [mesh_path?]
#
# Example (polynomial scene):
#   bash run_phase6_endtoend.sh \
#       TrainData/Polynomial/HyperbolicParaboloid/level_02/light_0 \
#       TrainData/Polynomial/HyperbolicParaboloid/level_02/light_0/output \
#       poly
#
# Example (TOSCA cat0):
#   bash run_phase6_endtoend.sh \
#       TrainData/TOSCA/processed/cat0  \
#       TrainData/TOSCA/processed/cat0/output \
#       tosca \
#       TrainData/TOSCA/matlab/high_res_off_files/cat0.off
set -euo pipefail

PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SRC="${1:?source dir}"
MODEL="${2:?model dir}"
KIND="${3:?poly|tosca}"
MESH_PATH="${4:-}"

# GPU sanity check
"$PY" - <<'EOF'
import torch, sys
if not torch.cuda.is_available():
    print("ERROR: no GPU visible; aborting Phase 6.", file=sys.stderr); sys.exit(1)
print("GPU:", torch.cuda.get_device_name(0))
EOF

# GT args for test_sdf_accuracy
case "$KIND" in
  poly)
    SURFACE_ARG="--surface_type HyperbolicParaboloid"
    GT_TEST="--surface_type HyperbolicParaboloid"
    TAU="0.6"
    ;;
  tosca)
    if [ -z "$MESH_PATH" ]; then
      echo "tosca mode requires <mesh_path>"; exit 1
    fi
    SURFACE_ARG="--mesh_path $MESH_PATH"
    GT_TEST="--mesh_path $MESH_PATH"
    TAU="0.5"
    ;;
  *)
    echo "Unknown kind: $KIND (expected poly|tosca)"; exit 1;;
esac

modes=("alpha" "derivative" "laplacian")
sides=("above" "all_cameras")

for mode in "${modes[@]}"; do
  for side in "${sides[@]}"; do
    # 'above' is meaningful only for surface scenes; skip alpha+all_cameras
    # which is degenerate (alpha mode requires a one-sided surface).
    if [[ "$mode" == "alpha" && "$side" == "all_cameras" ]]; then
      echo "[skip] $mode + $side (degenerate)"; continue
    fi
    if [[ "$KIND" == "tosca" && "$side" == "above" ]]; then
      echo "[skip] $mode + $side (TOSCA has no above/below)"; continue
    fi
    tag="${mode}_${side}"
    echo "=========================================="
    echo "RUN: search_mode=$mode  side_override=$side  tag=$tag"
    echo "=========================================="
    "$PY" calculate_sdf.py \
        -s "$SRC" -m "$MODEL" --iteration -1 \
        $SURFACE_ARG \
        --tau "$TAU" \
        --side_override "$side" \
        --search_mode "$mode" \
        --output_suffix "$tag" \
      | tee "calculate_sdf_${tag}.log"

    "$PY" test_sdf_accuracy.py -m "$MODEL" --iteration -1 \
        $GT_TEST \
        --ply_name "centers_sdf_${tag}.ply" \
        --json_name "sdf_accuracy_${tag}.json" \
      | tee "test_sdf_accuracy_${tag}.log"
  done
done

echo
echo "All combos done. Aggregating..."
"$PY" run_phase6_aggregate.py -m "$MODEL" --iteration -1
