#!/usr/bin/env bash
# Run FMM repair v3 + integrate v2 for ONE sweep directory.
# Usage: bash run_fmm_integrate_one_shape.sh <abs_sweep_path>
set -euo pipefail
SWEEP="$1"
REPO="/home/rotem.shezaf/RaDe-GS"

echo "=== [$(date)] FMM repair: $SWEEP ==="
conda run -n geo_splat python3 \
    "$REPO/scripts/tosca/subdivide/geodesic/compute_fmm_sentinel_repair_v3.py" \
    --base "$SWEEP" \
    --buffer-hops 2 \
    --max-patch-verts 500000 \
    --fmm-timeout 60 \
    --n-workers 1

echo "=== [$(date)] integrate: $SWEEP ==="
conda run -n geo_splat python3 \
    "$REPO/scripts/tosca/subdivide/geodesic/integrate_fmm_repair_v2.py" \
    --base "$SWEEP" \
    --require-num-sources 0

echo "=== [$(date)] DONE: $SWEEP ==="
