#!/usr/bin/env bash
# Build the local_geodesic extension in-place (run inside the geo_splat env).
set -euo pipefail
cd "$(dirname "$0")"
python setup.py build_ext --inplace
echo "Built:"; ls -1 local_geodesic*.so
