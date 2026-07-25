#!/bin/bash
# Run SDF correlation analysis for all 3 polynomial surfaces
set -e
cd /home/rotem.shezaf/RaDe-GS
source /home/rotem.shezaf/miniconda3/etc/profile.d/conda.sh
conda activate geo_splat

for surface in Paraboloid HyperbolicParaboloid Saddle; do
    echo "============================================================"
    echo "Correlation: $surface"
    echo "============================================================"
    python analyze_sdf_correlation.py --surface "$surface" --levels 02,03,04 --lights 0,1,2,3,4
done
