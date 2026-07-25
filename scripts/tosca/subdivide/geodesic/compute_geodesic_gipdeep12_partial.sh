#!/bin/bash
# Inner script for gipdeep12: partial continuation + dog0/u17 fresh run
# Shapes: dog0/sweep_u17 (fresh), dog0/sweep_u15 (continue from src 24)
#
# Runs sequentially: u17 first (fresh, longer), then u15 (resume, shorter).
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$PROJECT_ROOT"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate geo_splat

PYTHON=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SCRIPT=GenerateData/compute_gaussian_geodesic_distances_tosca.py
DATA_ROOT=TrainData/TOSCA/processed
BASE=TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture
RES=high_res_subdivide_butterfly_3/light_0
N_JOBS=63
DIST="--max_gauss_mesh_dist_for_source 0.8"

echo "============================================================"
echo "gipdeep12 — partial continuation runs"
echo "  dog0/sweep_u17  : fresh run (64 sources)"
echo "  dog0/sweep_u15  : resume from source 24 (sources 24–63)"
echo "============================================================"

# ── dog0 / sweep_u17 ── fresh full run ──────────────────────────────────────
echo ""
echo "### [1/2] dog0/sweep_u17 — full run (0–63) ###"
$PYTHON $SCRIPT \
    --gaussian_output "$BASE/dog0/$RES/sweep_u17" \
    --shape dog0 \
    --data_root "$DATA_ROOT" \
    --mesh_type gt \
    --embed_gaussians \
    --num_sources 64 \
    --geodesic_method mmp \
    --n_jobs $N_JOBS \
    --seed 42 \
    $DIST

# ── dog0 / sweep_u15 ── resume from source 24 ───────────────────────────────
echo ""
echo "### [2/2] dog0/sweep_u15 — resume (sources 24–63) ###"
$PYTHON $SCRIPT \
    --gaussian_output "$BASE/dog0/$RES/sweep_u15" \
    --shape dog0 \
    --data_root "$DATA_ROOT" \
    --mesh_type gt \
    --embed_gaussians \
    --num_sources 64 \
    --source_start 24 --source_end 64 \
    --geodesic_method mmp \
    --n_jobs $N_JOBS \
    --seed 42 \
    $DIST

echo ""
echo "============================================================"
echo "gipdeep12 partial runs complete."
echo "============================================================"
