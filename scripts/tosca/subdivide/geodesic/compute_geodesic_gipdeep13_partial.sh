#!/bin/bash
# Inner script for gipdeep13: partial continuations for cat0/u16, cat2/u20,
# centaur5/u14, centaur5/u19, gorilla8/u27.
#
# Each shape resumes from the source index where the previous run stopped.
# The new partial files are written to gt_partial/ and auto-merged at the end.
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
echo "gipdeep13 — partial continuation runs"
echo "  cat0/sweep_u16      : resume sources 58–63 (6 more)"
echo "  cat2/sweep_u20      : resume sources 55–63 (9 more)"
echo "  centaur5/sweep_u14  : resume sources 55–63 (9 more)"
echo "  centaur5/sweep_u19  : resume sources 58–63 (6 more)"
echo "  gorilla8/sweep_u27  : resume sources 37–63 (27 more)"
echo "============================================================"

# ── cat0 / sweep_u16 ── resume from source 58 ───────────────────────────────
echo ""
echo "### [1/5] cat0/sweep_u16 — resume (sources 58–63) ###"
$PYTHON $SCRIPT \
    --gaussian_output "$BASE/cat0/$RES/sweep_u16" \
    --shape cat0 \
    --data_root "$DATA_ROOT" \
    --mesh_type gt \
    --embed_gaussians \
    --num_sources 64 \
    --source_start 58 --source_end 64 \
    --geodesic_method mmp \
    --n_jobs $N_JOBS \
    --seed 42 \
    $DIST

# ── cat2 / sweep_u20 ── resume from source 55 ───────────────────────────────
echo ""
echo "### [2/5] cat2/sweep_u20 — resume (sources 55–63) ###"
$PYTHON $SCRIPT \
    --gaussian_output "$BASE/cat2/$RES/sweep_u20" \
    --shape cat2 \
    --data_root "$DATA_ROOT" \
    --mesh_type gt \
    --embed_gaussians \
    --num_sources 64 \
    --source_start 55 --source_end 64 \
    --geodesic_method mmp \
    --n_jobs $N_JOBS \
    --seed 42 \
    $DIST

# ── centaur5 / sweep_u14 ── resume from source 55 ───────────────────────────
echo ""
echo "### [3/5] centaur5/sweep_u14 — resume (sources 55–63) ###"
$PYTHON $SCRIPT \
    --gaussian_output "$BASE/centaur5/$RES/sweep_u14" \
    --shape centaur5 \
    --data_root "$DATA_ROOT" \
    --mesh_type gt \
    --embed_gaussians \
    --num_sources 64 \
    --source_start 55 --source_end 64 \
    --geodesic_method mmp \
    --n_jobs $N_JOBS \
    --seed 42 \
    $DIST

# ── centaur5 / sweep_u19 ── resume from source 58 ───────────────────────────
echo ""
echo "### [4/5] centaur5/sweep_u19 — resume (sources 58–63) ###"
$PYTHON $SCRIPT \
    --gaussian_output "$BASE/centaur5/$RES/sweep_u19" \
    --shape centaur5 \
    --data_root "$DATA_ROOT" \
    --mesh_type gt \
    --embed_gaussians \
    --num_sources 64 \
    --source_start 58 --source_end 64 \
    --geodesic_method mmp \
    --n_jobs $N_JOBS \
    --seed 42 \
    $DIST

# ── gorilla8 / sweep_u27 ── resume from source 37 ───────────────────────────
echo ""
echo "### [5/5] gorilla8/sweep_u27 — resume (sources 37–63) ###"
$PYTHON $SCRIPT \
    --gaussian_output "$BASE/gorilla8/$RES/sweep_u27" \
    --shape gorilla8 \
    --data_root "$DATA_ROOT" \
    --mesh_type gt \
    --embed_gaussians \
    --num_sources 64 \
    --source_start 37 --source_end 64 \
    --geodesic_method mmp \
    --n_jobs $N_JOBS \
    --seed 42 \
    $DIST

echo ""
echo "============================================================"
echo "gipdeep13 partial runs complete."
echo "============================================================"
