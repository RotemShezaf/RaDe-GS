#!/usr/bin/env python3
"""Analyze per-point mean_nn distances for outlier points in the multi-source
Paraboloid evaluation.

Loads the same Gaussian data and dataset config used during evaluation,
computes ring-3 neighborhoods with adaptive kNN, and reports the per-patch
normalization factor (mean of per_point_nn_distances[ring3_nbrs]) for each
outlier point vs the global distribution.
"""

import sys, os
import numpy as np
import pandas as pd

# Ensure project root is on path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from geodesic_propagation.input_builder import GaussianInputBuilder
from plyfile import PlyData

# ── Paths ──────────────────────────────────────────────────────────────
PLY_PATH = os.path.join(
    PROJECT_ROOT,
    "TrainData/Polynomial/SyntheticColmapData/blue_texture/Paraboloid/"
    "level_04/light_4/output/point_cloud/iteration_30000/point_cloud.ply",
)
CSV_PATH = os.path.join(
    PROJECT_ROOT,
    "geodesic_propagation/eval_output/combined_polynomial_ring3/"
    "blue_texture/Paraboloid/level_04/light_4/model_vs_gt.csv",
)
DATASET_CONFIG = os.path.join(
    PROJECT_ROOT,
    "DataSets/configs/polynomial/combined_polynomial_all.yaml",
)

# ── Load Gaussian data ────────────────────────────────────────────────
print("Loading Gaussian PLY …")
ply = PlyData.read(PLY_PATH)
vertex = ply['vertex']
positions = np.stack([vertex['x'], vertex['y'], vertex['z']], axis=-1).astype(np.float32)
scales = np.stack([vertex[f'scale_{i}'] for i in range(3)], axis=-1).astype(np.float32)
rotations = np.stack([vertex[f'rot_{i}'] for i in range(4)], axis=-1).astype(np.float32)
opacities = vertex['opacity'].astype(np.float32)
N = len(positions)
print(f"  {N} Gaussians loaded")

# ── Build GaussianInputBuilder (computes ring-3 neighborhoods + per_point_nn) ─
print("Building GaussianInputBuilder (adaptive kNN + ring-3) …")
builder = GaussianInputBuilder(
    positions=positions,
    dataset_config=DATASET_CONFIG,
    ring=3,
    scales=scales,
    rotations=rotations,
    opacities=opacities,
    device='cpu',
)

per_point_nn = builder.per_point_nn_distances  # (N,)
ring_neighbors = builder.ring_neighbors        # dict: idx -> np.array of neighbor indices
global_mean_nn = builder.normalization_factor   # float

print(f"  Global mean_nn_dist = {global_mean_nn:.8f}")
print(f"  per_point_nn shape  = {per_point_nn.shape}")
print(f"  per_point_nn stats: min={per_point_nn.min():.6f}, "
      f"max={per_point_nn.max():.6f}, mean={per_point_nn.mean():.6f}, "
      f"std={per_point_nn.std():.6f}, median={np.median(per_point_nn):.6f}")

# ── Compute per-patch mean_nn for every point ─────────────────────────
print("\nComputing per-patch mean_nn for all points …")
patch_mean_nn = np.zeros(N, dtype=np.float64)
patch_std_nn  = np.zeros(N, dtype=np.float64)
n_ring_nbrs   = np.zeros(N, dtype=np.int32)

for i in range(N):
    nbrs = ring_neighbors.get(i, np.array([], dtype=np.int64))
    n_ring_nbrs[i] = len(nbrs)
    if len(nbrs) > 0:
        nn_vals = per_point_nn[nbrs]
        patch_mean_nn[i] = nn_vals.mean()
        patch_std_nn[i]  = nn_vals.std()
    else:
        patch_mean_nn[i] = global_mean_nn
        patch_std_nn[i]  = 0.0

print(f"  patch_mean_nn stats: min={patch_mean_nn.min():.6f}, "
      f"max={patch_mean_nn.max():.6f}, mean={patch_mean_nn.mean():.6f}, "
      f"std={patch_mean_nn.std():.6f}")

# Ratio: how far each patch's normalization is from the global
ratio_to_global = patch_mean_nn / global_mean_nn

# ── Load CSV and merge ────────────────────────────────────────────────
print(f"\nLoading CSV: {CSV_PATH}")
df = pd.read_csv(CSV_PATH)
print(f"  {len(df)} rows")

# Add per-patch mean_nn info
df['patch_mean_nn'] = patch_mean_nn[df['point_idx'].values]
df['patch_std_nn']  = patch_std_nn[df['point_idx'].values]
df['point_nn_dist'] = per_point_nn[df['point_idx'].values]
df['ratio_to_global'] = ratio_to_global[df['point_idx'].values]
df['n_ring_nbrs_computed'] = n_ring_nbrs[df['point_idx'].values]

# ── Global distribution ───────────────────────────────────────────────
print("\n" + "="*70)
print("GLOBAL patch_mean_nn DISTRIBUTION (all evaluated points)")
print("="*70)
for pct in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
    val = np.percentile(df['patch_mean_nn'], pct)
    print(f"  P{pct:2d}: {val:.6f}")
print(f"  Mean: {df['patch_mean_nn'].mean():.6f}")
print(f"  Std:  {df['patch_mean_nn'].std():.6f}")

print(f"\nratio_to_global (patch_mean_nn / global_mean_nn={global_mean_nn:.6f}):")
for pct in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
    val = np.percentile(df['ratio_to_global'], pct)
    print(f"  P{pct:2d}: {val:.4f}")

# ── Top outliers by abs_err ───────────────────────────────────────────
print("\n" + "="*70)
print("TOP 20 OUTLIERS BY abs_err")
print("="*70)
top20 = df.nlargest(20, 'abs_err')
cols = ['point_idx', 'gt_dist', 'pred_dist', 'abs_err', 'rel_err',
        'n_valid_nbrs', 'n_ring_nbrs', 'patch_mean_nn', 'patch_std_nn',
        'point_nn_dist', 'ratio_to_global']
print(top20[cols].to_string(index=False))

# ── Specifically the known bad points ─────────────────────────────────
print("\n" + "="*70)
print("KNOWN BAD POINTS (from previous analysis)")
print("="*70)
bad_points = [16251, 4355, 31549, 643, 642, 17628]
for pid in bad_points:
    row = df[df['point_idx'] == pid]
    if len(row) == 0:
        print(f"\n  Point {pid}: NOT in CSV (may be source)")
        continue
    r = row.iloc[0]
    nbrs = ring_neighbors.get(pid, np.array([], dtype=np.int64))
    nn_vals = per_point_nn[nbrs] if len(nbrs) > 0 else np.array([])
    
    print(f"\n  Point {pid}:")
    print(f"    gt_dist={r['gt_dist']:.6f}, pred_dist={r['pred_dist']:.6f}, "
          f"abs_err={r['abs_err']:.6f}, rel_err={r['rel_err']:.4f}")
    print(f"    n_valid_nbrs={r['n_valid_nbrs']}, n_ring_nbrs={r['n_ring_nbrs']}")
    print(f"    point_nn_dist={r['point_nn_dist']:.6f} (this point's own NN dist)")
    print(f"    patch_mean_nn={r['patch_mean_nn']:.6f} (mean of nbrs' NN dists)")
    print(f"    patch_std_nn ={r['patch_std_nn']:.6f}")
    print(f"    ratio_to_global={r['ratio_to_global']:.4f}")
    if len(nn_vals) > 0:
        print(f"    nbr NN dists: min={nn_vals.min():.6f}, max={nn_vals.max():.6f}, "
              f"range={nn_vals.max()-nn_vals.min():.6f}")
        # Show how many neighbors have abnormal NN distances
        low_thresh = global_mean_nn * 0.5
        high_thresh = global_mean_nn * 2.0
        n_low = (nn_vals < low_thresh).sum()
        n_high = (nn_vals > high_thresh).sum()
        print(f"    nbrs with nn < 0.5×global: {n_low}/{len(nn_vals)}")
        print(f"    nbrs with nn > 2.0×global: {n_high}/{len(nn_vals)}")

# ── Correlation analysis ──────────────────────────────────────────────
print("\n" + "="*70)
print("CORRELATION: abs_err vs patch_mean_nn features")
print("="*70)
from scipy import stats
for col in ['patch_mean_nn', 'patch_std_nn', 'ratio_to_global', 'point_nn_dist']:
    r, p = stats.pearsonr(df['abs_err'], df[col])
    print(f"  Pearson(abs_err, {col:20s}): r={r:.4f}, p={p:.2e}")
    r_s, p_s = stats.spearmanr(df['abs_err'], df[col])
    print(f"  Spearman(abs_err, {col:20s}): r={r_s:.4f}, p={p_s:.2e}")

# ── Binned analysis: does extreme patch_mean_nn → more error? ─────────
print("\n" + "="*70)
print("BINNED ANALYSIS: abs_err by patch_mean_nn quintile")
print("="*70)
df['nn_quintile'] = pd.qcut(df['patch_mean_nn'], 5, labels=['Q1(low)', 'Q2', 'Q3', 'Q4', 'Q5(high)'])
for q, grp in df.groupby('nn_quintile', observed=True):
    print(f"  {q}: n={len(grp):5d}, mean_abs_err={grp['abs_err'].mean():.6f}, "
          f"median_abs_err={grp['abs_err'].median():.6f}, "
          f"patch_mean_nn=[{grp['patch_mean_nn'].min():.5f}, {grp['patch_mean_nn'].max():.5f}]")

# ── Extreme ratio points ─────────────────────────────────────────────
print("\n" + "="*70)
print("POINTS WITH EXTREME ratio_to_global (< 0.5 or > 2.0)")
print("="*70)
extreme = df[(df['ratio_to_global'] < 0.5) | (df['ratio_to_global'] > 2.0)]
print(f"  {len(extreme)} points with extreme ratio")
if len(extreme) > 0:
    print(f"  Their mean abs_err = {extreme['abs_err'].mean():.6f} vs "
          f"global mean abs_err = {df['abs_err'].mean():.6f}")
    print(f"  Top 10 extreme-ratio points:")
    ext_top = extreme.nlargest(10, 'abs_err')
    print(ext_top[cols].to_string(index=False))

print("\nDone.")
