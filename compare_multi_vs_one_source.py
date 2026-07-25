#!/usr/bin/env python3
"""Compare multi-source vs one-source model_vs_gt.csv for Paraboloid."""
import pandas as pd
import numpy as np

multi = pd.read_csv(
    "geodesic_propagation/eval_output/combined_polynomial_ring3/"
    "blue_texture/Paraboloid/level_04/light_4/model_vs_gt.csv"
)
one = pd.read_csv(
    "geodesic_propagation/eval_output/one_source/combined_polynomial_ring3/"
    "blue_texture/Paraboloid/level_04/light_4/model_vs_gt.csv"
)

print("=" * 80)
print("OVERALL STATISTICS")
print("=" * 80)
for name, df in [("Multi-source (4src)", multi), ("One-source (1src)", one)]:
    print(f"\n--- {name} ---")
    print(f"  Points:     {len(df)}")
    print(f"  GT range:   [{df.gt_dist.min():.6f}, {df.gt_dist.max():.6f}]")
    print(f"  Pred range: [{df.pred_dist.min():.6f}, {df.pred_dist.max():.6f}]")
    print(f"  MAE:        {df.abs_err.mean():.6f}")
    print(f"  Median AE:  {df.abs_err.median():.6f}")
    print(f"  RMSE:       {np.sqrt((df.abs_err**2).mean()):.6f}")
    print(f"  Mean RE:    {df.rel_err.mean():.6f} ({df.rel_err.mean()*100:.4f}%)")
    print(f"  P90 AE:     {df.abs_err.quantile(0.90):.6f}")
    print(f"  P95 AE:     {df.abs_err.quantile(0.95):.6f}")
    print(f"  P99 AE:     {df.abs_err.quantile(0.99):.6f}")
    print(f"  Max AE:     {df.abs_err.max():.6f}")
    # Bias
    bias = (df.pred_dist - df.gt_dist).mean()
    print(f"  Mean bias:  {bias:+.6f}")

# Merge on point_idx for per-point comparison
# The point_idx should be the same Gaussian index
merged = multi.merge(one, on="point_idx", suffixes=("_multi", "_one"))
print(f"\n{'=' * 80}")
print(f"PER-POINT COMPARISON (merged on point_idx: {len(merged)} points)")
print(f"{'=' * 80}")

# The GT distances are DIFFERENT between multi-source and one-source
# Multi-source uses elementwise min of 4 GT sources; one-source uses 1 GT source
print(f"\n--- GT distance comparison ---")
print(f"  Multi-src GT mean: {merged.gt_dist_multi.mean():.6f}")
print(f"  One-src GT mean:   {merged.gt_dist_one.mean():.6f}")
gt_diff = merged.gt_dist_multi - merged.gt_dist_one
print(f"  GT diff (multi - one): mean={gt_diff.mean():.6f}, "
      f"min={gt_diff.min():.6f}, max={gt_diff.max():.6f}")
print(f"  Points where multi GT < one GT: {(gt_diff < -0.001).sum()}")
print(f"  Points where multi GT > one GT: {(gt_diff > 0.001).sum()}")
print(f"  Correlation of GT dists: {merged.gt_dist_multi.corr(merged.gt_dist_one):.6f}")

# Error comparison
print(f"\n--- Error comparison ---")
print(f"  Multi-src mean abs_err: {merged.abs_err_multi.mean():.6f}")
print(f"  One-src mean abs_err:   {merged.abs_err_one.mean():.6f}")
err_ratio = merged.abs_err_multi.mean() / max(merged.abs_err_one.mean(), 1e-10)
print(f"  Error ratio (multi/one): {err_ratio:.4f}")

# Where does multi do much worse than one?
merged["err_diff"] = merged.abs_err_multi - merged.abs_err_one
print(f"\n--- Points where multi-source is WORSE ---")
worse = merged[merged.err_diff > 0.01].sort_values("err_diff", ascending=False)
print(f"  Count (err_diff > 0.01): {len(worse)}")
if len(worse) > 0:
    print(worse[["point_idx", "gt_dist_multi", "gt_dist_one",
                 "pred_dist_multi", "pred_dist_one",
                 "abs_err_multi", "abs_err_one", "err_diff",
                 "n_valid_nbrs_multi", "n_valid_nbrs_one"]].head(20).to_string())

# Where does multi do much better than one?
print(f"\n--- Points where multi-source is BETTER ---")
better = merged[merged.err_diff < -0.01].sort_values("err_diff")
print(f"  Count (err_diff < -0.01): {len(better)}")
if len(better) > 0:
    print(better[["point_idx", "gt_dist_multi", "gt_dist_one",
                  "pred_dist_multi", "pred_dist_one",
                  "abs_err_multi", "abs_err_one", "err_diff",
                  "n_valid_nbrs_multi", "n_valid_nbrs_one"]].head(20).to_string())

# Outlier analysis for multi-source
print(f"\n{'=' * 80}")
print(f"OUTLIER ANALYSIS - MULTI-SOURCE MODEL")
print(f"{'=' * 80}")
p99 = multi.abs_err.quantile(0.99)
outliers_m = multi[multi.abs_err > p99].sort_values("abs_err", ascending=False)
print(f"\nTop outliers (abs_err > P99={p99:.6f}): {len(outliers_m)} points")
print(outliers_m[["point_idx", "gt_dist", "pred_dist", "raw_pred",
                  "abs_err", "rel_err", "n_valid_nbrs", "n_ring_nbrs"]].head(20).to_string())

# Outlier analysis for one-source  
print(f"\n{'=' * 80}")
print(f"OUTLIER ANALYSIS - ONE-SOURCE MODEL")
print(f"{'=' * 80}")
p99 = one.abs_err.quantile(0.99)
outliers_o = one[one.abs_err > p99].sort_values("abs_err", ascending=False)
print(f"\nTop outliers (abs_err > P99={p99:.6f}): {len(outliers_o)} points")
print(outliers_o[["point_idx", "gt_dist", "pred_dist", "raw_pred",
                  "abs_err", "rel_err", "n_valid_nbrs", "n_ring_nbrs"]].head(20).to_string())

# Analysis by n_valid_nbrs bins
print(f"\n{'=' * 80}")
print(f"ERROR BY n_valid_nbrs BINS")
print(f"{'=' * 80}")
bins = [0, 1, 5, 10, 20, 50, 128, 300]
for name, df in [("Multi-source", multi), ("One-source", one)]:
    print(f"\n--- {name} ---")
    df["nbr_bin"] = pd.cut(df.n_valid_nbrs, bins=bins, right=True)
    grp = df.groupby("nbr_bin", observed=True).agg(
        count=("abs_err", "count"),
        mae=("abs_err", "mean"),
        mean_re=("rel_err", "mean"),
        mean_gt=("gt_dist", "mean"),
    )
    print(grp.to_string())

# Analysis by GT distance bins
print(f"\n{'=' * 80}")
print(f"ERROR BY GT DISTANCE BINS")
print(f"{'=' * 80}")
gt_bins = np.linspace(0, max(multi.gt_dist.max(), one.gt_dist.max()), 11)
for name, df in [("Multi-source", multi), ("One-source", one)]:
    print(f"\n--- {name} ---")
    df["gt_bin"] = pd.cut(df.gt_dist, bins=gt_bins, right=True)
    grp = df.groupby("gt_bin", observed=True).agg(
        count=("abs_err", "count"),
        mae=("abs_err", "mean"),
        mean_re=("rel_err", "mean"),
        mean_pred=("pred_dist", "mean"),
        mean_gt=("gt_dist", "mean"),
    )
    print(grp.to_string())

# raw_pred distribution comparison
print(f"\n{'=' * 80}")
print(f"RAW PREDICTION DISTRIBUTION")
print(f"{'=' * 80}")
for name, df in [("Multi-source", multi), ("One-source", one)]:
    print(f"\n--- {name} ---")
    print(f"  raw_pred: mean={df.raw_pred.mean():.6f}, "
          f"std={df.raw_pred.std():.6f}, "
          f"min={df.raw_pred.min():.6f}, max={df.raw_pred.max():.6f}")
    print(f"  pred_dist: mean={df.pred_dist.mean():.6f}, "
          f"std={df.pred_dist.std():.6f}")

# Check if multi-source worst outliers are near sources
print(f"\n{'=' * 80}")
print(f"NEAR-SOURCE ANALYSIS (gt_dist < 0.05)")
print(f"{'=' * 80}")
for name, df in [("Multi-source", multi), ("One-source", one)]:
    near = df[df.gt_dist < 0.05]
    print(f"\n--- {name} ---")
    print(f"  Near-source points: {len(near)}")
    if len(near) > 0:
        print(f"  MAE: {near.abs_err.mean():.6f}")
        print(f"  Mean RE: {near.rel_err.mean():.6f} ({near.rel_err.mean()*100:.2f}%)")
        # By n_valid_nbrs
        for nv in sorted(near.n_valid_nbrs.unique())[:10]:
            sub = near[near.n_valid_nbrs == nv]
            print(f"    n_valid={nv}: {len(sub)} pts, "
                  f"MAE={sub.abs_err.mean():.6f}, "
                  f"mean_RE={sub.rel_err.mean():.4f}")
