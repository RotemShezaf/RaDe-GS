#!/usr/bin/env python3
"""Analyze near-source errors from model_vs_gt CSVs."""
import pandas as pd
import numpy as np
import sys

csvs = {
    'Saddle': 'geodesic_propagation/eval_output/combined_polynomial_ring3/blue_texture/Saddle/level_04/light_4/model_vs_gt.csv',
    'Paraboloid': 'geodesic_propagation/eval_output/combined_polynomial_ring3/blue_texture/Paraboloid/level_04/light_4/model_vs_gt.csv',
}

for name, path in csvs.items():
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        print(f"SKIP {name}: {path} not found")
        continue

    print(f'\n{"="*70}')
    print(f'  {name}  ({len(df)} points, MAE={df.abs_err.mean():.6f})')
    print(f'{"="*70}')

    bins = [0, 0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, df.gt_dist.max()+0.001]
    df['gt_bin'] = pd.cut(df['gt_dist'], bins)
    grouped = df.groupby('gt_bin', observed=True).agg(
        count=('abs_err', 'count'),
        mae=('abs_err', 'mean'),
        med_ae=('abs_err', 'median'),
        mean_re=('rel_err', 'mean'),
        mean_pred=('pred_dist', 'mean'),
        mean_gt=('gt_dist', 'mean'),
        mean_raw=('raw_pred', 'mean'),
        mean_nbrs=('n_valid_nbrs', 'mean'),
    )
    print('\nBinned by GT distance:')
    print(grouped.to_string())

    # Focus: near source (gt < 0.02)
    near = df[df.gt_dist < 0.02]
    print(f'\n--- Near-source points (gt < 0.02): {len(near)} ---')
    print(f'  MAE: {near.abs_err.mean():.6f}')
    print(f'  Mean rel_err: {near.rel_err.mean():.4f}')
    print(f'  Mean bias: {(near.pred_dist - near.gt_dist).mean():.8f}')
    print(f'  Mean n_valid_nbrs: {near.n_valid_nbrs.mean():.1f}')

    # Worst by rel_err near source
    worst = near.nlargest(15, 'rel_err')
    print(f'\n  Worst 15 by rel_err (gt<0.02):')
    for _, r in worst.iterrows():
        print(f'    pid={int(r.point_idx):>6}  gt={r.gt_dist:.6f}  pred={r.pred_dist:.6f}  '
              f'raw={r.raw_pred:.4f}  ae={r.abs_err:.6f}  re={r.rel_err:.2f}  '
              f'nbrs={int(r.n_valid_nbrs)}')

    # Check: do points with fewer valid neighbors have higher error?
    print(f'\n--- Error vs valid neighbors (near-source gt<0.02) ---')
    if len(near) > 0:
        for nv in sorted(near.n_valid_nbrs.unique()):
            sub = near[near.n_valid_nbrs == nv]
            if len(sub) >= 2:
                print(f'  n_valid={int(nv):>3}  cnt={len(sub):>4}  mae={sub.abs_err.mean():.6f}  '
                      f'mean_re={sub.rel_err.mean():.4f}  mean_gt={sub.gt_dist.mean():.6f}')

    # Check: is the bias always positive (over-prediction)?
    print(f'\n--- Bias analysis (all points) ---')
    bias = df.pred_dist - df.gt_dist
    print(f'  Overall bias: {bias.mean():.8f}')
    print(f'  Near-source (gt<0.01) bias: {bias[df.gt_dist < 0.01].mean():.8f}')
    print(f'  Mid-range (0.01<gt<0.05) bias: {bias[(df.gt_dist > 0.01) & (df.gt_dist < 0.05)].mean():.8f}')
    print(f'  Far (gt>0.05) bias: {bias[df.gt_dist > 0.05].mean():.8f}')

    # Check raw prediction distribution for near-source points
    print(f'\n--- Raw prediction stats (near-source gt<0.005) ---')
    very_near = df[df.gt_dist < 0.005]
    if len(very_near) > 0:
        print(f'  count: {len(very_near)}')
        print(f'  raw_pred: min={very_near.raw_pred.min():.6f}  max={very_near.raw_pred.max():.6f}  '
              f'mean={very_near.raw_pred.mean():.6f}')
        print(f'  gt_dist: min={very_near.gt_dist.min():.8f}  max={very_near.gt_dist.max():.8f}')
        print(f'  pred_dist: min={very_near.pred_dist.min():.8f}  max={very_near.pred_dist.max():.8f}')
