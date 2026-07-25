#!/usr/bin/env python3
"""
Visualize the 2 real inflection points detected at k·Δt = 150
"""

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# Load cached data
npz_path = Path('analysis_output/raw_alpha_profiles_s500_p1000_all_cameras/raw_alpha.npz')
d = np.load(npz_path, allow_pickle=True)
alpha_profiles = d['alpha_profiles']
t_world = d['t_world']
gt_t = d['gt_t']

k_target = 150

print(f"Finding samples with exactly 2 inflections at k={k_target}...")

samples_with_2 = []

for gauss_i in range(alpha_profiles.shape[0]):
    alpha = alpha_profiles[gauss_i]
    t = t_world[gauss_i]
    
    # Compute first derivative
    dalpha = np.diff(alpha)
    dt = np.diff(t)
    first_deriv = dalpha / dt
    
    # Find all local minima in first derivative
    inflections_t = []
    inflections_deriv = []
    
    for i in range(1, len(first_deriv)-1):
        if first_deriv[i] < first_deriv[i-1] and first_deriv[i] < first_deriv[i+1]:
            inflections_t.append(t[i])
            inflections_deriv.append(first_deriv[i])
    
    if len(inflections_t) == 0:
        continue
    
    # Compute world-space Δt mean
    dt_world = np.diff(t)
    dt_world_mean = np.mean(dt_world)
    
    # Merge inflections within k·Δt
    inflections_t = np.array(inflections_t)
    inflections_deriv = np.array(inflections_deriv)
    
    merged_t = []
    used = set()
    
    for i in range(len(inflections_t)):
        if i in used:
            continue
        
        cluster_indices = [i]
        for j in range(i+1, len(inflections_t)):
            if j not in used and abs(inflections_t[j] - inflections_t[i]) <= k_target * dt_world_mean:
                cluster_indices.append(j)
        
        best_idx = cluster_indices[np.argmin(inflections_deriv[cluster_indices])]
        merged_t.append(inflections_t[best_idx])
        used.update(cluster_indices)
    
    if len(merged_t) == 2:
        samples_with_2.append((gauss_i, alpha, t, merged_t, gt_t[gauss_i]))

print(f"Found {len(samples_with_2)} gaussians with exactly 2 inflections at k={k_target}")

# Plot random 12 samples
np.random.seed(42)
sample_indices = np.random.choice(len(samples_with_2), min(12, len(samples_with_2)), replace=False)

fig, axes = plt.subplots(4, 3, figsize=(15, 12))
axes = axes.flatten()

for plot_idx, sample_idx in enumerate(sample_indices):
    gauss_i, alpha, t, inflections_t, t_gt = samples_with_2[sample_idx]
    
    ax = axes[plot_idx]
    
    # Plot alpha profile
    ax.plot(t, alpha, 'b-', linewidth=2, label='α(t)', alpha=0.7)
    
    # Plot inflection points
    alpha_at_inflections = [alpha[np.argmin(np.abs(t - t_inf))] for t_inf in inflections_t]
    ax.scatter(inflections_t, alpha_at_inflections, color='red', s=100, marker='X', 
               label=f'Inflections (k={k_target})', zorder=5)
    
    # Mark GT surface
    ax.axvline(t_gt, color='gold', linestyle=':', linewidth=2.5, label=f'GT (t={t_gt:.4f})')
    
    # Mark the two inflections
    ax.set_title(f'Gaussian {gauss_i}: 2 inflections found\n' + 
                 f't1={inflections_t[0]:.4f}, t2={inflections_t[1]:.4f}', fontsize=9)
    ax.set_xlabel('t (normalized)', fontsize=9)
    ax.set_ylabel('α (opacity)', fontsize=9)
    ax.grid(True, alpha=0.3)
    if plot_idx == 0:
        ax.legend(fontsize=8, loc='best')

plt.tight_layout()
plt.savefig('analysis_output/two_inflections_k150.png', dpi=150, bbox_inches='tight')
print(f"\n✓ Saved: analysis_output/two_inflections_k150.png")

# Analysis: which inflection is closest to GT?
print("\n" + "=" * 80)
print("Analysis of 2 inflections vs GT surface")
print("=" * 80)

errors_inf1 = []
errors_inf2 = []

for gauss_i, alpha, t, inflections_t, t_gt in samples_with_2:
    error1 = inflections_t[0] - t_gt
    error2 = inflections_t[1] - t_gt
    errors_inf1.append(error1)
    errors_inf2.append(error2)

errors_inf1 = np.array(errors_inf1)
errors_inf2 = np.array(errors_inf2)

print(f"\nInflection 1 (earlier):")
print(f"  Mean error from GT: {np.mean(errors_inf1):+.6f}")
print(f"  Median error:       {np.median(errors_inf1):+.6f}")
print(f"  Std dev:            {np.std(errors_inf1):.6f}")
print(f"  % within ±0.001:    {100*np.sum(np.abs(errors_inf1)<0.001)/len(errors_inf1):.1f}%")

print(f"\nInflection 2 (later):")
print(f"  Mean error from GT: {np.mean(errors_inf2):+.6f}")
print(f"  Median error:       {np.median(errors_inf2):+.6f}")
print(f"  Std dev:            {np.std(errors_inf2):.6f}")
print(f"  % within ±0.001:    {100*np.sum(np.abs(errors_inf2)<0.001)/len(errors_inf2):.1f}%")

# Which is closer?
closer_count_1 = np.sum(np.abs(errors_inf1) < np.abs(errors_inf2))
closer_count_2 = np.sum(np.abs(errors_inf2) < np.abs(errors_inf1))

print(f"\nWhich inflection is closer to GT?")
print(f"  Inflection 1 is closer: {closer_count_1} times ({100*closer_count_1/len(samples_with_2):.1f}%)")
print(f"  Inflection 2 is closer: {closer_count_2} times ({100*closer_count_2/len(samples_with_2):.1f}%)")

# Average of both
avg_errors = 0.5 * (errors_inf1 + errors_inf2)
print(f"\nAverage of both inflections:")
print(f"  Mean error:      {np.mean(avg_errors):+.6f}")
print(f"  Median error:    {np.median(avg_errors):+.6f}")
print(f"  Std dev:         {np.std(avg_errors):.6f}")
print(f"  % within ±0.001: {100*np.sum(np.abs(avg_errors)<0.001)/len(avg_errors):.1f}%")

print("\n" + "=" * 80)
