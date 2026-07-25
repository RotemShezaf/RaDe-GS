#!/usr/bin/env python3
"""
Analyze how close max(Laplacian) inflection is to GT surface.
Compare with min_deriv to see if they have different bias characteristics.
"""

import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import sys

def load_raw_alpha():
    """Load cached raw alpha profiles."""
    npz_path = Path('analysis_output/raw_alpha_profiles_s500_p1000_all_cameras/raw_alpha.npz')
    if not npz_path.exists():
        print(f"ERROR: {npz_path} not found")
        sys.exit(1)
    
    d = np.load(npz_path, allow_pickle=True)
    return {
        'alpha_profiles': d['alpha_profiles'],  # (500, 1000)
        't_world': d['t_world'],                # (500, 1000)
        'gt_t': d['gt_t'],                      # (500,)
    }

def compute_laplacian_3pt(alpha, t):
    """Compute d²α/dt² using 3-point stencil."""
    n = len(alpha)
    laplacian = np.zeros(n)
    
    for i in range(1, n-1):
        dt_left = t[i] - t[i-1]
        dt_right = t[i+1] - t[i]
        dt_avg = 0.5 * (dt_left + dt_right)
        
        alpha_left = alpha[i-1]
        alpha_center = alpha[i]
        alpha_right = alpha[i+1]
        
        first_deriv_left = (alpha_center - alpha_left) / dt_left
        first_deriv_right = (alpha_right - alpha_center) / dt_right
        laplacian[i] = (first_deriv_right - first_deriv_left) / dt_avg
    
    return laplacian

def find_max_laplacian_t(alpha, t):
    """Find t position with maximum Laplacian."""
    laplacian = compute_laplacian_3pt(alpha, t)
    max_idx = np.argmax(laplacian)
    return t[max_idx] if max_idx < len(t) else None

def find_min_deriv_t(alpha, t):
    """Find t position with minimum (most negative) derivative."""
    dalpha = np.diff(alpha)
    dt = np.diff(t)
    first_deriv = dalpha / dt
    
    if len(first_deriv) == 0:
        return None
    
    min_idx = np.argmin(first_deriv)
    return t[min_idx] if min_idx < len(t) else t[min_idx]

# ============================================================================
print("=" * 80)
print("INFLECTION FEATURE COMPARISON: max(Laplacian) vs min_deriv")
print("=" * 80)

data = load_raw_alpha()
alpha_profiles = data['alpha_profiles']  # (500, 1000)
t_world = data['t_world']                # (500, 1000)
gt_t = data['gt_t']                      # (500,)
n_gaussians = alpha_profiles.shape[0]

print(f"\nAnalyzing {n_gaussians} profiles...\n")

# Compute both features
errors_min_deriv = []
errors_max_laplacian = []
t_min_deriv_list = []
t_max_laplacian_list = []

for i in range(n_gaussians):
    alpha = alpha_profiles[i]
    t = t_world[i]
    t_gt = gt_t[i]
    
    # Feature 1: min_deriv
    t_min_deriv = find_min_deriv_t(alpha, t)
    if t_min_deriv is not None:
        error_min_deriv = t_min_deriv - t_gt
        errors_min_deriv.append(error_min_deriv)
        t_min_deriv_list.append(t_min_deriv)
    
    # Feature 2: max_laplacian
    t_max_laplacian = find_max_laplacian_t(alpha, t)
    if t_max_laplacian is not None:
        error_max_laplacian = t_max_laplacian - t_gt
        errors_max_laplacian.append(error_max_laplacian)
        t_max_laplacian_list.append(t_max_laplacian)

errors_min_deriv = np.array(errors_min_deriv)
errors_max_laplacian = np.array(errors_max_laplacian)
t_min_deriv_list = np.array(t_min_deriv_list)
t_max_laplacian_list = np.array(t_max_laplacian_list)

# ============================================================================
# FEATURE 1: min_deriv (reference)
print("=" * 80)
print("FEATURE 1: min(dα/dt)")
print("=" * 80)
print(f"  Mean error:        {np.mean(errors_min_deriv):+.6f}")
print(f"  Median error:      {np.median(errors_min_deriv):+.6f}")
print(f"  Std dev:           {np.std(errors_min_deriv):.6f}")
print(f"  Min/Max error:     [{np.min(errors_min_deriv):.6f}, {np.max(errors_min_deriv):.6f}]")
print(f"  % within ±0.001:   {100*np.sum(np.abs(errors_min_deriv)<0.001)/len(errors_min_deriv):.1f}%")
print(f"  % within ±0.005:   {100*np.sum(np.abs(errors_min_deriv)<0.005)/len(errors_min_deriv):.1f}%")

# ============================================================================
# FEATURE 2: max_laplacian
print("\n" + "=" * 80)
print("FEATURE 2: max(d²α/dt²)")
print("=" * 80)
print(f"  Mean error:        {np.mean(errors_max_laplacian):+.6f}")
print(f"  Median error:      {np.median(errors_max_laplacian):+.6f}")
print(f"  Std dev:           {np.std(errors_max_laplacian):.6f}")
print(f"  Min/Max error:     [{np.min(errors_max_laplacian):.6f}, {np.max(errors_max_laplacian):.6f}]")
print(f"  % within ±0.001:   {100*np.sum(np.abs(errors_max_laplacian)<0.001)/len(errors_max_laplacian):.1f}%")
print(f"  % within ±0.005:   {100*np.sum(np.abs(errors_max_laplacian)<0.005)/len(errors_max_laplacian):.1f}%")

# ============================================================================
# COMPARISON
print("\n" + "=" * 80)
print("COMPARISON")
print("=" * 80)

bias_diff = np.mean(errors_min_deriv) - np.mean(errors_max_laplacian)
print(f"\nBias difference (min_deriv - max_laplacian):")
print(f"  {bias_diff:+.6f}")

if abs(bias_diff) > 0.001:
    print(f"  → Different bias signs! Can be used for hybrid averaging")
    avg_error = 0.5 * (errors_min_deriv + errors_max_laplacian)
    print(f"\n  Hybrid average (mean of both features):")
    print(f"    Mean error:    {np.mean(avg_error):+.6f}")
    print(f"    Median error:  {np.median(avg_error):+.6f}")
    print(f"    Std dev:       {np.std(avg_error):.6f}")
    print(f"    % within ±0.001: {100*np.sum(np.abs(avg_error)<0.001)/len(avg_error):.1f}%")
else:
    print(f"  → Similar bias, unlikely to improve via averaging")

# ============================================================================
# VISUALIZATION
print("\n" + "=" * 80)
print("VISUALIZATION")
print("=" * 80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Error distribution comparison
ax = axes[0, 0]
ax.hist(errors_min_deriv, bins=40, alpha=0.6, label='min_deriv', edgecolor='black', color='blue')
ax.hist(errors_max_laplacian, bins=40, alpha=0.6, label='max_laplacian', edgecolor='black', color='red')
ax.axvline(np.mean(errors_min_deriv), color='blue', linestyle='--', linewidth=2, label=f'min_deriv mean={np.mean(errors_min_deriv):.4f}')
ax.axvline(np.mean(errors_max_laplacian), color='red', linestyle='--', linewidth=2, label=f'max_laplacian mean={np.mean(errors_max_laplacian):.4f}')
ax.axvline(0, color='gold', linestyle=':', linewidth=2, label='Perfect (GT)')
ax.set_xlabel('Error: t_detected - t_gt', fontsize=11)
ax.set_ylabel('Count', fontsize=11)
ax.set_title('Error Distribution Comparison', fontsize=12)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# 2. Scatter: min_deriv vs max_laplacian errors
ax = axes[0, 1]
ax.scatter(errors_min_deriv, errors_max_laplacian, alpha=0.5, s=20, color='steelblue')
ax.plot([-0.05, 0.05], [-0.05, 0.05], 'g--', linewidth=2, label='Perfect agreement')
ax.set_xlabel('min_deriv error', fontsize=11)
ax.set_ylabel('max_laplacian error', fontsize=11)
ax.set_title('Feature Error Correlation', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_aspect('equal')

# 3. GT vs detected positions (min_deriv)
ax = axes[1, 0]
ax.scatter(gt_t, t_min_deriv_list, alpha=0.5, s=20, color='blue', label='min_deriv')
lim = max(np.max(gt_t), np.max(t_min_deriv_list)) * 1.05
ax.plot([0, lim], [0, lim], 'g--', linewidth=2, label='Perfect')
ax.set_xlabel('GT t', fontsize=11)
ax.set_ylabel('Detected t', fontsize=11)
ax.set_title('min_deriv: GT vs Detected', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)

# 4. GT vs detected positions (max_laplacian)
ax = axes[1, 1]
ax.scatter(gt_t, t_max_laplacian_list, alpha=0.5, s=20, color='red', label='max_laplacian')
lim = max(np.max(gt_t), np.max(t_max_laplacian_list)) * 1.05
ax.plot([0, lim], [0, lim], 'g--', linewidth=2, label='Perfect')
ax.set_xlabel('GT t', fontsize=11)
ax.set_ylabel('Detected t', fontsize=11)
ax.set_title('max_laplacian: GT vs Detected', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('analysis_output/max_laplacian_vs_min_deriv.png', dpi=150, bbox_inches='tight')
print(f"✓ Saved: analysis_output/max_laplacian_vs_min_deriv.png")

# ============================================================================
# RECOMMENDATION
print("\n" + "=" * 80)
print("RECOMMENDATION")
print("=" * 80)

if abs(np.mean(errors_max_laplacian)) < abs(np.mean(errors_min_deriv)):
    print(f"\n✓ max_laplacian is BETTER:")
    print(f"  Mean error: {np.mean(errors_max_laplacian):+.6f} (vs min_deriv {np.mean(errors_min_deriv):+.6f})")
    print(f"  Consider switching to max_laplacian")
elif abs(bias_diff) > 0.001 and abs(np.mean(avg_error)) < abs(np.mean(errors_min_deriv)):
    print(f"\n✓ HYBRID approach is BEST:")
    print(f"  Averaging both features reduces bias to {np.mean(avg_error):+.6f}")
    print(f"  Can implement: t_corrected = 0.5*(t_min_deriv + t_max_laplacian)")
else:
    print(f"\n✗ max_laplacian is WORSE or similar:")
    print(f"  Mean error: {np.mean(errors_max_laplacian):+.6f}")
    print(f"  Stick with min_deriv + global bias correction")

print("=" * 80)
