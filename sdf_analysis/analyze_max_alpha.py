#!/usr/bin/env python3
"""
Test simplest approach: find position where alpha is maximum.
Compare against min_deriv, max_laplacian, and hybrid.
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

def find_max_alpha_t(alpha, t):
    """Find t position where alpha is maximum."""
    max_idx = np.argmax(alpha)
    return t[max_idx]

def find_min_deriv_t(alpha, t):
    """Find t position with minimum (most negative) derivative."""
    dalpha = np.diff(alpha)
    dt = np.diff(t)
    first_deriv = dalpha / dt
    
    if len(first_deriv) == 0:
        return None
    
    min_idx = np.argmin(first_deriv)
    return t[min_idx] if min_idx < len(t) else t[min_idx]

def find_max_laplacian_t(alpha, t):
    """Find t position with maximum Laplacian."""
    laplacian = compute_laplacian_3pt(alpha, t)
    max_idx = np.argmax(laplacian)
    return t[max_idx] if max_idx < len(t) else None

# ============================================================================
print("=" * 80)
print("APPROACH COMPARISON: max(α) vs inflection methods")
print("=" * 80)

data = load_raw_alpha()
alpha_profiles = data['alpha_profiles']  # (500, 1000)
t_world = data['t_world']                # (500, 1000)
gt_t = data['gt_t']                      # (500,)
n_gaussians = alpha_profiles.shape[0]

print(f"\nAnalyzing {n_gaussians} profiles...\n")

# Compute all methods
errors_max_alpha = []
errors_min_deriv = []
errors_max_laplacian = []
errors_hybrid = []

t_max_alpha_list = []
t_min_deriv_list = []
t_max_laplacian_list = []

for i in range(n_gaussians):
    alpha = alpha_profiles[i]
    t = t_world[i]
    t_gt = gt_t[i]
    
    # Method 1: max(alpha)
    t_max_alpha = find_max_alpha_t(alpha, t)
    error_max_alpha = t_max_alpha - t_gt
    errors_max_alpha.append(error_max_alpha)
    t_max_alpha_list.append(t_max_alpha)
    
    # Method 2: min_deriv
    t_min_deriv = find_min_deriv_t(alpha, t)
    if t_min_deriv is not None:
        error_min_deriv = t_min_deriv - t_gt
        errors_min_deriv.append(error_min_deriv)
        t_min_deriv_list.append(t_min_deriv)
    
    # Method 3: max_laplacian
    t_max_laplacian = find_max_laplacian_t(alpha, t)
    if t_max_laplacian is not None:
        error_max_laplacian = t_max_laplacian - t_gt
        errors_max_laplacian.append(error_max_laplacian)
        t_max_laplacian_list.append(t_max_laplacian)
    
    # Method 4: hybrid (average of min_deriv and max_laplacian)
    if t_min_deriv is not None and t_max_laplacian is not None:
        t_hybrid = 0.5 * (t_min_deriv + t_max_laplacian)
        error_hybrid = t_hybrid - t_gt
        errors_hybrid.append(error_hybrid)

errors_max_alpha = np.array(errors_max_alpha)
errors_min_deriv = np.array(errors_min_deriv)
errors_max_laplacian = np.array(errors_max_laplacian)
errors_hybrid = np.array(errors_hybrid)

# ============================================================================
# RESULTS TABLE
print("=" * 80)
print("RESULTS COMPARISON (all 500 gaussians)")
print("=" * 80)

methods = [
    ("max(α)", errors_max_alpha),
    ("min_deriv", errors_min_deriv),
    ("max_laplacian", errors_max_laplacian),
    ("hybrid", errors_hybrid),
]

for name, errors in methods:
    print(f"\n{name:20s}")
    print(f"  Mean error:        {np.mean(errors):+.6f}")
    print(f"  Median error:      {np.median(errors):+.6f}")
    print(f"  Std dev:           {np.std(errors):.6f}")
    print(f"  Min/Max error:     [{np.min(errors):.6f}, {np.max(errors):.6f}]")
    print(f"  % within ±0.001:   {100*np.sum(np.abs(errors)<0.001)/len(errors):.1f}%")
    print(f"  % within ±0.005:   {100*np.sum(np.abs(errors)<0.005)/len(errors):.1f}%")
    print(f"  Abs mean error:    {np.mean(np.abs(errors)):.6f}")

# ============================================================================
# RANKING
print("\n" + "=" * 80)
print("RANKING BY ABS MEAN ERROR (best first)")
print("=" * 80)

ranking = sorted(methods, key=lambda x: np.mean(np.abs(x[1])))
for rank, (name, errors) in enumerate(ranking, 1):
    print(f"{rank}. {name:20s}  abs_mean={np.mean(np.abs(errors)):.6f}  median={np.median(errors):+.6f}")

print("\n" + "=" * 80)
print("RANKING BY MEDIAN ERROR (best first)")
print("=" * 80)

ranking_median = sorted(methods, key=lambda x: np.abs(np.median(x[1])))
for rank, (name, errors) in enumerate(ranking_median, 1):
    print(f"{rank}. {name:20s}  median={np.median(errors):+.6f}  abs_mean={np.mean(np.abs(errors)):.6f}")

# ============================================================================
# VISUALIZATION
print("\n" + "=" * 80)
print("VISUALIZATION")
print("=" * 80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Error distribution comparison (all 4 methods)
ax = axes[0, 0]
colors = ['green', 'blue', 'red', 'purple']
for (name, errors), color in zip(methods, colors):
    ax.hist(errors, bins=40, alpha=0.4, label=f'{name} (μ={np.mean(errors):+.4f})', 
            edgecolor='black', color=color)

ax.axvline(0, color='gold', linestyle=':', linewidth=2, label='Perfect (GT)')
ax.set_xlabel('Error: t_detected - t_gt', fontsize=11)
ax.set_ylabel('Count', fontsize=11)
ax.set_title('Error Distribution Comparison (All 4 Methods)', fontsize=12)
ax.legend(fontsize=9, loc='upper right')
ax.grid(True, alpha=0.3)

# 2. Box plot comparison
ax = axes[0, 1]
box_data = [errors_max_alpha, errors_min_deriv, errors_max_laplacian, errors_hybrid]
box_labels = ['max(α)', 'min_deriv', 'max_laplacian', 'hybrid']
bp = ax.boxplot(box_data, labels=box_labels, patch_artist=True)
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
ax.axhline(0, color='gold', linestyle=':', linewidth=2)
ax.set_ylabel('Error: t_detected - t_gt', fontsize=11)
ax.set_title('Error Distribution (Box Plot)', fontsize=12)
ax.grid(True, alpha=0.3, axis='y')

# 3. Scatter: GT vs detected (max_alpha)
ax = axes[1, 0]
ax.scatter(gt_t, t_max_alpha_list, alpha=0.5, s=20, color='green', label='max(α)')
lim = max(np.max(gt_t), np.max(t_max_alpha_list)) * 1.05
ax.plot([0, lim], [0, lim], 'gold', linestyle=':', linewidth=2, label='Perfect')
ax.set_xlabel('GT t', fontsize=11)
ax.set_ylabel('Detected t', fontsize=11)
ax.set_title('max(α): GT vs Detected', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_aspect('equal')

# 4. Comparison: all methods at once
ax = axes[1, 1]
methods_names = ['max(α)', 'min_deriv', 'max_laplacian', 'hybrid']
means = [np.mean(np.abs(e)) for _, e in methods]
stds = [np.std(e) for _, e in methods]

x_pos = np.arange(len(methods_names))
ax.bar(x_pos, means, color=colors, alpha=0.6, edgecolor='black')
ax.errorbar(x_pos, means, yerr=stds, fmt='none', color='black', capsize=5, capthick=2)
ax.set_ylabel('Abs Mean Error ± Std Dev', fontsize=11)
ax.set_title('Method Comparison Summary', fontsize=12)
ax.set_xticks(x_pos)
ax.set_xticklabels(methods_names)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('analysis_output/method_comparison_max_alpha.png', dpi=150, bbox_inches='tight')
print(f"✓ Saved: analysis_output/method_comparison_max_alpha.png")

# ============================================================================
# RECOMMENDATION
print("\n" + "=" * 80)
print("RECOMMENDATION")
print("=" * 80)

best_name, best_errors = ranking[0]
print(f"\n🏆 WINNER: {best_name}")
print(f"   Abs Mean Error: {np.mean(np.abs(best_errors)):.6f}")
print(f"   Median Error: {np.median(best_errors):+.6f}")

if best_name == "max(α)":
    print(f"\n   ✓ Simplest approach is BEST!")
    print(f"   ✓ Just find argmax(alpha) at each profile")
    print(f"   ✓ No derivatives or Laplacian needed")
elif best_name == "hybrid":
    print(f"\n   ✓ Hybrid approach (average min_deriv + max_laplacian) is best")
else:
    print(f"\n   ✓ Use {best_name}")

print("=" * 80)
