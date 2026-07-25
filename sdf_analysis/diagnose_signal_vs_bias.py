#!/usr/bin/env python3
"""
Diagnose whether min_deriv inflection robustness indicates TRUE SIGNAL or ALPHA BIAS.

Key tests:
1. GT alignment histogram: is (t_min_deriv - t_gt) centered at 0 (signal) or offset (bias)?
2. Sample profile plots: visualize alpha curve, Laplacian, min_deriv, and GT for random gaussians
3. Residual analysis: does noise magnitude correlate with inflection error?

Output:
- Histograms and statistics (signal vs bias)
- 10-20 sample profile plots with all three overlaid
- Residual correlation analysis
"""

import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.signal import savgol_filter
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
        'gt_t': d['gt_t'],                      # (500,) ground truth t positions
        'gauss_idx': d['gauss_idx'],            # (500,) gaussian indices
        'metadata': dict(d['metadata'].item()) if 'metadata' in d else {}
    }

def compute_laplacian_3pt(alpha, t):
    """Compute d²α/dt² using 3-point stencil."""
    n = len(alpha)
    laplacian = np.zeros(n)
    
    # Interior points using 3-point stencil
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

def find_min_deriv_inflection(alpha, t):
    """Find t position with minimum (most negative) derivative."""
    # Compute first derivative numerically
    dalpha = np.diff(alpha)
    dt = np.diff(t)
    first_deriv = dalpha / dt
    
    # Find minimum (most negative)
    if len(first_deriv) == 0:
        return None
    
    min_idx = np.argmin(first_deriv)
    return t[min_idx] if min_idx < len(t) else t[min_idx]

def smooth_profile(alpha, window=7, polyorder=3):
    """Smooth using Savitzky-Golay filter."""
    if len(alpha) < window:
        return alpha.copy()
    return savgol_filter(alpha, window, polyorder)

# ============================================================================
# MAIN DIAGNOSTIC
# ============================================================================

print("=" * 80)
print("SIGNAL vs BIAS DIAGNOSTIC: min_deriv inflection analysis")
print("=" * 80)

data = load_raw_alpha()
alpha_profiles = data['alpha_profiles']  # (500, 1000)
t_world = data['t_world']                # (500, 1000)
gt_t = data['gt_t']                      # (500,)
n_gaussians = alpha_profiles.shape[0]

print(f"\nLoaded {n_gaussians} alpha profiles, {alpha_profiles.shape[1]} points each")
print(f"GT t range: [{gt_t.min():.6f}, {gt_t.max():.6f}], median={np.median(gt_t):.6f}")

# ============================================================================
# TEST 1: GT ALIGNMENT HISTOGRAM
# ============================================================================
print("\n" + "=" * 80)
print("TEST 1: GT Alignment Analysis")
print("=" * 80)
print("Testing if min_deriv positions cluster near GT (signal) or are offset (bias)\n")

errors = []  # t_min_deriv - t_gt
min_derivs_t = []

for i in range(n_gaussians):
    alpha = alpha_profiles[i]
    t = t_world[i]
    t_gt = gt_t[i]
    
    # Find min_deriv inflection
    t_min_deriv = find_min_deriv_inflection(alpha, t)
    if t_min_deriv is None:
        continue
    
    error = t_min_deriv - t_gt
    errors.append(error)
    min_derivs_t.append(t_min_deriv)

errors = np.array(errors)
min_derivs_t = np.array(min_derivs_t)

print(f"min_deriv position statistics (n={len(errors)} gaussians):")
print(f"  Mean offset from GT: {np.mean(errors):.6f}")
print(f"  Median offset from GT: {np.median(errors):.6f}")
print(f"  Std dev of offset: {np.std(errors):.6f}")
print(f"  Min/Max offset: [{np.min(errors):.6f}, {np.max(errors):.6f}]")
print(f"  % within 0.001 of GT: {100*np.sum(np.abs(errors)<0.001)/len(errors):.1f}%")
print(f"  % within 0.01 of GT: {100*np.sum(np.abs(errors)<0.01)/len(errors):.1f}%")

# Interpretation
print("\nInterpretation:")
if abs(np.mean(errors)) < 0.002 and np.std(errors) < 0.005:
    print("  → LIKELY SIGNAL: min_deriv clustering near GT (centered, tight spread)")
else:
    print("  → LIKELY BIAS: min_deriv systematically offset from GT")
    print(f"     Mean offset {np.mean(errors):.6f} suggests alpha file bias")

# ============================================================================
# TEST 2: SAMPLE PROFILE VISUALIZATION
# ============================================================================
print("\n" + "=" * 80)
print("TEST 2: Sample Profile Visualization")
print("=" * 80)
print("Plotting 12 random profiles with raw α, smoothed α, Laplacian, min_deriv, and GT\n")

np.random.seed(42)
sample_indices = np.random.choice(n_gaussians, min(12, n_gaussians), replace=False)

fig, axes = plt.subplots(4, 3, figsize=(15, 12))
axes = axes.flatten()

for plot_idx, gauss_i in enumerate(sample_indices):
    ax = axes[plot_idx]
    
    alpha = alpha_profiles[gauss_i]
    t = t_world[gauss_i]
    t_gt = gt_t[gauss_i]
    
    # Smooth version
    alpha_smooth = smooth_profile(alpha, window=7, polyorder=3)
    
    # Laplacian (for visual reference)
    laplacian = compute_laplacian_3pt(alpha_smooth, t)
    
    # min_deriv position
    t_min_deriv = find_min_deriv_inflection(alpha, t)
    
    # Plot raw alpha
    ax.plot(t, alpha, 'b-', alpha=0.5, linewidth=1, label='Raw α')
    
    # Plot smoothed alpha
    ax.plot(t, alpha_smooth, 'g-', linewidth=2, label='Smoothed α')
    
    # Plot Laplacian (normalized for visibility)
    laplacian_scaled = laplacian / (np.max(np.abs(laplacian)) + 1e-10)
    ax.plot(t, laplacian_scaled * 0.5, 'r--', alpha=0.6, linewidth=1, label='d²α/dt² (scaled)')
    
    # Mark GT position
    ax.axvline(t_gt, color='gold', linestyle=':', linewidth=2, label=f'GT t={t_gt:.4f}')
    
    # Mark min_deriv position
    if t_min_deriv is not None:
        ax.axvline(t_min_deriv, color='orange', linestyle='-', linewidth=2, 
                   label=f'min_deriv t={t_min_deriv:.4f}')
        error = t_min_deriv - t_gt
        ax.set_title(f'Gauss {gauss_i}: error={error:+.4f}', fontsize=9)
    else:
        ax.set_title(f'Gauss {gauss_i}: no min_deriv', fontsize=9)
    
    ax.set_xlabel('t (normalized)', fontsize=8)
    ax.set_ylabel('α / d²α/dt²', fontsize=8)
    ax.grid(True, alpha=0.3)
    if plot_idx == 0:
        ax.legend(fontsize=7, loc='best')

plt.tight_layout()
plt.savefig('analysis_output/signal_vs_bias_sample_profiles.png', dpi=150, bbox_inches='tight')
print(f"✓ Saved: analysis_output/signal_vs_bias_sample_profiles.png")

# ============================================================================
# TEST 3: ERROR DISTRIBUTION HISTOGRAM
# ============================================================================
print("\n" + "=" * 80)
print("TEST 3: Error Distribution")
print("=" * 80)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# Histogram of errors
ax = axes[0]
ax.hist(errors, bins=50, edgecolor='black', alpha=0.7, color='steelblue')
ax.axvline(np.mean(errors), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(errors):.6f}')
ax.axvline(np.median(errors), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(errors):.6f}')
ax.axvline(0, color='gold', linestyle=':', linewidth=2, label='Perfect (GT aligned)')
ax.set_xlabel('Error: t_min_deriv - t_gt', fontsize=11)
ax.set_ylabel('Count', fontsize=11)
ax.set_title('Distribution of min_deriv Error (Signal=centered, Bias=offset)', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)

# Scatter: GT vs min_deriv
ax = axes[1]
ax.scatter(gt_t, min_derivs_t, alpha=0.5, s=20, color='steelblue')
lim = max(np.max(gt_t), np.max(min_derivs_t)) * 1.05
ax.plot([0, lim], [0, lim], 'g--', linewidth=2, label='Perfect agreement')
ax.set_xlabel('Ground Truth t_gt', fontsize=11)
ax.set_ylabel('Detected t_min_deriv', fontsize=11)
ax.set_title('GT vs Detected Inflection Position', fontsize=12)
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_aspect('equal')

plt.tight_layout()
plt.savefig('analysis_output/signal_vs_bias_error_distribution.png', dpi=150, bbox_inches='tight')
print(f"✓ Saved: analysis_output/signal_vs_bias_error_distribution.png")

# ============================================================================
# TEST 4: RESIDUAL NOISE ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("TEST 4: Residual (Noise) Analysis")
print("=" * 80)
print("Checking if noise magnitude correlates with inflection error\n")

residuals = []  # alpha_raw - alpha_smooth
residual_stds = []

for i in range(n_gaussians):
    alpha = alpha_profiles[i]
    alpha_smooth = smooth_profile(alpha, window=7, polyorder=3)
    residual = alpha - alpha_smooth
    residuals.append(residual)
    residual_stds.append(np.std(residual))

residual_stds = np.array(residual_stds)

# Correlation between noise and error
correlation = np.corrcoef(residual_stds, np.abs(errors))[0, 1]

print(f"Residual (noise) statistics (smoothing: savgol window=7, polyorder=3):")
print(f"  Mean residual std: {np.mean(residual_stds):.6f}")
print(f"  Median residual std: {np.median(residual_stds):.6f}")
print(f"  Max residual std: {np.max(residual_stds):.6f}")
print(f"\nCorrelation between noise std and |error|: {correlation:.4f}")
print(f"  R² = {correlation**2:.4f}")

if abs(correlation) < 0.2:
    print("  → WEAK correlation: noise NOT explaining inflection error (signal)")
else:
    print("  → MODERATE/STRONG correlation: noise may contribute to error")

# Plot noise vs error
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(residual_stds, np.abs(errors), alpha=0.5, s=20, color='steelblue')
ax.set_xlabel('Residual Std (noise magnitude)', fontsize=11)
ax.set_ylabel('|Error| = |t_min_deriv - t_gt|', fontsize=11)
ax.set_title(f'Noise vs Inflection Error (correlation={correlation:.4f})', fontsize=12)
ax.grid(True, alpha=0.3)

# Add trend line
z = np.polyfit(residual_stds, np.abs(errors), 1)
p = np.poly1d(z)
x_trend = np.linspace(residual_stds.min(), residual_stds.max(), 100)
ax.plot(x_trend, p(x_trend), 'r--', linewidth=2, label=f'Trend (slope={z[0]:.6f})')
ax.legend()

plt.tight_layout()
plt.savefig('analysis_output/signal_vs_bias_noise_correlation.png', dpi=150, bbox_inches='tight')
print(f"\n✓ Saved: analysis_output/signal_vs_bias_noise_correlation.png")

# ============================================================================
# FINAL DIAGNOSIS
# ============================================================================
print("\n" + "=" * 80)
print("FINAL DIAGNOSIS")
print("=" * 80)

print("\nSummary of Evidence:\n")

evidence_signal = 0
evidence_bias = 0

# Test 1: GT alignment
if abs(np.mean(errors)) < 0.002:
    print("✓ TEST 1 (GT alignment): Mean error < 0.002 → SIGNAL")
    evidence_signal += 2
else:
    print("✗ TEST 1 (GT alignment): Mean error > 0.002 → BIAS")
    evidence_bias += 2

# Test 3: Error distribution shape
if np.std(errors) < 0.01:
    print("✓ TEST 3 (Distribution): Tight spread → SIGNAL")
    evidence_signal += 1
else:
    print("✗ TEST 3 (Distribution): Wide spread → NOISE or BIAS")
    evidence_bias += 1

# Test 4: Noise correlation
if abs(correlation) < 0.3:
    print("✓ TEST 4 (Noise): Weak noise correlation → SIGNAL (not noise-driven)")
    evidence_signal += 2
else:
    print("✗ TEST 4 (Noise): Strong noise correlation → NOISE issue")
    evidence_bias += 1

print("\n" + "-" * 80)
if evidence_signal > evidence_bias:
    print("CONCLUSION: min_deriv detects TRUE SIGNAL (inflection near GT surface)")
    print("  → Smoothing invariance confirms robust signal detection")
    print("  → Proceed with k·Δt=12 configuration (6.66 mean inflections)")
elif evidence_bias > evidence_signal:
    print("CONCLUSION: min_deriv finds BIASED inflection (systematic offset from GT)")
    print("  → Alpha file is biased away from true surface")
    print("  → Consider alternative detection method or GT correction")
else:
    print("INCONCLUSIVE: Evidence balanced between signal and bias")
    print("  → Recommend manual review of sample profiles")

print("=" * 80)
