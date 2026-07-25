#!/usr/bin/env python3
"""
Analyze correlation between Gaussian center distance from the Hyperbolic Paraboloid
surface and Gaussian properties (scale, opacity) and the computed alpha-SDF.

For each level/light, this script:
  1. Loads centers_sdf.ply  (alpha-based SDF)
  2. Loads point_cloud.ply  (opacity, scale per Gaussian)
  3. Computes geometric distance from each Gaussian center to the GT mesh
  4. Plots and prints correlation statistics
"""

import os
import sys
from pathlib import Path

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, str(Path("GenerateData").resolve()))
from utils.geodesic_mesh_utils import project_gaussians_to_surface

# ---------------------------------------------------------------------------
# Config (overridable via CLI)
# ---------------------------------------------------------------------------
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--surface",   default="HyperbolicParaboloid")
_parser.add_argument("--levels",    default="02,03,04")
_parser.add_argument("--lights",    default="0,1,2,3,4")
_parser.add_argument("--iteration", default=30000, type=int)
_parser.add_argument("--ply_suffix", default="",
                     help="Suffix in centers_sdf_{suffix}.ply (default: '' = centers_sdf.ply)")
_parser.add_argument("--out_dir",   default=None)
_args, _ = _parser.parse_known_args()

SURFACE_TYPE = _args.surface
LEVELS       = _args.levels.split(",")
LIGHTS       = _args.lights.split(",")
ITERATION    = _args.iteration
PLY_SUFFIX   = _args.ply_suffix
PLY_NAME     = f"centers_sdf{'_' + PLY_SUFFIX if PLY_SUFFIX else ''}.ply"

SYNTH_BASE = Path(f"TrainData/Polynomial/SyntheticColmapData/blue_texture/{SURFACE_TYPE}")

_out_default = f"analysis_output/sdf_correlation_{SURFACE_TYPE}"
OUT_DIR = Path(_args.out_dir if _args.out_dir else _out_default)
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_sdf_ply(path: Path):
    p = PlyData.read(str(path))
    v = p["vertex"]
    xyz = np.stack([np.array(v["x"]), np.array(v["y"]), np.array(v["z"])], axis=1)
    sdf = np.array(v["sdf"])
    return xyz, sdf


def load_gaussian_props(path: Path):
    p = PlyData.read(str(path))
    v = p["vertex"]
    opacity = 1.0 / (1.0 + np.exp(-np.array(v["opacity"])))  # sigmoid
    scales  = np.exp(np.stack([np.array(v[f"scale_{i}"]) for i in range(3)], axis=1))
    max_scale = scales.max(axis=1)
    mean_scale = scales.mean(axis=1)
    return opacity, max_scale, mean_scale


def _surface_outward_normal(proj: np.ndarray, surface_type: str) -> np.ndarray:
    """Unit outward normals of z=f(x,y) at projected points.

    'Outward' = gradient of F(x,y,z) = z - f(x,y), pointing toward z > f(x,y).
    N = (-∂f/∂x, -∂f/∂y, 1) / ||…||
    """
    px, py = proj[:, 0], proj[:, 1]
    if surface_type == 'Paraboloid':
        nx, ny = -2.0 * px, -2.0 * py
    elif surface_type == 'Saddle':
        nx, ny = -2.0 * px, 2.0 * py
    elif surface_type == 'HyperbolicParaboloid':
        # f = x²-y²+xy; ∂f/∂x = 2x+y, ∂f/∂y = x-2y
        nx = -(2.0 * px + py)
        ny = -(px - 2.0 * py)
    else:
        raise ValueError(f"Unknown surface_type: '{surface_type}'")
    nz = np.ones(len(px), dtype=np.float64)
    n = np.stack([np.asarray(nx, np.float64), np.asarray(ny, np.float64), nz], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return n.astype(np.float32)


def compute_signed_geo_dist(xyz: np.ndarray) -> np.ndarray:
    """Signed point-to-surface distance using outward-normal dot product.

    Sign convention: positive if (p - proj(p)) · N(proj(p)) > 0  (outside/above).
    This is correct for curved surfaces where z-difference can misclassify points.
    """
    projected = project_gaussians_to_surface(xyz, SURFACE_TYPE)
    diff = xyz.astype(np.float64) - projected.astype(np.float64)
    dist = np.linalg.norm(diff, axis=1)
    normal = _surface_outward_normal(projected, SURFACE_TYPE).astype(np.float64)
    dot = np.einsum('ij,ij->i', diff, normal)
    sign = np.sign(dot)
    sign[sign == 0] = 1.0
    return sign * dist


def correlation_str(a, b, label_a, label_b):
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    r, p_r = pearsonr(a, b)
    rho, p_s = spearmanr(a, b)
    return (f"  {label_a} vs {label_b}: Pearson r={r:.3f} (p={p_r:.2e}), "
            f"Spearman ρ={rho:.3f} (p={p_s:.2e}), n={mask.sum()}")


# ---------------------------------------------------------------------------
# Collect data
# ---------------------------------------------------------------------------
print("Loading data...")

rows = []  # list of dicts, one per Gaussian (subsampled)
level_summaries = {}  # level -> aggregated arrays

for level in LEVELS:
    level_geo_dists, level_sdfs, level_opacities, level_max_scales = [], [], [], []

    for light in LIGHTS:
        sdf_path = SYNTH_BASE / f"level_{level}" / f"light_{light}" / "output" / \
                   "point_cloud" / f"iteration_{ITERATION}" / PLY_NAME
        pc_path  = SYNTH_BASE / f"level_{level}" / f"light_{light}" / "output" / \
                   "point_cloud" / f"iteration_{ITERATION}" / "point_cloud.ply"
        if not sdf_path.exists():
            print(f"  SKIP level={level} light={light}: no {PLY_NAME}")
            continue

        xyz, sdf    = load_sdf_ply(sdf_path)
        opacity, max_scale, _ = load_gaussian_props(pc_path)
        geo_dist    = compute_signed_geo_dist(xyz)

        level_geo_dists.append(geo_dist)
        level_sdfs.append(sdf)
        level_opacities.append(opacity)
        level_max_scales.append(max_scale)

        print(f"  level={level} light={light}: n={len(sdf)}, "
              f"geo_dist mean={geo_dist.mean():.4f} max={geo_dist.max():.4f}, "
              f"sdf mean={sdf.mean():.4f}")

    if not level_geo_dists:
        continue

    level_summaries[level] = {
        "geo_dist":  np.concatenate(level_geo_dists),
        "sdf":       np.concatenate(level_sdfs),
        "opacity":   np.concatenate(level_opacities),
        "max_scale": np.concatenate(level_max_scales),
    }


# ---------------------------------------------------------------------------
# Print correlation statistics
# ---------------------------------------------------------------------------
print("\n=== Correlation Statistics ===")
all_geo_dist, all_sdf, all_opacity, all_max_scale = [], [], [], []
for level, d in level_summaries.items():
    print(f"\n-- Level {level} (n={len(d['sdf'])}) --")
    print(correlation_str(d["geo_dist"], d["sdf"],       "signed_geo_dist", "alpha_sdf"))
    print(correlation_str(d["geo_dist"], d["opacity"],   "signed_geo_dist", "opacity"))
    print(correlation_str(d["geo_dist"], d["max_scale"], "signed_geo_dist", "max_scale"))
    print(correlation_str(d["sdf"],      d["opacity"],   "alpha_sdf","opacity"))
    print(correlation_str(d["sdf"],      d["max_scale"], "alpha_sdf","max_scale"))
    all_geo_dist.append(d["geo_dist"])
    all_sdf.append(d["sdf"])
    all_opacity.append(d["opacity"])
    all_max_scale.append(d["max_scale"])

if all_geo_dist:
    all_geo_dist  = np.concatenate(all_geo_dist)
    all_sdf       = np.concatenate(all_sdf)
    all_opacity   = np.concatenate(all_opacity)
    all_max_scale = np.concatenate(all_max_scale)
    print(f"\n-- ALL LEVELS COMBINED (n={len(all_sdf)}) --")
    print(correlation_str(all_geo_dist, all_sdf,       "signed_geo_dist", "alpha_sdf"))
    print(correlation_str(all_geo_dist, all_opacity,   "signed_geo_dist", "opacity"))
    print(correlation_str(all_geo_dist, all_max_scale, "signed_geo_dist", "max_scale"))
    print(correlation_str(all_sdf,      all_opacity,   "alpha_sdf","opacity"))
    print(correlation_str(all_sdf,      all_max_scale, "alpha_sdf","max_scale"))

    # ---- SDF quality vs GT geometric distance ----------------------------
    print("\n=== SDF Quality vs GT Geometric Distance ===")
    n_total = len(all_sdf)
    inf_mask = ~np.isfinite(all_sdf)
    n_inf = int(inf_mask.sum())
    print(f"  Floater rate (inf SDF):     {n_inf}/{n_total} ({100*n_inf/n_total:.2f}%)")
    finite = ~inf_mask
    if finite.any():
        sdf_f = all_sdf[finite]
        gd_f  = all_geo_dist[finite]
        # Sign accuracy: do alpha_sdf and signed_geo_dist agree on inside/outside?
        # Convention: alpha_sdf = 0.5 - alpha_int, so positive = outside (above surface).
        sign_agree = (np.sign(sdf_f) == np.sign(gd_f))
        # Exclude exact zeros from denominator-of-zero noise
        nz = (sdf_f != 0) & (gd_f != 0)
        sign_acc = sign_agree[nz].mean() if nz.any() else float('nan')
        print(f"  Sign accuracy (finite):     {100*sign_acc:.2f}% (n={int(nz.sum())})")
        # Magnitude correlation
        from scipy.stats import pearsonr as _pr, spearmanr as _sr
        mag_r, _   = _pr(np.abs(sdf_f), np.abs(gd_f))
        mag_rho, _ = _sr(np.abs(sdf_f), np.abs(gd_f))
        print(f"  Magnitude correlation:      Pearson r={mag_r:.3f}  Spearman ρ={mag_rho:.3f}")
        # MAE between |alpha_sdf| and |geo_dist|
        mae_abs = np.mean(np.abs(np.abs(sdf_f) - np.abs(gd_f)))
        print(f"  MAE(|alpha_sdf|, |geo_dist|): {mae_abs:.4f}")
        # MAE between signed alpha_sdf and signed geo_dist
        mae_signed = np.mean(np.abs(sdf_f - gd_f))
        print(f"  MAE(alpha_sdf, geo_dist):     {mae_signed:.4f}")
        # Near-surface MAE
        for thr in [0.005, 0.01, 0.02, 0.05]:
            m = np.abs(gd_f) < thr
            if m.sum() < 100:
                continue
            mae_near = np.mean(np.abs(sdf_f[m] - gd_f[m]))
            sign_acc_near = (np.sign(sdf_f[m]) == np.sign(gd_f[m])).mean()
            print(f"    |geo_dist|<{thr:.3f}: n={int(m.sum()):6d}  "
                  f"MAE={mae_near:.4f}  sign_acc={100*sign_acc_near:.1f}%")

    # ---- Saturation analysis ----
    print("\n=== Alpha-SDF saturation analysis ===")
    for label, lo, hi in [("sdf == -0.5 (min)", -0.501, -0.499),
                           ("sdf near -0.5 (<-0.49)", -0.501, -0.49),
                           ("sdf unsaturated (>-0.49)", -0.49, 0.501)]:
        mask = (all_sdf > lo) & (all_sdf <= hi)
        print(f"  {label}: {mask.sum()} ({100*mask.mean():.1f}%)")

    print("\n=== Correlation restricted to near-surface Gaussians ===")
    abs_dist = np.abs(all_geo_dist)
    for thresh in [0.005, 0.01, 0.02, 0.05]:
        mask = abs_dist < thresh
        if mask.sum() < 100:
            continue
        r, _ = pearsonr(all_geo_dist[mask], all_sdf[mask])
        rho, _ = spearmanr(all_geo_dist[mask], all_sdf[mask])
        # fraction of sdf values that are NOT saturated in this subset
        unsaturated = (all_sdf[mask] > -0.49).mean()
        print(f"  |geo_dist| < {thresh:.3f}: n={mask.sum()}, "
              f"Pearson r={r:.3f}, Spearman ρ={rho:.3f}, "
              f"unsaturated_sdf={100*unsaturated:.1f}%")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
print("\nGenerating plots...")

SUBSAMPLE = 20_000  # avoid overplotting

def subsample(*arrs, n=SUBSAMPLE):
    idx = np.random.default_rng(42).choice(len(arrs[0]), size=min(n, len(arrs[0])), replace=False)
    return [a[idx] for a in arrs]


colors = {"02": "#1f77b4", "03": "#ff7f0e", "04": "#2ca02c"}

# ---- Figure 1: geo_dist vs alpha_sdf, one panel per level ----
fig, axes = plt.subplots(1, len(level_summaries), figsize=(5 * len(level_summaries), 4), squeeze=False)
for ax, (level, d) in zip(axes[0], level_summaries.items()):
    gd, sdf = subsample(d["geo_dist"], d["sdf"])
    ax.scatter(gd, sdf, s=2, alpha=0.3, c=colors[level], rasterized=True)
    r, _ = pearsonr(d["geo_dist"], d["sdf"])
    ax.set_xlabel("Signed geometric distance to GT surface (+above, -below)")
    ax.set_ylabel("Alpha-SDF value")
    ax.set_title(f"Level {level}  (r={r:.3f})")
    ax.axhline(0, color="k", lw=0.5, ls="--")
    ax.axvline(0, color="k", lw=0.5, ls="--")
fig.suptitle("Signed Gaussian distance to GT surface  vs  alpha-SDF")
fig.tight_layout()
fig.savefig(str(OUT_DIR / "geo_dist_vs_alpha_sdf.png"), dpi=150)
plt.close(fig)

# ---- Figure 2: geo_dist vs opacity and max_scale, all levels ----
if all_geo_dist is not None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    gd_s, op_s, sc_s = subsample(all_geo_dist, all_opacity, all_max_scale)
    axes[0].scatter(gd_s, op_s, s=2, alpha=0.3, c="steelblue", rasterized=True)
    r0, _ = pearsonr(all_geo_dist, all_opacity)
    axes[0].set_xlabel("Signed geometric distance to GT surface")
    axes[0].set_ylabel("Opacity (sigmoid)")
    axes[0].set_title(f"signed_geo_dist vs opacity  (r={r0:.3f})")

    axes[1].scatter(gd_s, sc_s, s=2, alpha=0.3, c="darkorange", rasterized=True)
    r1, _ = pearsonr(all_geo_dist, all_max_scale)
    axes[1].set_xlabel("Signed geometric distance to GT surface")
    axes[1].set_ylabel("Max scale (world units)")
    axes[1].set_title(f"signed_geo_dist vs max_scale  (r={r1:.3f})")

    fig.suptitle("All levels combined")
    fig.tight_layout()
    fig.savefig(str(OUT_DIR / "geo_dist_vs_opacity_scale.png"), dpi=150)
    plt.close(fig)

# ---- Figure 3: distribution of geo_dist per level ----
fig, ax = plt.subplots(figsize=(8, 4))
for level, d in level_summaries.items():
    ax.hist(d["geo_dist"], bins=200, density=True, alpha=0.6,
            label=f"level {level}", color=colors[level])
ax.set_xlabel("Signed geometric distance to GT surface (+above, -below)")
ax.set_ylabel("Density")
ax.set_title("Distribution of signed Gaussian-center distances to GT surface")
ax.legend()
fig.tight_layout()
fig.savefig(str(OUT_DIR / "geo_dist_distribution.png"), dpi=150)
plt.close(fig)

# ---- Figure 4: cumulative fraction within threshold ----
fig, ax = plt.subplots(figsize=(8, 4))
thresholds = np.linspace(-0.2, 0.2, 500)
for level, d in level_summaries.items():
    fracs = [(d["geo_dist"] < t).mean() for t in thresholds]
    ax.plot(thresholds, fracs, label=f"level {level}", color=colors[level])
ax.set_xlabel("Signed distance threshold")
ax.set_ylabel("Fraction of Gaussians within threshold")
ax.set_title("Cumulative % of Gaussians near GT surface")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(str(OUT_DIR / "geo_dist_cumulative.png"), dpi=150)
plt.close(fig)

# ---- Figure 5: binned stats - mean opacity & max_scale vs geo_dist ----
if all_geo_dist is not None:
    bins = np.percentile(all_geo_dist, np.linspace(0, 100, 31))
    bins = np.unique(bins)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    mean_op   = [all_opacity[(all_geo_dist >= bins[i]) & (all_geo_dist < bins[i+1])].mean()
                 for i in range(len(bins)-1)]
    mean_sc   = [all_max_scale[(all_geo_dist >= bins[i]) & (all_geo_dist < bins[i+1])].mean()
                 for i in range(len(bins)-1)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(bin_centers, mean_op, marker="o", ms=4)
    axes[0].set_xlabel("Signed geometric distance to GT surface")
    axes[0].set_ylabel("Mean opacity")
    axes[0].set_title("Opacity vs signed distance (binned means)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(bin_centers, mean_sc, marker="o", ms=4, color="darkorange")
    axes[1].set_xlabel("Signed geometric distance to GT surface")
    axes[1].set_ylabel("Mean max scale")
    axes[1].set_title("Max scale vs signed distance (binned means)")
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("All levels combined")
    fig.tight_layout()
    fig.savefig(str(OUT_DIR / "binned_stats_vs_geo_dist.png"), dpi=150)
    plt.close(fig)

# ---- Figure 6: floater detection — sdf vs |geo_dist| 2D scatter ----
# Floater criterion: high alpha-SDF (not opaque from any view) AND far from GT surface.
# Thresholds chosen to highlight the top-right quadrant.
SDF_FLOATER_THRESH    = 0.0   # sdf > 0  → not fully opaque
DIST_FLOATER_THRESH   = 0.01  # |geo_dist| > 10 mm from surface

if all_geo_dist is not None:
    abs_dist   = np.abs(all_geo_dist)
    floater_mask = (all_sdf > SDF_FLOATER_THRESH) & (abs_dist > DIST_FLOATER_THRESH)
    surface_mask = ~floater_mask

    print("\n=== Floater Detection ===")
    print(f"  Thresholds: sdf > {SDF_FLOATER_THRESH}, |geo_dist| > {DIST_FLOATER_THRESH}")
    print(f"  Floaters detected: {floater_mask.sum()} / {len(all_sdf)} "
          f"({100*floater_mask.mean():.2f}%)")
    if floater_mask.sum() > 0:
        print(f"  Floater properties:  mean opacity={all_opacity[floater_mask].mean():.3f}  "
              f"mean max_scale={all_max_scale[floater_mask].mean():.4f}")
        print(f"  Surface properties:  mean opacity={all_opacity[surface_mask].mean():.3f}  "
              f"mean max_scale={all_max_scale[surface_mask].mean():.4f}")

    # Also sweep SDF threshold to show precision-recall trade-off
    print("\n  SDF-only floater candidates (|geo_dist| > 0.01):")
    for sdf_thr in [0.0, -0.1, -0.2, -0.3, -0.4]:
        cand = all_sdf > sdf_thr
        if cand.sum() == 0:
            continue
        true_far = (abs_dist[cand] > DIST_FLOATER_THRESH).mean()
        print(f"    sdf > {sdf_thr:+.1f}: {cand.sum():5d} candidates, "
              f"{100*true_far:.1f}% are geometrically far (|dist|>{DIST_FLOATER_THRESH})")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: scatter sdf vs abs geo_dist, floaters highlighted
    gd_s2, sdf_s2, fl_s2 = subsample(abs_dist, all_sdf, floater_mask.astype(float))
    c = np.where(fl_s2 > 0.5, "red", "steelblue")
    axes[0].scatter(gd_s2, sdf_s2, s=3, alpha=0.3, c=c, rasterized=True)
    axes[0].axhline(SDF_FLOATER_THRESH, color="red", lw=1, ls="--", label=f"sdf={SDF_FLOATER_THRESH}")
    axes[0].axvline(DIST_FLOATER_THRESH, color="orange", lw=1, ls="--",
                    label=f"|dist|={DIST_FLOATER_THRESH}")
    axes[0].set_xlabel("|Geo distance| to GT surface")
    axes[0].set_ylabel("Alpha-SDF")
    axes[0].set_title(f"Floater detection  (red={floater_mask.sum()} floaters)")
    axes[0].legend(fontsize=8)

    # Right: max_scale distribution — floaters vs surface
    bins_sc = np.linspace(0, np.percentile(all_max_scale, 99), 60)
    if floater_mask.sum() > 0:
        axes[1].hist(all_max_scale[floater_mask], bins=bins_sc, density=True,
                     alpha=0.7, color="red", label=f"floaters ({floater_mask.sum()})")
    axes[1].hist(all_max_scale[surface_mask], bins=bins_sc, density=True,
                 alpha=0.5, color="steelblue", label=f"surface ({surface_mask.sum()})")
    axes[1].set_xlabel("Max scale (world units)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Max scale: floaters vs surface Gaussians")
    axes[1].legend(fontsize=8)

    fig.suptitle("Floater detection  (sdf > 0  AND  |geo_dist| > 0.01)")
    fig.tight_layout()
    fig.savefig(str(OUT_DIR / "floater_detection.png"), dpi=150)
    plt.close(fig)

print(f"\nPlots saved to {OUT_DIR}/")
print("Done.")
