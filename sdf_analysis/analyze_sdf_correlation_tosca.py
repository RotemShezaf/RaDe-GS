#!/usr/bin/env python3
"""
Analyze correlation between Gaussian center distance from the TOSCA cat0 GT mesh
and Gaussian properties (alpha-SDF, opacity, max_scale).

Unlike the polynomial surface case, the GT is a triangulated mesh (.off file),
so we use Open3D raycasting to compute point-to-mesh distance.

Usage:
    python analyze_sdf_correlation_tosca.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData
from scipy.stats import pearsonr, spearmanr

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OUTPUT_DIR   = Path("TrainData/TOSCA/SyntheticColmapData/blue_texture_old/cat0"
                    "/high_res/decoupled_appearance/output")
ITERATION    = 30000
GT_MESH_PATH = Path("TrainData/TOSCA/matlab/high_res_off_files/cat0.off")

OUT_DIR = Path("analysis_output/sdf_correlation_tosca")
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
    opacity   = 1.0 / (1.0 + np.exp(-np.array(v["opacity"])))
    scales    = np.exp(np.stack([np.array(v[f"scale_{i}"]) for i in range(3)], axis=1))
    max_scale  = scales.max(axis=1)
    mean_scale = scales.mean(axis=1)
    return opacity, max_scale, mean_scale


def compute_mesh_distance(xyz: np.ndarray, mesh_path: Path):
    """Unsigned point-to-mesh distance using Open3D raycasting (CPU)."""
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    mesh.compute_vertex_normals()

    scene = o3d.t.geometry.RaycastingScene()
    mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene.add_triangles(mesh_t)

    query = o3d.core.Tensor(xyz.astype(np.float32), dtype=o3d.core.Dtype.Float32)
    result = scene.compute_closest_points(query)
    closest = result["points"].numpy()          # (N, 3) closest points on mesh

    dist = np.linalg.norm(xyz.astype(np.float32) - closest, axis=1)

    # Sign: use pseudo-normal (dot product of (point - closest) with mesh normal at closest)
    # Simple approximation: check which side the point is on relative to the closest triangle normal
    normals_at_closest = result["primitive_normals"].numpy()   # (N, 3) face normals
    delta = xyz.astype(np.float32) - closest                   # vector from surface to point
    dot   = np.einsum("ij,ij->i", delta, normals_at_closest)   # positive = outside mesh
    sign  = np.sign(dot)
    sign[sign == 0] = 1.0
    return sign * dist


def correlation_str(a, b, label_a, label_b):
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    r,   p_r = pearsonr(a, b)
    rho, p_s = spearmanr(a, b)
    return (f"  {label_a} vs {label_b}: Pearson r={r:.3f} (p={p_r:.2e}), "
            f"Spearman ρ={rho:.3f} (p={p_s:.2e}), n={mask.sum()}")


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
sdf_path = OUTPUT_DIR / "point_cloud" / f"iteration_{ITERATION}" / "centers_sdf.ply"
pc_path  = OUTPUT_DIR / "point_cloud" / f"iteration_{ITERATION}" / "point_cloud.ply"

if not sdf_path.exists():
    print(f"ERROR: centers_sdf.ply not found at {sdf_path}")
    print("Run calculate_sdf.py first.")
    sys.exit(1)

print("Loading SDF PLY...")
xyz, sdf = load_sdf_ply(sdf_path)
print(f"  {len(sdf)} Gaussians loaded")

print("Loading Gaussian properties...")
opacity, max_scale, mean_scale = load_gaussian_props(pc_path)

print(f"Computing point-to-mesh distances against {GT_MESH_PATH} ...")
geo_dist = compute_mesh_distance(xyz, GT_MESH_PATH)
print(f"  Done.  min={geo_dist.min():.5f}  max={geo_dist.max():.5f}  "
      f"mean={geo_dist.mean():.5f}  std={geo_dist.std():.5f}")

# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
print("\n=== SDF distribution ===")
print(f"  min={sdf.min():.5f}  max={sdf.max():.5f}  mean={sdf.mean():.5f}  std={sdf.std():.5f}")
for label, lo, hi in [("near -0.5  (<-0.49)", -0.501, -0.49),
                       ("mid  (-0.49 to 0.0)",  -0.49,  0.0),
                       ("positive (>0.0)",        0.0,   0.501),
                       ("== +0.5 (unseen)",       0.499, 0.501)]:
    mask = (sdf > lo) & (sdf <= hi)
    print(f"  {label}: {mask.sum()} ({100*mask.mean():.1f}%)")

print("\n=== Geo distance distribution ===")
abs_dist = np.abs(geo_dist)
for thr in [0.005, 0.01, 0.02, 0.05, 0.10]:
    print(f"  |geo_dist| < {thr:.3f}: {(abs_dist < thr).mean()*100:.1f}%")

print("\n=== Correlation Statistics ===")
print(correlation_str(geo_dist, sdf,       "signed_geo_dist", "alpha_sdf"))
print(correlation_str(geo_dist, opacity,   "signed_geo_dist", "opacity"))
print(correlation_str(geo_dist, max_scale, "signed_geo_dist", "max_scale"))
print(correlation_str(sdf,      opacity,   "alpha_sdf",       "opacity"))
print(correlation_str(sdf,      max_scale, "alpha_sdf",       "max_scale"))

print("\n=== Correlation restricted to near-surface Gaussians ===")
for thresh in [0.005, 0.01, 0.02, 0.05]:
    mask = abs_dist < thresh
    if mask.sum() < 100:
        continue
    r,   _ = pearsonr(geo_dist[mask], sdf[mask])
    rho, _ = spearmanr(geo_dist[mask], sdf[mask])
    unsaturated = (sdf[mask] > -0.49).mean()
    print(f"  |geo_dist| < {thresh:.3f}: n={mask.sum()},  "
          f"Pearson r={r:.3f},  Spearman ρ={rho:.3f},  "
          f"unsaturated_sdf={100*unsaturated:.1f}%")

print("\n=== Floater Detection ===")
SDF_FLOATER_THRESH  = 0.0
DIST_FLOATER_THRESH = 0.05   # larger threshold for 3D object (different scale than polynomial)
floater_mask = (sdf > SDF_FLOATER_THRESH) & (abs_dist > DIST_FLOATER_THRESH)
surface_mask = ~floater_mask
print(f"  Thresholds: sdf > {SDF_FLOATER_THRESH}, |geo_dist| > {DIST_FLOATER_THRESH}")
print(f"  Floaters: {floater_mask.sum()} / {len(sdf)} ({100*floater_mask.mean():.2f}%)")
if floater_mask.sum() > 0:
    print(f"  Floater props:  opacity={opacity[floater_mask].mean():.3f}  "
          f"max_scale={max_scale[floater_mask].mean():.4f}")
print(f"  Surface props:  opacity={opacity[surface_mask].mean():.3f}  "
      f"max_scale={max_scale[surface_mask].mean():.4f}")

# SDF-only sweep
print("\n  SDF-only sweep (fraction that are geometrically far):")
for sdf_thr in [0.0, -0.1, -0.2, -0.3, -0.4]:
    cand = sdf > sdf_thr
    if cand.sum() == 0:
        continue
    true_far = (abs_dist[cand] > DIST_FLOATER_THRESH).mean()
    print(f"    sdf > {sdf_thr:+.1f}: {cand.sum():5d} candidates, "
          f"{100*true_far:.1f}% are geometrically far (|dist|>{DIST_FLOATER_THRESH})")

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
SUBSAMPLE = 20_000
rng = np.random.default_rng(42)

def subsample(*arrs, n=SUBSAMPLE):
    idx = rng.choice(len(arrs[0]), size=min(n, len(arrs[0])), replace=False)
    return [a[idx] for a in arrs]

print("\nGenerating plots...")

# Fig 1: geo_dist vs alpha_sdf
fig, ax = plt.subplots(figsize=(6, 5))
gd_s, sdf_s = subsample(geo_dist, sdf)
ax.scatter(gd_s, sdf_s, s=2, alpha=0.3, c="steelblue", rasterized=True)
r, _ = pearsonr(geo_dist, sdf)
rho, _ = spearmanr(geo_dist, sdf)
ax.set_xlabel("Signed distance to GT mesh (+outside, -inside)")
ax.set_ylabel("Alpha-SDF")
ax.set_title(f"cat0  geo_dist vs alpha_sdf\nPearson r={r:.3f}  Spearman ρ={rho:.3f}")
ax.axhline(0, color="k", lw=0.5, ls="--")
ax.axvline(0, color="k", lw=0.5, ls="--")
fig.tight_layout()
fig.savefig(str(OUT_DIR / "geo_dist_vs_alpha_sdf.png"), dpi=150)
plt.close(fig)

# Fig 2: geo_dist vs opacity and max_scale
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
gd_s, op_s, sc_s = subsample(geo_dist, opacity, max_scale)
r0, _ = pearsonr(geo_dist, opacity)
axes[0].scatter(gd_s, op_s, s=2, alpha=0.3, c="steelblue", rasterized=True)
axes[0].set_xlabel("Signed distance to GT mesh")
axes[0].set_ylabel("Opacity")
axes[0].set_title(f"geo_dist vs opacity (r={r0:.3f})")
r1, _ = pearsonr(geo_dist, max_scale)
axes[1].scatter(gd_s, sc_s, s=2, alpha=0.3, c="darkorange", rasterized=True)
axes[1].set_xlabel("Signed distance to GT mesh")
axes[1].set_ylabel("Max scale")
axes[1].set_title(f"geo_dist vs max_scale (r={r1:.3f})")
fig.suptitle("cat0 — all Gaussians")
fig.tight_layout()
fig.savefig(str(OUT_DIR / "geo_dist_vs_opacity_scale.png"), dpi=150)
plt.close(fig)

# Fig 3: SDF distribution
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(sdf, bins=200, density=True, color="steelblue", alpha=0.8)
ax.set_xlabel("Alpha-SDF value")
ax.set_ylabel("Density")
ax.set_title("cat0 — Alpha-SDF distribution")
fig.tight_layout()
fig.savefig(str(OUT_DIR / "sdf_distribution.png"), dpi=150)
plt.close(fig)

# Fig 4: Geo-dist distribution
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(geo_dist, bins=200, density=True, color="darkorange", alpha=0.8)
ax.set_xlabel("Signed distance to GT mesh (+outside, -inside)")
ax.set_ylabel("Density")
ax.set_title("cat0 — Signed geo-distance distribution")
fig.tight_layout()
fig.savefig(str(OUT_DIR / "geo_dist_distribution.png"), dpi=150)
plt.close(fig)

# Fig 5: floater detection scatter + scale histogram
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
gd_s2, sdf_s2, fl_s2 = subsample(abs_dist, sdf, floater_mask.astype(float))
c = np.where(fl_s2 > 0.5, "red", "steelblue")
axes[0].scatter(gd_s2, sdf_s2, s=3, alpha=0.3, c=c, rasterized=True)
axes[0].axhline(SDF_FLOATER_THRESH, color="red", lw=1, ls="--",
                label=f"sdf={SDF_FLOATER_THRESH}")
axes[0].axvline(DIST_FLOATER_THRESH, color="orange", lw=1, ls="--",
                label=f"|dist|={DIST_FLOATER_THRESH}")
axes[0].set_xlabel("|Geo distance| to GT mesh")
axes[0].set_ylabel("Alpha-SDF")
axes[0].set_title(f"Floater detection  (red={floater_mask.sum()})")
axes[0].legend(fontsize=8)

bins_sc = np.linspace(0, np.percentile(max_scale, 99), 60)
if floater_mask.sum() > 0:
    axes[1].hist(max_scale[floater_mask], bins=bins_sc, density=True,
                 alpha=0.7, color="red", label=f"floaters ({floater_mask.sum()})")
axes[1].hist(max_scale[surface_mask], bins=bins_sc, density=True,
             alpha=0.5, color="steelblue", label=f"surface ({surface_mask.sum()})")
axes[1].set_xlabel("Max scale")
axes[1].set_ylabel("Density")
axes[1].set_title("Max scale: floaters vs surface")
axes[1].legend(fontsize=8)
fig.suptitle(f"cat0 — floater detection (sdf>{SDF_FLOATER_THRESH}, |dist|>{DIST_FLOATER_THRESH})")
fig.tight_layout()
fig.savefig(str(OUT_DIR / "floater_detection.png"), dpi=150)
plt.close(fig)

print(f"\nPlots saved to {OUT_DIR}/")
print("Done.")
