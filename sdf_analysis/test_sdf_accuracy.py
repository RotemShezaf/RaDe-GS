#!/usr/bin/env python3
"""Evaluate accuracy of computed Gaussian-center SDF values against ground truth.

Loads ``centers_sdf.ply`` (produced by ``calculate_sdf.py``) and computes
accuracy metrics against a ground-truth signed distance:

- ``--mesh_path``    : signed distance computed via Open3D raycasting
                       (for TOSCA or any triangle mesh).
- ``--surface_type`` : analytical signed distance to a polynomial surface
                       (Paraboloid / Saddle / HyperbolicParaboloid).

Metrics printed and saved to ``sdf_accuracy.json``:
  - Global: RMSE, MAE, Pearson r, Spearman ρ  (finite predictions only)
  - Sign accuracy: % correct inside/outside classification
  - Near-surface subset (|gt| < floater_thresh/5): RMSE, MAE, sign accuracy
  - Inside/outside split: RMSE and MAE separately for gt<0 and gt>0 subsets
  - Floater detection P/R/F1 at multiple thresholds
    (ground-truth floater = |gt_sdf| > floater_thresh)

Plots saved to ``<model_path>/point_cloud/iteration_N/sdf_plots/``:
  1. Predicted vs GT scatter (density-coloured)
  2. Error histogram  (predicted - gt)
  3. Abs-error vs |gt_sdf| (binned mean ± std)
  4. 3D sign-error map (Gaussian centers coloured correct/wrong)
  5. Floater precision-recall curve

Usage::

    python test_sdf_accuracy.py -m <model_path> --surface_type HyperbolicParaboloid
    python test_sdf_accuracy.py -m <model_path> --mesh_path TrainData/TOSCA/...cat0.off
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from plyfile import PlyData
from scipy.stats import pearsonr, spearmanr


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(description="Evaluate SDF accuracy against GT")
    p.add_argument("-m", "--model_path", required=True,
                   help="Path to the Gaussian model output directory.")
    p.add_argument("--iteration", default=-1, type=int,
                   help="Iteration to evaluate (default: highest available).")
    p.add_argument("--mesh_path", default=None,
                   help="Path to a GT triangle mesh (.off / .ply / .obj) for "
                        "signed distance computation via Open3D raycasting.")
    p.add_argument("--surface_type", default=None,
                   help="Polynomial surface type for analytical GT SDF: "
                        "Paraboloid, Saddle, or HyperbolicParaboloid.")
    p.add_argument("--floater_thresh", default=0.05, type=float,
                   help="GT distance threshold above which a Gaussian is "
                        "considered a floater (default: 0.05).")
    p.add_argument("--ply_name", default="centers_sdf.ply",
                   help="Name of the SDF PLY inside iteration_<N>/ "
                        "(default: centers_sdf.ply). Use this to evaluate "
                        "sweep variants like centers_sdf_modeC.ply.")
    p.add_argument("--json_name", default="sdf_accuracy.json",
                   help="Output JSON filename (default: sdf_accuracy.json).")
    p.add_argument("--floater_max_pred_over_scale", default=None, type=float,
                   help="Post-filter: any prediction with |pred_sdf| > K * "
                        "max_scale is reclassified as a floater (set to inf) "
                        "BEFORE all metric computation. Default None = no filter. "
                        "Use e.g. 5.0 to drop only the worst phantom-bracket-boundary "
                        "hits (recommended for Mode A on cat0).")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Iteration resolution
# ---------------------------------------------------------------------------

def _resolve_iteration(model_path: str, iteration: int) -> int:
    pc_dir = Path(model_path) / "point_cloud"
    iters = []
    for d in pc_dir.iterdir():
        if d.is_dir() and d.name.startswith("iteration_"):
            try:
                iters.append(int(d.name.split("_", 1)[1]))
            except ValueError:
                continue
    if not iters:
        raise FileNotFoundError(f"No iteration_* sub-folders under {pc_dir}")
    if iteration is None or iteration < 0:
        return max(iters)
    return iteration


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_sdf_ply(path: Path):
    """Return (xyz, sdf) arrays; inf entries preserved (floater predictions)."""
    p = PlyData.read(str(path))
    v = p["vertex"]
    xyz = np.stack([np.array(v["x"]), np.array(v["y"]), np.array(v["z"])], axis=1)
    sdf = np.array(v["sdf"], dtype=np.float32)
    return xyz, sdf


def _load_gaussian_scales(path: Path):
    """Return per-Gaussian (min, mean, max) scales from point_cloud.ply.

    3DGS stores log-scales in ``scale_0/1/2``; convert to metric scales via exp.
    """
    p = PlyData.read(str(path))
    v = p["vertex"]
    s0 = np.array(v["scale_0"], dtype=np.float32)
    s1 = np.array(v["scale_1"], dtype=np.float32)
    s2 = np.array(v["scale_2"], dtype=np.float32)
    scales = np.exp(np.stack([s0, s1, s2], axis=1))
    return scales.min(axis=1), scales.mean(axis=1), scales.max(axis=1)


# ---------------------------------------------------------------------------
# GT SDF computation
# ---------------------------------------------------------------------------

def _gt_sdf_mesh(xyz: np.ndarray, mesh_path: str) -> np.ndarray:
    """Signed distance to a triangle mesh using Open3D raycasting."""
    import open3d as o3d
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    mesh.compute_vertex_normals()
    scene = o3d.t.geometry.RaycastingScene()
    mesh_t = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene.add_triangles(mesh_t)
    query = o3d.core.Tensor(xyz.astype(np.float32), dtype=o3d.core.Dtype.Float32)
    result = scene.compute_closest_points(query)
    closest = result["points"].numpy()
    dist = np.linalg.norm(xyz.astype(np.float32) - closest, axis=1)
    normals = result["primitive_normals"].numpy()
    delta = xyz.astype(np.float32) - closest
    dot = np.einsum("ij,ij->i", delta, normals)
    sign = np.sign(dot)
    sign[sign == 0] = 1.0
    return (sign * dist).astype(np.float32)


def _surface_outward_normal(proj: np.ndarray, surface_type: str) -> np.ndarray:
    px, py = proj[:, 0], proj[:, 1]
    if surface_type == "Paraboloid":
        nx, ny = -2.0 * px, -2.0 * py
    elif surface_type == "Saddle":
        nx, ny = -2.0 * px, 2.0 * py
    elif surface_type == "HyperbolicParaboloid":
        nx = -(2.0 * px + py)
        ny = -(px - 2.0 * py)
    else:
        raise ValueError(f"Unknown surface_type: {surface_type!r}")
    nz = np.ones(len(px), dtype=np.float64)
    n = np.stack([np.asarray(nx, np.float64), np.asarray(ny, np.float64), nz], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return n.astype(np.float32)


def _gt_sdf_polynomial(xyz: np.ndarray, surface_type: str) -> np.ndarray:
    """Analytical signed distance to a polynomial surface z = f(x, y)."""
    sys.path.insert(0, str(Path(__file__).parent / "GenerateData"))
    from utils.geodesic_mesh_utils import project_gaussians_to_surface  # noqa: E402

    projected = project_gaussians_to_surface(xyz, surface_type)
    diff = xyz.astype(np.float64) - projected.astype(np.float64)
    dist = np.linalg.norm(diff, axis=1)
    normal = _surface_outward_normal(projected, surface_type).astype(np.float64)
    dot = np.einsum("ij,ij->i", diff, normal)
    sign = np.sign(dot)
    sign[sign == 0] = 1.0
    return (sign * dist).astype(np.float32)


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _mae(a, b):
    return float(np.mean(np.abs(a - b)))


def _pearson_spearman(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 5:
        return float("nan"), float("nan")
    r, _ = pearsonr(a[mask], b[mask])
    rho, _ = spearmanr(a[mask], b[mask])
    return float(r), float(rho)


def _floater_pr_f1(pred_inf: np.ndarray, gt_floater: np.ndarray):
    """P/R/F1 for binary floater detection (pred_inf = predicted as inf)."""
    tp = (pred_inf & gt_floater).sum()
    fp = (pred_inf & ~gt_floater).sum()
    fn = (~pred_inf & gt_floater).sum()
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec  = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def _sign_diagnostics(pred_finite: np.ndarray, gt_finite: np.ndarray) -> dict:
    """Return sign diagnostics robust to inside/outside imbalance."""
    pred_sign = np.sign(pred_finite)
    gt_sign = np.sign(gt_finite)
    sign_acc = float((pred_sign == gt_sign).mean())

    inside = gt_finite < 0
    outside = gt_finite > 0
    inside_acc = float((pred_sign[inside] == gt_sign[inside]).mean()) if inside.any() else float("nan")
    outside_acc = float((pred_sign[outside] == gt_sign[outside]).mean()) if outside.any() else float("nan")

    bal = float(np.nanmean([inside_acc, outside_acc]))

    pred_neg = pred_finite < 0
    pred_pos = pred_finite > 0
    tp = int(np.logical_and(pred_neg, inside).sum())
    fn = int(np.logical_and(pred_pos, inside).sum())
    tn = int(np.logical_and(pred_pos, outside).sum())
    fp = int(np.logical_and(pred_neg, outside).sum())

    return {
        "sign_accuracy": sign_acc,
        "inside_sign_accuracy": inside_acc,
        "outside_sign_accuracy": outside_acc,
        "balanced_sign_accuracy": bal,
        "confusion": {
            "tp_inside_pred_negative": tp,
            "fn_inside_pred_positive": fn,
            "tn_outside_pred_positive": tn,
            "fp_outside_pred_negative": fp,
        },
    }


def _scale_floater_stats(pred_inf, abs_gt, min_scale, mean_scale, max_scale):
    """Compute floater stats where GT floater is defined by |gt| > scale."""
    defs = {
        "gt_gt_min_scale": abs_gt > min_scale,
        "gt_gt_mean_scale": abs_gt > mean_scale,
        "gt_gt_max_scale": abs_gt > max_scale,
        "gt_gt_3x_min_scale": abs_gt > (3.0 * min_scale),
    }
    out = {}
    n_total = len(abs_gt)
    for key, mask in defs.items():
        prec, rec, f1 = _floater_pr_f1(pred_inf, mask)
        out[key] = {
            "n_gt_floaters": int(mask.sum()),
            "ratio_gt_floaters": float(mask.mean()),
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
    out["scale_quantiles"] = {
        "min_scale_q01_q10_q50_q90_q99": [
            float(x) for x in np.quantile(min_scale, [0.01, 0.10, 0.50, 0.90, 0.99])
        ],
        "abs_gt_over_min_scale_q50_q75_q90_q95_q99": [
            float(x)
            for x in np.quantile(
                abs_gt / np.maximum(min_scale, 1e-12), [0.50, 0.75, 0.90, 0.95, 0.99]
            )
        ],
    }
    return out


def _sanity_summary(pred: np.ndarray, gt: np.ndarray, floater_thresh: float) -> dict:
    """Return extra sanity diagnostics for quick debugging."""
    finite = np.isfinite(pred)
    out = {
        "finite_ratio": float(finite.mean()),
        "pred_inf_count": int((~finite).sum()),
        "gt_abs_max": float(np.abs(gt).max()),
        "floater_thresh": float(floater_thresh),
    }
    if finite.any():
        abs_err = np.abs(pred[finite] - gt[finite])
        out.update({
            "median_abs_error": float(np.median(abs_err)),
            "p95_abs_error": float(np.percentile(abs_err, 95)),
            "pred_min_finite": float(pred[finite].min()),
            "pred_max_finite": float(pred[finite].max()),
        })
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _make_plots(
    xyz: np.ndarray,
    pred: np.ndarray,
    gt: np.ndarray,
    floater_thresh: float,
    out_dir: Path,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    finite = np.isfinite(pred)
    p = pred[finite]
    g = gt[finite]
    err = p - g
    SUBSAMPLE = 25_000
    rng = np.random.default_rng(42)

    def sub(*arrs, n=SUBSAMPLE):
        idx = rng.choice(len(arrs[0]), size=min(n, len(arrs[0])), replace=False)
        return [a[idx] for a in arrs]

    # ---- Plot 1: Predicted vs GT scatter ------------------------------------
    fig, ax = plt.subplots(figsize=(6, 6))
    ps, gs = sub(p, g)
    h = ax.hist2d(gs, ps, bins=100, cmap="Blues", density=True)
    plt.colorbar(h[3], ax=ax, label="Density")
    lo = min(gs.min(), ps.min())
    hi = max(gs.max(), ps.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="y=x (perfect)")
    ax.set_xlabel("GT signed distance")
    ax.set_ylabel("Predicted SDF")
    r, rho = _pearson_spearman(p, g)
    ax.set_title(f"Predicted vs GT  (Pearson r={r:.3f}, Spearman ρ={rho:.3f})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(str(out_dir / "pred_vs_gt_scatter.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 2: Error histogram --------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(err, bins=200, density=True, color="steelblue", alpha=0.8)
    ax.axvline(0, color="k", lw=1, ls="--")
    ax.set_xlabel("Predicted SDF − GT signed distance")
    ax.set_ylabel("Density")
    ax.set_title(f"Error distribution  (mean={err.mean():.4f}, std={err.std():.4f})")
    fig.tight_layout()
    fig.savefig(str(out_dir / "error_histogram.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 3: Abs error vs |GT| (binned) ---------------------------------
    abs_gt = np.abs(g)
    abs_err = np.abs(err)
    bins = np.percentile(abs_gt, np.linspace(0, 100, 31))
    bins = np.unique(bins)
    centers_b = 0.5 * (bins[:-1] + bins[1:])
    means, stds = [], []
    for i in range(len(bins) - 1):
        mask_b = (abs_gt >= bins[i]) & (abs_gt < bins[i + 1])
        if mask_b.sum() > 0:
            means.append(abs_err[mask_b].mean())
            stds.append(abs_err[mask_b].std())
        else:
            means.append(float("nan"))
            stds.append(0.0)
    means, stds = np.array(means), np.array(stds)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(centers_b, means, marker="o", ms=4, label="Mean abs error")
    ax.fill_between(centers_b, means - stds, means + stds, alpha=0.25, label="±1 std")
    ax.set_xlabel("|GT signed distance|")
    ax.set_ylabel("Mean |predicted − gt|")
    ax.set_title("Abs error vs distance from surface (binned)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out_dir / "error_vs_gt_distance.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 4: 3D sign-error map -----------------------------------------
    xyz_f = xyz[finite]
    sign_correct = np.sign(p) == np.sign(g)
    xs, cs = sub(xyz_f, sign_correct.astype(float), n=10_000)
    fig = plt.figure(figsize=(8, 6))
    ax3 = fig.add_subplot(111, projection="3d")
    sc = ax3.scatter(xs[:, 0], xs[:, 1], xs[:, 2],
                     c=cs, cmap="RdYlGn", s=1, alpha=0.4, vmin=0, vmax=1)
    plt.colorbar(sc, ax=ax3, label="Sign correct (1=yes)")
    ax3.set_title(f"Sign accuracy: {100*sign_correct.mean():.1f}% correct")
    ax3.set_xlabel("X"); ax3.set_ylabel("Y"); ax3.set_zlabel("Z")
    fig.tight_layout()
    fig.savefig(str(out_dir / "sign_error_map.png"), dpi=150)
    plt.close(fig)

    # ---- Plot 5: Floater P/R curve -----------------------------------------
    gt_floater = np.abs(gt) > floater_thresh
    thresholds = np.concatenate([
        np.linspace(0.0, floater_thresh * 3, 60),
        [float("inf")]
    ])
    precs, recs = [], []
    for thr in thresholds:
        pred_fl = ~np.isfinite(pred) if thr == float("inf") else np.abs(pred) > thr
        prec, rec, _ = _floater_pr_f1(pred_fl, gt_floater)
        precs.append(prec)
        recs.append(rec)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recs, precs, marker=".", ms=4)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Floater detection P/R curve\n(GT floater = |gt_sdf| > "
                 f"{floater_thresh:.3f})")
    ax.set_xlim(0, 1.05); ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(str(out_dir / "floater_pr_curve.png"), dpi=150)
    plt.close(fig)

    print(f"  Plots saved to {out_dir}/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = _parse_args()

    if not args.mesh_path and not args.surface_type:
        print("ERROR: provide --mesh_path or --surface_type for GT SDF computation.")
        sys.exit(1)

    model_path = Path(args.model_path)
    resolved_iter = _resolve_iteration(str(model_path), args.iteration)
    iter_dir = model_path / "point_cloud" / f"iteration_{resolved_iter}"

    sdf_path = iter_dir / args.ply_name
    if not sdf_path.exists():
        print(f"ERROR: {sdf_path} not found. Run calculate_sdf.py first.")
        sys.exit(1)
    pc_path = iter_dir / "point_cloud.ply"
    if not pc_path.exists():
        print(f"ERROR: {pc_path} not found. Cannot compute scale-based diagnostics.")
        sys.exit(1)

    print(f"Loading {sdf_path} ...")
    xyz, pred_sdf = _load_sdf_ply(sdf_path)
    min_scale, mean_scale, max_scale = _load_gaussian_scales(pc_path)
    N = len(pred_sdf)
    if len(min_scale) != N:
        print("ERROR: centers_sdf.ply and point_cloud.ply have different vertex counts.")
        sys.exit(1)
    print(f"  {N} Gaussians loaded")

    # ---- Post-filter: reclassify phantom-bracket-boundary hits as floaters --
    if args.floater_max_pred_over_scale is not None:
        k_post = float(args.floater_max_pred_over_scale)
        finite_before = np.isfinite(pred_sdf)
        ratio = np.abs(pred_sdf) / np.maximum(max_scale, 1e-12)
        drop_mask = finite_before & (ratio > k_post)
        n_drop = int(drop_mask.sum())
        pred_sdf = pred_sdf.copy()
        pred_sdf[drop_mask] = np.inf
        print(f"  Post-filter |pred_sdf| > {k_post:.2f} * max_scale: "
              f"reclassified {n_drop} / {int(finite_before.sum())} finite predictions "
              f"as floaters ({100.0 * n_drop / max(int(finite_before.sum()),1):.2f}% of finite)")

    # GT SDF
    if args.mesh_path:
        print(f"Computing GT SDF via Open3D raycasting against {args.mesh_path} ...")
        gt_sdf = _gt_sdf_mesh(xyz, args.mesh_path)
    else:
        print(f"Computing GT SDF analytically for surface '{args.surface_type}' ...")
        gt_sdf = _gt_sdf_polynomial(xyz, args.surface_type)

    print(f"  GT SDF: min={gt_sdf.min():.4f}  max={gt_sdf.max():.4f}  "
          f"mean={gt_sdf.mean():.4f}  std={gt_sdf.std():.4f}")

    # Masks
    finite = np.isfinite(pred_sdf)
    pred_inf = ~finite
    floater_thresh = args.floater_thresh
    gt_floater = np.abs(gt_sdf) > floater_thresh

    print(f"\n  Predicted floaters (inf): {pred_inf.sum()} / {N} "
          f"({100*pred_inf.mean():.1f}%)")
    print(f"  GT floaters (|gt|>{floater_thresh:.3f}): {gt_floater.sum()} / {N} "
          f"({100*gt_floater.mean():.1f}%)")

    sanity = _sanity_summary(pred_sdf, gt_sdf, floater_thresh)
    print("\n=== Sanity Checks ===")
    print(f"  finite_ratio={sanity['finite_ratio']:.3f}  "
          f"median_abs_error={sanity.get('median_abs_error', float('nan')):.5f}  "
          f"p95_abs_error={sanity.get('p95_abs_error', float('nan')):.5f}")
    if sanity["gt_abs_max"] < floater_thresh:
        print(
            f"  WARNING: floater_thresh ({floater_thresh:.3f}) is larger than "
            f"max |gt| ({sanity['gt_abs_max']:.3f}); GT floater count may be 0."
        )

    results = {
        "sanity": sanity,
        "post_filter": {
            "floater_max_pred_over_scale": args.floater_max_pred_over_scale,
        },
    }

    # ---- Global metrics (finite predictions) --------------------------------
    p_f = pred_sdf[finite]
    g_f = gt_sdf[finite]
    r, rho = _pearson_spearman(p_f, g_f)
    sign_diag = _sign_diagnostics(p_f, g_f)
    results["global"] = {
        "n": int(finite.sum()),
        "rmse": _rmse(p_f, g_f),
        "mae":  _mae(p_f, g_f),
        "pearson_r": r,
        "spearman_rho": rho,
        "sign_accuracy": sign_diag["sign_accuracy"],
        "inside_sign_accuracy": sign_diag["inside_sign_accuracy"],
        "outside_sign_accuracy": sign_diag["outside_sign_accuracy"],
        "balanced_sign_accuracy": sign_diag["balanced_sign_accuracy"],
        "sign_confusion": sign_diag["confusion"],
    }
    print(f"\n=== Global (n={finite.sum()}) ===")
    print(f"  RMSE={results['global']['rmse']:.5f}  "
          f"MAE={results['global']['mae']:.5f}  "
          f"r={r:.3f}  ρ={rho:.3f}  "
          f"sign_acc={100*results['global']['sign_accuracy']:.1f}%  "
          f"bal_sign_acc={100*results['global']['balanced_sign_accuracy']:.1f}%")
    print(
        f"  inside_sign_acc={100*results['global']['inside_sign_accuracy']:.1f}%  "
        f"outside_sign_acc={100*results['global']['outside_sign_accuracy']:.1f}%"
    )

    # ---- Near-surface subset ------------------------------------------------
    near_thresh = floater_thresh / 5.0
    near_mask = finite & (np.abs(gt_sdf) < near_thresh)
    if near_mask.sum() >= 5:
        pn, gn = pred_sdf[near_mask], gt_sdf[near_mask]
        sa_n = float((np.sign(pn) == np.sign(gn)).mean())
        results["near_surface"] = {
            "threshold": near_thresh,
            "n": int(near_mask.sum()),
            "rmse": _rmse(pn, gn),
            "mae":  _mae(pn, gn),
            "sign_accuracy": sa_n,
        }
        print(f"\n=== Near-surface (|gt|<{near_thresh:.4f}, n={near_mask.sum()}) ===")
        print(f"  RMSE={results['near_surface']['rmse']:.5f}  "
              f"MAE={results['near_surface']['mae']:.5f}  "
              f"sign_acc={100*sa_n:.1f}%")

    # ---- Inside / outside split ---------------------------------------------
    inside_mask  = finite & (gt_sdf < 0)
    outside_mask = finite & (gt_sdf > 0)
    results["inside"]  = {}
    results["outside"] = {}
    for label, mask, d in [("inside", inside_mask, results["inside"]),
                            ("outside", outside_mask, results["outside"])]:
        if mask.sum() >= 5:
            pa, ga = pred_sdf[mask], gt_sdf[mask]
            d.update({"n": int(mask.sum()), "rmse": _rmse(pa, ga), "mae": _mae(pa, ga)})
            print(f"\n=== {label.capitalize()} (gt{'<' if label=='inside' else '>'}0, "
                  f"n={mask.sum()}) ===")
            print(f"  RMSE={d['rmse']:.5f}  MAE={d['mae']:.5f}")

    # ---- Floater detection --------------------------------------------------
    fl_results = {}
    for thr in [0.01, 0.02, 0.05, 0.10]:
        gt_fl_thr = np.abs(gt_sdf) > thr
        prec, rec, f1 = _floater_pr_f1(pred_inf, gt_fl_thr)
        fl_results[str(thr)] = {"precision": prec, "recall": rec, "f1": f1,
                                 "n_gt_floaters": int(gt_fl_thr.sum())}
    results["floater_detection"] = fl_results
    print("\n=== Floater Detection (predicted=inf) ===")
    print(f"  {'thresh':>8}  {'n_gt':>7}  {'prec':>6}  {'rec':>6}  {'f1':>6}")
    for thr_s, v in fl_results.items():
        print(f"  {float(thr_s):>8.3f}  {v['n_gt_floaters']:>7}  "
              f"{v['precision']:>6.3f}  {v['recall']:>6.3f}  {v['f1']:>6.3f}")

    # ---- Scale-based "real floater" diagnostics ---------------------------
    abs_gt = np.abs(gt_sdf)
    scale_stats = _scale_floater_stats(pred_inf, abs_gt, min_scale, mean_scale, max_scale)
    results["scale_based_floaters"] = scale_stats
    print("\n=== Scale-Based Real Floaters (GT: |gt| > scale) ===")
    print(f"  {'def':>18}  {'n_gt':>7}  {'ratio':>7}  {'prec':>6}  {'rec':>6}  {'f1':>6}")
    for key in ["gt_gt_min_scale", "gt_gt_mean_scale", "gt_gt_max_scale", "gt_gt_3x_min_scale"]:
        v = scale_stats[key]
        print(
            f"  {key:>18}  {v['n_gt_floaters']:>7}  {100*v['ratio_gt_floaters']:>6.2f}%  "
            f"{v['precision']:>6.3f}  {v['recall']:>6.3f}  {v['f1']:>6.3f}"
        )

    # ---- Save JSON ----------------------------------------------------------
    json_path = iter_dir / args.json_name
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nStats saved -> {json_path}")

    # ---- Plots --------------------------------------------------------------
    plot_dir = iter_dir / "sdf_plots"
    _make_plots(xyz, pred_sdf, gt_sdf, floater_thresh, plot_dir)


if __name__ == "__main__":
    main()
