#!/usr/bin/env python3
"""Diagnose why Mode A has bad outside-MAE (0.387 vs inside 0.089) on cat0.

Hypothesis: Gaussians outside the GT mesh (gt_sdf > 0) that survive Mode A's
floater filter latch onto their OWN alpha bell (a phantom self-surface), not
the real mesh surface. Such phantom crossings should be:
  - close to the Gaussian center: |sdf_pred| ~ O(max_scale)
  - associated with isolated Gaussians (few neighbors)

This script loads the SDF-PLY, the gaussian PLY (for scales), computes GT SDF
via Open3D raycasting, and stratifies the prediction quality.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from plyfile import PlyData


def _load_sdf_ply(path: Path):
    p = PlyData.read(str(path))
    e = p.elements[0]
    xyz = np.stack([e['x'], e['y'], e['z']], axis=1).astype(np.float32)
    sdf = np.asarray(e['sdf'], dtype=np.float32)
    return xyz, sdf


def _load_gaussian_ply(path: Path):
    p = PlyData.read(str(path))
    e = p.elements[0]
    # scales stored in log-space; exp to get actual scales (matches GaussianModel.get_scaling)
    scales = np.stack([e['scale_0'], e['scale_1'], e['scale_2']], axis=1).astype(np.float32)
    scales = np.exp(scales)
    rots = np.stack([e['rot_0'], e['rot_1'], e['rot_2'], e['rot_3']], axis=1).astype(np.float32)
    rots = rots / (np.linalg.norm(rots, axis=1, keepdims=True) + 1e-12)
    opacity = np.asarray(e['opacity'], dtype=np.float32)
    opacity = 1.0 / (1.0 + np.exp(-opacity))   # sigmoid
    return scales, rots, opacity


def _gt_sdf_via_raycast(xyz: np.ndarray, mesh_path: Path) -> np.ndarray:
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    mesh.compute_vertex_normals()
    t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(t_mesh)
    q = o3d.core.Tensor(xyz, dtype=o3d.core.Dtype.Float32)
    sd = scene.compute_signed_distance(q).numpy()
    return sd.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdf_ply", required=True, type=Path)
    ap.add_argument("--gaussian_ply", required=True, type=Path)
    ap.add_argument("--mesh_path", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--worst_n", type=int, default=100)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[load] sdf ply: {args.sdf_ply}")
    centers, pred_sdf = _load_sdf_ply(args.sdf_ply)
    print(f"  N={len(centers)}  finite={np.isfinite(pred_sdf).sum()}  inf={(~np.isfinite(pred_sdf)).sum()}")

    print(f"[load] gaussian ply: {args.gaussian_ply}")
    scales, rots, opacity = _load_gaussian_ply(args.gaussian_ply)
    assert len(scales) == len(centers), f"Mismatch: {len(scales)} vs {len(centers)}"
    max_scale = scales.max(axis=1)
    min_scale = scales.min(axis=1)
    mean_scale = scales.mean(axis=1)

    print(f"[gt] raycasting against {args.mesh_path}")
    gt_sdf = _gt_sdf_via_raycast(centers, args.mesh_path)
    print(f"  gt: min={gt_sdf.min():.4f} max={gt_sdf.max():.4f} mean={gt_sdf.mean():.4f}")

    finite = np.isfinite(pred_sdf)
    err = pred_sdf - gt_sdf

    # --- Stratification ---------------------------------------------------
    inside_gt  = (gt_sdf < 0) & finite
    outside_gt = (gt_sdf > 0) & finite

    def _stats(mask, label):
        if not mask.any():
            return {"label": label, "n": 0}
        e = err[mask]
        p = pred_sdf[mask]
        g = gt_sdf[mask]
        return {
            "label": label,
            "n": int(mask.sum()),
            "mae": float(np.abs(e).mean()),
            "rmse": float(np.sqrt((e ** 2).mean())),
            "pearson_r": float(np.corrcoef(p, g)[0, 1]) if mask.sum() > 1 else None,
            "sign_acc": float(((np.sign(p) == np.sign(g))).mean()),
            "pred_sdf_mean": float(p.mean()), "pred_sdf_std": float(p.std()),
            "pred_sdf_med":  float(np.median(p)),
            "gt_sdf_mean":   float(g.mean()), "gt_sdf_std": float(g.std()),
            "pred_abs_mean": float(np.abs(p).mean()),
        }

    rows = [_stats(inside_gt, "inside_gt"), _stats(outside_gt, "outside_gt")]
    for r in rows:
        print(f"  [{r['label']}] n={r['n']} MAE={r.get('mae'):.4f} sign_acc={r.get('sign_acc'):.3f} pred_abs_mean={r.get('pred_abs_mean'):.4f}")

    # --- The 73% sign-flipped outside Gaussians ----------------------------
    out_flipped = outside_gt & (pred_sdf < 0)
    out_correct = outside_gt & (pred_sdf > 0)
    print(f"\n[outside split] flipped={int(out_flipped.sum())}  correct={int(out_correct.sum())}")

    def _ratio_stats(mask, label):
        if not mask.any():
            return None
        ratio = np.abs(pred_sdf[mask]) / np.maximum(max_scale[mask], 1e-8)
        return {
            "label": label, "n": int(mask.sum()),
            "abs_pred_over_max_scale": {
                "mean": float(ratio.mean()),
                "median": float(np.median(ratio)),
                "p10": float(np.percentile(ratio, 10)),
                "p90": float(np.percentile(ratio, 90)),
            },
            "max_scale": {
                "mean": float(max_scale[mask].mean()),
                "median": float(np.median(max_scale[mask])),
            },
            "opacity": {
                "mean": float(opacity[mask].mean()),
                "median": float(np.median(opacity[mask])),
            },
        }

    ratio_block = {
        "inside_gt":        _ratio_stats(inside_gt,  "inside_gt"),
        "outside_gt":       _ratio_stats(outside_gt, "outside_gt"),
        "outside_flipped":  _ratio_stats(out_flipped, "outside_flipped"),
        "outside_correct":  _ratio_stats(out_correct, "outside_correct"),
    }
    print("\n[ratio |pred_sdf| / max_scale]")
    for k, v in ratio_block.items():
        if v is None: continue
        r = v["abs_pred_over_max_scale"]
        print(f"  {k:20s} n={v['n']:6d}  median={r['median']:.3f}  p10={r['p10']:.3f}  p90={r['p90']:.3f}  max_scale_med={v['max_scale']['median']:.5f}  opacity_med={v['opacity']['median']:.3f}")

    # --- Floater post-filter sweep: drop if |pred_sdf| > k·max_scale -------
    print("\n[post-filter sweep: drop |pred_sdf| > k * max_scale]")
    sweep = []
    for k in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]:
        keep = finite & (np.abs(pred_sdf) <= k * max_scale)
        if not keep.any():
            continue
        e = err[keep]
        sign_ok = (np.sign(pred_sdf[keep]) == np.sign(gt_sdf[keep])).mean()
        bal = 0.5 * (
            ((np.sign(pred_sdf[keep & (gt_sdf<0)]) == np.sign(gt_sdf[keep & (gt_sdf<0)])).mean() if (keep & (gt_sdf<0)).any() else 0.0)
            + ((np.sign(pred_sdf[keep & (gt_sdf>0)]) == np.sign(gt_sdf[keep & (gt_sdf>0)])).mean() if (keep & (gt_sdf>0)).any() else 0.0)
        )
        out_mae = (np.abs(err[keep & (gt_sdf>0)]).mean() if (keep & (gt_sdf>0)).any() else float("nan"))
        in_mae  = (np.abs(err[keep & (gt_sdf<0)]).mean() if (keep & (gt_sdf<0)).any() else float("nan"))
        r = {
            "k": k, "kept": int(keep.sum()),
            "kept_frac": float(keep.sum() / len(centers)),
            "mae": float(np.abs(e).mean()),
            "rmse": float(np.sqrt((e ** 2).mean())),
            "inside_mae": float(in_mae), "outside_mae": float(out_mae),
            "sign_acc": float(sign_ok), "bal_sign_acc": float(bal),
        }
        sweep.append(r)
        print(f"  k={k:5.2f}  kept={r['kept']:6d} ({r['kept_frac']*100:.1f}%)  mae={r['mae']:.4f}  in_mae={r['inside_mae']:.4f}  out_mae={r['outside_mae']:.4f}  bal_sign={r['bal_sign_acc']:.3f}")

    # --- Reverse post-filter: |pred_sdf| > k·max_scale flags floater
    # (already in sweep above; the "dropped" set = "phantom self-surface" candidates)

    # --- Top-N worst Gaussians by |err| -----------------------------------
    worst_idx = np.argsort(-np.abs(err) * finite.astype(np.float32))[: args.worst_n]
    print(f"\n[top-{args.worst_n} worst]")
    print(f"  {'idx':>7s} {'gt':>9s} {'pred':>9s} {'err':>9s} {'max_s':>8s} {'|p|/mxs':>8s} {'opac':>6s}  xyz")
    worst_rows = []
    for i in worst_idx[:30]:
        row = {
            "idx": int(i),
            "gt_sdf": float(gt_sdf[i]),
            "pred_sdf": float(pred_sdf[i]),
            "err": float(err[i]),
            "max_scale": float(max_scale[i]),
            "abs_pred_over_max_scale": float(abs(pred_sdf[i]) / max(max_scale[i], 1e-8)),
            "opacity": float(opacity[i]),
            "xyz": centers[i].tolist(),
        }
        worst_rows.append(row)
        print(f"  {i:7d}  {gt_sdf[i]:+.4f}  {pred_sdf[i]:+.4f}  {err[i]:+.4f}  {max_scale[i]:.5f}  {abs(pred_sdf[i])/max(max_scale[i],1e-8):8.2f}  {opacity[i]:.3f}  ({centers[i][0]:+.3f},{centers[i][1]:+.3f},{centers[i][2]:+.3f})")

    # --- Dump full report --------------------------------------------------
    out = {
        "sdf_ply": str(args.sdf_ply),
        "gaussian_ply": str(args.gaussian_ply),
        "mesh_path": str(args.mesh_path),
        "n_total": len(centers),
        "n_finite": int(finite.sum()),
        "n_inf": int((~finite).sum()),
        "strat": rows,
        "outside_split": {
            "flipped": int(out_flipped.sum()),
            "correct": int(out_correct.sum()),
        },
        "ratio_pred_over_maxscale": ratio_block,
        "post_filter_sweep": sweep,
        "top_worst": worst_rows,
    }
    out_path = args.out_dir / f"diag_{args.sdf_ply.stem}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[done] wrote {out_path}")


if __name__ == "__main__":
    main()
