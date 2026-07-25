#!/usr/bin/env python3
"""DBSCAN-cluster outlier gaussians per shape and output cluster centroids.

For each shape × sweep config that has both `recon.ply` and a trained
gaussian point cloud, find gaussian centers whose distance to the recon
mesh exceeds a threshold (default 0.5% of bbox diag) and cluster them
spatially with DBSCAN. Per shape, AGGREGATE clusters across all configs
(stacking outlier points then re-clustering) so the centroids are
config-independent and represent persistent failure regions.

Outputs:
  * per-(shape,config) CSV row: n_outliers, n_clusters, biggest cluster size
  * per-shape JSON: cluster centroids (world coords), radii, sizes
    -> consumable by `create_synthetic_colmap_dataset_from_mesh_tosca.py`
       to add close-up bubble cameras targeting persistent failure regions.

Usage:
    python scripts/tosca/benchmark/cluster_gaussian_outliers.py \
        --shapes centaur1,centaur5,cat2 \
        --output_csv  logs/benchmark_eval/outlier_clusters_3shapes.csv \
        --output_json_dir logs/benchmark_eval/outlier_clusters
"""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path

import numpy as np
import trimesh
from plyfile import PlyData
from sklearn.cluster import DBSCAN

DEFAULT_SHAPES = ("cat0,cat2,centaur0,centaur1,centaur5,david0,dog0,"
                  "gorilla5,gorilla8,horse0,horse10,michael0,michael2,"
                  "michael16,victoria0,victoria2,wolf0")


def load_outliers(recon_path: Path, gauss_path: Path,
                  threshold_pct: float, chunk: int = 20000):
    """Return (outlier_xyz Nx3, sigma_max N, opacity N, bbox_diag float)."""
    m = trimesh.load(str(recon_path), process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(m.dump())
    diag = float(np.linalg.norm(m.extents))

    ply = PlyData.read(str(gauss_path))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], axis=1).astype(np.float64)
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(v['opacity'])))
    scale = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=1)
    sigma_max = np.exp(scale).max(axis=1)

    prox = trimesh.proximity.ProximityQuery(m)
    N = len(xyz)
    d = np.empty(N, dtype=np.float64)
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        d[i:j] = np.abs(prox.signed_distance(xyz[i:j]))

    thr = threshold_pct / 100.0 * diag
    mask = d > thr
    return xyz[mask], sigma_max[mask], opacity[mask], diag, m


def cluster(points: np.ndarray, eps: float, min_samples: int):
    """Return labels (-1 for noise) using DBSCAN."""
    if len(points) == 0:
        return np.zeros(0, dtype=int)
    return DBSCAN(eps=eps, min_samples=min_samples).fit(points).labels_


def cluster_summary(points: np.ndarray, sigma: np.ndarray,
                    labels: np.ndarray, mesh: trimesh.Trimesh,
                    diag: float) -> list[dict]:
    """Return list of cluster dicts (centroid, radius, size, mesh proj)."""
    out = []
    if len(points) == 0:
        return out
    prox = trimesh.proximity.ProximityQuery(mesh)
    uniq = sorted(int(l) for l in set(labels) if l >= 0)
    for cid in uniq:
        m = labels == cid
        pts = points[m]
        ctr = pts.mean(axis=0)
        radius = float(np.linalg.norm(pts - ctr, axis=1).max())
        # Project centroid onto mesh surface for camera targeting
        cls_pts, dist, _ = prox.on_surface(ctr[None, :])
        surf = cls_pts[0]
        out.append({
            "cluster_id": cid,
            "size": int(m.sum()),
            "centroid": ctr.tolist(),
            "surface_point": surf.tolist(),
            "centroid_to_surface": float(dist[0]),
            "radius": radius,
            "radius_pct_diag": 100.0 * radius / max(diag, 1e-9),
            "sigma_max_med": float(np.median(sigma[m])),
        })
    out.sort(key=lambda d: d["size"], reverse=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=DEFAULT_SHAPES)
    ap.add_argument("--textures", default="ncc_3d")
    ap.add_argument("--colmap_resolutions", default="high_res_subdivide_butterfly_3")
    ap.add_argument("--light_id", default="0")
    ap.add_argument("--iteration", type=int, default=45000)
    ap.add_argument("--data_root", default="TrainData/TOSCA/SyntheticColmapData")
    ap.add_argument("--threshold_pct", type=float, default=0.5,
                    help="Outlier dist threshold as %% of bbox diag.")
    ap.add_argument("--eps_pct", type=float, default=2.0,
                    help="DBSCAN eps as %% of bbox diag.")
    ap.add_argument("--min_samples", type=int, default=10)
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--output_json_dir", required=True,
                    help="Per-shape JSON of aggregated cluster centroids.")
    args = ap.parse_args()

    json_dir = Path(args.output_json_dir)
    json_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    # shape -> list of (xyz, sigma) arrays + (mesh, diag, n_configs)
    by_shape: dict[str, dict] = {}

    runs = []
    for shape in args.shapes.split(","):
        for tex in args.textures.split(","):
            for res in args.colmap_resolutions.split(","):
                src = Path(args.data_root) / f"{tex}_texture" / shape / res / f"light_{args.light_id}"
                if not src.is_dir():
                    continue
                for sw in sorted(src.glob("sweep_*")):
                    recon = sw / "recon.ply"
                    pc = sw / "point_cloud" / f"iteration_{args.iteration}" / "point_cloud.ply"
                    if recon.exists() and pc.exists():
                        runs.append((shape, tex, res, sw.name, recon, pc))
    print(f"Found {len(runs)} runs", file=sys.stderr)

    for k, (shape, tex, res, cfg, recon, pc) in enumerate(runs, 1):
        print(f"[{k}/{len(runs)}] {shape}/{cfg}", file=sys.stderr, flush=True)
        try:
            xyz, sig, opa, diag, mesh = load_outliers(recon, pc, args.threshold_pct)
        except Exception as e:
            print(f"  ERROR: {e}", file=sys.stderr)
            continue
        eps = args.eps_pct / 100.0 * diag
        labels = cluster(xyz, eps=eps, min_samples=args.min_samples)
        n_clusters = int(len({int(l) for l in labels if l >= 0}))
        n_noise = int((labels < 0).sum()) if len(labels) else 0
        biggest = int(np.bincount(labels[labels >= 0]).max()) if n_clusters else 0
        rows.append({
            "shape": shape, "config": cfg.replace("sweep_", ""),
            "bbox_diag": diag,
            "n_outliers": int(len(xyz)),
            "n_clusters": n_clusters,
            "n_noise": n_noise,
            "biggest_cluster": biggest,
            "outlier_sigma_med": float(np.median(sig)) if len(sig) else 0.0,
            "outlier_opacity_med": float(np.median(opa)) if len(opa) else 0.0,
        })
        d = by_shape.setdefault(shape, {"xyz": [], "sig": [], "diag": diag,
                                       "mesh": mesh, "n_configs": 0})
        d["xyz"].append(xyz); d["sig"].append(sig); d["n_configs"] += 1

    # Per-shape aggregated clustering
    for shape, d in by_shape.items():
        xyz = np.concatenate(d["xyz"], axis=0) if d["xyz"] else np.zeros((0, 3))
        sig = np.concatenate(d["sig"], axis=0) if d["sig"] else np.zeros(0)
        diag = d["diag"]
        eps = args.eps_pct / 100.0 * diag
        labels = cluster(xyz, eps=eps, min_samples=max(args.min_samples,
                                                      5 * d["n_configs"]))
        clusters = cluster_summary(xyz, sig, labels, d["mesh"], diag)
        out_json = json_dir / f"{shape}_clusters.json"
        out_json.write_text(json.dumps({
            "shape": shape, "bbox_diag": diag,
            "n_configs_aggregated": d["n_configs"],
            "threshold_pct": args.threshold_pct,
            "eps_pct_diag": args.eps_pct,
            "min_samples_aggregated": max(args.min_samples, 5 * d["n_configs"]),
            "n_outliers_total": int(len(xyz)),
            "n_clusters": len(clusters),
            "clusters": clusters,
        }, indent=2))
        print(f"  {shape}: {len(clusters)} clusters from "
              f"{len(xyz)} pooled outliers -> {out_json}", file=sys.stderr)

    if not rows:
        print("no runs", file=sys.stderr); sys.exit(1)
    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {out}")

    # Per-shape summary
    by_s: dict[str, list] = {}
    for r in rows:
        by_s.setdefault(r["shape"], []).append(r)
    print("\n=== per-shape clustering summary ===")
    print(f"{'shape':<10}{'cfgs':>5}{'mean_n_out':>11}{'mean_clu':>10}{'max_clu':>9}")
    for s in sorted(by_s):
        sub = by_s[s]
        print(f"{s:<10}{len(sub):>5d}"
              f"{sum(r['n_outliers'] for r in sub)/len(sub):>11.0f}"
              f"{sum(r['n_clusters'] for r in sub)/len(sub):>10.2f}"
              f"{max(r['n_clusters'] for r in sub):>9d}")


if __name__ == "__main__":
    main()
