#!/usr/bin/env python3
"""Outlier-gaussian analysis across all available sweep_* runs.

For every shape × config that has both `recon.ply` and
`point_cloud/iteration_<I>/point_cloud.ply`, compute distance from each
gaussian center to the recon mesh surface and summarise:
  - distance percentiles (mean / median / p90 / p95 / p99 / p99.9 / max)
  - outlier counts at thresholds 0.5%, 1%, 5%, 10% of recon bbox diag
  - opacity / sigma_max distribution of outliers
  - DBSCAN cluster counts of >5%-diag outliers

Aggregates results into a single CSV and prints a summary table grouped
by shape and by config.

Usage:
    python scripts/tosca/benchmark/analyze_gaussian_outliers_all.py \
        --output_csv logs/benchmark_eval/gaussian_outliers.csv
"""
import argparse, csv, json, sys, math
from pathlib import Path
import numpy as np
import trimesh
from plyfile import PlyData

DEFAULT_SHAPES = ("cat0,cat2,centaur0,centaur1,centaur5,david0,dog0,"
                  "gorilla5,gorilla8,horse0,horse10,michael0,michael2,"
                  "michael16,victoria0,victoria2,wolf0")


def analyse(recon_path: Path, gauss_path: Path, chunk: int = 20000) -> dict:
    m = trimesh.load(str(recon_path), process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(m.dump())
    diag = float(np.linalg.norm(m.extents))

    ply = PlyData.read(str(gauss_path))
    v = ply['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], axis=1).astype(np.float64)
    N = len(xyz)
    # opacity + scale
    opacity = 1.0 / (1.0 + np.exp(-np.asarray(v['opacity'])))
    scale = np.stack([v['scale_0'], v['scale_1'], v['scale_2']], axis=1)
    sigma_max = np.exp(scale).max(axis=1)

    prox = trimesh.proximity.ProximityQuery(m)
    d = np.empty(N, dtype=np.float64)
    for i in range(0, N, chunk):
        j = min(i + chunk, N)
        d[i:j] = np.abs(prox.signed_distance(xyz[i:j]))

    out = {
        "n_gaussians": N,
        "bbox_diag": diag,
        "d_mean": float(d.mean()),
        "d_median": float(np.median(d)),
        "d_p90": float(np.percentile(d, 90)),
        "d_p95": float(np.percentile(d, 95)),
        "d_p99": float(np.percentile(d, 99)),
        "d_p999": float(np.percentile(d, 99.9)),
        "d_max": float(d.max()),
        "sigma_max_med": float(np.median(sigma_max)),
        "opacity_med": float(np.median(opacity)),
    }
    for pct in (0.5, 1.0, 2.0, 5.0, 10.0):
        thr = pct / 100.0 * diag
        mask = d > thr
        out[f"n_gt_{pct:g}pct"] = int(mask.sum())
        out[f"frac_gt_{pct:g}pct"] = float(mask.mean())
    # Outliers > 5% diag stats
    thr5 = 0.05 * diag
    om = d > thr5
    if om.any():
        out["outlier5_opacity_med"]   = float(np.median(opacity[om]))
        out["outlier5_opacity_lt05"]  = int((opacity[om] < 0.05).sum())
        out["outlier5_sigma_med"]     = float(np.median(sigma_max[om]))
        out["outlier5_sigma_p90"]     = float(np.percentile(sigma_max[om], 90))
    else:
        for k in ("outlier5_opacity_med", "outlier5_opacity_lt05",
                  "outlier5_sigma_med",   "outlier5_sigma_p90"):
            out[k] = ""
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=DEFAULT_SHAPES)
    ap.add_argument("--textures", default="ncc_3d")
    ap.add_argument("--colmap_resolutions", default="high_res_subdivide_butterfly_3")
    ap.add_argument("--light_id", default="0")
    ap.add_argument("--iteration", type=int, default=45000)
    ap.add_argument("--data_root", default="TrainData/TOSCA/SyntheticColmapData")
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--limit", type=int, default=0,
                    help="Only process first N runs (debug).")
    args = ap.parse_args()

    rows = []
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
                    if not (recon.exists() and pc.exists()):
                        continue
                    runs.append((shape, tex, res, sw.name, recon, pc))
    if args.limit:
        runs = runs[:args.limit]
    print(f"Found {len(runs)} runs to analyse", file=sys.stderr)

    for k, (shape, tex, res, cfg, recon, pc) in enumerate(runs, 1):
        print(f"[{k}/{len(runs)}] {shape}/{cfg}", file=sys.stderr, flush=True)
        try:
            stats = analyse(recon, pc)
        except Exception as e:
            print(f"  ERROR: {e}", file=sys.stderr)
            continue
        row = {"shape": shape, "texture": tex, "resolution": res,
               "config": cfg.replace("sweep_", ""), "path": str(recon.parent)}
        row.update(stats)
        rows.append(row)

    if not rows:
        print("no runs", file=sys.stderr); sys.exit(1)

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {out}")

    # Brief summary
    by_cfg = {}
    for r in rows:
        by_cfg.setdefault(r["config"], []).append(r)
    print("\n=== per-config summary ===")
    print(f"{'cfg':<6} {'n':>3} {'d_med':>7} {'d_p99':>7} {'d_max':>7} "
          f"{'%>1%':>7} {'%>5%':>7} {'sig_med':>8}")
    for cfg in sorted(by_cfg):
        sub = by_cfg[cfg]
        def avg(k):
            xs = [r[k] for r in sub if isinstance(r[k], (int, float))]
            return sum(xs) / len(xs) if xs else float("nan")
        print(f"{cfg:<6} {len(sub):>3d} "
              f"{avg('d_median'):>7.3f} {avg('d_p99'):>7.3f} {avg('d_max'):>7.2f} "
              f"{100*avg('frac_gt_1pct'):>6.2f}% {100*avg('frac_gt_5pct'):>6.2f}% "
              f"{avg('sigma_max_med'):>8.3f}")


if __name__ == "__main__":
    main()
