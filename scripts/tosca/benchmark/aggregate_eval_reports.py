#!/usr/bin/env python3
"""Aggregate benchmark_report.json files across all sweep_* dirs into one CSV
plus per-metric pivot tables (shapes x configs).

Reads:   <SyntheticColmapData>/<tex>_texture/<shape>/<res>/light_<id>/sweep_<u>/benchmark_report.json
Writes:  --output_csv (long-form CSV) and pivot tables next to it.
"""
import argparse, csv, json, sys
from pathlib import Path

METRICS = [
    ("test_psnr",    lambda r: r.get("psnr", {}).get("test_psnr")),
    ("train_psnr",   lambda r: r.get("psnr", {}).get("train_psnr")),
    ("chamfer",      lambda r: r.get("chamfer_distance")),
    ("chamfer_pct",  lambda r: r.get("chamfer_pct_bbox")),
    ("g2s_msq",      lambda r: r.get("gaussian_to_recon_mesh_surface", {}).get("mean_squared")),
    ("g2s_mean",     lambda r: r.get("gaussian_to_recon_mesh_surface", {}).get("mean")),
    ("g2s_max",      lambda r: r.get("gaussian_to_recon_mesh_surface", {}).get("max")),
    ("g2s_p99",      lambda r: r.get("gaussian_to_recon_mesh_surface", {}).get("p99")),
    ("g2gt_mean",    lambda r: r.get("gaussian_to_gt_surface", {}).get("mean")),
    ("g2gt_max",     lambda r: r.get("gaussian_to_gt_surface", {}).get("max")),
    ("recon2gt_mean",lambda r: r.get("recon_to_gt_accuracy", {}).get("mean")),
    ("gt2recon_mean",lambda r: r.get("gt_to_recon_completeness", {}).get("mean")),
    ("num_gaussians",lambda r: r.get("num_gaussians")),
    ("num_components", lambda r: r.get("connected_components", {}).get("num_components")),
    ("is_watertight",  lambda r: r.get("holes", {}).get("is_watertight")),
    ("num_holes",      lambda r: r.get("holes", {}).get("num_holes")),
    ("mesh_bbox_diag", lambda r: r.get("mesh_bbox_diagonal")),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--textures", default="ncc_3d")
    ap.add_argument("--colmap_resolutions", default="high_res_subdivide_butterfly_3")
    ap.add_argument("--light_id", default="0")
    ap.add_argument("--use_decoupled_appearance", action="store_true",
                    help="Scan 'decoupled_appearance' subdir instead of 'light_<id>'")
    ap.add_argument("--data_root", default="TrainData/TOSCA/SyntheticColmapData")
    ap.add_argument("--output_csv", required=True)
    args = ap.parse_args()

    light_subdir = "decoupled_appearance" if args.use_decoupled_appearance else f"light_{args.light_id}"
    light_label = "decoupled" if args.use_decoupled_appearance else args.light_id
    rows = []
    for shape in args.shapes.split(","):
        for tex in args.textures.split(","):
            for res in args.colmap_resolutions.split(","):
                src = Path(args.data_root) / f"{tex}_texture" / shape / res / light_subdir
                if not src.is_dir():
                    continue
                for sweep in sorted(src.glob("sweep_*")):
                    rep = sweep / "benchmark_report.json"
                    if not rep.exists():
                        continue
                    try:
                        report = json.loads(rep.read_text())
                    except Exception as e:
                        print(f"  [warn] cannot parse {rep}: {e}", file=sys.stderr)
                        continue
                    if "error" in report:
                        continue
                    row = {
                        "shape": shape, "texture": tex, "resolution": res,
                        "light": light_label, "config": sweep.name.replace("sweep_", ""),
                        "path": str(sweep),
                    }
                    for k, fn in METRICS:
                        try:
                            row[k] = fn(report)
                        except Exception:
                            row[k] = None
                    rows.append(row)

    if not rows:
        print("No reports found.", file=sys.stderr)
        sys.exit(1)

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["shape", "texture", "resolution", "light", "config"] + [m for m, _ in METRICS] + ["path"]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {out}")

    # Pivot tables for the four headline metrics
    headline = ["test_psnr", "chamfer", "g2s_msq", "g2s_max"]
    configs = sorted({r["config"] for r in rows})
    shapes_present = sorted({r["shape"] for r in rows})

    for metric in headline:
        pivot_path = out.with_name(out.stem + f".pivot_{metric}.csv")
        with pivot_path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["shape"] + configs + ["best_config", "best_value"])
            for shp in shapes_present:
                vals = {}
                for r in rows:
                    if r["shape"] == shp and r[metric] is not None:
                        vals[r["config"]] = r[metric]
                row = [shp] + [vals.get(c, "") for c in configs]
                if vals:
                    if metric == "test_psnr":   # higher better
                        best = max(vals, key=lambda k: vals[k])
                    else:                        # lower better
                        best = min(vals, key=lambda k: vals[k])
                    row += [best, vals[best]]
                else:
                    row += ["", ""]
                w.writerow(row)
        print(f"  pivot[{metric}] -> {pivot_path}")

    # Per-config means across shapes
    summary_path = out.with_name(out.stem + ".per_config.csv")
    with summary_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "n_shapes"] + headline)
        for cfg in configs:
            sub = [r for r in rows if r["config"] == cfg]
            line = [cfg, len(sub)]
            for m in headline:
                vs = [r[m] for r in sub if r[m] is not None]
                line.append(f"{sum(vs)/len(vs):.4f}" if vs else "")
            w.writerow(line)
    print(f"  per-config summary -> {summary_path}")


if __name__ == "__main__":
    main()
