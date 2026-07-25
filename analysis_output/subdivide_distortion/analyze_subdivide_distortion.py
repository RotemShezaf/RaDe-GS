#!/usr/bin/env python3
"""Analyze √3 subdivision distortion vs step count on TOSCA high-res meshes.

For each shape with mesh_high_res_*.ply we apply √3 subdivision N=1..K times.
For every (shape, steps) we record:

* vertex / face count
* mean / max one-sided Hausdorff (subdivided → original surface)
* edge length statistics (mean, std, cv = std / mean)
* runtime

Writes:
    analysis_output/subdivide_distortion/per_shape.csv
    analysis_output/subdivide_distortion/summary.csv
    analysis_output/subdivide_distortion/recommendations.txt
"""
from __future__ import annotations

import sys
import time
import csv
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from GenerateData.utils.mesh_subdivision import sqrt3_subdivide  # noqa: E402

DATA_ROOT = PROJECT_ROOT / "TrainData" / "TOSCA" / "processed"
OUT_DIR = PROJECT_ROOT / "analysis_output" / "subdivide_distortion"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_STEPS = 4  # √3 grows ×3 per step; step 4 ≈ 81× original verts (cat0→2.3M, dog0→2M)
HAUS_SAMPLE = 200_000  # cap subdivided-vertex sample for proximity query


def edge_stats(v: np.ndarray, f: np.ndarray) -> Dict[str, float]:
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e.sort(axis=1)
    e = np.unique(e, axis=0)
    L = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    return {
        "edge_mean": float(L.mean()),
        "edge_std": float(L.std()),
        "edge_cv": float(L.std() / max(L.mean(), 1e-12)),
        "edge_min": float(L.min()),
        "edge_max": float(L.max()),
    }


def distortion_to_original(
    sub_v: np.ndarray, original_mesh: trimesh.Trimesh, diag: float
) -> Dict[str, float]:
    """One-sided Hausdorff: subdivided vertices → nearest point on original surface.
    Normalized by mesh bounding-box diagonal. Subsamples to HAUS_SAMPLE points
    for speed; the max/mean over a 200k uniform sample is statistically tight."""
    if len(sub_v) > HAUS_SAMPLE:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(sub_v), HAUS_SAMPLE, replace=False)
        pts = sub_v[idx]
    else:
        pts = sub_v
    _, dist, _ = trimesh.proximity.closest_point(original_mesh, pts)
    return {
        "haus_mean_abs": float(dist.mean()),
        "haus_max_abs": float(dist.max()),
        "haus_p95_abs": float(np.percentile(dist, 95)),
        "haus_mean_rel": float(dist.mean() / diag),
        "haus_max_rel": float(dist.max() / diag),
        "haus_p95_rel": float(np.percentile(dist, 95) / diag),
    }


def collect_shapes() -> List[Path]:
    out = []
    for sd in sorted(DATA_ROOT.iterdir()):
        if not sd.is_dir():
            continue
        cands = sorted(sd.glob("mesh_high_res_*.ply"))
        cands = [p for p in cands if "_subdivide_" not in p.name]
        if cands:
            out.append(cands[0])
    return out


def run() -> None:
    shapes = collect_shapes()
    print(f"Found {len(shapes)} high-res meshes.\n")

    rows: List[Dict[str, Any]] = []
    for i, mesh_path in enumerate(shapes, start=1):
        shape = mesh_path.parent.name
        print(f"[{i}/{len(shapes)}] {shape}: loading {mesh_path.name}")
        m = trimesh.load(str(mesh_path), process=False)
        v0 = np.asarray(m.vertices, dtype=np.float64)
        f0 = np.asarray(m.faces, dtype=np.int64)
        diag = float(np.linalg.norm(v0.max(axis=0) - v0.min(axis=0)))
        es0 = edge_stats(v0, f0)
        # Step 0 baseline (no distortion)
        rows.append({
            "shape": shape, "steps": 0, "n_vertices": len(v0), "n_faces": len(f0),
            "diag": diag, "subdivide_seconds": 0.0,
            "haus_mean_abs": 0.0, "haus_max_abs": 0.0, "haus_p95_abs": 0.0,
            "haus_mean_rel": 0.0, "haus_max_rel": 0.0, "haus_p95_rel": 0.0,
            **es0,
        })

        v, f = v0, f0
        for n in range(1, MAX_STEPS + 1):
            t0 = time.time()
            v, f = sqrt3_subdivide(v, f, steps=1)
            dt = time.time() - t0
            es = edge_stats(v, f)
            d = distortion_to_original(v, m, diag)
            print(
                f"    step={n} V={len(v):>8d} F={len(f):>8d} "
                f"haus_max/diag={d['haus_max_rel']:.4%} mean/diag={d['haus_mean_rel']:.4%} "
                f"edge_cv={es['edge_cv']:.3f} ({dt:.1f}s)"
            )
            rows.append({
                "shape": shape, "steps": n, "n_vertices": len(v), "n_faces": len(f),
                "diag": diag, "subdivide_seconds": dt, **d, **es,
            })

    # ── per-shape CSV ──────────────────────────────────────────────────
    per_shape_csv = OUT_DIR / "per_shape.csv"
    with per_shape_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {per_shape_csv}")

    # ── per-step summary across shapes ─────────────────────────────────
    summary: Dict[int, Dict[str, List[float]]] = {}
    for r in rows:
        s = r["steps"]
        bag = summary.setdefault(s, {k: [] for k in (
            "n_vertices", "haus_mean_rel", "haus_max_rel", "haus_p95_rel",
            "edge_cv", "subdivide_seconds",
        )})
        for k in bag:
            bag[k].append(float(r[k]))

    summary_rows = []
    for s in sorted(summary):
        row = {"steps": s}
        for k, vals in summary[s].items():
            row[f"{k}_mean"] = float(np.mean(vals))
            row[f"{k}_max"] = float(np.max(vals))
        summary_rows.append(row)

    summary_csv = OUT_DIR / "summary.csv"
    with summary_csv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"Wrote {summary_csv}")

    # ── recommendations ────────────────────────────────────────────────
    print("\nPer-step summary (averaged across shapes):")
    print(f"{'steps':>5s} {'avg_V':>10s} {'avg_haus_mean/diag':>22s} {'max_haus_max/diag':>22s} {'avg_edge_cv':>14s}")
    for r in summary_rows:
        print(
            f"{r['steps']:>5d} {r['n_vertices_mean']:>10,.0f} "
            f"{r['haus_mean_rel_mean']:>22.4%} {r['haus_max_rel_max']:>22.4%} "
            f"{r['edge_cv_mean']:>14.3f}"
        )

    # Pick the smallest #steps where avg_V ≥ 700k AND max_haus_max/diag < 0.5%.
    rec_steps_700k = None
    for r in summary_rows:
        if r["steps"] == 0:
            continue
        if r["n_vertices_mean"] >= 700_000 and r["haus_max_rel_max"] < 0.005:
            rec_steps_700k = r["steps"]
            break

    rec_path = OUT_DIR / "recommendations.txt"
    with rec_path.open("w") as fh:
        fh.write("√3 subdivision distortion analysis — TOSCA high-res meshes\n")
        fh.write("=" * 70 + "\n\n")
        fh.write("Distortion is one-sided Hausdorff (subdivided→original surface)\n")
        fh.write("normalized by the mesh bounding-box diagonal.\n\n")
        fh.write("Per-step averages:\n")
        for r in summary_rows:
            fh.write(
                f"  steps={r['steps']}  avg_V={r['n_vertices_mean']:,.0f}  "
                f"avg_haus_mean/diag={r['haus_mean_rel_mean']:.4%}  "
                f"max_haus_max/diag={r['haus_max_rel_max']:.4%}  "
                f"avg_edge_cv={r['edge_cv_mean']:.3f}\n"
            )
        fh.write("\n")
        if rec_steps_700k is not None:
            fh.write(
                f"Recommendation: use the smallest steps that reaches ≥700k verts on "
                f"average AND keeps max worst-case Hausdorff below 0.5% of the bbox diagonal.\n"
                f"  → recommended steps = {rec_steps_700k}\n"
            )
        else:
            fh.write(
                "No step count meets both ≥700k average vertices and worst-case "
                "Hausdorff < 0.5% of diagonal.  Pick by per-shape analysis.\n"
            )
    print(f"\nWrote {rec_path}")


if __name__ == "__main__":
    run()
