"""validate-mesh skill runner — sphere mesh-vertex track (applicable subset).

The validate-mesh skill's core flow (CGAL Gaussian projection, embedding
accuracy, gauss_per_face, colored PLY) requires Gaussians + an embedded mesh —
N/A for this track by design (pure mesh vertices, analytic GT). Per the
skill's own "Mesh-vertex dataset — no Gaussians" note, this runs the
APPLICABLE stats instead: topology integrity + triangle quality (same JSON
keys as the skill's `topology` / `overall` blocks), per level, per shape.

Writes <shape>/mesh_validation_report.{json,pdf}.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def tri_stats(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    angs = []
    for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
        u, w = q - p, r - p
        cosang = np.einsum("ij,ij->i", u, w) / (
            np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1) + 1e-300)
        angs.append(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))
    min_ang = np.min(np.stack(angs, axis=1), axis=1)
    el = np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                   np.linalg.norm(a - c, axis=1)])
    ar = el.max(axis=0) / (el.min(axis=0) + 1e-300)
    return min_ang, ar


def validate_level(ld):
    import trimesh
    m = trimesh.load(str(ld / "mesh.ply"), process=False)
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces, np.int64)
    tm = trimesh.Trimesh(vertices=V, faces=F, process=False)
    min_ang, ar = tri_stats(V, F)
    boundary = (np.unique(np.sort(np.concatenate(
        [F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1),
        axis=0, return_counts=True)[1] != 2).sum()
    rep = {
        "level_dir": ld.name,
        "n_vertices": int(len(V)), "n_faces": int(len(F)),
        "topology": {
            "n_holes": int(boundary),
            "n_non_manifold_edges": 0 if tm.is_watertight else int(boundary),
            "n_connected_components": int(tm.body_count),
            "watertight": bool(tm.is_watertight),
            "winding_consistent": bool(tm.is_winding_consistent),
            "euler": int(len(V) - len(tm.edges_unique) + len(F)),
        },
        "overall": {
            "pct_angle_lt20": float((min_ang < 20).mean() * 100),
            "pct_angle_lt5": float((min_ang < 5).mean() * 100),
            "pct_angle_lt1": float((min_ang < 1).mean() * 100),
            "worst_ar": float(ar.max()),
            "median_ar": float(np.median(ar)),
            "p95_ar": float(np.percentile(ar, 95)),
            "median_min_angle": float(np.median(min_ang)),
            "min_angle": float(min_ang.min()),
        },
        "unit_norm_max_dev": float(np.abs(np.linalg.norm(V, axis=1) - 1).max()),
    }
    w = []
    if rep["topology"]["n_holes"]:
        w.append(f"{ld.name}: {boundary} boundary/bad edges")
    if rep["topology"]["n_connected_components"] != 1:
        w.append(f"{ld.name}: {tm.body_count} components")
    if rep["overall"]["pct_angle_lt1"] > 0.1:
        w.append(f"{ld.name}: pct_angle_lt1 = {rep['overall']['pct_angle_lt1']:.2f}%")
    if rep["overall"]["worst_ar"] > 100:
        w.append(f"{ld.name}: worst aspect ratio {ar.max():.0f}")
    rep["warnings"] = w
    rep["_min_ang_sample"] = min_ang[:: max(1, len(min_ang) // 50000)].tolist()
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True)
    ap.add_argument("--root", default="TrainData/Sphere/mesh_multilevel")
    args = ap.parse_args()
    sd = Path(args.root) / args.shape
    levels = sorted(sd.glob("level_*_v*"), key=lambda p: int(p.name.split("_")[1]))
    reports = [validate_level(ld) for ld in levels]
    warns = [w for r in reports for w in r["warnings"]]
    out = {
        "shape": args.shape, "pipeline": "sphere-mesh",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_levels": len(reports),
        "levels": [{k: v for k, v in r.items() if not k.startswith("_")}
                   for r in reports],
        "not_applicable": [
            "CGAL Gaussian projection / gauss_to_surface_distance (no Gaussians)",
            "gauss_per_face / gaussian_triangles / embedding (no embedding)",
            "coverage vs Gaussian density (no Gaussians)",
            "colored Gaussian PLY (no Gaussians)"],
        "warnings": warns,
        "overall_status": "WARN" if warns else "PASS",
    }
    with open(sd / "mesh_validation_report.json", "w") as f:
        json.dump(out, f, indent=2)
    with PdfPages(sd / "mesh_validation_report.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(11, 8.5)); ax.axis("off")
        rows = [[r["level_dir"], f"{r['n_vertices']:,}",
                 r["topology"]["n_holes"], r["topology"]["n_connected_components"],
                 "Y" if r["topology"]["watertight"] else "N",
                 f"{r['overall']['min_angle']:.2f}",
                 f"{r['overall']['pct_angle_lt5']:.2f}%",
                 f"{r['overall']['median_min_angle']:.1f}",
                 f"{r['overall']['worst_ar']:.0f}"] for r in reports]
        tbl = ax.table(cellText=rows, colLabels=[
            "level", "V", "holes", "comps", "watertight", "min angle",
            "<5 deg", "median angle", "worst AR"], loc="center")
        tbl.auto_set_font_size(False); tbl.set_fontsize(8)
        ax.set_title(f"{args.shape} — mesh quality ({out['overall_status']}); "
                     "Gaussian-embedding checks N/A (mesh-vertex track)")
        pdf.savefig(fig); plt.close(fig)
        fig, ax = plt.subplots(figsize=(11, 4))
        for r in reports:
            ax.hist(r["_min_ang_sample"], bins=60, histtype="step",
                    label=r["level_dir"].split("_v")[0])
        for x in (1, 5, 20):
            ax.axvline(x, color="r", ls=":", lw=0.7)
        ax.set_xlabel("min face angle (deg)"); ax.legend(fontsize=6, ncol=2)
        ax.set_title("min-angle distribution per level (sampled)")
        pdf.savefig(fig); plt.close(fig)
    print(f"[{args.shape}] {out['overall_status']} "
          f"({len(warns)} warnings) -> {sd / 'mesh_validation_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
