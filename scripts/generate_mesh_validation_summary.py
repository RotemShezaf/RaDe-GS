#!/usr/bin/env python3
"""Aggregate per-shape validation_report.json files into a summary."""
import json, os, datetime, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

import glob as _glob

out_base = sys.argv[1] if len(sys.argv) > 1 else "/tmp/validate_mesh_out"
shapes_data = []

json_files = sorted(_glob.glob(os.path.join(out_base, "**/validation_report.json"), recursive=True))
print(f"Found {len(json_files)} validation reports under {out_base}")

for json_path in json_files:
    with open(json_path) as f:
        s = json.load(f)
    topo = s.get("topology", {})
    gt = s.get("gaussian_triangles", {})
    ov = s.get("overall", {})
    g2s = s.get("gauss_to_surface_distance", {})
    n_warns = sum([
        int(not s.get("gaussian_count_match", True)),
        int(topo.get("n_holes", 0) > 0),
        int(topo.get("n_non_manifold_edges", 0) > 0),
        int(topo.get("n_connected_components", 1) > 1),
        int(gt.get("n_gauss_sliver", 0) > 0),
        int(ov.get("pct_bad", 0) > 10),
        int(ov.get("pct_angle_lt1", 0) > 0.1),
        int(ov.get("worst_ar", 0) > 100),
    ])
    shapes_data.append({
        "shape": s.get("shape", os.path.basename(os.path.dirname(json_path))),
        "n_gaussians": s.get("n_gaussians", 0),
        "n_faces": s.get("n_faces", 0),
        "n_holes": topo.get("n_holes", 0),
        "n_nm_edges": topo.get("n_non_manifold_edges", 0),
        "n_components": topo.get("n_connected_components", 1),
        "n_slivers": gt.get("n_gauss_sliver", 0),
        "pct_bad": ov.get("pct_bad", 0),
        "pct_angle_lt1": ov.get("pct_angle_lt1", 0),
        "worst_ar": ov.get("worst_ar", 0),
        "gauss_surf_p99": g2s.get("p99", 0),
        "gauss_surf_max": g2s.get("max", 0),
        "n_proj_mismatch": s.get("projection_correspondence", {}).get("n_proj_vertex_mismatch", -1),
        "pct_proj_mismatch": s.get("projection_correspondence", {}).get("pct_proj_vertex_mismatch", -1),
        "dist_ratio_p99": s.get("projection_correspondence", {}).get("dist_ratio_p99", -1),
        "n_dist_ratio_gt10": s.get("projection_correspondence", {}).get("n_dist_ratio_gt10", -1),
        "n_orphan_gauss": s.get("orphan_gaussians", {}).get("n_orphan_gaussians", -1),
        "pct_orphan_gauss": s.get("orphan_gaussians", {}).get("pct_orphan_gaussians", -1),
        "n_warnings": n_warns,
    })

print(f"Loaded {len(shapes_data)} shapes")
total_slivers = int(sum(s["n_slivers"] for s in shapes_data))
total_orphans = int(sum(s["n_orphan_gauss"] for s in shapes_data if s.get("n_orphan_gauss", -1) >= 0))
mean_pct_bad = float(np.mean([s["pct_bad"] for s in shapes_data]))
mean_p99 = float(np.mean([s["gauss_surf_p99"] for s in shapes_data]))
print(f"Total slivers: {total_slivers:,}")
print(f"Total orphan Gaussians: {total_orphans:,}")
print(f"Mean pct_bad: {mean_pct_bad:.2f}%")
print(f"Mean gauss_surf_p99: {mean_p99:.4f}")

summary = {
    "timestamp": datetime.datetime.now().isoformat(),
    "total_shapes": len(shapes_data),
    "shapes_with_warnings": sum(1 for s in shapes_data if s["n_warnings"] > 0),
    "total_slivers": total_slivers,
    "total_orphan_gaussians": total_orphans,
    "mean_pct_bad": round(mean_pct_bad, 2),
    "mean_gauss_surf_p99": round(mean_p99, 4),
    "shapes": shapes_data,
}
summary_json = os.path.join(out_base, "validation_summary.json")
with open(summary_json, "w") as f:
    json.dump(summary, f, indent=2)
print(f"JSON: {summary_json}")

names = [s["shape"].replace("_sweep_", "\n") for s in shapes_data]

with PdfPages(os.path.join(out_base, "validation_summary.pdf")) as pdf:
    # Page 1: table
    fig, ax = plt.subplots(figsize=(18, 12))
    ax.axis("off")
    col_labels = ["Shape", "N_gauss", "Holes", "NM_edges", "Comps", "Slivers",
                  "pct_bad%", "pct_lt1%", "worst_ar", "surf_p99",
                  "proj_mis%", "orphans", "N_warn"]
    rows = [[s["shape"], f"{s['n_gaussians']:,}", str(s["n_holes"]), str(s["n_nm_edges"]),
             str(s["n_components"]), str(s["n_slivers"]), f"{s['pct_bad']:.1f}",
             f"{s['pct_angle_lt1']:.3f}", f"{s['worst_ar']:.0f}", f"{s['gauss_surf_p99']:.3f}",
             f"{s.get('pct_proj_mismatch',-1):.1f}", str(s.get("n_orphan_gauss", "?")),
             str(s["n_warnings"])]
            for s in shapes_data]
    tbl = ax.table(cellText=rows, colLabels=col_labels, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.5)
    tbl.scale(1, 1.4)
    for i, s in enumerate(shapes_data):
        clr = ("#FFD0D0" if s["n_slivers"] > 25000 else
               "#FFE8CC" if s["n_slivers"] > 15000 else
               "#FFFACD" if s["n_slivers"] > 0 else "#E8FFE8")
        for j in range(len(col_labels)):
            tbl[i+1, j].set_facecolor(clr)
    ax.set_title(f"TOSCA Mesh Validation — {len(shapes_data)} shapes\n"
                 f"All have slivers.  Total slivers: {total_slivers:,}  |  "
                 f"Total orphan Gaussians: {total_orphans:,}  |  Mean pct_bad: {mean_pct_bad:.1f}%",
                 fontsize=10)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # Page 2: sliver bar chart
    fig, ax = plt.subplots(figsize=(15, 6))
    slivers = [s["n_slivers"] for s in shapes_data]
    colors = ["#d62728" if v > 25000 else "#ff7f0e" if v > 15000 else "#2ca02c" for v in slivers]
    ax.bar(range(len(names)), slivers, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("n_gauss_slivers")
    ax.set_title(f"Sliver Count per Shape  (total={total_slivers:,})\nred>25K  orange>15K  green<15K")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # Page 3: pct_bad
    fig, ax = plt.subplots(figsize=(15, 5))
    pct_bads = [s["pct_bad"] for s in shapes_data]
    ax.bar(range(len(names)), pct_bads,
           color=["#d62728" if v > 15 else "#ff7f0e" if v > 10 else "#2ca02c" for v in pct_bads])
    ax.axhline(10, color="red", linestyle="--", label="10% threshold")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("pct_bad (%)")
    ax.set_title("% Bad Triangles (AR>2 or min_angle<20°)")
    ax.legend()
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # Page 4: gauss surf p99
    fig, ax = plt.subplots(figsize=(15, 5))
    ax.bar(range(len(names)), [s["gauss_surf_p99"] for s in shapes_data], color="steelblue")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("Gauss-to-surface p99")
    ax.set_title("Gaussian-to-Surface Distance (p99)")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # Page 5: orphan Gaussians
    fig, ax = plt.subplots(figsize=(15, 5))
    orphan_counts = [s.get("n_orphan_gauss", 0) for s in shapes_data]
    ax.bar(range(len(names)), orphan_counts,
           color=["#d62728" if v > 5000 else "#ff7f0e" if v > 2000 else "#2ca02c" for v in orphan_counts])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("n_orphan_gaussians")
    ax.set_title(f"Orphan Gaussians per Shape  (total={total_orphans:,})\n"
                 "Orphans map to isolated vertices — MMP cannot assign geodesic distances to them")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # Page 6: projection mismatch %
    fig, ax = plt.subplots(figsize=(15, 5))
    mismatch_pcts = [s.get("pct_proj_mismatch", 0) for s in shapes_data]
    ax.bar(range(len(names)), mismatch_pcts, color="mediumpurple")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=7, rotation=45, ha="right")
    ax.set_ylabel("% Gaussians with proj mismatch")
    ax.set_title("Projection Correspondence Mismatch %\n"
                 "(Gaussians whose embedding vertex is not in their closest face — includes collapsed + orphans)")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)

print(f"PDF: {os.path.join(out_base, 'validation_summary.pdf')}")
