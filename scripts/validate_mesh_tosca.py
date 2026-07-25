#!/usr/bin/env python3
"""Standalone mesh validation script for RaDe-GS embedded meshes (TOSCA / Polynomial).

Usage:
    python validate_mesh_tosca.py \
        --mesh_npz <path>/geodesic_mesh_data.npz \
        --ply_path  <path>/point_cloud/iteration_45000/point_cloud.ply \
        --output_dir <dir> \
        --pipeline tosca \
        --shape cat0
"""
import argparse
import json
import sys
import os
import datetime
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import plyfile


# ── Inline mesh quality helpers ───────────────────────────────────────────────

def _triangle_quality(vertices, faces):
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    d10 = v1 - v0
    d21 = v2 - v1
    d02 = v0 - v2
    e0_sq = (d10 * d10).sum(axis=1)
    e1_sq = (d21 * d21).sum(axis=1)
    e2_sq = (d02 * d02).sum(axis=1)
    e0 = np.sqrt(e0_sq)
    e1 = np.sqrt(e1_sq)
    e2 = np.sqrt(e2_sq)
    shortest = np.minimum(np.minimum(e0, e1), e2)
    longest = np.maximum(np.maximum(e0, e1), e2)
    aspect_ratio = longest / np.maximum(shortest, 1e-15)
    cos_A = np.clip((e1_sq + e2_sq - e0_sq) / (2 * e1 * e2 + 1e-30), -1, 1)
    cos_B = np.clip((e0_sq + e2_sq - e1_sq) / (2 * e0 * e2 + 1e-30), -1, 1)
    cos_C = np.clip((e0_sq + e1_sq - e2_sq) / (2 * e0 * e1 + 1e-30), -1, 1)
    max_cos = np.maximum(np.maximum(cos_A, cos_B), cos_C)
    min_angle = np.degrees(np.arccos(max_cos))
    return aspect_ratio, min_angle, longest


def _count_mesh_holes(faces):
    if len(faces) == 0:
        return 0
    e0 = np.sort(faces[:, [0, 1]], axis=1)
    e1 = np.sort(faces[:, [1, 2]], axis=1)
    e2 = np.sort(faces[:, [2, 0]], axis=1)
    all_edges = np.vstack([e0, e1, e2])
    dt = np.dtype([("a", np.int64), ("b", np.int64)])
    structured = np.empty(len(all_edges), dtype=dt)
    structured["a"] = all_edges[:, 0]
    structured["b"] = all_edges[:, 1]
    _, inv, counts = np.unique(structured, return_inverse=True, return_counts=True)
    occ = counts[inv]
    boundary_edges = all_edges[occ == 1]
    if len(boundary_edges) == 0:
        return 0
    n_edges = len(boundary_edges)
    boundary_verts = set(boundary_edges[:, 0].tolist()) | set(boundary_edges[:, 1].tolist())
    n_verts = len(boundary_verts)
    adj = defaultdict(set)
    for a, b in boundary_edges:
        adj[int(a)].add(int(b))
        adj[int(b)].add(int(a))
    visited = set()
    n_components = 0
    for node in adj:
        if node not in visited:
            n_components += 1
            queue = deque([node])
            while queue:
                v = queue.popleft()
                if v in visited:
                    continue
                visited.add(v)
                for nb in adj[v]:
                    if nb not in visited:
                        queue.append(nb)
    n_cycles = n_edges - n_verts + n_components
    return max(0, n_cycles - 1)


def _detect_non_manifold_edges(faces):
    from collections import Counter
    all_edges = []
    for i in range(3):
        j = (i + 1) % 3
        e = np.stack([np.minimum(faces[:, i], faces[:, j]),
                      np.maximum(faces[:, i], faces[:, j])], axis=1)
        all_edges.append(e)
    all_edges = np.vstack(all_edges)
    edge_tuples = list(map(tuple, all_edges.tolist()))
    edge_counts = Counter(edge_tuples)
    details = [(e, c) for e, c in edge_counts.items() if c > 2]
    return len(details), details


# ── Main validation logic ──────────────────────────────────────────────────────

def load_gaussians(ply_path):
    data = plyfile.PlyData.read(ply_path)
    el = data["vertex"]
    xyz = np.stack([np.asarray(el["x"]), np.asarray(el["y"]), np.asarray(el["z"])], axis=1)
    return xyz.astype(np.float64)


def load_mesh_npz(mesh_npz):
    d = np.load(mesh_npz)
    vertices = d["vertices"].astype(np.float64)
    faces = d["faces"].astype(np.int64)
    gauss_vi = d["gaussian_vertex_indices"].astype(np.int64)
    # main_component_vertex_mask marks orphan vertices (False = not in any face)
    comp_mask = d["main_component_vertex_mask"] if "main_component_vertex_mask" in d else None
    return vertices, faces, gauss_vi, comp_mask


def compute_stats(vertices, faces, gauss_vi, gauss_positions, gauss_dists, shape, pipeline,
                  face_verts=None, comp_mask=None):
    n_verts = len(vertices)
    n_faces = len(faces)
    n_gauss = len(gauss_vi)
    n_gauss_ply = len(gauss_positions)

    # Topology
    tm = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    vcc = trimesh.graph.connected_components(tm.edges_unique)
    n_components = len(vcc)
    component_sizes = sorted([len(c) for c in vcc], reverse=True)[:5]
    n_holes = _count_mesh_holes(faces)
    n_nm_edges, _ = _detect_non_manifold_edges(faces)

    # Triangle quality
    ar, min_angle, longest_edge = _triangle_quality(vertices, faces)

    # Edge lengths
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    e0 = np.linalg.norm(v1 - v0, axis=1)
    e1 = np.linalg.norm(v2 - v1, axis=1)
    e2 = np.linalg.norm(v0 - v2, axis=1)
    all_edges = np.concatenate([e0, e1, e2])
    med_edge = float(np.median(all_edges))

    # Area coverage
    cross = np.cross(v1 - v0, v2 - v0)
    tri_areas = 0.5 * np.linalg.norm(cross, axis=1)
    med_area = float(np.median(tri_areas)) if len(tri_areas) > 0 else 0.0
    n_large_10x = int((tri_areas > 10.0 * med_area).sum()) if med_area > 0 else 0
    n_large_50x = int((tri_areas > 50.0 * med_area).sum()) if med_area > 0 else 0
    pct_large_10x = round(100.0 * n_large_10x / n_faces, 3) if n_faces > 0 else 0.0

    # Overall quality
    bad_overall = (ar > 2.0) | (min_angle < 20.0)
    pct_bad = round(100.0 * bad_overall.sum() / n_faces, 2) if n_faces > 0 else 0.0

    # Gaussian-touching triangles
    is_gauss_vert = np.zeros(n_verts, dtype=bool)
    is_gauss_vert[gauss_vi] = True
    gauss_face_mask = (is_gauss_vert[faces[:, 0]] | is_gauss_vert[faces[:, 1]] | is_gauss_vert[faces[:, 2]])
    n_gauss_faces = int(gauss_face_mask.sum())
    gauss_ar = ar[gauss_face_mask]
    gauss_min_angle = min_angle[gauss_face_mask]
    bad_gauss = (gauss_ar > 2.0) | (gauss_min_angle < 20.0)
    pct_gauss_bad = round(100.0 * bad_gauss.sum() / n_gauss_faces, 2) if n_gauss_faces > 0 else 0.0
    n_gauss_sliver = int((gauss_min_angle < 1.0).sum()) if len(gauss_min_angle) > 0 else 0

    # Gaussians per face
    vert_faces_map = [[] for _ in range(n_verts)]
    for fi in range(n_faces):
        for col in range(3):
            vert_faces_map[int(faces[fi, col])].append(fi)
    gauss_per_face = np.zeros(n_faces, dtype=np.int32)
    for gi in range(n_gauss):
        vi = int(gauss_vi[gi])
        for fi in vert_faces_map[vi]:
            gauss_per_face[fi] += 1
    n_zero_faces = int((gauss_per_face == 0).sum())
    n_one_faces = int((gauss_per_face == 1).sum())
    n_two_faces = int((gauss_per_face == 2).sum())
    n_5plus_faces = int((gauss_per_face >= 5).sum())
    occupied = gauss_per_face[gauss_per_face > 0]
    mean_per_occupied = round(float(occupied.mean()), 4) if len(occupied) > 0 else 0.0
    max_per_face = int(gauss_per_face.max()) if n_faces > 0 else 0

    # Gauss-to-vertex distance
    mesh_verts_at_gauss = vertices[gauss_vi]
    g2v_dist = np.linalg.norm(gauss_positions[:n_gauss] - mesh_verts_at_gauss, axis=1)

    def _scalar_stats(arr):
        if len(arr) == 0:
            return {}
        return {
            "min": round(float(np.min(arr)), 8),
            "median": round(float(np.median(arr)), 8),
            "mean": round(float(np.mean(arr)), 8),
            "max": round(float(np.max(arr)), 8),
        }

    # ── Projection correspondence ──────────────────────────────────────────
    # Does the fresh CGAL projection land on the face that contains gauss_vi[i]?
    # A mismatch means the stored embedding vertex is not the nearest surface point
    # — common for orphan Gaussians and significantly collapsed vertices.
    if face_verts is not None and len(face_verts) == n_gauss:
        # Check: gauss_vi[i] in face_verts[i] (any of the 3 face vertex indices)
        vi_expanded = gauss_vi[:n_gauss].reshape(-1, 1)          # (G, 1)
        proj_match = (face_verts == vi_expanded).any(axis=1)      # (G,) bool
        n_proj_mismatch = int((~proj_match).sum())
        pct_proj_mismatch = round(100.0 * n_proj_mismatch / max(n_gauss, 1), 2)
        # Distance ratio: g2v_dist / gauss_dists — ratio >> 1 means embedding vertex
        # is much farther from the Gaussian than the true closest surface point.
        ratio = g2v_dist / np.maximum(gauss_dists, 1e-15)
        proj_corr = {
            "n_proj_vertex_mismatch": n_proj_mismatch,
            "pct_proj_vertex_mismatch": pct_proj_mismatch,
            "dist_ratio_median": round(float(np.median(ratio)), 4),
            "dist_ratio_p95": round(float(np.percentile(ratio, 95)), 4),
            "dist_ratio_p99": round(float(np.percentile(ratio, 99)), 4),
            "n_dist_ratio_gt2": int((ratio > 2.0).sum()),
            "n_dist_ratio_gt10": int((ratio > 10.0).sum()),
        }
    else:
        proj_corr = {"n_proj_vertex_mismatch": -1, "note": "face_verts not available"}

    # ── Orphan Gaussians ───────────────────────────────────────────────────
    # Orphan vertices have main_component_vertex_mask == False.
    # Their Gaussians are isolated — MMP cannot reach them through the face graph.
    if comp_mask is not None:
        gauss_in_main = comp_mask[gauss_vi[:n_gauss]]          # (G,) bool
        n_orphan_gauss = int((~gauss_in_main).sum())
        # Cross-check: vertices that appear in no face (independent of comp_mask)
        verts_in_faces = np.zeros(n_verts, dtype=bool)
        verts_in_faces[faces.ravel()] = True
        n_verts_orphan = int((~verts_in_faces).sum())
        gauss_in_face_set = verts_in_faces[gauss_vi[:n_gauss]]
        n_gauss_orphan_face = int((~gauss_in_face_set).sum())
        orphan_stats = {
            "has_component_mask": True,
            "n_orphan_gaussians": n_orphan_gauss,
            "pct_orphan_gaussians": round(100.0 * n_orphan_gauss / max(n_gauss, 1), 3),
            "n_orphan_vertices_total": n_verts_orphan,
            "n_gaussians_not_in_any_face": n_gauss_orphan_face,
            "mask_agrees_with_face_set": n_orphan_gauss == n_gauss_orphan_face,
        }
    else:
        # No mask in NPZ — detect orphans purely from face adjacency
        verts_in_faces = np.zeros(n_verts, dtype=bool)
        verts_in_faces[faces.ravel()] = True
        n_verts_orphan = int((~verts_in_faces).sum())
        gauss_in_face_set = verts_in_faces[gauss_vi[:n_gauss]]
        n_gauss_orphan_face = int((~gauss_in_face_set).sum())
        orphan_stats = {
            "has_component_mask": False,
            "n_orphan_gaussians": n_gauss_orphan_face,
            "pct_orphan_gaussians": round(100.0 * n_gauss_orphan_face / max(n_gauss, 1), 3),
            "n_orphan_vertices_total": n_verts_orphan,
            "n_gaussians_not_in_any_face": n_gauss_orphan_face,
            "mask_agrees_with_face_set": True,
        }

    return {
        "shape": shape,
        "pipeline": pipeline,
        "timestamp": datetime.datetime.now().isoformat(),
        "n_vertices": n_verts,
        "n_faces": n_faces,
        "n_gaussians": n_gauss,
        "n_gaussians_ply": n_gauss_ply,
        "gaussian_count_match": n_gauss == n_gauss_ply,
        "topology": {
            "n_holes": n_holes,
            "n_non_manifold_edges": n_nm_edges,
            "n_connected_components": n_components,
            "component_sizes": component_sizes,
        },
        "overall": {
            "pct_bad": pct_bad,
            "pct_angle_lt20": round(100.0 * (min_angle < 20.0).sum() / n_faces, 2) if n_faces > 0 else 0.0,
            "pct_angle_lt5": round(100.0 * (min_angle < 5.0).sum() / n_faces, 3) if n_faces > 0 else 0.0,
            "pct_angle_lt1": round(100.0 * (min_angle < 1.0).sum() / n_faces, 4) if n_faces > 0 else 0.0,
            "worst_ar": round(float(ar.max()), 2) if n_faces > 0 else 0.0,
            "median_ar": round(float(np.median(ar)), 4) if n_faces > 0 else 0.0,
            "p95_ar": round(float(np.percentile(ar, 95)), 3) if n_faces > 0 else 0.0,
            "median_min_angle": round(float(np.median(min_angle)), 2) if n_faces > 0 else 0.0,
        },
        "gaussian_triangles": {
            "n_gauss_faces": n_gauss_faces,
            "pct_gauss_bad": pct_gauss_bad,
            "worst_gauss_ar": round(float(gauss_ar.max()), 2) if len(gauss_ar) > 0 else 0.0,
            "median_gauss_min_angle": round(float(np.median(gauss_min_angle)), 2) if len(gauss_min_angle) > 0 else 0.0,
            "p1_gauss_min_angle": round(float(np.percentile(gauss_min_angle, 1)), 2) if len(gauss_min_angle) > 0 else 0.0,
            "n_gauss_sliver": n_gauss_sliver,
        },
        "coverage": {
            "median_edge": round(med_edge, 6),
            "max_edge": round(float(all_edges.max()), 6) if len(all_edges) > 0 else 0.0,
            "n_large_10x": n_large_10x,
            "pct_large_10x": pct_large_10x,
            "n_large_50x": n_large_50x,
        },
        "gauss_per_face": {
            "pct_0": round(100.0 * n_zero_faces / n_faces, 2) if n_faces > 0 else 0.0,
            "pct_1": round(100.0 * n_one_faces / n_faces, 2) if n_faces > 0 else 0.0,
            "pct_2": round(100.0 * n_two_faces / n_faces, 2) if n_faces > 0 else 0.0,
            "pct_5plus": round(100.0 * n_5plus_faces / n_faces, 2) if n_faces > 0 else 0.0,
            "mean_per_occupied": mean_per_occupied,
            "max": max_per_face,
        },
        "gauss_to_mesh_vertex_distance": {
            **_scalar_stats(g2v_dist),
            "pct_exact_match": round(100.0 * (g2v_dist < 1e-10).sum() / max(n_gauss, 1), 2),
            "n_mismatch_gt_1e6": int((g2v_dist > 1e-6).sum()),
        },
        "gauss_to_surface_distance": {
            **_scalar_stats(gauss_dists),
            "p95": round(float(np.percentile(gauss_dists, 95)), 8) if len(gauss_dists) > 0 else 0.0,
            "p99": round(float(np.percentile(gauss_dists, 99)), 8) if len(gauss_dists) > 0 else 0.0,
            "pct_lt_1e3": round(100.0 * (gauss_dists < 1e-3).sum() / max(n_gauss, 1), 2),
            "pct_lt_1e6": round(100.0 * (gauss_dists < 1e-6).sum() / max(n_gauss, 1), 2),
        },
        "embedding": {
            "n_snapped": int((gauss_vi < n_verts - n_gauss).sum()),
            "n_inserted": n_gauss,
            "pct_snapped": 0.0,
        },
        "projection_correspondence": proj_corr,
        "orphan_gaussians": orphan_stats,
    }


def collect_warnings(stats):
    warns = []
    if not stats.get("gaussian_count_match", True):
        warns.append(f"n_gaussians_ply ({stats['n_gaussians_ply']}) != n_gaussians_npz ({stats['n_gaussians']})")
    topo = stats.get("topology", {})
    if topo.get("n_holes", 0) > 0:
        warns.append(f"topology.n_holes = {topo['n_holes']} (boundary loops present)")
    if topo.get("n_non_manifold_edges", 0) > 0:
        warns.append(f"topology.n_non_manifold_edges = {topo['n_non_manifold_edges']}")
    if topo.get("n_connected_components", 1) > 1:
        warns.append(f"topology.n_connected_components = {topo['n_connected_components']}")
    gt = stats.get("gaussian_triangles", {})
    if gt.get("n_gauss_sliver", 0) > 0:
        warns.append(f"gaussian_triangles.n_gauss_sliver = {gt['n_gauss_sliver']} (MMP may hang!)")
    ov = stats.get("overall", {})
    if ov.get("pct_bad", 0) > 10:
        warns.append(f"overall.pct_bad = {ov['pct_bad']}% > 10%")
    if ov.get("pct_angle_lt1", 0) > 0.1:
        warns.append(f"overall.pct_angle_lt1 = {ov['pct_angle_lt1']}% > 0.1%")
    if ov.get("worst_ar", 0) > 100:
        warns.append(f"overall.worst_ar = {ov['worst_ar']} > 100")
    pc = stats.get("projection_correspondence", {})
    if pc.get("n_proj_vertex_mismatch", 0) > 0:
        warns.append(
            f"projection_correspondence: {pc['n_proj_vertex_mismatch']:,} Gaussians "
            f"({pc.get('pct_proj_vertex_mismatch',0):.2f}%) project to a face that does NOT "
            f"contain their embedding vertex"
        )
    if pc.get("n_dist_ratio_gt10", 0) > 0:
        warns.append(
            f"projection_correspondence: {pc['n_dist_ratio_gt10']:,} Gaussians have "
            f"g2v_dist/surf_dist > 10 (embedding vertex far from true surface projection)"
        )
    og = stats.get("orphan_gaussians", {})
    if og.get("n_orphan_gaussians", 0) > 0:
        warns.append(
            f"orphan_gaussians: {og['n_orphan_gaussians']:,} Gaussians "
            f"({og.get('pct_orphan_gaussians',0):.3f}%) map to orphan vertices "
            f"(not in any face — MMP unreachable)"
        )
    return warns


def generate_pdf(stats, gauss_dists, faces, vertices, min_angle_arr, ar_arr, output_dir, shape):
    pdf_path = os.path.join(output_dir, "validation_plots.pdf")
    warns = collect_warnings(stats)
    ov = stats.get("overall", {})
    topo = stats.get("topology", {})
    gt = stats.get("gaussian_triangles", {})

    pc = stats.get("projection_correspondence", {})
    og = stats.get("orphan_gaussians", {})

    with PdfPages(pdf_path) as pdf:
        # Page 1: Checklist
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.axis("off")
        lines = [
            f"Shape: {stats.get('shape', '?')}   Pipeline: {stats.get('pipeline', '?')}",
            f"Timestamp: {stats.get('timestamp', '')}",
            "",
            f"  N vertices: {stats['n_vertices']:,}   N faces: {stats['n_faces']:,}   N Gaussians: {stats['n_gaussians']:,}",
            f"  Gaussian count match: {'PASS ✓' if stats.get('gaussian_count_match') else 'WARN ⚠'}",
            f"  n_holes:              {'PASS ✓' if topo.get('n_holes', 0) == 0 else 'WARN ⚠  ' + str(topo['n_holes'])}",
            f"  n_non_manifold_edges: {'PASS ✓' if topo.get('n_non_manifold_edges', 0) == 0 else 'WARN ⚠  ' + str(topo['n_non_manifold_edges'])}",
            f"  n_components:         {'PASS ✓' if topo.get('n_connected_components', 1) == 1 else 'WARN ⚠  ' + str(topo['n_connected_components'])}",
            f"  n_gauss_slivers:      {'PASS ✓' if gt.get('n_gauss_sliver', 0) == 0 else 'WARN ⚠  ' + str(gt['n_gauss_sliver'])}",
            f"  pct_bad:              {'PASS ✓' if ov.get('pct_bad', 0) <= 10 else 'WARN ⚠  '}{ov.get('pct_bad', '?')}%",
            f"  pct_angle_lt1:        {'PASS ✓' if ov.get('pct_angle_lt1', 0) <= 0.1 else 'WARN ⚠  '}{ov.get('pct_angle_lt1', '?')}%",
            f"  worst_ar:             {'PASS ✓' if ov.get('worst_ar', 0) <= 100 else 'WARN ⚠  '}{ov.get('worst_ar', '?')}",
            f"  proj_mismatch:        {'PASS ✓' if pc.get('n_proj_vertex_mismatch', 0) == 0 else 'WARN ⚠  ' + str(pc.get('n_proj_vertex_mismatch',0))}  "
            f"(dist_ratio p99={pc.get('dist_ratio_p99', '?')}  ratio_gt10={pc.get('n_dist_ratio_gt10', '?')})",
            f"  orphan_gaussians:     {'PASS ✓' if og.get('n_orphan_gaussians', 0) == 0 else 'WARN ⚠  ' + str(og.get('n_orphan_gaussians',0))}  "
            f"({og.get('pct_orphan_gaussians', 0):.3f}%  mask_agrees={og.get('mask_agrees_with_face_set','?')})",
            "",
            f"  Warnings ({len(warns)}):",
        ]
        for w in warns:
            lines.append(f"    ⚠ {w}")
        if not warns:
            lines.append("    None")
        text = "\n".join(lines)
        ax.text(0.02, 0.98, text, transform=ax.transAxes,
                fontfamily="monospace", fontsize=10, verticalalignment="top")
        ax.set_title(f"Mesh Validation Checklist — {shape}", fontsize=13)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Page 2: Triangle quality histograms
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].hist(min_angle_arr, bins=80, color="steelblue", edgecolor="none")
        for th, col in [(1, "red"), (5, "orange"), (20, "gold")]:
            axes[0].axvline(th, color=col, linestyle="--", label=f"{th}°")
        axes[0].set_xlabel("Min angle (degrees)")
        axes[0].set_ylabel("Count")
        axes[0].set_title("Min angle per triangle")
        axes[0].legend()

        axes[1].hist(np.clip(ar_arr, 0, 20), bins=80, color="salmon", edgecolor="none")
        for th, col in [(2, "orange"), (5, "red")]:
            axes[1].axvline(th, color=col, linestyle="--", label=f"AR={th}")
        axes[1].set_xlabel("Aspect ratio (clipped at 20)")
        axes[1].set_ylabel("Count")
        axes[1].set_title("Aspect ratio per triangle")
        axes[1].legend()
        fig.suptitle(f"Triangle Quality — {shape}", fontsize=12)
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Page 3: Gauss-to-surface distance
        fig, ax = plt.subplots(figsize=(9, 5))
        pos_dists = np.clip(gauss_dists, 1e-12, None)
        ax.hist(np.log10(pos_dists), bins=80, color="teal", edgecolor="none")
        g2s = stats.get("gauss_to_surface_distance", {})
        for key, val in [("p50", g2s.get("median", None)), ("p95", g2s.get("p95", None)), ("p99", g2s.get("p99", None)), ("max", g2s.get("max", None))]:
            if val and val > 0:
                ax.axvline(np.log10(val), linestyle="--", label=f"{key}={val:.2e}")
        ax.set_xlabel("log10(Gauss-to-surface distance)")
        ax.set_ylabel("Count")
        ax.set_title(f"Gaussian-to-Surface Distance Distribution — {shape}")
        ax.legend()
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        # Page 4: Placeholder for colored PLY render
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.axis("off")
        ax.text(0.5, 0.5, "Colored PLY written to:\nvalidation_gaussians_colored.ply\n(render offline with Open3D or MeshLab)",
                ha="center", va="center", fontsize=12, transform=ax.transAxes)
        ax.set_title(f"Gaussian Surface Distance Render — {shape}")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

    return pdf_path


def write_colored_ply(gaussian_positions, gauss_dists, output_dir):
    n = len(gaussian_positions)
    p99 = float(np.percentile(gauss_dists, 99)) if n > 0 else 1.0
    p_min = float(np.min(gauss_dists)) if n > 0 else 0.0
    norm = np.clip((gauss_dists - p_min) / max(p99 - p_min, 1e-15), 0, 1)

    cmap = plt.get_cmap("jet")
    colors = (cmap(norm)[:, :3] * 255).astype(np.uint8)

    dtype = [("x", np.float32), ("y", np.float32), ("z", np.float32),
             ("red", np.uint8), ("green", np.uint8), ("blue", np.uint8)]
    arr = np.zeros(n, dtype=dtype)
    arr["x"] = gaussian_positions[:, 0].astype(np.float32)
    arr["y"] = gaussian_positions[:, 1].astype(np.float32)
    arr["z"] = gaussian_positions[:, 2].astype(np.float32)
    arr["red"] = colors[:, 0]
    arr["green"] = colors[:, 1]
    arr["blue"] = colors[:, 2]

    el = plyfile.PlyElement.describe(arr, "vertex")
    out_path = os.path.join(output_dir, "validation_gaussians_colored.ply")
    plyfile.PlyData([el], text=False).write(out_path)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh_npz", required=True)
    parser.add_argument("--ply_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--pipeline", default="tosca", choices=["tosca", "poly"])
    parser.add_argument("--shape", default="unknown")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f" validate-mesh  shape={args.shape}  pipeline={args.pipeline}")
    print(f"{'='*60}")
    print(f"  mesh_npz : {args.mesh_npz}")
    print(f"  ply_path : {args.ply_path}")
    print(f"  output   : {args.output_dir}")

    # 1. Load data
    print("\n[1] Loading Gaussians from PLY ...")
    gaussian_positions = load_gaussians(args.ply_path)
    print(f"    {len(gaussian_positions):,} Gaussians")

    print("[2] Loading mesh NPZ ...")
    vertices, faces, gauss_vi, comp_mask = load_mesh_npz(args.mesh_npz)
    has_mask = comp_mask is not None
    print(f"    {len(vertices):,} vertices, {len(faces):,} faces, {len(gauss_vi):,} embedded Gaussians"
          f"  (component_mask={'yes' if has_mask else 'no'})")

    if len(gauss_vi) != len(gaussian_positions):
        print(f"  WARN: Gaussian count mismatch — npz has {len(gauss_vi)}, PLY has {len(gaussian_positions)}")

    # 2. CGAL projection
    print("[3] Running CGAL projection for fresh surface distances ...")
    sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")
    from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
        find_closest_mesh_faces_barycentric_cgal,
    )
    n_gauss = min(len(gauss_vi), len(gaussian_positions))
    face_verts, bary, gauss_dists = find_closest_mesh_faces_barycentric_cgal(
        gaussian_centers=gaussian_positions[:n_gauss],
        mesh_vertices=vertices,
        mesh_faces=faces.astype(np.int64),
        return_distances=True,
    )

    # 3. Compute stats
    print("[4] Computing mesh quality statistics ...")
    ar_arr, min_angle_arr, _ = _triangle_quality(vertices, faces)
    stats = compute_stats(
        vertices=vertices,
        faces=faces,
        gauss_vi=gauss_vi[:n_gauss],
        gauss_positions=gaussian_positions[:n_gauss],
        gauss_dists=gauss_dists,
        shape=args.shape,
        pipeline=args.pipeline,
        face_verts=face_verts,
        comp_mask=comp_mask,
    )

    # 4. Write JSON
    json_path = os.path.join(args.output_dir, "validation_report.json")
    with open(json_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[5] JSON report → {json_path}")

    # 5. Write PDF
    pdf_path = generate_pdf(stats, gauss_dists, faces, vertices, min_angle_arr, ar_arr, args.output_dir, args.shape)
    print(f"[6] PDF report  → {pdf_path}")

    # 6. Write colored PLY
    ply_out = write_colored_ply(gaussian_positions[:n_gauss], gauss_dists, args.output_dir)
    print(f"[7] Colored PLY → {ply_out}")

    # 7. Print summary
    warns = collect_warnings(stats)
    print(f"\n{'='*60}")
    status = "PASS" if not warns else "WARN"
    print(f" {status} — {args.shape}  ({len(warns)} warnings)")
    print(f"{'='*60}")
    print(f"  n_verts={stats['n_vertices']:,}  n_faces={stats['n_faces']:,}  n_gauss={stats['n_gaussians']:,}")
    topo = stats.get("topology", {})
    ov = stats.get("overall", {})
    gt_tri = stats.get("gaussian_triangles", {})
    g2s = stats.get("gauss_to_surface_distance", {})
    print(f"  holes={topo.get('n_holes',0)}  nm_edges={topo.get('n_non_manifold_edges',0)}  components={topo.get('n_connected_components',1)}")
    print(f"  pct_bad={ov.get('pct_bad',0)}%  median_min_angle={ov.get('median_min_angle',0):.1f}°  worst_ar={ov.get('worst_ar',0)}")
    print(f"  n_gauss_slivers={gt_tri.get('n_gauss_sliver',0)}")
    print(f"  gauss_surf_dist: median={g2s.get('median',0):.3e}  p95={g2s.get('p95',0):.3e}  p99={g2s.get('p99',0):.3e}  max={g2s.get('max',0):.3e}")
    pc = stats.get("projection_correspondence", {})
    print(f"  proj_mismatch={pc.get('n_proj_vertex_mismatch',0):,}  dist_ratio_median={pc.get('dist_ratio_median',0):.3f}  dist_ratio_gt10={pc.get('n_dist_ratio_gt10',0):,}")
    og = stats.get("orphan_gaussians", {})
    print(f"  orphan_gaussians={og.get('n_orphan_gaussians',0):,} ({og.get('pct_orphan_gaussians',0):.3f}%)  mask_agrees={og.get('mask_agrees_with_face_set','?')}")
    if warns:
        print(f"\n  Warnings:")
        for w in warns:
            print(f"    ⚠ {w}")
    print()


if __name__ == "__main__":
    main()
