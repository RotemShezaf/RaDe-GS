#!/usr/bin/env python3
"""Multi-mesh subdivision analysis on all TOSCA high-res shapes.

Compares Kobbelt √3 vs MBASS butterfly (Jeong, Kim, Yoon 2024 — Appl. Math.
Lett. 154, 109087) at multiple subdivision levels chosen *per shape* so the
two schemes hit the same target vertex count. Sweeps ω across the C² range
proven in the paper (ω ∈ [0.4, 2.5], Sec. 4) plus the boundary values
ω = 0 (classical interpolatory butterfly, only C¹) and ω = 1 (Loop scheme
per Remark 3.1).

Per (shape, scheme, level, ω) we report:

Geometry
  - V, F, runtime
  - mean / std edge length, edge length CV (σ/μ)
  - mean min triangle angle, min min triangle angle
  - triangle quality Q = 4√3·area / Σℓ²  (mean and min)
  - surface area + signed Δarea% vs original

Surface fidelity
  - Hausdorff p50, p95, max from 200k area-weighted subdivided samples
    to the original surface; normalized to bbox diagonal

Topological / "deficiency" checks   (the user's "watered regions" check)
  - watertight  (trimesh.is_watertight; True iff every edge has 2 incident
    faces and the surface is consistent)
  - n_boundary_edges, n_non_manifold_edges, euler_characteristic
  - euler_match_original  (Euler characteristic preserved? topology check)
  - n_zero_area_faces, n_duplicate_vertices

C² smoothness proxies   (the paper proves C² over a regular grid only;
  here we measure it indirectly on the irregular TOSCA meshes)
  - normal_lap_l2:  L² norm of (n_face1 − n_face2) summed across interior
    edges and divided by the edge count.  Smaller ⇒ smoother face-normal
    field ⇒ at least C¹.
  - dihedral_var:  std-dev of |180° − dihedral| across interior edges.
    Smaller ⇒ flatter / smoother surface.
  - curvature_lap_l2:  per-vertex discrete mean-curvature magnitude
    H_i = ‖cot-Lap(p)_i‖.  We then take the L² norm of the *Laplacian
    of H* across vertices.  Lower ⇒ H varies smoothly ⇒ C² behavior
    (a continuous mean-curvature field is the discrete signature of C²).

Behavior preservation (interpolatory check)
  - max_orig_vertex_displacement:  max ‖v_subdiv[:V₀] − v_orig‖
    (zero ⇔ original control points lie on the limit surface)

Outputs
  - results.json
  - report.md  (table + per-metric per-tier verdicts and final recommendation)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from GenerateData.utils.mesh_subdivision import (  # noqa: E402
    butterfly_subdivide,
    compute_subdivision_steps,
    sqrt3_subdivide,
)


# ----- helpers (mostly shared with the earlier comparison script) ----------

def edge_lengths(v, f):
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    return np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)


def face_normals_areas(v, f):
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    a = np.linalg.norm(n, axis=1)
    nrm = np.where(a[:, None] > 0, n / np.maximum(a[:, None], 1e-30), 0.0)
    return nrm, 0.5 * a


def triangle_min_angles_deg(v, f):
    p = v[f]
    a = np.linalg.norm(p[:, 1] - p[:, 2], axis=1)
    b = np.linalg.norm(p[:, 0] - p[:, 2], axis=1)
    c = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
    cosA = np.clip((b * b + c * c - a * a) / (2 * b * c + 1e-30), -1, 1)
    cosB = np.clip((a * a + c * c - b * b) / (2 * a * c + 1e-30), -1, 1)
    cosC = np.clip((a * a + b * b - c * c) / (2 * a * b + 1e-30), -1, 1)
    ang = np.degrees(np.arccos(np.stack([cosA, cosB, cosC], axis=1)))
    return ang.min(axis=1)


def triangle_quality(v, f):
    p = v[f]
    a2 = np.sum((p[:, 1] - p[:, 2]) ** 2, axis=1)
    b2 = np.sum((p[:, 0] - p[:, 2]) ** 2, axis=1)
    c2 = np.sum((p[:, 0] - p[:, 1]) ** 2, axis=1)
    _, area = face_normals_areas(v, f)
    denom = a2 + b2 + c2
    return 4.0 * np.sqrt(3.0) * area / np.maximum(denom, 1e-30)


def _edge_data(f):
    """Vectorized edge analysis.

    Returns:
      counts            (E,) int   — face count per unique edge
      edge_vertex_idx   (E, 2) int — sorted vertex indices per unique edge
      pair_face_a/b     (Ei,) int  — face ids on each side of every interior edge
      pair_edge_id      (Ei,) int  — unique-edge id of each pair
    """
    F = len(f)
    half = np.empty((3 * F, 2), dtype=np.int64)
    half[0::3, 0] = f[:, 0]; half[0::3, 1] = f[:, 1]
    half[1::3, 0] = f[:, 1]; half[1::3, 1] = f[:, 2]
    half[2::3, 0] = f[:, 2]; half[2::3, 1] = f[:, 0]
    half_sorted = np.sort(half, axis=1)
    # unique-edge bookkeeping
    edge_vertex_idx, inverse, counts = np.unique(
        half_sorted, axis=0, return_inverse=True, return_counts=True
    )
    face_id_per_half = np.repeat(np.arange(F, dtype=np.int64), 3)
    # interior edges: count == 2
    order = np.argsort(inverse, kind="stable")
    sorted_inverse = inverse[order]
    sorted_face = face_id_per_half[order]
    interior_mask_per_edge = counts == 2
    # Build start indices for each unique edge in sorted_inverse
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    interior_starts = starts[interior_mask_per_edge]
    pair_face_a = sorted_face[interior_starts]
    pair_face_b = sorted_face[interior_starts + 1]
    pair_edge_id = np.flatnonzero(interior_mask_per_edge)
    return counts, edge_vertex_idx, pair_face_a, pair_face_b, pair_edge_id


def topology_stats(v, f, orig_euler):
    counts, edges, _, _, _ = _edge_data(f)
    n_boundary = int((counts == 1).sum())
    n_nonmanifold = int((counts > 2).sum())
    V, F = len(v), len(f)
    E = len(counts)
    euler = V - E + F
    watertight = (n_boundary == 0) and (n_nonmanifold == 0)
    return {
        "watertight": bool(watertight),
        "n_boundary_edges": n_boundary,
        "n_non_manifold_edges": n_nonmanifold,
        "euler_characteristic": int(euler),
        "euler_match_original": int(euler == orig_euler),
    }


def smoothness_stats(v, f):
    """Compute normal-field L², dihedral mean/std, and curvature C² proxy
    with one shared edge-pass."""
    fn, _ = face_normals_areas(v, f)
    counts, _, fa, fb, _ = _edge_data(f)
    if len(fa) == 0:
        return 0.0, 180.0, 0.0
    diff = fn[fa] - fn[fb]
    nls = float(np.sqrt(np.mean(np.einsum("ij,ij->i", diff, diff))))
    cosang = np.clip(np.einsum("ij,ij->i", fn[fa], fn[fb]), -1.0, 1.0)
    angles = 180.0 - np.degrees(np.arccos(cosang))
    return nls, float(angles.mean()), float(angles.std())


def cotangent_mean_curvature(v, f):
    """Vectorized per-vertex discrete mean-curvature magnitude (Meyer 2003)."""
    V = len(v)
    p = v[f]                                            # (F, 3, 3)
    e0 = p[:, 2] - p[:, 1]                              # opposite vertex 0
    e1 = p[:, 0] - p[:, 2]                              # opposite vertex 1
    e2 = p[:, 1] - p[:, 0]                              # opposite vertex 2
    # Cotangents of angles at vertex i are formed by the two edges incident at i.
    # angle at v0: between (-e2) and (e1)
    def _cot(a, b):
        dot = np.einsum("ij,ij->i", a, b)
        cross = np.cross(a, b)
        sn = np.linalg.norm(cross, axis=1)
        return dot / np.maximum(sn, 1e-30)
    cot0 = _cot(-e2, e1)
    cot1 = _cot(-e0, e2)
    cot2 = _cot(-e1, e0)
    # Laplacian contributions per face per vertex:
    # L(i) += cot(angle opposite edge ij) * (p_j - p_i) + cot(angle opposite edge ik) * (p_k - p_i)
    # opposite edge (0,1) = e2 → angle at v2 → cot2
    # opposite edge (1,2) = e0 → angle at v0 → cot0
    # opposite edge (2,0) = e1 → angle at v1 → cot1
    L = np.zeros((V, 3), dtype=np.float64)
    # vertex 0 contributions
    np.add.at(L, f[:, 0],  cot2[:, None] * (p[:, 1] - p[:, 0]) + cot1[:, None] * (p[:, 2] - p[:, 0]))
    np.add.at(L, f[:, 1],  cot2[:, None] * (p[:, 0] - p[:, 1]) + cot0[:, None] * (p[:, 2] - p[:, 1]))
    np.add.at(L, f[:, 2],  cot1[:, None] * (p[:, 0] - p[:, 2]) + cot0[:, None] * (p[:, 1] - p[:, 2]))
    # Vertex Voronoi area approx: 1/3 of incident triangle area
    tri_area = 0.5 * np.linalg.norm(np.cross(e2, -e1), axis=1)
    A = np.zeros(V, dtype=np.float64)
    np.add.at(A, f[:, 0], tri_area / 3.0)
    np.add.at(A, f[:, 1], tri_area / 3.0)
    np.add.at(A, f[:, 2], tri_area / 3.0)
    A = np.maximum(A, 1e-30)
    H = 0.5 * L / A[:, None]
    return np.linalg.norm(H, axis=1)


def curvature_smoothness(v, f):
    """C² proxy: per-vertex |H_i − mean(H_neighbors)|, RMS over vertices."""
    H = cotangent_mean_curvature(v, f)
    H = np.nan_to_num(H, nan=0.0, posinf=0.0, neginf=0.0)
    V = len(v)
    # neighbor sum / count via half-edges
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges = np.vstack([edges, edges[:, ::-1]])  # undirected
    nbr_sum = np.zeros(V, dtype=np.float64)
    nbr_cnt = np.zeros(V, dtype=np.int64)
    np.add.at(nbr_sum, edges[:, 0], H[edges[:, 1]])
    np.add.at(nbr_cnt, edges[:, 0], 1)
    mean_nbr = nbr_sum / np.maximum(nbr_cnt, 1)
    diff = H - mean_nbr
    diff = diff[nbr_cnt > 0]
    if diff.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(diff * diff)))


def sample_surface(v, f, n_samples, rng):
    _, areas = face_normals_areas(v, f)
    total = areas.sum()
    if total <= 0 or len(f) == 0:
        return v
    probs = areas / total
    fi = rng.choice(len(f), size=n_samples, p=probs)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    w0, w1, w2 = 1 - r1, r1 * (1 - r2), r1 * r2
    return (
        w0[:, None] * v[f[fi, 0]]
        + w1[:, None] * v[f[fi, 1]]
        + w2[:, None] * v[f[fi, 2]]
    )


def hausdorff(samples_a, samples_b):
    tree_b = cKDTree(samples_b)
    d, _ = tree_b.query(samples_a, k=1)
    return (
        float(np.percentile(d, 50)),
        float(np.percentile(d, 95)),
        float(d.max()),
    )


# ----- evaluation pipeline -------------------------------------------------

def evaluate_one(v_orig, f_orig, v, f, ref_samples, bbox_diag, orig_area,
                 orig_euler, n_samples, rng):
    el = edge_lengths(v, f)
    _, areas = face_normals_areas(v, f)
    minang = triangle_min_angles_deg(v, f)
    qual = triangle_quality(v, f)
    samples = sample_surface(v, f, n_samples, rng)
    p50, p95, pmax = hausdorff(samples, ref_samples)
    topo = topology_stats(v, f, orig_euler)
    nls, di_mean, di_std = smoothness_stats(v, f)
    cs = curvature_smoothness(v, f)
    surf_area = float(areas.sum())
    if len(v) >= len(v_orig):
        disp = np.linalg.norm(v[: len(v_orig)] - v_orig, axis=1)
        max_disp = float(disp.max())
    else:
        max_disp = float("nan")
    return {
        "vertex_count": int(len(v)),
        "face_count": int(len(f)),
        "mean_arc_length": float(el.mean()),
        "edge_length_cv": float(el.std() / max(el.mean(), 1e-30)),
        "mean_min_triangle_angle_deg": float(minang.mean()),
        "min_min_triangle_angle_deg": float(minang.min()),
        "mean_triangle_quality": float(qual.mean()),
        "min_triangle_quality": float(qual.min()),
        "mean_shape_distortion": float(1.0 - qual.mean()),
        "max_shape_distortion": float(1.0 - qual.min()),
        "hausdorff_p50_to_gt": p50,
        "hausdorff_p95_to_gt": p95,
        "hausdorff_max_to_gt": pmax,
        "hausdorff_p95_normalized_pct": 100.0 * p95 / max(bbox_diag, 1e-30),
        "surface_area": surf_area,
        "surface_area_loss_pct": 100.0 * (orig_area - surf_area) / max(orig_area, 1e-30),
        "max_orig_vertex_displacement": max_disp,
        "n_zero_area_faces": int((areas < 1e-12).sum()),
        "n_duplicate_vertices": int(len(v) - len(np.unique(np.round(v, 10), axis=0))),
        # Smoothness proxies (lower = smoother)
        "normal_lap_l2": nls,
        "dihedral_mean_deg": di_mean,
        "dihedral_std_deg": di_std,
        "curvature_smoothness_l2": cs,
        # Topology
        **topo,
    }


# ----- main ---------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="TrainData/TOSCA/processed")
    p.add_argument("--out_dir", default="analysis_output/subdivide_multi_mesh")
    p.add_argument("--shapes", default="",
                   help="Comma-separated subset; empty = all shapes")
    p.add_argument("--target_mid", type=int, default=400_000,
                   help="Mid tier target vertex count.")
    p.add_argument("--target_high", type=int, default=2_000_000,
                   help="High tier target vertex count (~2M).")
    p.add_argument("--n_samples", type=int, default=150_000,
                   help="Surface sample count for Hausdorff.")
    p.add_argument("--high_tier_shapes", default="",
                   help="Comma-separated subset for the expensive high tier; "
                        "empty → all shapes")
    p.add_argument("--omegas", default="0.0,0.4,1.0",
                   help="Comma-separated butterfly ω values to evaluate. "
                        "ω∈[0.4, 2.5] is the C² range from the paper.")
    p.add_argument("--skip_high", action="store_true",
                   help="Skip the high-resolution (~2M) tier for speed.")
    args = p.parse_args()

    data_root = ROOT / args.data_root
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.shapes.strip():
        shape_names = [s.strip() for s in args.shapes.split(",") if s.strip()]
    else:
        shape_names = sorted(d.name for d in data_root.iterdir() if d.is_dir())

    if args.high_tier_shapes.strip():
        high_shapes = set(s.strip() for s in args.high_tier_shapes.split(","))
    else:
        high_shapes = set(shape_names)

    omegas = [float(x) for x in args.omegas.split(",")]
    rng = np.random.default_rng(0)

    tiers = [("mid", args.target_mid)]
    if not args.skip_high:
        tiers.append(("high", args.target_high))

    rows = []
    n_shapes_done = 0
    for shape in shape_names:
        cands = [
            p for p in sorted((data_root / shape).glob("mesh_high_res_*.ply"))
            if "_subdivide_" not in p.name
        ]
        if not cands:
            print(f"[skip] {shape}: no high-res mesh")
            continue
        src = cands[0]
        m = trimesh.load(str(src), process=False)
        v0 = np.asarray(m.vertices, dtype=np.float64)
        f0 = np.asarray(m.faces, dtype=np.int32)
        bbox_diag = float(np.linalg.norm(v0.max(0) - v0.min(0)))
        _, areas0 = face_normals_areas(v0, f0)
        orig_area = float(areas0.sum())
        orig_euler = (
            len(v0) - len(_edge_data(f0)[0]) + len(f0)
        )

        # Pre-sample reference surface ONCE per shape
        n_samples = args.n_samples
        ref_samples = sample_surface(v0, f0, n_samples, rng)

        # Original baseline row
        base = {
            "shape": shape,
            "tier": "orig",
            "scheme": "original",
            "step": 0,
            "omega": None,
            "runtime_s": 0.0,
            **evaluate_one(
                v0, f0, v0, f0, ref_samples, bbox_diag, orig_area,
                orig_euler, n_samples, rng,
            ),
        }
        rows.append(base)

        for tier_name, target in tiers:
            if tier_name == "high" and shape not in high_shapes:
                continue
            ks_sqrt3 = compute_subdivision_steps(len(v0), target, scheme="sqrt3")
            ks_butter = compute_subdivision_steps(len(v0), target, scheme="butterfly")
            print(
                f"\n=== {shape}  tier={tier_name}  target={target:,}  "
                f"V₀={len(v0):,}  ⇒  √3 k={ks_sqrt3}, butterfly k={ks_butter} ==="
            )
            # √3
            t0 = time.time()
            try:
                v_s, f_s = sqrt3_subdivide(v0, f0, ks_sqrt3)
                dt = time.time() - t0
                row = {
                    "shape": shape,
                    "tier": tier_name,
                    "scheme": "sqrt3",
                    "step": int(ks_sqrt3),
                    "omega": None,
                    "runtime_s": float(dt),
                    **evaluate_one(
                        v0, f0, v_s, f_s, ref_samples, bbox_diag, orig_area,
                        orig_euler, n_samples, rng,
                    ),
                }
                rows.append(row)
                print(
                    f"  √3 k={ks_sqrt3:1d}  V={len(v_s):>8,}  t={dt:5.1f}s  "
                    f"H95/diag={row['hausdorff_p95_normalized_pct']:.4f}%  "
                    f"Q={row['mean_triangle_quality']:.3f}  "
                    f"NLap={row['normal_lap_l2']:.3e}  "
                    f"CSm={row['curvature_smoothness_l2']:.3e}  "
                    f"WT={row['watertight']}"
                )
                del v_s, f_s
            except Exception as e:
                print(f"  √3 FAILED: {e}")

            # Butterfly across ω grid
            for omega in omegas:
                t0 = time.time()
                try:
                    v_b, f_b = butterfly_subdivide(v0, f0, ks_butter, omega=omega)
                    dt = time.time() - t0
                    row = {
                        "shape": shape,
                        "tier": tier_name,
                        "scheme": "butterfly",
                        "step": int(ks_butter),
                        "omega": float(omega),
                        "runtime_s": float(dt),
                        **evaluate_one(
                            v0, f0, v_b, f_b, ref_samples, bbox_diag, orig_area,
                            orig_euler, n_samples, rng,
                        ),
                    }
                    rows.append(row)
                    print(
                        f"  bfly k={ks_butter:1d} ω={omega:>4.2f}  "
                        f"V={len(v_b):>8,}  t={dt:5.1f}s  "
                        f"H95/diag={row['hausdorff_p95_normalized_pct']:.4f}%  "
                        f"Q={row['mean_triangle_quality']:.3f}  "
                        f"NLap={row['normal_lap_l2']:.3e}  "
                        f"CSm={row['curvature_smoothness_l2']:.3e}  "
                        f"WT={row['watertight']}"
                    )
                    del v_b, f_b
                except Exception as e:
                    print(f"  bfly k={ks_butter} ω={omega} FAILED: {e}")

        # Periodic checkpoint of partial results
        n_shapes_done += 1
        with (out_dir / "results.json").open("w") as fh:
            json.dump({"rows": rows}, fh, indent=1)

    # ===== aggregate report =====
    write_report(out_dir / "report.md", rows, omegas, args)


def write_report(path, rows, omegas, args):
    """Aggregate per-tier averages and write a markdown summary."""
    by_key: "dict[tuple[str, str, str | None], list[dict]]" = defaultdict(list)
    for r in rows:
        if r["scheme"] == "original":
            continue
        omega_key = None if r["omega"] is None else round(float(r["omega"]), 4)
        by_key[(r["tier"], r["scheme"], omega_key)].append(r)

    # metrics for which lower is better
    LOWER = {
        "hausdorff_p95_normalized_pct",
        "edge_length_cv",
        "mean_shape_distortion",
        "max_shape_distortion",
        "normal_lap_l2",
        "dihedral_std_deg",
        "curvature_smoothness_l2",
        "max_orig_vertex_displacement",
        "runtime_s",
        "abs_surface_area_loss_pct",  # synthetic
    }
    # higher is better
    HIGHER = {
        "mean_triangle_quality",
        "min_triangle_quality",
        "mean_min_triangle_angle_deg",
        "min_min_triangle_angle_deg",
    }

    def _agg(rs, key):
        vals = [r[key] for r in rs if key in r and r[key] is not None]
        if not vals:
            return float("nan")
        return float(np.mean(vals))

    lines = []
    lines.append("# All-TOSCA √3 vs MBASS butterfly analysis\n\n")
    lines.append(
        "Subdivision schemes:\n"
        "- **√3** (Kobbelt 2000) — face count ×3 per step, smooths originals.\n"
        "- **butterfly / MBASS** (Jeong, Kim, Yoon 2024) — face count ×4 per "
        "step, ω is the tension parameter. Paper proves **C² for ω ∈ [0.4, 2.5]** "
        "(Sec. 4); ω = 0 is the classical interpolatory butterfly (only C¹).\n\n"
        f"ω grid evaluated: {omegas}.\n"
        f"Targets: mid≈{args.target_mid:,} verts, "
        f"high≈{args.target_high:,} verts.\n\n"
    )

    # Per-tier summary table — average over all shapes for each (scheme, ω).
    metric_cols = [
        ("hausdorff_p95_normalized_pct", "H95/diag %"),
        ("edge_length_cv", "edge CV"),
        ("mean_triangle_quality", "Q avg"),
        ("max_shape_distortion", "1-Q max"),
        ("normal_lap_l2", "‖∇n‖₂  (C¹ proxy, ↓)"),
        ("dihedral_std_deg", "dihedral σ°"),
        ("curvature_smoothness_l2", "‖∇H‖₂  (C² proxy, ↓)"),
        ("abs_surface_area_loss_pct", "|Δarea|%"),
        ("max_orig_vertex_displacement", "max ΔP₀"),
        ("watertight_rate", "watertight"),
        ("runtime_s", "t̄ [s]"),
    ]
    for tier, target in [("mid", args.target_mid), ("high", args.target_high)]:
        if args.skip_high and tier == "high":
            continue
        tier_rows = [r for r in rows if r["tier"] == tier and r["scheme"] != "original"]
        if not tier_rows:
            continue
        lines.append(f"## Tier `{tier}`  (target ≈ {target:,} verts)\n\n")
        # Group by (scheme, ω)
        groups: "dict[tuple[str, float | None], list[dict]]" = defaultdict(list)
        for r in tier_rows:
            ok = None if r["omega"] is None else round(float(r["omega"]), 4)
            groups[(r["scheme"], ok)].append(r)

        # Synthesize derived metrics
        def _avg(rs, key):
            if key == "abs_surface_area_loss_pct":
                return float(np.mean([abs(r["surface_area_loss_pct"]) for r in rs]))
            if key == "watertight_rate":
                return float(np.mean([1.0 if r["watertight"] else 0.0 for r in rs]))
            return _agg(rs, key)

        header = "| scheme | ω | n | " + " | ".join(c[1] for c in metric_cols) + " |\n"
        sep = "|" + "|".join(["---"] * (3 + len(metric_cols))) + "|\n"
        lines.append(header)
        lines.append(sep)
        # Order: sqrt3 first, then butterfly by ω
        order = []
        if ("sqrt3", None) in groups:
            order.append(("sqrt3", None))
        for ok in sorted(o for s, o in groups if s == "butterfly"):
            order.append(("butterfly", ok))
        for scheme, omega in order:
            rs = groups[(scheme, omega)]
            cells = [
                scheme,
                "—" if omega is None else f"{omega:.2f}",
                str(len(rs)),
            ]
            for key, _ in metric_cols:
                v = _avg(rs, key)
                if key == "watertight_rate":
                    cells.append(f"{v*100:.0f}%")
                elif "pct" in key or "rate" in key:
                    cells.append(f"{v:.4f}")
                elif key in ("normal_lap_l2", "curvature_smoothness_l2"):
                    cells.append(f"{v:.3e}")
                elif "deg" in key or "Q" in key or "cv" in key:
                    cells.append(f"{v:.3f}")
                elif "displacement" in key:
                    cells.append(f"{v:.3g}")
                elif "runtime" in key:
                    cells.append(f"{v:.2f}")
                else:
                    cells.append(f"{v:.4g}")
            lines.append("| " + " | ".join(cells) + " |\n")
        lines.append("\n")

        # Per-tier verdict
        lines.append(f"### `{tier}`-tier per-metric tally\n\n")
        # Compute per-metric winners
        keys_for_tally = [
            ("hausdorff_p95_normalized_pct", "Surface fidelity (H95/diag)", "lower"),
            ("edge_length_cv", "Edge regularity (CV)", "lower"),
            ("mean_triangle_quality", "Triangle quality Q avg", "higher"),
            ("max_shape_distortion", "Worst-triangle distortion", "lower"),
            ("normal_lap_l2", "Normal-field smoothness (C¹ proxy)", "lower"),
            ("dihedral_std_deg", "Dihedral angle spread", "lower"),
            ("curvature_smoothness_l2", "Curvature-field smoothness (C² proxy)", "lower"),
            ("abs_surface_area_loss_pct", "Absolute area loss", "lower"),
            ("max_orig_vertex_displacement", "Original-vertex preservation", "lower"),
            ("watertight_rate", "Watertight rate (higher better)", "higher"),
        ]
        sqrt3_avgs = {k: _avg(groups.get(("sqrt3", None), []), k)
                      for k, _, _ in keys_for_tally}
        # For each ω, count winners vs sqrt3
        lines.append("| metric | √3 | " +
                     " | ".join(f"butterfly ω={ok:.2f}" for ok in sorted(o for s, o in groups if s == "butterfly")) +
                     " |\n")
        lines.append("|" + "|".join(["---"] * (2 + len({o for s, o in groups if s == "butterfly"}))) + "|\n")
        butter_omegas = sorted({o for s, o in groups if s == "butterfly"})
        for key, label, direction in keys_for_tally:
            row_cells = [label, f"{sqrt3_avgs[key]:.4g}"]
            for ok in butter_omegas:
                v = _avg(groups[("butterfly", ok)], key)
                marker = ""
                s_v = sqrt3_avgs[key]
                if direction == "lower" and v < s_v:
                    marker = "✓"
                elif direction == "higher" and v > s_v:
                    marker = "✓"
                row_cells.append(f"{v:.4g}{(' '+marker) if marker else ''}")
            lines.append("| " + " | ".join(row_cells) + " |\n")
        lines.append("\n(✓ = beats √3 on this metric.)\n\n")

    # Final recommendation
    lines.append("## Recommendation\n\n")
    lines.append(
        "The paper proves the MBASS limit surface is **C² for ω ∈ [0.4, 2.5]**. "
        "At ω = 0 the scheme reduces to the classical interpolatory butterfly "
        "(only C¹). Of the C² values tested, ω = 0.4 is closest to interpolatory "
        "(smallest perturbation of original vertices) while still producing C² "
        "limit surfaces.\n\n"
        "The numbers above let you verify whether C² butterfly (ω ≥ 0.4) is "
        "competitive with √3 across all TOSCA shapes on surface fidelity, "
        "triangle quality and watertightness.\n"
    )
    path.write_text("".join(lines))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
