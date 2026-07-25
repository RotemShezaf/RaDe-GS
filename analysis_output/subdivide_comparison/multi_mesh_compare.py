#!/usr/bin/env python3
"""Multi-mesh comparison of √3 (Kobbelt 2000) vs MBASS butterfly
(Jeong et al., Appl. Math. Lett. 154 (2024) 109087) on TOSCA high-res shapes.

Goal: pick the best subdivision scheme and the best ω for the synthetic
COLMAP pipeline that targets ~2 M vertices.

Per the paper (Section 3 / Theorem 4.1):
    The MBASS limit surface is C² for ω ∈ [0.4, 2.5];
    ω = 0 is the original interpolatory butterfly (only C¹).
    Recommended scaling: ω = τ · 2^{−2k₀}, τ > 0.

For each shape × scheme × step-count × ω we record:
    - vertex/face counts, runtime
    - surface fidelity:       Hausdorff p50/p95/max (sub→GT, GT→sub),
                              normalized to bbox diagonal
    - area loss:              (orig_area − new_area) / orig_area · 100 %
    - triangle quality:       Q = 4√3·area / Σℓ²  (mean & min)
    - edge regularity:        edge-length CV  and max/min ratio
    - C² proxies:
        * dihedral_angle_std        — std of (π − dihedral) over interior edges
                                       (lower ⇒ smoother normal field;
                                        a true C² limit surface has this
                                        decrease at each step)
        * normal_2nd_diff_l2        — RMS L2 norm of second differences of
                                       per-vertex normals across one-rings
                                       (discrete analog of |∇²n|)
        * dihedral_decay_ratio      — std at step k vs std at step k−1
                                       (≤ 1/2 expected for true C² scheme)
    - watertight / manifold deficiencies:
        * is_watertight             — every edge incident to exactly 2 faces
                                       and the mesh is edge-manifold
        * n_boundary_edges          — edges incident to <2 faces
        * n_nonmanifold_edges       — edges incident to >2 faces
        * n_zero_area_faces         — degenerate triangles (eps 1e-12)
        * n_duplicate_vertices      — collapsed vertex slots
    - original-vertex preservation: max & mean displacement of leading rows.

Outputs:
    analysis_output/subdivide_comparison/multi_mesh/
        results.json   — every per-shape per-config row
        report.md      — per-shape table + per-shape recommendation +
                         global aggregated tally and final recommendation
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
    sqrt3_subdivide,
)


DATA_ROOT = ROOT / "TrainData/TOSCA/processed"
OUT_DIR = Path(__file__).resolve().parent / "multi_mesh"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
#  Vectorised helpers
# ---------------------------------------------------------------------------

def edge_lengths(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    e = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    return np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)


def face_normals_areas(v: np.ndarray, f: np.ndarray):
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = np.cross(p1 - p0, p2 - p0)
    a = np.linalg.norm(n, axis=1)
    nrm = np.where(a[:, None] > 0, n / np.maximum(a[:, None], 1e-30), 0.0)
    return nrm, 0.5 * a


def triangle_quality(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    p = v[f]
    a2 = np.sum((p[:, 1] - p[:, 2]) ** 2, axis=1)
    b2 = np.sum((p[:, 0] - p[:, 2]) ** 2, axis=1)
    c2 = np.sum((p[:, 0] - p[:, 1]) ** 2, axis=1)
    _, area = face_normals_areas(v, f)
    return 4.0 * np.sqrt(3.0) * area / np.maximum(a2 + b2 + c2, 1e-30)


def topology_stats(v: np.ndarray, f: np.ndarray):
    """Vectorised manifold/watertight detection.

    Returns dict with: n_boundary_edges, n_nonmanifold_edges, is_watertight.
    """
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    keys = edges[:, 0].astype(np.int64) * np.int64(len(v) + 1) + edges[:, 1]
    _, counts = np.unique(keys, return_counts=True)
    n_boundary = int((counts == 1).sum())
    n_nonmanif = int((counts > 2).sum())
    return {
        "n_boundary_edges": n_boundary,
        "n_nonmanifold_edges": n_nonmanif,
        "is_watertight": bool(n_boundary == 0 and n_nonmanif == 0),
    }


def dihedral_angle_std(v: np.ndarray, f: np.ndarray) -> float:
    """Standard deviation of (π − dihedral) over interior edges.

    Uses face_normals; faster than per-edge dictionaries by sorting edge
    keys and pairing the two faces sharing each interior edge.
    """
    fn, _ = face_normals_areas(v, f)
    F = len(f)
    src_face = np.repeat(np.arange(F), 3)
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    keys = edges[:, 0].astype(np.int64) * np.int64(len(v) + 1) + edges[:, 1]
    order = np.argsort(keys, kind="stable")
    keys_s = keys[order]
    faces_s = src_face[order]
    # Edges that appear exactly twice are interior; pair them up.
    same = keys_s[:-1] == keys_s[1:]
    starts = np.where(same)[0]
    # ensure paired edge isn't part of a triple
    if len(starts):
        keep = np.ones_like(starts, dtype=bool)
        if len(starts) >= 2:
            consec = (starts[1:] - starts[:-1]) == 1
            keep[1:] &= ~consec
            keep[:-1] &= ~consec
        starts = starts[keep]
    f1 = faces_s[starts]
    f2 = faces_s[starts + 1]
    if len(f1) == 0:
        return 0.0
    cos = np.clip(np.einsum("ij,ij->i", fn[f1], fn[f2]), -1, 1)
    deflection = np.arccos(cos)  # = π − dihedral; flat surface ⇒ 0
    return float(np.std(deflection))


def vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    fn, area = face_normals_areas(v, f)
    weighted = fn * area[:, None]
    vn = np.zeros_like(v)
    np.add.at(vn, f[:, 0], weighted)
    np.add.at(vn, f[:, 1], weighted)
    np.add.at(vn, f[:, 2], weighted)
    norms = np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
    return vn / norms


def normal_2nd_diff_l2(v: np.ndarray, f: np.ndarray) -> float:
    """RMS L2 norm of (n_i − mean over neighbours of n_j).

    Discrete proxy for the Laplacian of the normal field; a smaller value
    means the normal field is locally more affine, i.e. closer to C².
    """
    vn = vertex_normals(v, f)
    V = len(v)
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    # Sum of neighbour normals + degree per vertex, vectorised
    nbr_sum = np.zeros_like(v)
    deg = np.zeros(V, dtype=np.float64)
    np.add.at(nbr_sum, edges[:, 0], vn[edges[:, 1]])
    np.add.at(nbr_sum, edges[:, 1], vn[edges[:, 0]])
    np.add.at(deg, edges[:, 0], 1)
    np.add.at(deg, edges[:, 1], 1)
    valid = deg > 0
    avg = np.zeros_like(v)
    avg[valid] = nbr_sum[valid] / deg[valid, None]
    diff = vn - avg
    return float(np.sqrt(np.mean(np.linalg.norm(diff, axis=1) ** 2)))


def sample_surface(v: np.ndarray, f: np.ndarray, n_samples: int, rng) -> np.ndarray:
    _, areas = face_normals_areas(v, f)
    total = areas.sum()
    if total <= 0:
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


def hausdorff_metrics(samples_a, samples_b):
    tree_b = cKDTree(samples_b)
    d, _ = tree_b.query(samples_a, k=1)
    return (
        float(np.percentile(d, 50)),
        float(np.percentile(d, 95)),
        float(d.max()),
    )


def n_duplicates(v: np.ndarray, decimals: int = 10) -> int:
    uniq = np.unique(np.round(v, decimals), axis=0)
    return int(len(v) - len(uniq))


# ---------------------------------------------------------------------------
#  Per-config evaluation
# ---------------------------------------------------------------------------

def evaluate(
    name: str,
    v_orig: np.ndarray,
    f_orig: np.ndarray,
    v: np.ndarray,
    f: np.ndarray,
    ref_samples: np.ndarray,
    bbox_diag: float,
    n_samples: int,
    rng,
    orig_area: float,
):
    el = edge_lengths(v, f)
    _, areas = face_normals_areas(v, f)
    qual = triangle_quality(v, f)
    topo = topology_stats(v, f)
    dih_std = dihedral_angle_std(v, f)
    nrm_2nd = normal_2nd_diff_l2(v, f)
    samples_subdiv = sample_surface(v, f, n_samples, rng)
    p50, p95, pmax = hausdorff_metrics(samples_subdiv, ref_samples)
    p50_inv, p95_inv, pmax_inv = hausdorff_metrics(ref_samples, samples_subdiv)
    n0 = len(v_orig)
    if len(v) >= n0:
        d = np.linalg.norm(v[:n0] - v_orig, axis=1)
        max_orig_disp = float(d.max())
        mean_orig_disp = float(d.mean())
    else:
        max_orig_disp = mean_orig_disp = float("nan")
    surface_area = float(areas.sum())
    area_loss_pct = (
        100.0 * (orig_area - surface_area) / orig_area if orig_area > 0 else 0.0
    )
    return {
        "name": name,
        "vertex_count": int(len(v)),
        "face_count": int(len(f)),
        "mean_arc_length": float(el.mean()),
        "edge_length_cv": float(el.std() / max(el.mean(), 1e-30)),
        "edge_length_max_min_ratio": float(el.max() / max(el.min(), 1e-30)),
        "min_face_area": float(areas.min()),
        "n_zero_area_faces": int((areas < 1e-12).sum()),
        "n_duplicate_vertices": n_duplicates(v),
        "n_boundary_edges": topo["n_boundary_edges"],
        "n_nonmanifold_edges": topo["n_nonmanifold_edges"],
        "is_watertight": topo["is_watertight"],
        "mean_triangle_quality": float(qual.mean()),
        "min_triangle_quality": float(qual.min()),
        "dihedral_angle_std": dih_std,
        "normal_2nd_diff_l2": nrm_2nd,
        "hausdorff_p95_to_gt": p95,
        "hausdorff_max_to_gt": pmax,
        "hausdorff_p95_normalized_pct": 100.0 * p95 / bbox_diag,
        "hausdorff_p95_gt_to_subdiv_pct": 100.0 * p95_inv / bbox_diag,
        "surface_area": surface_area,
        "surface_area_loss_pct": area_loss_pct,
        "max_orig_vertex_displacement": max_orig_disp,
        "mean_orig_vertex_displacement": mean_orig_disp,
    }


# ---------------------------------------------------------------------------
#  Per-shape sweep
# ---------------------------------------------------------------------------

# Per the paper's Theorem 4.1 / Section 3: MBASS is C² for ω ∈ [0.4, 2.5].
# We test 0 (interpolatory baseline), 0.4 (smallest C²), 1.0 (mid), 2.5 (top).
BUTTERFLY_OMEGAS = [0.0, 0.4, 1.0, 2.5]
TARGET_VERTEX_COUNT = 2_000_000  # the user's working budget


def _select_steps(v0_count: int, target: int) -> tuple[list[int], list[int]]:
    """Pick step counts for √3 (×3 per step) and butterfly (×4 per step) so
    both reach ≈ target. Always include the smallest step count that hits
    target and one step below to bracket it.
    """
    sqrt3 = []
    v = v0_count
    for k in range(1, 8):
        v *= 3
        sqrt3.append(k)
        if v >= target:
            break
    butter = []
    v = v0_count
    for k in range(1, 6):
        v *= 4
        butter.append(k)
        if v >= target:
            break
    return sqrt3, butter


def _find_high_res_mesh(shape_dir: Path) -> Path | None:
    cands = sorted(
        p for p in shape_dir.glob("mesh_high_res_*.ply")
        if "_subdivide_" not in p.name
    )
    return cands[0] if cands else None


def evaluate_shape(shape_dir: Path, n_samples: int, target: int):
    src = _find_high_res_mesh(shape_dir)
    if src is None:
        return None
    m = trimesh.load(str(src), process=False)
    v0 = np.asarray(m.vertices, dtype=np.float64)
    f0 = np.asarray(m.faces, dtype=np.int32)
    bbox = v0.max(axis=0) - v0.min(axis=0)
    bbox_diag = float(np.linalg.norm(bbox))
    rng = np.random.default_rng(0)
    ref = sample_surface(v0, f0, n_samples, rng)

    base = evaluate(
        "original", v0, f0, v0, f0, ref, bbox_diag, n_samples, rng, orig_area=0.0
    )
    base["surface_area_loss_pct"] = 0.0
    orig_area = base["surface_area"]
    rows = [{"shape": shape_dir.name, "scheme": "original", "step": 0, "omega": None,
             "runtime_s": 0.0, **base}]
    print(
        f"  [{shape_dir.name}] V0={len(v0):,}  F0={len(f0):,}  "
        f"bbox-diag={bbox_diag:.3f}  area={orig_area:.3f}  "
        f"watertight={base['is_watertight']}"
    )

    sqrt3_steps, butter_steps = _select_steps(len(v0), target)

    # Track previous-step dihedral_std for decay-ratio diagnostic.
    sqrt3_prev_std = base["dihedral_angle_std"]
    butter_prev_std = {ω: base["dihedral_angle_std"] for ω in BUTTERFLY_OMEGAS}

    for k in sqrt3_steps:
        t0 = time.time()
        v, f = sqrt3_subdivide(v0, f0, k)
        dt = time.time() - t0
        m = evaluate(
            f"sqrt3_k{k}", v0, f0, v, f, ref, bbox_diag, n_samples, rng,
            orig_area=orig_area,
        )
        m["dihedral_decay_ratio"] = (
            m["dihedral_angle_std"] / max(sqrt3_prev_std, 1e-30)
        )
        sqrt3_prev_std = m["dihedral_angle_std"]
        rows.append({
            "shape": shape_dir.name, "scheme": "sqrt3", "step": k, "omega": None,
            "runtime_s": dt, **m,
        })
        print(
            f"    √3   k={k}  V={len(v):>9,}  t={dt:5.1f}s  "
            f"H95/diag={m['hausdorff_p95_normalized_pct']:.4f}%  "
            f"Q={m['mean_triangle_quality']:.3f}  "
            f"dih_std={m['dihedral_angle_std']:.4f}  "
            f"ΔA={m['surface_area_loss_pct']:+.3f}%"
        )

    for k in butter_steps:
        for omega in BUTTERFLY_OMEGAS:
            t0 = time.time()
            v, f = butterfly_subdivide(v0, f0, k, omega=omega)
            dt = time.time() - t0
            m = evaluate(
                f"bfly_k{k}_w{omega}", v0, f0, v, f, ref, bbox_diag,
                n_samples, rng, orig_area=orig_area,
            )
            m["dihedral_decay_ratio"] = (
                m["dihedral_angle_std"] / max(butter_prev_std[omega], 1e-30)
            )
            butter_prev_std[omega] = m["dihedral_angle_std"]
            rows.append({
                "shape": shape_dir.name, "scheme": "butterfly", "step": k,
                "omega": omega, "runtime_s": dt, **m,
            })
            print(
                f"    bfly k={k} ω={omega}  V={len(v):>9,}  t={dt:5.1f}s  "
                f"H95/diag={m['hausdorff_p95_normalized_pct']:.4f}%  "
                f"Q={m['mean_triangle_quality']:.3f}  "
                f"dih_std={m['dihedral_angle_std']:.4f}  "
                f"ΔA={m['surface_area_loss_pct']:+.3f}%"
            )

    return rows


# ---------------------------------------------------------------------------
#  Aggregation & report
# ---------------------------------------------------------------------------

def _best_at_target(rows, scheme, omega=None, target=TARGET_VERTEX_COUNT):
    """Pick the row of (scheme, omega) closest to and ≥ target — falling
    back to the row with the largest vertex count if none reaches it."""
    cand = [
        r for r in rows
        if r["scheme"] == scheme
        and (omega is None or r["omega"] == omega)
    ]
    if not cand:
        return None
    above = [r for r in cand if r["vertex_count"] >= target]
    if above:
        return min(above, key=lambda r: r["vertex_count"])
    return max(cand, key=lambda r: r["vertex_count"])


def _format_cell(k, v):
    if isinstance(v, float):
        if "pct" in k:
            return f"{v:+.3f}" if "loss" in k else f"{v:.4f}"
        if "decay" in k or "quality" in k or "cv" in k:
            return f"{v:.3f}"
        if "displacement" in k:
            return f"{v:.3g}"
        if "std" in k or "_l2" in k:
            return f"{v:.4g}"
        if "runtime" in k:
            return f"{v:.1f}"
        return f"{v:.4g}"
    if isinstance(v, bool):
        return "✓" if v else "✗"
    if isinstance(v, int):
        return f"{v:,}"
    if v is None:
        return "—"
    return str(v)


def write_report(all_rows, md_path: Path):
    cols = [
        ("scheme", "scheme"),
        ("step", "k"),
        ("omega", "ω"),
        ("vertex_count", "V"),
        ("runtime_s", "t [s]"),
        ("hausdorff_p95_normalized_pct", "H95/diag [%]"),
        ("surface_area_loss_pct", "Δarea [%]"),
        ("mean_triangle_quality", "Q avg"),
        ("min_triangle_quality", "Q min"),
        ("edge_length_cv", "edge CV"),
        ("dihedral_angle_std", "dih std"),
        ("normal_2nd_diff_l2", "‖∇²n‖"),
        ("dihedral_decay_ratio", "dih decay"),
        ("is_watertight", "watertight"),
        ("n_boundary_edges", "bnd E"),
        ("n_nonmanifold_edges", "nm E"),
        ("n_zero_area_faces", "0-area"),
        ("max_orig_vertex_displacement", "max ΔP₀"),
    ]
    with md_path.open("w") as fh:
        fh.write("# √3 vs MBASS butterfly — multi-shape TOSCA comparison\n\n")
        fh.write(
            f"Target vertex count: **{TARGET_VERTEX_COUNT:,}**.\n"
            "Per Jeong et al. 2024 (Theorem 4.1) MBASS limit surfaces are "
            "**C² for ω ∈ [0.4, 2.5]**; ω = 0 is the original interpolatory "
            "butterfly (only C¹). Below we sweep ω ∈ {0, 0.4, 1.0, 2.5}.\n\n"
        )
        # ---- per-shape tables ------------------------------------------
        by_shape = defaultdict(list)
        for r in all_rows:
            by_shape[r["shape"]].append(r)

        per_shape_winner = {}  # shape -> ("sqrt3"|"butterfly_w0.4"|...)

        for shape, rows in by_shape.items():
            v0 = next(r["vertex_count"] for r in rows if r["scheme"] == "original")
            fh.write(f"## {shape}  (V₀ = {v0:,})\n\n")
            fh.write("| " + " | ".join(c[1] for c in cols) + " |\n")
            fh.write("|" + "|".join(["---"] * len(cols)) + "|\n")
            for r in rows:
                fh.write(
                    "| " + " | ".join(_format_cell(k, r.get(k, "")) for k, _ in cols)
                    + " |\n"
                )
            # Pick the best (scheme, ω) at TARGET ≥ 2 M for this shape.
            sqrt3_best = _best_at_target(rows, "sqrt3")
            butter_best = {
                ω: _best_at_target(rows, "butterfly", omega=ω)
                for ω in BUTTERFLY_OMEGAS
            }
            cand = []
            if sqrt3_best:
                cand.append(("sqrt3", None, sqrt3_best))
            for ω, r in butter_best.items():
                if r is not None:
                    cand.append(("butterfly", ω, r))
            # Score: lower H95/diag is best, tiebreak on lower dihedral_std,
            # then higher mean_triangle_quality.
            cand.sort(key=lambda x: (
                x[2]["hausdorff_p95_normalized_pct"],
                x[2]["dihedral_angle_std"],
                -x[2]["mean_triangle_quality"],
            ))
            best = cand[0]
            tag = (
                f"butterfly ω={best[1]}" if best[0] == "butterfly" else "√3"
            )
            per_shape_winner[shape] = best
            fh.write(
                f"\n**Per-shape winner @ ≥{TARGET_VERTEX_COUNT//1000}K verts: "
                f"{tag}** (H95/diag = "
                f"{best[2]['hausdorff_p95_normalized_pct']:.4f}%, "
                f"dih std = {best[2]['dihedral_angle_std']:.4g}, "
                f"Q avg = {best[2]['mean_triangle_quality']:.3f}, "
                f"watertight = "
                f"{'✓' if best[2]['is_watertight'] else '✗'}).\n\n"
            )

        # ---- global aggregation ----------------------------------------
        fh.write("## Global summary\n\n")

        # Average H95/diag, dihedral_std, mean_Q at the per-shape best for
        # each (scheme, ω) variant, restricted to rows reaching ≥ TARGET.
        variants = [("sqrt3", None)] + [("butterfly", ω) for ω in BUTTERFLY_OMEGAS]
        agg = {}
        for scheme, ω in variants:
            best_rows = []
            for shape, rows in by_shape.items():
                r = _best_at_target(rows, scheme, omega=ω)
                if r is not None:
                    best_rows.append(r)
            if not best_rows:
                continue
            agg[(scheme, ω)] = {
                "n_shapes": len(best_rows),
                "mean_H95_pct": float(np.mean([r["hausdorff_p95_normalized_pct"] for r in best_rows])),
                "max_H95_pct":  float(np.max([r["hausdorff_p95_normalized_pct"] for r in best_rows])),
                "mean_dih_std": float(np.mean([r["dihedral_angle_std"] for r in best_rows])),
                "mean_Q_avg":   float(np.mean([r["mean_triangle_quality"] for r in best_rows])),
                "mean_area_loss_pct": float(np.mean([r["surface_area_loss_pct"] for r in best_rows])),
                "mean_max_origP_disp": float(np.mean([r["max_orig_vertex_displacement"] for r in best_rows])),
                "n_watertight":  int(sum(1 for r in best_rows if r["is_watertight"])),
                "n_nonmanifold_total": int(sum(r["n_nonmanifold_edges"] for r in best_rows)),
                "mean_runtime_s": float(np.mean([r["runtime_s"] for r in best_rows])),
            }
        fh.write("| variant | shapes | mean H95/diag % | max H95/diag % | mean dih_std (C² proxy ↓) "
                 "| mean Q avg ↑ | mean Δarea % | mean max ΔP₀ | watertight | NM edges | t [s] |\n")
        fh.write("|" + "|".join(["---"] * 11) + "|\n")
        for (scheme, ω), s in agg.items():
            tag = f"butterfly ω={ω}" if scheme == "butterfly" else "√3"
            fh.write(
                f"| {tag} | {s['n_shapes']} | {s['mean_H95_pct']:.4f} | "
                f"{s['max_H95_pct']:.4f} | {s['mean_dih_std']:.4g} | "
                f"{s['mean_Q_avg']:.3f} | {s['mean_area_loss_pct']:+.3f} | "
                f"{s['mean_max_origP_disp']:.3g} | {s['n_watertight']}/{s['n_shapes']} | "
                f"{s['n_nonmanifold_total']} | "
                f"{s['mean_runtime_s']:.1f} |\n"
            )
        # winner counts
        fh.write("\n### Per-shape winner tally\n\n")
        tally = defaultdict(int)
        for shape, (scheme, ω, _) in per_shape_winner.items():
            tag = f"butterfly ω={ω}" if scheme == "butterfly" else "√3"
            tally[tag] += 1
        for tag, n in sorted(tally.items(), key=lambda x: -x[1]):
            fh.write(f"- {tag}: **{n}** shape(s)\n")

        # ---- recommendation --------------------------------------------
        fh.write("\n### Recommendation\n\n")
        # Best variant by combined score (mean H95 first, mean dih_std next).
        scored = []
        for (scheme, ω), s in agg.items():
            tag = f"butterfly ω={ω}" if scheme == "butterfly" else "√3"
            scored.append((tag, scheme, ω, s))
        scored.sort(key=lambda x: (
            x[3]["mean_H95_pct"],
            x[3]["mean_dih_std"],
            -x[3]["mean_Q_avg"],
        ))
        winner_tag, winner_scheme, winner_omega, winner_stats = scored[0]
        fh.write(
            f"**Best variant by mean surface fidelity at ≥ "
            f"{TARGET_VERTEX_COUNT:,} vertices: `{winner_tag}`**  "
            f"(mean H95/diag = {winner_stats['mean_H95_pct']:.4f}%, "
            f"mean dihedral std = {winner_stats['mean_dih_std']:.4g}, "
            f"mean Q avg = {winner_stats['mean_Q_avg']:.3f}, "
            f"all {winner_stats['n_watertight']}/{winner_stats['n_shapes']} "
            f"watertight).\n\n"
        )
        # C² constraint: explicitly call out which ω values guarantee C².
        c2_ok = sorted(
            [(tag, s) for tag, sch, ω, s in scored
             if sch == "butterfly" and ω is not None and 0.4 <= ω <= 2.5],
            key=lambda x: x[1]["mean_H95_pct"],
        )
        if c2_ok:
            tag, s = c2_ok[0]
            fh.write(
                f"Among **C²-guaranteed** (ω ∈ [0.4, 2.5]) variants, "
                f"`{tag}` gives the best mean H95/diag = "
                f"{s['mean_H95_pct']:.4f}% — recommended for the 2 M-vertex "
                f"pipeline when C² continuity is required.\n"
            )


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--shapes", type=str, default="cat0,wolf0,gorilla0,david0,horse0",
        help="Comma-separated shape names under TrainData/TOSCA/processed/.",
    )
    ap.add_argument("--n_samples", type=int, default=200_000)
    ap.add_argument("--target", type=int, default=TARGET_VERTEX_COUNT)
    return ap.parse_args()


def main():
    args = parse_args()
    shapes = [s.strip() for s in args.shapes.split(",") if s.strip()]
    print(f"Analysing {len(shapes)} shapes → target {args.target:,} verts; "
          f"butterfly ω ∈ {BUTTERFLY_OMEGAS}\n")

    all_rows = []
    for s in shapes:
        rows = evaluate_shape(DATA_ROOT / s, args.n_samples, args.target)
        if rows is None:
            print(f"  [skip] {s}: no high-res mesh found")
            continue
        all_rows.extend(rows)

    out_json = OUT_DIR / "results.json"
    with out_json.open("w") as fh:
        json.dump({"shapes": shapes, "rows": all_rows}, fh, indent=2)
    print(f"\nWrote {out_json}")

    out_md = OUT_DIR / "report.md"
    write_report(all_rows, out_md)
    print(f"Wrote {out_md}")


if __name__ == "__main__":
    main()
