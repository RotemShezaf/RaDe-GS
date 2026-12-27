#!/usr/bin/env python3
"""create_sphere_cap.py — spherical-cap meshes for the h -> 0 test below the trained range
(plans/plan_experiment_run_E1_E3_2026-12-17.md, step E1-2).

A cap with 1/16 (1/64) of the area of the unit sphere reaches the mesh size of a
1,740,800- (6,963,200-) vertex sphere with about 108,800 vertices. The reference stays
analytic (great-circle distance), and the error is read only on vertices that are far
enough from the border (`r_read` in `cap_info.json`).

Modes
  cut   keep the vertices of an EXISTING full sphere within great-circle distance R of the
        evaluation source, with bit-identical coordinates (tests the truncation alone);
  gen   force relaxation inside the cap, in the style of `iso_force_rand` (tests the
        generator; the only way to reach sizes for which no full sphere exists).

Presets (sphere<i>, one level `level_1_v<count>` each):
  cut16  TrainData/Sphere/mesh_caps_iso_cut16   R = arccos(7/8),   cut from mesh_multilevel_iso_fine
  gen16  TrainData/Sphere/mesh_caps_iso_gen16   R = arccos(7/8),   density of V = 1,740,800
  gen32  TrainData/Sphere/mesh_caps_iso_gen32   R = arccos(31/32), density of V = 6,963,200

Usage
  python GenerateData/sphere_mesh/create_sphere_cap.py --preset gen16 --shapes 80-84 [--skip_existing] [--dry_run]
  python GenerateData/sphere_mesh/create_sphere_cap.py --preset cut16 --shapes 80-84
  python GenerateData/sphere_mesh/create_sphere_cap.py --preset gen16 --validate      # manifest + validation JSON

Every level dir holds what `run_eval_propagation.py --input_type mesh` reads (mesh.ply
float64, gt_geodesic.npz with ONE source) plus normals.npz, source_map.npz,
avg_edge_length.txt, cap_info.json and, for cut caps, cap_map.npz (cap index -> sphere index).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from GenerateData.sphere_mesh import sphere_mesh_lib as sml  # noqa: E402

EDGE_CV_MAX = sml.ISO_EDGE_CV_MAX          # 0.10, the sphere-track gate
MIN_ANGLE_DEG = sml.ISO_MIN_ANGLE_DEG      # 25 deg, the sphere-track gate
READ_MARGIN_H = 6.0                        # r_read = R - 6 h_mean - |source - centre|
READ_MIN_RINGS = 5                         # every read-out vertex is >= 5 rings from the border
EVAL_SEED = 42                             # run_eval_propagation.py --seed default
# Stored distances are re-derived at validation, possibly on another CPU. arccos(u.v) turns a
# one-ulp difference of the dot product into about 1e-16 / d next to the source (d ~ h ~ 1e-3),
# so equality holds to about 1e-13, not to the last bit.
DVERT_TOL = 1e-12

PRESETS = {
    "cut16": dict(mode="cut", area_fraction=1 / 16, equiv_vertices=1_740_800,
                  out_root="TrainData/Sphere/mesh_caps_iso_cut16",
                  source_root="TrainData/Sphere/mesh_multilevel_iso_fine", source_level=1,
                  eval_tree=("geodesic_propagation/eval_propagation_debug/sphere/"
                             "mesh_multilevel_iso_log/sphere_iso_log_mm_80_k4_geo_ring4/Sphere")),
    "gen16": dict(mode="gen", area_fraction=1 / 16, equiv_vertices=1_740_800,
                  out_root="TrainData/Sphere/mesh_caps_iso_gen16"),
    "gen32": dict(mode="gen", area_fraction=1 / 64, equiv_vertices=6_963_200,
                  out_root="TrainData/Sphere/mesh_caps_iso_gen32"),
}


# ───────────────────────────── geometry helpers ─────────────────────────────

def cap_radius(area_fraction: float) -> float:
    """Geodesic radius of the cap that covers `area_fraction` of the unit sphere."""
    return float(np.arccos(1.0 - 2.0 * float(area_fraction)))


def great_circle(c: np.ndarray, V: np.ndarray) -> np.ndarray:
    """arccos(clip(c . v)) in float64 — the formula of sml.analytic_geodesic."""
    return np.arccos(np.clip(np.asarray(V, np.float64) @ np.asarray(c, np.float64), -1.0, 1.0))


def edges_with_counts(F: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unique undirected edges and the number of faces on each."""
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0, return_counts=True)


def border_vertex_mask(n: int, F: np.ndarray) -> np.ndarray:
    e, cnt = edges_with_counts(F)
    m = np.zeros(n, bool)
    m[e[cnt == 1].ravel()] = True
    return m


def rings_from_border(n: int, F: np.ndarray, max_rings: int = 64) -> np.ndarray:
    """Hop distance of every vertex from the border (border = 0). Vertices farther than
    `max_rings` keep the value `max_rings + 1`."""
    from scipy import sparse
    e, _ = edges_with_counts(F)
    A = sparse.coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(n, n))
    A = (A + A.T).tocsr()
    ring = np.full(n, max_rings + 1, np.int32)
    front = border_vertex_mask(n, F)
    ring[front] = 0
    seen = front.copy()
    for k in range(1, max_rings + 1):
        nxt = (A @ front.astype(np.int8)) > 0
        nxt &= ~seen
        if not nxt.any():
            break
        ring[nxt] = k
        seen |= nxt
        front = nxt
    return ring


def _orient_outward(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = np.einsum("ij,ij->i", n, V[F].mean(axis=1)) < 0
    F = F.copy()
    F[flip] = F[flip][:, [0, 2, 1]]
    return F


def cap_hull_faces(V: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """Spherical Delaunay triangulation of cap points: convex hull of the points plus one
    apex at the antipode of the cap centre; the faces that touch the apex close the cap
    from below and are dropped. (Without the apex the closing lid is one flat polygon
    through all border points — a degenerate input for the hull code.)"""
    from scipy.spatial import ConvexHull
    P = np.vstack([V, -np.asarray(centre, np.float64)[None]])
    hull = ConvexHull(P)
    if len(hull.vertices) != len(P):
        raise RuntimeError(f"convex hull dropped {len(P) - len(hull.vertices)} points")
    S = hull.simplices
    F = S[(S < len(V)).all(axis=1)].astype(np.int64)
    return _orient_outward(V, F)


def clamp_to_cap(V: np.ndarray, centre: np.ndarray, R: float) -> Tuple[np.ndarray, np.ndarray]:
    """Move points that left the cap onto its border circle. Returns (V, moved mask)."""
    c = np.asarray(centre, np.float64)
    z = V @ c
    out = z < np.cos(R)
    if out.any():
        t = V[out] - z[out, None] * c
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-300)
        V = V.copy()
        V[out] = sml._project_unit(np.cos(R) * c + np.sin(R) * t)
    return V, out


def random_cap_points(n: int, centre: np.ndarray, R: float, rng: np.random.Generator) -> np.ndarray:
    """i.i.d. points, uniform in area, inside the cap."""
    c = np.asarray(centre, np.float64)
    a = np.cross(c, [1.0, 0.0, 0.0] if abs(c[0]) < 0.9 else [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(c, a)
    z = rng.uniform(np.cos(R), 1.0, size=n)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    return sml._project_unit(z[:, None] * c + (r * np.cos(phi))[:, None] * a + (r * np.sin(phi))[:, None] * b)


def force_relax_cap(V: np.ndarray, centre: np.ndarray, R: float, n_iters: int = sml.ISO_FORCE_ITERS,
                    rehull_every: int = 2, fscale: float = 1.2, dt: float = 0.3
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """sml.force_relax_sphere with a border: repulsive edge springs, re-projection to the
    unit sphere, and points that leave the cap are put back on its border circle (the
    DistMesh treatment of a boundary). The count is preserved.

    One difference from the sphere version: the rest length uses the mean of the edges
    shorter than twice the median, because before the border has formed the hull holds a
    few long edges that bridge the ragged outline and would inflate a plain mean."""
    V = np.asarray(V, np.float64).copy()
    n = len(V)
    V, _ = clamp_to_cap(V, centre, R)
    e = None
    for it in range(int(n_iters)):
        if e is None or it % int(rehull_every) == 0:
            F = cap_hull_faces(V, centre)
            e, _ = edges_with_counts(F)
        d = V[e[:, 1]] - V[e[:, 0]]
        L = np.linalg.norm(d, axis=1)
        h0 = fscale * L[L < 2.0 * np.median(L)].mean()
        fmag = np.maximum(0.0, h0 - L) / np.maximum(L, 1e-300)
        f = fmag[:, None] * d
        disp = np.zeros_like(V)
        for k in range(3):
            disp[:, k] = (np.bincount(e[:, 1], weights=f[:, k], minlength=n)
                          - np.bincount(e[:, 0], weights=f[:, k], minlength=n))
        V = sml._project_unit(V + dt * disp)
        V, _ = clamp_to_cap(V, centre, R)
    return snap_flat_border_vertices(V, centre, R)


def snap_flat_border_vertices(V: np.ndarray, centre: np.ndarray, R: float,
                              min_angle_deg: float = MIN_ANGLE_DEG, max_rounds: int = 50,
                              max_inset_h: float = 0.5
                              ) -> Tuple[np.ndarray, np.ndarray]:
    """Finish the border after the relaxation. A few points are still on their way to the
    border circle when the iterations end: such a point sits a fraction of an edge inside
    the circle, between two border points about two edges apart, and the triangle of the
    three is flat (min angle down to 1.5 deg on the production caps; thin triangles are
    the classic hazard of the exact geodesic solver). The point is put on the circle,
    where the springs were taking it, and the cap is re-triangulated. The count does not
    change. Returns (V, F)."""
    V = np.asarray(V, np.float64).copy()
    c = np.asarray(centre, np.float64)
    for _ in range(int(max_rounds)):
        F = cap_hull_faces(V, c)
        border = border_vertex_mask(len(V), F)
        ang = sml.face_min_angles_deg(V, F)
        cand = F[(ang < min_angle_deg) & (border[F].sum(axis=1) == 2)]
        move = np.unique(cand[~border[cand]])
        # only points within half an edge of the circle: a point of the next row inwards
        # is never moved, so the step cannot eat its way into the cap
        e, _ = edges_with_counts(F)
        h = float(np.median(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)))
        move = move[(R - great_circle(c, V[move])) < max_inset_h * h]
        if len(move) == 0:
            return V, F
        t = V[move] - (V[move] @ c)[:, None] * c
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-300)
        V[move] = sml._project_unit(np.cos(R) * c + np.sin(R) * t)
    return V, cap_hull_faces(V, c)


def _largest_face_component(F: np.ndarray, keep_vertex: Optional[int] = None) -> np.ndarray:
    """Faces of one edge-connected component (the one that holds `keep_vertex`, else the
    largest). Two fans that touch only at a vertex are different components."""
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    fid = np.tile(np.arange(len(F)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, fid = e[order], fid[order]
    same = (e[1:] == e[:-1]).all(axis=1)
    a, b = fid[:-1][same], fid[1:][same]
    G = sparse.coo_matrix((np.ones(len(a), np.int8), (a, b)), shape=(len(F), len(F)))
    ncomp, lab = connected_components(G, directed=False)
    if ncomp == 1:
        return np.ones(len(F), bool)
    if keep_vertex is not None:
        hit = lab[(F == keep_vertex).any(axis=1)]
        target = np.bincount(hit).argmax()
    else:
        target = np.bincount(lab).argmax()
    return lab == target


def cut_cap(V: np.ndarray, F: np.ndarray, centre_vertex: int, R: float
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Sub-mesh of the vertices within great-circle distance R of `centre_vertex`.
    Returns (V_cap, F_cap, cap_to_full, info). Coordinates are copied, never recomputed."""
    V = np.asarray(V, np.float64)
    d = great_circle(V[centre_vertex], V)
    d[centre_vertex] = 0.0
    keep = d <= R
    Fk = F[keep[F].all(axis=1)]
    n_faces_all_kept = len(Fk)
    Fk = Fk[_largest_face_component(Fk, keep_vertex=int(centre_vertex))]
    used = np.zeros(len(V), bool)
    used[Fk.ravel()] = True
    cap_to_full = np.flatnonzero(used).astype(np.int64)
    remap = np.full(len(V), -1, np.int64)
    remap[cap_to_full] = np.arange(len(cap_to_full))
    info = {"n_within_R": int(keep.sum()), "n_vertices_dropped_no_face": int(keep.sum() - used.sum()),
            "n_faces_dropped_side_components": int(n_faces_all_kept - len(Fk))}
    return V[cap_to_full].copy(), remap[Fk], cap_to_full, info


# ───────────────────────────── quality + read-out ─────────────────────────────

def cap_report(V: np.ndarray, F: np.ndarray, src: int, centre: np.ndarray, R: float) -> Dict:
    """Topology, quality (interior and border separately) and the read-out radius."""
    n = len(V)
    e, cnt = edges_with_counts(F)
    L = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    border = border_vertex_mask(n, F)
    ring = rings_from_border(n, F)
    d_src = great_circle(V[src], V)
    d_src[src] = 0.0
    h_mean, h_max = float(L.mean()), float(L.max())
    # chord form: exactly 0 when the source IS the centre (arccos(u.u) can return 1.5e-8)
    offset = float(2.0 * np.arcsin(min(1.0, 0.5 * np.linalg.norm(np.asarray(centre, np.float64) - V[src]))))
    r_read = float(R - READ_MARGIN_H * h_mean - offset)
    inside = d_src <= r_read

    # interior = everything at least READ_MIN_RINGS rings from the border
    v_int = ring >= READ_MIN_RINGS
    e_int = v_int[e].all(axis=1)
    f_int = v_int[F].all(axis=1)
    ang = sml.face_min_angles_deg(V, F)
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area2 = np.linalg.norm(nrm, axis=1)
    outward = np.einsum("ij,ij->i", nrm, V[F].mean(axis=1)) > 0
    bdeg = np.bincount(e[cnt == 1].ravel(), minlength=n)

    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    G = sparse.coo_matrix((np.ones(len(e), np.int8), (e[:, 0], e[:, 1])), shape=(n, n))
    ncomp = int(connected_components(G, directed=False)[0])

    # smallest source distance among the vertices of ring <= k: every vertex closer to
    # the source than this value is at least k + 1 rings from the border.
    ring_radius = {str(k): float(d_src[ring <= k].min()) for k in range(0, 11) if (ring <= k).any()}

    rep = {
        "n_vertices": int(n), "n_faces": int(len(F)), "n_edges": int(len(e)),
        "n_border_vertices": int(border.sum()),
        "euler": int(n - len(e) + len(F)), "n_components": ncomp,
        "n_nonmanifold_edges": int((cnt > 2).sum()),
        "n_border_vertices_not_on_one_loop": int(((bdeg != 0) & (bdeg != 2)).sum()),
        "n_degenerate_faces": int((area2 <= 0).sum()),
        "winding_outward": bool(outward.all()),
        "unit_norm_max_dev": float(np.abs(np.linalg.norm(V, axis=1) - 1.0).max()),
        "h_mean": h_mean, "h_max": h_max, "h_min": float(L.min()),
        "interior": {"n_vertices": int(v_int.sum()), "edge_mean": float(L[e_int].mean()),
                     "edge_cv": float(L[e_int].std() / L[e_int].mean()),
                     "edge_max": float(L[e_int].max()), "min_angle_deg": float(ang[f_int].min())},
        "border_zone": {"n_faces": int((~f_int).sum()),
                        "edge_cv": float(L[~e_int].std() / L[~e_int].mean()),
                        "edge_max": float(L[~e_int].max()),
                        "min_angle_deg": float(ang[~f_int].min()),
                        "n_faces_angle_lt25": int((ang[~f_int] < MIN_ANGLE_DEG).sum()),
                        "n_faces_angle_lt10": int((ang[~f_int] < 10.0).sum())},
        "source_vertex": int(src), "source_offset_from_centre": offset,
        "max_source_distance": float(d_src.max()),
        "r_read": r_read, "n_read_vertices": int(inside.sum()),
        "min_rings_inside_r_read": int(ring[inside].min()) if inside.any() else -1,
        "four_hmax_lt_six_hmean": bool(4.0 * h_max < READ_MARGIN_H * h_mean),
        "five_hmax_lt_six_hmean": bool(5.0 * h_max < READ_MARGIN_H * h_mean),
        "ring_radius": ring_radius,
    }
    rep["gates"] = {
        "on_sphere": rep["unit_norm_max_dev"] < sml.UNIT_NORM_TOL,
        "disk_topology": (rep["euler"] == 1 and ncomp == 1 and rep["n_nonmanifold_edges"] == 0
                          and rep["n_border_vertices_not_on_one_loop"] == 0),
        "no_degenerate_faces": rep["n_degenerate_faces"] == 0 and rep["winding_outward"],
        "interior_edge_cv": rep["interior"]["edge_cv"] < EDGE_CV_MAX,
        "interior_min_angle": rep["interior"]["min_angle_deg"] >= MIN_ANGLE_DEG,
        "border_min_angle": rep["border_zone"]["min_angle_deg"] >= MIN_ANGLE_DEG,
        "read_rings": rep["min_rings_inside_r_read"] >= READ_MIN_RINGS,
    }
    rep["pass"] = bool(all(rep["gates"].values()))
    return rep


# ───────────────────────────── IO ─────────────────────────────

def save_cap_level(level_dir: Path, V: np.ndarray, F: np.ndarray, src: int, info: Dict,
                   src_bookkeeping: Optional[int] = None, cap_to_full: Optional[np.ndarray] = None,
                   dvert_row: Optional[np.ndarray] = None) -> None:
    """`dvert_row`: reference distances to store instead of recomputing them (cut caps
    keep the values stored with the sphere, so cap and sphere share one reference)."""
    level_dir.mkdir(parents=True, exist_ok=True)
    normals = sml._project_unit(V)
    sml.save_mesh_f64(level_dir / "mesh.ply", V, F, normals)
    np.savez(level_dir / "normals.npz", normals=normals.astype(np.float32))
    np.savez(level_dir / "source_map.npz", source_local=np.asarray([src], np.int64))
    if dvert_row is None:
        dvert = great_circle(V[src], V)[None]  # float64; the formula of sml.analytic_geodesic
        dvert[0, src] = 0.0
    else:
        dvert = np.asarray(dvert_row, np.float64)[None].copy()
        if dvert.shape != (1, len(V)):
            raise ValueError(f"dvert_row has shape {dvert.shape}, expected (1, {len(V)})")
    book = np.asarray([src if src_bookkeeping is None else src_bookkeeping], np.int64)
    np.savez(level_dir / "gt_geodesic.npz", dvert=dvert,
             source_vertex_indices=np.asarray([src], np.int64),
             source_positions=np.asarray(V[[src]], np.float64),
             source_level0_indices=book, all_source_level0_indices=book)
    if cap_to_full is not None:
        np.savez(level_dir / "cap_map.npz", cap_to_full=np.asarray(cap_to_full, np.int64))
    (level_dir / "avg_edge_length.txt").write_text(
        f"avg_edge_length: {info['h_mean']!r}\nn_edges: {info['n_edges']}\n"
        "source: cap_info.json h_mean (create_sphere_cap.py)\n")
    (level_dir / "cap_info.json").write_text(json.dumps(info, indent=2) + "\n")


def load_ply(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    import trimesh
    m = trimesh.load(str(path), process=False)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def find_level_dir(shape_dir: Path, level: int = 1) -> Optional[Path]:
    hits = sorted(shape_dir.glob(f"level_{level}_v*"))
    for h in hits:
        if (h / "mesh.ply").exists() and (h / "gt_geodesic.npz").exists() and (h / "cap_info.json").exists():
            return h
    return None


def eval_source_vertex(src_level_dir: Path, eval_tree: Optional[Path], n_vertices: int) -> Tuple[int, str]:
    """The source that the stored full-sphere evaluation used. run_eval_propagation.py
    draws ONE row of gt_geodesic.npz with numpy seed 42; the result file records the
    vertex. Use the recorded vertex when a result exists, else reproduce the draw."""
    with np.load(src_level_dir / "gt_geodesic.npz") as g:
        src_all = np.asarray(g["source_vertex_indices"])
    state = np.random.get_state()
    np.random.seed(EVAL_SEED)
    row = int(np.random.choice(len(src_all), 1, replace=False)[0])
    np.random.set_state(state)
    drawn = int(src_all[row])
    if eval_tree is not None:
        res = eval_tree / src_level_dir.parent.parent.name / src_level_dir.parent.name / src_level_dir.name / "propagation_debug.npz"
        if res.exists():
            with np.load(res) as r:
                rec = int(r["source_indices"][0])
                if len(r["distances"]) != n_vertices:
                    raise RuntimeError(f"{res}: {len(r['distances'])} vertices, mesh has {n_vertices}")
            if rec != drawn:
                raise RuntimeError(f"{res}: recorded source {rec} != seed-{EVAL_SEED} draw {drawn} (row {row})")
            return rec, f"recorded in {res.relative_to(ROOT)} (= seed-{EVAL_SEED} draw, row {row})"
    return drawn, f"seed-{EVAL_SEED} draw of run_eval_propagation.py (row {row}); no stored result to cross-check"


# ───────────────────────────── builders ─────────────────────────────

def build_gen(shape_idx: int, area_fraction: float, equiv_vertices: int, n_iters: int,
              n_points: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, int, Dict]:
    R = cap_radius(area_fraction)
    n = int(round(equiv_vertices * area_fraction)) if n_points is None else int(n_points)
    rng = sml._rng(shape_idx, 0xCA9, n)
    centre = sml._project_unit(rng.normal(size=(1, 3)))[0]
    V0 = random_cap_points(n, centre, R, rng)
    V, F = force_relax_cap(V0, centre, R, n_iters=n_iters)
    src = int(np.argmax(V @ centre))
    info = cap_report(V, F, src, centre, R)
    info.update({"mode": "gen", "shape": sml.shape_name(shape_idx), "seed": int(shape_idx),
                 "R": R, "area_fraction": float(area_fraction), "centre": centre.tolist(),
                 "equivalent_full_sphere_V": int(equiv_vertices), "iso_iters": int(n_iters),
                 "generator": "create_sphere_cap.py v2: force_relax_cap (random init, border clamp) "
                              "+ snap_flat_border_vertices"})
    return V, F, src, info


def stored_dvert_row(level_dir: Path, source_vertex: int) -> Optional[np.ndarray]:
    """The stored float64 distance row of `source_vertex` on a sphere level, or None when
    the level stores float32 distances or has no row for that vertex."""
    with np.load(level_dir / "gt_geodesic.npz") as g:
        rows = np.flatnonzero(np.asarray(g["source_vertex_indices"]) == int(source_vertex))
        if len(rows) == 0:
            return None
        dv = g["dvert"]
        return np.array(dv[rows[0]]) if dv.dtype == np.float64 else None


def build_cut(shape_idx: int, area_fraction: float, source_root: Path, source_level: int,
              eval_tree: Optional[Path], source_vertex: Optional[int] = None
              ) -> Tuple[np.ndarray, np.ndarray, int, Dict, np.ndarray, Optional[np.ndarray]]:
    R = cap_radius(area_fraction)
    hits = sorted((source_root / sml.shape_name(shape_idx)).glob(f"level_{source_level}_v*"))
    if not hits:
        raise FileNotFoundError(f"no level_{source_level}_v* under {source_root / sml.shape_name(shape_idx)}")
    src_dir = hits[0]
    Vf, Ff = load_ply(src_dir / "mesh.ply")
    if source_vertex is None:
        src_full, how = eval_source_vertex(src_dir, eval_tree, len(Vf))
    else:
        src_full, how = int(source_vertex), "--source_vertex"
    V, F, cap_to_full, cut_info = cut_cap(Vf, Ff, src_full, R)
    src = int(np.flatnonzero(cap_to_full == src_full)[0])
    if not np.array_equal(V, Vf[cap_to_full]):
        raise RuntimeError("cut cap coordinates are not bit-identical to the sphere")
    info = cap_report(V, F, src, V[src], R)
    info.update({"mode": "cut", "shape": sml.shape_name(shape_idx), "R": R,
                 "area_fraction": float(area_fraction), "centre": V[src].tolist(),
                 "equivalent_full_sphere_V": int(len(Vf)),
                 "cut_from": str(src_dir.relative_to(ROOT)) if src_dir.is_relative_to(ROOT) else str(src_dir),
                 "source_vertex_full_sphere": int(src_full), "source_choice": how, **cut_info})
    row = stored_dvert_row(src_dir, src_full)
    info["dvert_source"] = ("copied from the sphere's gt_geodesic.npz (same reference as the full-sphere "
                            "evaluation)" if row is not None else "recomputed arccos(u.v), float64")
    return V, F, src, info, cap_to_full, (row[cap_to_full] if row is not None else None)


# ───────────────────────────── validation (from disk) ─────────────────────────────

def validate_level(level_dir: Path) -> Dict:
    """Re-check one stored cap from its files only."""
    V, F = load_ply(level_dir / "mesh.ply")
    info = json.loads((level_dir / "cap_info.json").read_text())
    with np.load(level_dir / "gt_geodesic.npz") as g:
        dvert, src = np.asarray(g["dvert"]), int(g["source_vertex_indices"][0])
        n_src = len(g["source_vertex_indices"])
        src_pos = np.asarray(g["source_positions"])
    rep = cap_report(V, F, src, np.asarray(info["centre"]), float(info["R"]))
    ref = great_circle(V[src], V)
    ref[src] = 0.0
    out = {"level_dir": str(level_dir), "shape": level_dir.parent.name, "mode": info["mode"],
           "n_vertices": rep["n_vertices"], "dirname_count_ok": level_dir.name.endswith(f"_v{len(V)}"),
           "one_source": n_src == 1, "dvert_dtype": str(dvert.dtype), "dvert_shape": list(dvert.shape),
           "dvert_max_abs_dev_from_analytic": float(np.abs(dvert[0] - ref).max()),
           "source_position_exact": bool(np.array_equal(src_pos[0], V[src])),
           "gates": rep["gates"], "report_matches_cap_info": (
               all(rep[k] == info[k] for k in ("n_vertices", "n_faces", "n_border_vertices",
                                               "min_rings_inside_r_read"))
               and all(np.isclose(rep[k], info[k], rtol=1e-9, atol=0.0) for k in ("h_mean", "h_max", "r_read"))
               and abs(rep["n_read_vertices"] - info["n_read_vertices"]) <= 1),
           "h_mean": rep["h_mean"], "h_max": rep["h_max"], "interior": rep["interior"],
           "border_zone": rep["border_zone"], "r_read": rep["r_read"],
           "n_read_vertices": rep["n_read_vertices"],
           "min_rings_inside_r_read": rep["min_rings_inside_r_read"],
           "four_hmax_lt_six_hmean": rep["four_hmax_lt_six_hmean"], "ring_radius": rep["ring_radius"]}
    ok = (rep["pass"] and out["dirname_count_ok"] and out["one_source"] and dvert.dtype == np.float64
          and out["dvert_max_abs_dev_from_analytic"] <= DVERT_TOL and out["source_position_exact"]
          and out["report_matches_cap_info"])
    if info["mode"] == "cut":
        with np.load(level_dir / "cap_map.npz") as m:
            c2f = np.asarray(m["cap_to_full"])
        Vf, Ff = load_ply(ROOT / info["cut_from"] / "mesh.ply")
        out["cut_coords_bit_identical"] = bool(np.array_equal(V, Vf[c2f]))
        fset = {tuple(sorted(t)) for t in Ff[np.isin(Ff, c2f).all(axis=1)].tolist()}
        out["cut_faces_subset_of_sphere"] = all(tuple(sorted(t)) in fset for t in c2f[F].tolist())
        out["cut_source_is_sphere_source"] = int(c2f[src]) == int(info["source_vertex_full_sphere"])
        row = stored_dvert_row(ROOT / info["cut_from"], int(info["source_vertex_full_sphere"]))
        out["cut_dvert_equals_sphere_dvert"] = (bool(np.array_equal(dvert[0], row[c2f]))
                                                if row is not None else None)
        ok = ok and out["cut_coords_bit_identical"] and out["cut_faces_subset_of_sphere"] \
            and out["cut_source_is_sphere_source"] and out["cut_dvert_equals_sphere_dvert"] is not False
    out["pass"] = bool(ok)
    return out


def validate_set(out_root: Path, shapes) -> Dict:
    rows, manifest = [], []
    for s in shapes:
        d = find_level_dir(out_root / sml.shape_name(s))
        if d is None:
            rows.append({"shape": sml.shape_name(s), "pass": False, "error": "level dir missing"})
            continue
        rows.append(validate_level(d))
        info = json.loads((d / "cap_info.json").read_text())
        info["dir"] = f"{sml.shape_name(s)}/{d.name}"
        manifest.append(info)
    res = {"set": out_root.name, "n_expected": len(list(shapes)), "n_pass": sum(r["pass"] for r in rows),
           "all_pass": all(r["pass"] for r in rows), "caps": rows}
    (out_root / "manifest_caps.json").write_text(json.dumps({"set": out_root.name, "caps": manifest}, indent=2) + "\n")
    (out_root / "validate_caps.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


# ───────────────────────────── CLI ─────────────────────────────

def _parse_shapes(spec: str):
    out = []
    for tok in spec.replace(" ", "").split(","):
        if "-" in tok:
            lo, hi = tok.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif tok:
            out.append(int(tok))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS), help="cut16 | gen16 | gen32")
    ap.add_argument("--mode", choices=["cut", "gen"])
    ap.add_argument("--shapes", default="80-84", help="sphere indices, e.g. '80-84'")
    ap.add_argument("--out_root", default=None)
    ap.add_argument("--area_fraction", type=float, default=None, help="cap area / sphere area")
    ap.add_argument("--equiv_vertices", type=int, default=None,
                    help="gen: vertex count of the full sphere with the wanted density")
    ap.add_argument("--n_points", type=int, default=None, help="gen: explicit point count")
    ap.add_argument("--iso_iters", type=int, default=sml.ISO_FORCE_ITERS)
    ap.add_argument("--source_root", default=None, help="cut: mesh root of the full spheres")
    ap.add_argument("--source_level", type=int, default=None)
    ap.add_argument("--eval_tree", default=None,
                    help="cut: '<eval dir of a model>/Sphere' — cross-checks the source against the stored result")
    ap.add_argument("--source_vertex", type=int, default=None, help="cut: explicit centre vertex")
    ap.add_argument("--validate", action="store_true", help="re-check the stored set; write manifest + validation JSON")
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--allow_gate_fail", action="store_true", help="save even when a gate fails (diagnosis only)")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args(argv)

    cfg = dict(PRESETS[a.preset]) if a.preset else {}
    for k in ("mode", "out_root", "area_fraction", "equiv_vertices", "source_root", "source_level", "eval_tree"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    for k in ("mode", "out_root", "area_fraction"):
        if cfg.get(k) is None:
            ap.error(f"--{k} (or --preset) is required")
    out_root = ROOT / cfg["out_root"]
    shapes = _parse_shapes(a.shapes)

    if a.validate:
        res = validate_set(out_root, shapes)
        for r in res["caps"]:
            print(f"  {r['shape']:9s} {'PASS' if r['pass'] else 'FAIL'}  "
                  + (f"V={r['n_vertices']} h={r['h_mean']:.6f} cv_int={r['interior']['edge_cv']:.4f} "
                     f"minang_int={r['interior']['min_angle_deg']:.1f} r_read={r['r_read']:.4f} "
                     f"n_read={r['n_read_vertices']} rings>={r['min_rings_inside_r_read']}"
                     if "n_vertices" in r else r.get("error", "")))
        print(f"validate {out_root.name}: {res['n_pass']}/{res['n_expected']} pass -> {out_root / 'validate_caps.json'}")
        return 0 if res["all_pass"] else 1

    R = cap_radius(cfg["area_fraction"])
    print(f"[cap] mode={cfg['mode']} R={R:.6f} (area fraction {cfg['area_fraction']:.6g}) -> {out_root}")
    rc = 0
    for s in shapes:
        shape_dir = out_root / sml.shape_name(s)
        if a.skip_existing and find_level_dir(shape_dir) is not None:
            print(f"  [skip_existing] {sml.shape_name(s)}")
            continue
        if a.dry_run:
            what = (f"gen {int(round(cfg['equiv_vertices'] * cfg['area_fraction'])) if a.n_points is None else a.n_points} points"
                    if cfg["mode"] == "gen" else f"cut from {cfg['source_root']} level_{cfg['source_level']}")
            print(f"  [dry_run] {sml.shape_name(s)}: {what}")
            continue
        t0 = time.time()
        if cfg["mode"] == "gen":
            if cfg.get("equiv_vertices") is None and a.n_points is None:
                ap.error("gen needs --equiv_vertices or --n_points")
            V, F, src, info = build_gen(s, cfg["area_fraction"], cfg.get("equiv_vertices") or 0,
                                        a.iso_iters, a.n_points)
            c2f, book, dv = None, None, None
        else:
            V, F, src, info, c2f, dv = build_cut(
                s, cfg["area_fraction"], ROOT / cfg["source_root"], int(cfg["source_level"]),
                (ROOT / cfg["eval_tree"]) if cfg.get("eval_tree") else None, a.source_vertex)
            book = int(c2f[src])
        info["seconds"] = round(time.time() - t0, 2)
        print(f"  {sml.shape_name(s)}: V={info['n_vertices']} border={info['n_border_vertices']} "
              f"h_mean={info['h_mean']:.6f} h_max/h_mean={info['h_max'] / info['h_mean']:.3f} "
              f"cv_int={info['interior']['edge_cv']:.4f} minang_int={info['interior']['min_angle_deg']:.1f} "
              f"minang_border={info['border_zone']['min_angle_deg']:.1f} r_read={info['r_read']:.4f} "
              f"n_read={info['n_read_vertices']} rings>={info['min_rings_inside_r_read']} "
              f"{'PASS' if info['pass'] else 'FAIL ' + str([k for k, v in info['gates'].items() if not v])} "
              f"[{info['seconds']}s]", flush=True)
        if not info["pass"] and not a.allow_gate_fail:
            print(f"  ERROR: {sml.shape_name(s)} failed a gate; nothing saved (see --allow_gate_fail)")
            rc = 1
            continue
        save_cap_level(shape_dir / f"level_1_v{len(V)}", V, F, src, info, book, c2f, dv)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
