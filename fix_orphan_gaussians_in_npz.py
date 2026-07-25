#!/usr/bin/env python3
"""
Scan / repair orphaned Gaussian vertices in protected-remesh NPZ caches.

An orphaned Gaussian vertex is one that was left with valence-0 (no incident
faces) after the CGAL sanitize step dropped degenerate triangles.  Such
vertices are invisible to trimesh's connected-component traversal, so they
get False in main_component_vertex_mask and their geodesic distances are
forced to inf — incorrectly for non-gorilla shapes.

NOTE: This fix ONLY helps Gaussians that became isolated due to face
sanitisation.  Gaussians that were originally outside the main connected
component (gorilla5, gorilla8 — 38 mesh components, e.g. teeth) are NOT
fixed here; their inf distances are expected and correct.

For every repaired shape this script:
  • Rewrites geodesic_mesh_data.npz (repaired faces + correct mask).
  • Rewrites geodesic_mesh.ply         (face-split faces kept in sync).
  • Updates protected_remesh_stats.json with 5 new diagnostic fields.
  • Deletes gt_geodesic.npz and gt_partial/ so MMP reruns from scratch.

Usage (scan-all mode):
    python fix_orphan_gaussians_in_npz.py [--dry_run] [--include_gorilla]

Usage (single-shape mode, for parallel dispatch):
    python fix_orphan_gaussians_in_npz.py --shape centaur0 --sweep sweep_u8

Gorilla shapes (gorilla5, gorilla8) are SKIPPED by default.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import trimesh

SHAPE_SWEEPS = [
    ("cat0",       "sweep_u16"),
    ("cat0",       "sweep_u17"),
    ("cat2",       "sweep_u20"),
    ("centaur0",   "sweep_u17"),
    ("centaur0",   "sweep_u8"),
    ("centaur1",   "sweep_u14"),
    ("centaur5",   "sweep_u14"),
    ("centaur5",   "sweep_u19"),
    ("david0",     "sweep_u16"),
    ("david0",     "sweep_u17"),
    ("dog0",       "sweep_u15"),
    ("dog0",       "sweep_u17"),
    ("gorilla5",   "sweep_u14"),   # will be skipped unless --include_gorilla
    ("gorilla5",   "sweep_u8"),    # will be skipped unless --include_gorilla
    ("gorilla8",   "sweep_u27"),   # will be skipped unless --include_gorilla
    ("horse0",     "sweep_u8"),
    ("horse10",    "sweep_u14"),
    ("horse10",    "sweep_u15"),
    ("michael0",   "sweep_u15"),
    ("michael0",   "sweep_u17"),
    ("michael16",  "sweep_u16"),
    ("michael16",  "sweep_u17"),
    ("michael2",   "sweep_u14"),
    ("michael2",   "sweep_u17"),
    ("victoria0",  "sweep_u15"),
    ("victoria2",  "sweep_u15_okd"),
    ("victoria2",  "sweep_u17"),
    ("wolf0",      "sweep_u8"),
]

GORILLA_SHAPES = {"gorilla5", "gorilla8"}

DATA_ROOT = Path("TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture")


def subdivide_dir(shape: str) -> str:
    """Return the subdivision subdirectory for this shape."""
    if shape == "wolf0":
        return "high_res_subdivide_butterfly_4"
    return "high_res_subdivide_butterfly_3"


def npz_path(shape: str, sweep: str) -> Path:
    return (
        DATA_ROOT
        / shape
        / subdivide_dir(shape)
        / "light_0"
        / sweep
        / "geodesic_distance"
        / "embedded_mesh"
        / "geodesic_mesh_data.npz"
    )


def geodesic_dir(shape: str, sweep: str) -> Path:
    return (
        DATA_ROOT
        / shape
        / subdivide_dir(shape)
        / "light_0"
        / sweep
        / "geodesic_distance"
    )


def stats_json_path(shape: str, sweep: str) -> Path:
    return npz_path(shape, sweep).parent / "protected_remesh_stats.json"


# ------------- helpers for project+barycentric orphan repair -------------

def _closest_point_on_triangle(p, a, b, c):
    """Closest point on triangle abc to p, plus barycentric (u,v,w).

    Returns (q, u, v, w) with q = u*a + v*b + w*c, u+v+w=1, all in [0,1].
    Standard Ericson / Real-Time Collision Detection algorithm.
    """
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = ab @ ap
    d2 = ac @ ap
    if d1 <= 0.0 and d2 <= 0.0:
        return a.copy(), 1.0, 0.0, 0.0
    bp = p - b
    d3 = ab @ bp
    d4 = ac @ bp
    if d3 >= 0.0 and d4 <= d3:
        return b.copy(), 0.0, 1.0, 0.0
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3) if (d1 - d3) != 0.0 else 0.0
        return a + v * ab, 1.0 - v, v, 0.0
    cp = p - c
    d5 = ab @ cp
    d6 = ac @ cp
    if d6 >= 0.0 and d5 <= d6:
        return c.copy(), 0.0, 0.0, 1.0
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6) if (d2 - d6) != 0.0 else 0.0
        return a + w * ac, 1.0 - w, 0.0, w
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b), 0.0, 1.0 - w, w
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    u = 1.0 - v - w
    return a + ab * v + ac * w, u, v, w


def _tri_area(v0, v1, v2):
    return 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0))


def repair_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    gauss_idx: np.ndarray,
    label: str,
    verbose: bool = True,
    count_only: bool = False,
) -> tuple[np.ndarray, int]:
    """Return (new_faces, n_orphans_repaired). vertices is unchanged.

    Strategy (faces-only; vertex array is NEVER modified):
      For every orphan vertex `og`:
        1. Find the closest face by exact point-triangle distance.
        2. Compute barycentric of closest point on that face. Classify:
             - interior (all bary > BARY_EPS): fan-split into 3 sub-tris
                 [og,a,b], [og,b,c], [og,c,a]
             - on edge (one bary near 0): split BOTH faces sharing that edge
                 into 2 each => 4 sub-tris. Avoids [og,p,q] where og,p,q are
                 collinear (the bug in the prior implementation).
             - on vertex (two bary near 0): skip — orphan already coincides
                 with a mesh vertex; inserting would create duplicates.
        3. Validate every produced sub-tri has area > AREA_EPS; if not, try
           the next-closest face. Otherwise leave the orphan unrepaired.
    """
    BARY_EPS = 1e-6
    AREA_EPS = 1e-12
    MAX_CANDIDATES = 8

    valence = np.zeros(len(vertices), dtype=np.int64)
    for c in range(3):
        np.add.at(valence, faces[:, c], 1)

    orphans = gauss_idx[valence[gauss_idx] == 0]
    if len(orphans) == 0:
        if verbose:
            print(f"  [{label}] no orphan Gaussians — OK")
        return faces, 0

    if count_only:
        print(f"  [{label}] {len(orphans)} orphaned Gaussian(s) — would repair")
        return faces, int(len(orphans))

    print(f"  [{label}] {len(orphans)} orphaned Gaussian(s) — repairing "
          "(project+barycentric, faces-only)")

    fdtype = faces.dtype
    face_list: list[tuple[int, int, int]] = [
        (int(f[0]), int(f[1]), int(f[2])) for f in faces
    ]

    def _candidate_faces(og_pos, flist, k):
        F = np.asarray(flist, dtype=np.int64)
        centroids = (vertices[F[:, 0]] + vertices[F[:, 1]] + vertices[F[:, 2]]) / 3.0
        cdist = np.linalg.norm(centroids - og_pos, axis=1)
        pre_k = min(len(flist), max(4 * k, 32))
        cand = np.argpartition(cdist, pre_k - 1)[:pre_k]
        exact = np.empty(len(cand), dtype=np.float64)
        for j, fi in enumerate(cand):
            a, b, c = flist[fi]
            q, _, _, _ = _closest_point_on_triangle(
                og_pos, vertices[a], vertices[b], vertices[c]
            )
            exact[j] = np.linalg.norm(q - og_pos)
        order = np.argsort(exact)
        return [int(cand[order[i]]) for i in range(min(k, len(order)))]

    def _edge_other_face(flist, fi, e_p, e_q):
        for j, (x, y, z) in enumerate(flist):
            if j == fi:
                continue
            if (e_p == x or e_p == y or e_p == z) and (e_q == x or e_q == y or e_q == z):
                return j
        return -1

    n_failed = 0
    n_interior = 0
    n_edge_int = 0
    n_edge_bnd = 0
    n_vertex_skipped = 0

    for og in orphans:
        og_int = int(og)
        og_pos = vertices[og_int]
        candidates = _candidate_faces(og_pos, face_list, MAX_CANDIDATES)
        repaired = False
        for fi in candidates:
            a, b, c = face_list[fi]
            va, vb, vc = vertices[a], vertices[b], vertices[c]
            _, ba, bb, bc = _closest_point_on_triangle(og_pos, va, vb, vc)
            zeros = [ba < BARY_EPS, bb < BARY_EPS, bc < BARY_EPS]
            n_zero = sum(zeros)

            if n_zero >= 2:
                continue

            if n_zero == 0:
                new_tris = [(og_int, a, b), (og_int, b, c), (og_int, c, a)]
                areas = [
                    _tri_area(vertices[t[0]], vertices[t[1]], vertices[t[2]])
                    for t in new_tris
                ]
                if min(areas) < AREA_EPS:
                    continue
                face_list[fi] = new_tris[0]
                face_list.append(new_tris[1])
                face_list.append(new_tris[2])
                n_interior += 1
                repaired = True
                if verbose:
                    print(f"    [interior] v[{og_int}] -> face [{a},{b},{c}]"
                          f"  bary=({ba:.3f},{bb:.3f},{bc:.3f})"
                          f"  min_area={min(areas):.2e}")
                break

            # n_zero == 1 -> on edge
            verts3 = (a, b, c)
            non_zero_idx = [i for i in range(3) if not zeros[i]]
            zero_idx = [i for i in range(3) if zeros[i]][0]
            e_p, e_q = verts3[non_zero_idx[0]], verts3[non_zero_idx[1]]
            third_a = verts3[zero_idx]

            fi2 = _edge_other_face(face_list, fi, e_p, e_q)

            if fi2 < 0:
                new_tris_t1 = [(og_int, e_p, third_a), (og_int, third_a, e_q)]
                areas = [
                    _tri_area(vertices[t[0]], vertices[t[1]], vertices[t[2]])
                    for t in new_tris_t1
                ]
                if min(areas) < AREA_EPS:
                    continue
                face_list[fi] = new_tris_t1[0]
                face_list.append(new_tris_t1[1])
                n_edge_bnd += 1
                repaired = True
                if verbose:
                    print(f"    [edge-bnd] v[{og_int}] on edge [{e_p},{e_q}]"
                          f"  face [{a},{b},{c}]  (1->2)")
                break

            a2, b2, c2 = face_list[fi2]
            third_b_list = [v for v in (a2, b2, c2) if v != e_p and v != e_q]
            if len(third_b_list) != 1:
                continue
            third_b = third_b_list[0]

            new_tris_t1 = [(og_int, e_p, third_a), (og_int, third_a, e_q)]
            new_tris_t2 = [(og_int, e_q, third_b), (og_int, third_b, e_p)]
            all_new = new_tris_t1 + new_tris_t2
            areas = [
                _tri_area(vertices[t[0]], vertices[t[1]], vertices[t[2]])
                for t in all_new
            ]
            if min(areas) < AREA_EPS:
                continue

            face_list[fi] = new_tris_t1[0]
            face_list[fi2] = new_tris_t2[0]
            face_list.append(new_tris_t1[1])
            face_list.append(new_tris_t2[1])
            n_edge_int += 1
            repaired = True
            if verbose:
                print(f"    [edge-int] v[{og_int}] on edge [{e_p},{e_q}]"
                      f"  faces [{a},{b},{c}] & [{a2},{b2},{c2}]  (2->4)"
                      f"  min_area={min(areas):.2e}")
            break

        if not repaired:
            n_failed += 1
            n_vertex_skipped += 1
            if verbose:
                print(f"    [SKIP] v[{og_int}] - no non-degenerate split among "
                      f"{len(candidates)} closest faces")

    new_faces = np.asarray(face_list, dtype=fdtype)
    n_repaired = int(len(orphans)) - n_failed

    v_in = vertices[faces]
    v_out = vertices[new_faces]
    n_degen_in = int(
        (0.5 * np.linalg.norm(
            np.cross(v_in[:, 1] - v_in[:, 0], v_in[:, 2] - v_in[:, 0]),
            axis=1,
        ) < AREA_EPS).sum()
    )
    n_degen_out = int(
        (0.5 * np.linalg.norm(
            np.cross(v_out[:, 1] - v_out[:, 0], v_out[:, 2] - v_out[:, 0]),
            axis=1,
        ) < AREA_EPS).sum()
    )
    print(f"  [{label}] repair summary: orphans={len(orphans)}  "
          f"interior={n_interior}  edge_int={n_edge_int}  edge_bnd={n_edge_bnd}  "
          f"vertex_skipped={n_vertex_skipped}  failed={n_failed}")
    print(f"  [{label}] faces: {len(faces)} -> {len(new_faces)}  "
          f"degen_tris: {n_degen_in} -> {n_degen_out}")

    return new_faces, n_repaired


def recompute_main_mask(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, int]:
    """Return (main_component_vertex_mask, n_components)."""
    m = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    comps = trimesh.graph.connected_components(m.edges_unique)
    main = max(comps, key=len)
    mask = np.zeros(len(vertices), dtype=bool)
    mask[main] = True
    return mask, len(comps)


def verify_gauss_indices(
    vertices: np.ndarray,
    gauss_idx: np.ndarray,
    label: str,
) -> bool:
    """Verify Gaussian vertex indices are in-bounds and positions are finite.

    Returns True if all checks pass, False (+ prints warnings) otherwise.
    """
    ok = True
    if gauss_idx.max() >= len(vertices):
        print(f"  [VERIFY FAIL] {label}: gauss_idx max={gauss_idx.max()} "
              f">= n_vertices={len(vertices)}")
        ok = False
    if gauss_idx.min() < 0:
        print(f"  [VERIFY FAIL] {label}: gauss_idx contains negative indices")
        ok = False
    positions = vertices[gauss_idx]
    if not np.isfinite(positions).all():
        n_bad = int((~np.isfinite(positions)).any(axis=1).sum())
        print(f"  [VERIFY FAIL] {label}: {n_bad} Gaussian positions are non-finite")
        ok = False
    if ok:
        print(f"  [verify] gauss indices OK — {len(gauss_idx)} Gaussians, "
              f"positions finite, indices in [0, {len(vertices)-1}]")
    return ok


def process_shape(
    shape: str,
    sweep: str,
    *,
    dry_run: bool,
    include_gorilla: bool,
) -> str:
    """Process one (shape, sweep) pair.

    Returns one of: 'repaired', 'clean', 'skipped', 'missing', 'error'.
    """
    label = f"{shape}/{sweep}"

    if not include_gorilla and shape in GORILLA_SHAPES:
        print(f"[SKIP ] {label}  (gorilla — inf expected; see module docstring)")
        return "skipped"

    p = npz_path(shape, sweep)
    if not p.exists():
        print(f"[MISS ] {label}  — {p} does not exist")
        return "missing"

    print(f"[check] {label}")
    d = np.load(str(p))
    vertices = d["vertices"].astype(np.float64)
    faces = d["faces"].astype(np.int64)
    gauss_idx = d["gaussian_vertex_indices"].astype(np.int64)

    # ── Count isolated vertices in the CURRENT (pre-repair) faces ──────
    referenced = np.unique(faces.ravel())
    n_isolated = int(len(vertices) - len(referenced))

    new_faces, n_orphans = repair_mesh(
        vertices, faces, gauss_idx, label, count_only=dry_run
    )

    if n_orphans == 0:
        return "clean"

    # ── A repair is needed ────────────────────────────────────────────
    if dry_run:
        print(f"  [DRY] would repair {n_orphans} orphan(s), "
              f"isolated_v={n_isolated}, rewrite NPZ+PLY+stats, delete geodesic outputs")
        return "repaired"

    # Recompute main component mask with fixed faces
    print(f"  recomputing main_component_vertex_mask …")
    new_mask, n_components = recompute_main_mask(vertices, new_faces)
    n_gauss_in_main = int(new_mask[gauss_idx].sum())
    n_gauss_outside = int((~new_mask[gauss_idx]).sum())
    print(f"  main component: {int(new_mask.sum()):,} / {len(vertices):,}  "
          f"n_components={n_components}  "
          f"gauss_in_main={n_gauss_in_main}  gauss_outside={n_gauss_outside}")

    # ── Verify Gaussian mesh indices ───────────────────────────────────
    if not verify_gauss_indices(vertices, gauss_idx, label):
        print(f"  ERROR: index verification failed for {label} — aborting this shape")
        return "error"
    if n_gauss_outside > 0:
        print(f"  WARNING: {n_gauss_outside} Gaussians still outside main component "
              f"after repair.  This is unexpected for non-gorilla shapes.")

    # ── Write repaired NPZ (backup first) ─────────────────────────────
    bak = Path(str(p) + ".bak_pre_orphan_fix")
    if not bak.exists():
        shutil.copy2(p, bak)
        print(f"  backed up NPZ to {bak.name}")

    npz_dict = {k: d[k] for k in d.files}
    npz_dict["faces"] = new_faces.astype(np.int32)
    npz_dict["main_component_vertex_mask"] = new_mask
    np.savez_compressed(str(p), **npz_dict)
    print(f"  saved repaired NPZ: {p}")

    # ── Write repaired PLY (faces changed, vertices unchanged) ────────
    ply_p = p.parent / "geodesic_mesh.ply"
    if ply_p.exists():
        ply_bak = Path(str(ply_p) + ".bak_pre_orphan_fix")
        if not ply_bak.exists():
            shutil.copy2(ply_p, ply_bak)
            print(f"  backed up PLY to {ply_bak.name}")
    trimesh.Trimesh(vertices=vertices, faces=new_faces, process=False).export(str(ply_p))
    print(f"  saved repaired PLY: {ply_p}")

    # ── Update protected_remesh_stats.json with new diagnostic fields ──
    sj = stats_json_path(shape, sweep)
    if sj.exists():
        try:
            stats = json.loads(sj.read_text())
        except Exception:
            stats = {}
    else:
        stats = {}
    stats["n_isolated_vertices_after_sanitize"] = n_isolated
    stats["n_orphan_gauss_repaired"] = n_orphans
    stats["n_components"] = n_components
    stats["n_gaussians_in_main_component"] = n_gauss_in_main
    stats["n_gaussians_outside_main_component"] = n_gauss_outside
    sj.write_text(json.dumps(stats, indent=2))
    print(f"  updated stats JSON: {sj}")

    # ── Delete stale geodesic outputs ─────────────────────────────────
    geo_dir = geodesic_dir(shape, sweep)
    gt_npz = geo_dir / "gt_geodesic.npz"
    gt_partial = geo_dir / "gt_partial"
    if gt_npz.exists():
        gt_npz.unlink()
        print(f"  deleted {gt_npz}")
    if gt_partial.exists():
        shutil.rmtree(gt_partial)
        print(f"  deleted {gt_partial}/")

    return "repaired"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry_run", action="store_true",
                    help="Print what would be done but don't modify files.")
    ap.add_argument("--include_gorilla", action="store_true",
                    help="Also process gorilla shapes (skipped by default).")
    ap.add_argument("--shapes", nargs="*", default=None,
                    help="Restrict to specific shape names, e.g. centaur0 horse10.")
    # Single-shape mode (used by parallel dispatcher)
    ap.add_argument("--shape", default=None,
                    help="Single shape name (use with --sweep for single-shape mode).")
    ap.add_argument("--sweep", default=None,
                    help="Single sweep name (use with --shape for single-shape mode).")
    args = ap.parse_args()

    # Single-shape mode: run exactly one (shape, sweep) pair
    if args.shape is not None and args.sweep is not None:
        result = process_shape(
            args.shape, args.sweep,
            dry_run=args.dry_run,
            include_gorilla=args.include_gorilla,
        )
        print(f"\nResult: {args.shape}/{args.sweep} -> {result}")
        sys.exit(0 if result in ("repaired", "clean", "skipped") else 1)

    # Scan-all mode
    counts: dict[str, list[str]] = {"repaired": [], "clean": [], "skipped": [],
                                     "missing": [], "error": []}

    for shape, sweep in SHAPE_SWEEPS:
        if args.shapes and shape not in args.shapes:
            continue
        result = process_shape(
            shape, sweep,
            dry_run=args.dry_run,
            include_gorilla=args.include_gorilla,
        )
        counts[result].append(f"{shape}/{sweep}")

    print()
    print("=" * 60)
    for status in ("repaired", "clean", "skipped", "missing", "error"):
        lst = counts[status]
        print(f"{status.upper():10s}: {len(lst)}")
        for s in lst:
            print(f"  {s}")

    if counts["repaired"] and not args.dry_run:
        print()
        print("ACTION REQUIRED: Relaunch MMP jobs for the repaired shapes above.")
        print("  Their gt_geodesic.npz and gt_partial/ have been deleted.")
    if counts["error"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
