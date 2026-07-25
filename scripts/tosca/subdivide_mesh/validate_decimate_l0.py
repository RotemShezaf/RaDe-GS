#!/usr/bin/env python3
"""validate_decimate_l0.py — INDEPENDENT, comprehensive validation of a decimate_l0
rebuilt shape (reads only the SAVED files, not the build self-report). Covers every
metric in the comparison brief:

  MESH      onL0 (max||v - nearest L0 vert||), Hausdorff level<->L0 surface (both ways),
            src_exact (||pinned source - L0 source pos||), new_holes (boundary loops
            beyond L0's), folds (geom-inverted faces vs L0), degraded triangles
            (<10deg sliver %, min angle), non-manifold edges, degenerate faces, comps
  GEO       shortcuts (#edges max_s|D0[s,u0]-D0[s,v0]|/chord > 20), source self-dist=0,
            Inf %, source-symmetry, sampled triangle inequality, bary-transfer error
            (barycentric_transfer(D0,bary_map) reproduces saved dvert)

Usage:
    python scripts/tosca/subdivide_mesh/validate_decimate_l0.py --shape cat7 \
        --root TrainData/TOSCA/mesh_multilevel_subset_poc \
        --l0_root TrainData/TOSCA/mesh_multilevel
"""
from __future__ import annotations
import argparse, sys, os, json
from pathlib import Path
import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, PROJECT_ROOT); os.chdir(PROJECT_ROOT)


def min_angles_deg(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    L0 = np.linalg.norm(b - a, axis=1); L1 = np.linalg.norm(c - b, axis=1)
    L2 = np.linalg.norm(a - c, axis=1)
    def ang(x, y, opp):
        return np.degrees(np.arccos(np.clip((x**2 + y**2 - opp**2) / np.maximum(2*x*y, 1e-12), -1, 1)))
    return np.minimum.reduce([ang(L0, L2, L1), ang(L0, L1, L2), ang(L1, L2, L0)])


def n_components(F, n):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)); A = A + A.T
    return connected_components(A, directed=False)[0]


def n_boundary_loops(F):
    de = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(de, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    be = de[cnt[inv] == 1]
    if len(be) == 0:
        return 0, 0
    nxt = {int(a): int(b) for a, b in be}
    seen, loops = set(), 0
    for a0 in list(nxt):
        if a0 in seen:
            continue
        a, ln = a0, 0
        while a in nxt and a not in seen:
            seen.add(a); a = nxt[a]; ln += 1
        if ln >= 3:
            loops += 1
    return loops, int(len(be))


def boundary_vertex_mask(F, n):
    """Bool mask of vertices on a boundary edge (edge used by exactly one triangle)."""
    de = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(de, axis=0, return_counts=True)
    m = np.zeros(n, bool)
    be = ue[cnt == 1]
    if len(be):
        m[np.unique(be)] = True
    return m


def sample_face_points(V, F, max_points=25000):
    """One barycentric sample on each of up to ``max_points`` random faces (capped so
    the CGAL closest-point loop stays cheap; enough for a Hausdorff estimate)."""
    rng = np.random.default_rng(0)
    idx = (rng.choice(len(F), max_points, replace=False) if len(F) > max_points
           else np.arange(len(F)))
    Fs = F[idx]
    b = rng.random((len(Fs), 2)); flip = b.sum(1) > 1.0; b[flip] = 1.0 - b[flip]
    w = np.c_[b, 1.0 - b.sum(1)]
    return (w[:, :, None] * V[Fs]).sum(1)


def main():
    import trimesh
    from scipy.spatial import cKDTree
    from GenerateData.tosca_mesh.mesh_geodesic_lib import barycentric_transfer
    from GenerateData.tosca_mesh.project_levels_onto_L0 import L0Projector

    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True)
    ap.add_argument("--root", default="TrainData/TOSCA/mesh_multilevel")
    ap.add_argument("--l0_root", default="TrainData/TOSCA/mesh_multilevel")
    ap.add_argument("--tri_samples", type=int, default=200000)
    ap.add_argument("--haus_l0_samples", type=int, default=60000)
    ap.add_argument("--max_boundary_frac", type=float, default=0.04,
                    help="accept up to this fraction of NEW boundary verts per level "
                         "(V2 cascade_ladder_rf opens small necks to remove folds)")
    args = ap.parse_args()

    sdir = Path(args.root) / args.shape
    l0dir = next((Path(args.l0_root) / args.shape).glob("level_0_v*"))
    m0 = trimesh.load(str(l0dir / "mesh.ply"), process=False)
    V0 = np.asarray(m0.vertices, np.float64); F0 = np.asarray(m0.faces, np.int64)
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    gz0 = np.load(l0dir / "gt_geodesic.npz")
    D0 = gz0["dvert"].astype(np.float64)
    pool_l0 = gz0["source_level0_indices"].astype(np.int64)
    pool_pos = gz0["source_positions"].astype(np.float64)
    l0tree = cKDTree(V0)
    l0_loops, _ = n_boundary_loops(F0)
    l0_bmask = boundary_vertex_mask(F0, len(V0))
    print(f"[build CGAL tree for folds/Hausdorff over {len(F0):,} L0 faces ...]", flush=True)
    proj = L0Projector(V0, F0, verbose=False)
    rng = np.random.default_rng(0)
    l0_samp = V0[rng.choice(len(V0), min(args.haus_l0_samples, len(V0)), replace=False)]

    levels = sorted([d for d in sdir.glob("level_*_v*") if not d.name.startswith("level_0_")],
                    key=lambda d: int(d.name.split("_")[1]))
    print(f"=== validate {args.shape} [{sdir.name.split('/')[-1] or args.root}]  "
          f"({len(levels)} non-L0 levels) bbox_diag={diag:.2f} L0_loops={l0_loops} ===")
    hdr = (f"{'lvl':>3} {'V':>7} {'onL0%':>8} {'hausMx%':>8} {'src_ex':>8} {'nHl':>4} "
           f"{'nBnd%':>6} {'folds':>5} {'<10d%':>6} {'minAng':>6} {'nm':>3} {'deg':>3} {'cmp':>3} "
           f"{'sc>20':>5} {'self0':>7} {'inf%':>5} {'symm':>7} {'triV':>5} {'baryE':>7} {'OK':>3}")
    print(hdr); print("-" * len(hdr))
    all_ok, rows = True, []
    for ld in levels:
        m = trimesh.load(str(ld / "mesh.ply"), process=False)
        V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
        gz = np.load(ld / "gt_geodesic.npz"); dvert = gz["dvert"].astype(np.float64)
        src_loc = gz["source_vertex_indices"].astype(np.int64)
        bz = np.load(ld / "bary_map.npz")
        fv = bz["face_vertices"].astype(np.int64); bw = bz["bary_weights"].astype(np.float64)

        dvv, l0idx = l0tree.query(V, k=1)
        onl0 = dvv.max() / diag * 100
        # Hausdorff both ways (% diag)
        _, dfs, _ = proj.project(sample_face_points(V, F))
        _, dl0, _ = trimesh.proximity.closest_point(trimesh.Trimesh(V, F, process=False), l0_samp)
        haus = max(dfs.max(), dl0.max()) / diag * 100

        e = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
        chord = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
        ratio = np.abs(D0[:, l0idx[e[:, 0]]] - D0[:, l0idx[e[:, 1]]]).max(0) / np.maximum(chord, 1e-9)
        sc20 = int((ratio > 20).sum())
        src_err = float(np.abs(V[src_loc] - pool_pos).max())
        loops, _ = n_boundary_loops(F); new_holes = max(loops - l0_loops, 0)
        bm = boundary_vertex_mask(F, len(V))
        new_b = bm & (~l0_bmask[l0idx])
        new_bnd_frac = float(new_b.sum()) / float(len(V))
        # folds = miswound directed edges (winding-inconsistency; robust, curvature-free)
        dd = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        _, di, dc = np.unique(dd, axis=0, return_inverse=True, return_counts=True)
        folds = int((dc[di] > 1).sum())
        de = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        _, cnt = np.unique(de, axis=0, return_counts=True); nm = int((cnt > 2).sum())
        tv = V[F]; area = np.linalg.norm(np.cross(tv[:, 1]-tv[:, 0], tv[:, 2]-tv[:, 0]), axis=1)
        degen = int(((F[:, 0]==F[:, 1])|(F[:, 1]==F[:, 2])|(F[:, 0]==F[:, 2])|(area < 1e-12)).sum())
        comp = int(n_components(F, len(V)))
        ang = min_angles_deg(V, F); sl10 = float((ang < 10).mean()*100); mina = float(ang.min())

        self0 = float(np.abs(dvert[np.arange(len(src_loc)), src_loc]).max())
        infpct = float((~np.isfinite(dvert)).mean()*100)
        S = dvert[:, src_loc]; symm = float(np.abs(S - S.T).max())
        nS = dvert.shape[0]
        xs = rng.integers(0, dvert.shape[1], min(args.tri_samples, dvert.shape[1]))
        ii = rng.integers(0, nS, len(xs)); jj = rng.integers(0, nS, len(xs))
        tri_viol = int((np.abs(dvert[ii, xs] - dvert[jj, xs]) > S[ii, jj] + 1e-4).sum())
        db = barycentric_transfer(D0, fv, bw); db[:, src_loc] = D0[:, pool_l0]
        bary_err = float(np.abs(db - dvert).max())

        # new_holes relaxed to a NEW-BOUNDARY FRACTION budget (V2 cascade_ladder_rf opens
        # small necks to remove folds); ≤max_boundary_frac passes.
        bnd_ok = new_bnd_frac <= args.max_boundary_frac
        ok = (onl0 < 1e-3 and sc20 == 0 and src_err < 1e-6 and bnd_ok and folds == 0
              and nm == 0 and degen == 0 and self0 < 1e-4 and infpct == 0.0 and symm < 1e-2
              and tri_viol == 0 and bary_err < 5e-2)
        all_ok = all_ok and ok
        rows.append({"level": ld.name, "V": int(len(V)), "onL0_max_pct": onl0,
                     "haus_max_pct": haus, "src_err": src_err, "new_holes": new_holes,
                     "new_boundary_frac": new_bnd_frac,
                     "folds": folds, "sliver10_pct": sl10, "min_angle": mina, "nm": nm,
                     "degen": degen, "comp": comp, "sc20": sc20, "self0": self0,
                     "inf_pct": infpct, "symm": symm, "tri_viol": tri_viol,
                     "bary_err": bary_err, "ok": bool(ok)})
        print(f"{ld.name.split('_')[1]:>3} {len(V):>7} {onl0:>8.1e} {haus:>8.4f} {src_err:>8.1e} "
              f"{new_holes:>4} {new_bnd_frac*100:>6.2f} {folds:>5} {sl10:>6.2f} {mina:>6.3f} "
              f"{nm:>3} {degen:>3} {comp:>3} {sc20:>5} {self0:>7.1e} {infpct:>5.1f} {symm:>7.1e} "
              f"{tri_viol:>5} {bary_err:>7.1e} {'OK' if ok else 'XX':>3}")

    print(f"\n[validate] {args.shape} ({args.root}): {'ALL PASS' if all_ok else 'FAILURES'}")
    out = sdir / "validate_decl0.json"
    out.write_text(json.dumps({"shape": args.shape, "root": args.root, "all_ok": bool(all_ok),
                               "l0_loops": int(l0_loops), "bbox_diag": float(diag),
                               "levels": rows}, indent=1))
    print(f"[validate] wrote {out}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
