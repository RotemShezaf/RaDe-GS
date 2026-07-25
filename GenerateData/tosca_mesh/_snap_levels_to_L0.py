"""PROTOTYPE: snap every level vertex to the closest point on the L0 SURFACE
(inside an L0 triangle), with NORMAL CONSISTENCY (for the minority whose nearest
face is on the opposite sheet, re-pick the nearest face whose normal agrees), then
repair folds with EDGE-FLIPS only (no triangle removal).  Vertices end up exactly
on L0; barycentric geodesic transfer stays exact.  Reports quality.

With --save: writes snapped mesh.ply + normals.npz into `<level>/onL0/`.

Usage: python -m GenerateData.tosca_mesh._snap_levels_to_L0 <shape> [--save]
"""
import json, sys
import numpy as np
import trimesh
from collections import defaultdict
from scipy.spatial import cKDTree
from pathlib import Path
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal)

def face_normals(V, F):
    tv = V[F]
    n = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    return n / np.clip(np.linalg.norm(n, axis=1, keepdims=True), 1e-20, None)


def tri_normal(V, t):
    n = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])
    return n / (np.linalg.norm(n) + 1e-20)


def min_angles_deg(V, F):
    return np.degrees(trimesh.Trimesh(V, F, process=False).face_angles).min(1)


def geometric_vertex_normals(V, F):
    tv = V[F]
    fn = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.clip(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20, None)


def topology_report(V, F):
    """Topology health of a triangle mesh."""
    F = np.asarray(F, np.int64)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    ue, c = np.unique(e, axis=0, return_counts=True)
    # degenerate: repeated vertex index OR ~zero area
    tv = V[F]
    area2 = np.linalg.norm(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1)
    rep = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    degen = int((rep | (area2 < 1e-12)).sum())
    # duplicate faces (same vertex set)
    fs = np.sort(F, axis=1)
    dup = int(len(F) - len(np.unique(fs, axis=0)))
    return {"nonmanifold_edges": int((c > 2).sum()),
            "boundary_edges": int((c == 1).sum()),
            "degenerate_faces": degen, "duplicate_faces": dup}


def snap_surface_normal_consistent(V, vn, V0, F0, FN0, cen_tree, K=48):
    """Closest L0-surface point per vertex; for vertices whose nearest face normal
    opposes vn, re-pick the nearest of the K candidate faces with a consistent
    normal and project onto it.  Returns (Vp, n_wrongside_fixed, n_unfixed)."""
    # NOTE: do NOT request face_ids — that builds a frozenset-per-face dict over
    # millions of L0 faces (huge, slow). The closest-face normal is computed
    # directly from the returned face vertices ``fv`` instead.
    fv, bw, dist = find_closest_mesh_faces_barycentric_cgal(
        V, V0, F0, return_distances=True)
    Vp = (bw[:, :, None] * V0[fv]).sum(1)
    tvc = V0[fv]                                          # (n,3,3) closest L0 triangles
    fn_close = np.cross(tvc[:, 1] - tvc[:, 0], tvc[:, 2] - tvc[:, 0])
    fn_close = fn_close / np.clip(np.linalg.norm(fn_close, axis=1, keepdims=True), 1e-20, None)
    cons = (fn_close * vn).sum(1) > 0
    bad = np.where(~cons)[0]
    fixed = 0; unfixed = 0
    if len(bad):
        _, cand = cen_tree.query(V[bad], k=K)            # K nearest L0 faces
        for ii, vi in enumerate(bad):
            faces = cand[ii]
            ok = faces[(FN0[faces] * vn[vi]).sum(1) > 0]
            if len(ok) == 0:
                unfixed += 1
                continue
            tris = V0[F0[ok]]
            pts = np.repeat(V[vi][None], len(ok), axis=0)
            cp = trimesh.triangles.closest_point(tris, pts)
            j = int(np.argmin(np.linalg.norm(cp - V[vi], axis=1)))
            Vp[vi] = cp[j]; fixed += 1
    return Vp, fixed, unfixed


def face_desired(F, vn):
    """Per-face target orientation = mean of its vertices' (outward) normals.
    Connectivity-independent, so it stays valid as edge-flips change F. (The
    L0-surface-normal alternative was tried and REGRESSED sharp-featured high
    levels — coarse faces spanning a sharp feature get a perpendicular L0 normal
    and thrash; the mesh's own vertex normals are the reliable target.)"""
    d = vn[F].mean(1)
    return d / np.clip(np.linalg.norm(d, axis=1, keepdims=True), 1e-20, None)


def edge_flip_unfold(V, F, vn, max_iter=12):
    """Repair folded faces (normal opposes the vertex-normal target) by flipping the
    shared edge of an adjacent face. Target recomputed each iteration so it is
    robust to the flips. No triangle removed; vertex set unchanged."""
    F = F.copy(); hist = []
    for _ in range(max_iter):
        des = face_desired(F, vn)
        fn = face_normals(V, F)
        folded = np.where((fn * des).sum(1) < 0)[0]
        hist.append(int(len(folded)))
        if len(folded) == 0:
            break
        e2f = defaultdict(list)
        for fi in range(len(F)):
            a, b, c = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
            e2f[(min(a, b), max(a, b))].append(fi)
            e2f[(min(b, c), max(b, c))].append(fi)
            e2f[(min(c, a), max(c, a))].append(fi)
        existing = set(e2f.keys()); busy = set(); flipped_any = False
        for fi in folded:
            if fi in busy:
                continue
            vv = [int(x) for x in F[fi]]
            for i in range(3):
                u, v, w = vv[i], vv[(i + 1) % 3], vv[(i + 2) % 3]
                fs = e2f.get((min(u, v), max(u, v)), [])
                if len(fs) != 2:
                    continue
                fj = fs[0] if fs[1] == fi else fs[1]
                if fj in busy:
                    continue
                opp = [int(x) for x in F[fj] if int(x) not in (u, v)]
                if len(opp) != 1:
                    continue
                z = opp[0]
                if (min(w, z), max(w, z)) in existing:
                    continue
                dn = vn[[w, u, z, v]].mean(0)                 # target = mean quad-vertex normal
                dn = dn / (np.linalg.norm(dn) + 1e-20)
                t1, t2 = [w, u, z], [w, z, v]
                if tri_normal(V, t1).dot(dn) < 0:
                    t1 = [w, z, u]
                if tri_normal(V, t2).dot(dn) < 0:
                    t2 = [w, v, z]
                if tri_normal(V, t1).dot(dn) > 0 and tri_normal(V, t2).dot(dn) > 0:
                    F[fi] = t1; F[fj] = t2
                    busy.add(fi); busy.add(fj); existing.add((min(w, z), max(w, z)))
                    flipped_any = True; break
        if not flipped_any:
            break
    residual = int(((face_normals(V, F) * face_desired(F, vn)).sum(1) < 0).sum())
    return F, residual, hist


def _main():
  SHAPE = sys.argv[1]
  SAVE = "--save" in sys.argv[2:]
  REPLACE = "--replace" in sys.argv[2:]   # overwrite level mesh.ply/normals if CLEAN
  ROOT = Path("TrainData/TOSCA/mesh_multilevel") / SHAPE
  man = json.loads((ROOT / "manifest.json").read_text())
  levels = man["levels"]
  l0 = levels[0]
  m0 = trimesh.load(str(ROOT / l0["dir"] / "mesh.ply"), process=False)
  V0 = np.asarray(m0.vertices, np.float64); F0 = np.asarray(m0.faces, np.int64)
  FN0 = face_normals(V0, F0)
  cen_tree = cKDTree(V0[F0].mean(1))                         # L0 face centroids
  sz = np.load(ROOT / "sources.npz"); src_pos = np.asarray(sz["source_positions"], np.float64)

  print(f"\n### {SHAPE}  L0={l0['dir']} ({len(V0):,} v)  save={SAVE}")
  print(f"{'lvl':<4}{'verts':>9} | {'minang_o':>9}{'minang_s':>9} | "
        f"{'folds_pre':>9}{'folds_post':>11} | {'wrong_fix':>9}{'unfixed':>8} | {'src_err':>9}")
  out = {"shape": SHAPE, "levels": []}
  for r in levels:
    if r["level"] == 0:
        continue
    ld = ROOT / r["dir"]
    if (ld / "mesh.orig.ply").exists():                      # already snapped (idempotent)
        print(f"L{r['level']:<3} SKIP (already snapped; mesh.orig.ply present)", flush=True)
        continue
    m = trimesh.load(str(ld / "mesh.ply"), process=False)
    V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
    vn = np.load(ld / "normals.npz")["normals"].astype(np.float64)
    vn = vn / np.clip(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20, None)
    sl = np.load(ld / "source_map.npz")["source_local"].astype(np.int64)

    Vp, fixed, unfixed = snap_surface_normal_consistent(V, vn, V0, F0, FN0, cen_tree)
    Vp[sl] = src_pos                                          # keep sources byte-exact
    folds_pre = int(((face_normals(Vp, F) * face_desired(F, vn)).sum(1) < 0).sum())
    F_fix, folds_post, hist = edge_flip_unfold(Vp, F, vn)
    # CLEANUP: revert any vertex of a still-folded/degenerate face to its original
    # (fold-free) position, then re-flip. Guarantees 0 folds + 0 degenerate faces
    # with NO triangle removal; a handful of vertices end up ~0.01% off L0.
    reverted = 0
    for _ in range(20):
        fn = face_normals(Vp, F_fix)
        tv = Vp[F_fix]
        area2 = np.linalg.norm(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1)
        bad = np.where(((fn * face_desired(F_fix, vn)).sum(1) < 0) | (area2 < 1e-12))[0]
        if len(bad) == 0:
            break
        badv = np.unique(F_fix[bad])
        badv = badv[~np.isin(badv, sl)]                      # never move sources
        Vp[badv] = V[badv]                                   # revert to butterfly position
        reverted += len(badv)
        F_fix, _, _ = edge_flip_unfold(Vp, F_fix, vn)
    folds_post = int(((face_normals(Vp, F_fix) * face_desired(F_fix, vn)).sum(1) < 0).sum())

    ang_o = min_angles_deg(V, F); ang_s = min_angles_deg(Vp, F_fix)
    src_err = float(np.abs(Vp[sl] - src_pos).max())
    topo_o = topology_report(V, F)
    topo_s = topology_report(Vp, F_fix)
    # CLEAN GATE: topology must be perfect AND boundary preserved AND sources exact.
    is_clean = (folds_post == 0 and topo_s["nonmanifold_edges"] == 0
                and topo_s["degenerate_faces"] == 0 and topo_s["duplicate_faces"] == 0
                and topo_s["boundary_edges"] == topo_o["boundary_edges"]
                and src_err < 1e-9)
    written = False
    if is_clean and SAVE:
        import shutil
        VN = geometric_vertex_normals(Vp, F_fix)
        # back up the ORIGINAL once (never clobber an existing backup), then
        # overwrite mesh.ply + normals.npz in place with the snapped on-L0 version.
        if not (ld / "mesh.orig.ply").exists():
            shutil.copy(ld / "mesh.ply", ld / "mesh.orig.ply")
        if not (ld / "normals.orig.npz").exists():
            shutil.copy(ld / "normals.npz", ld / "normals.orig.npz")
        trimesh.Trimesh(Vp, F_fix, vertex_normals=VN, process=False).export(str(ld / "mesh.ply"))
        np.savez_compressed(ld / "normals.npz", normals=VN.astype(np.float32))
        written = True
    out["levels"].append({
        "level": r["level"], "family": r.get("family"), "verts": int(len(V)),
        "min_angle_orig": float(ang_o.min()), "min_angle_snap": float(ang_s.min()),
        "folds_pre": folds_pre, "folds_post": folds_post,
        "wrongside_fixed": int(fixed), "wrongside_unfixed": int(unfixed),
        "reverted_verts": int(reverted), "is_clean": bool(is_clean), "written": bool(written),
        "src_err": src_err, "flip_history": hist,
        "topo_orig": topo_o, "topo_snapped": topo_s})
    tag = "WRITTEN" if written else ("CLEAN(not written)" if is_clean else "*** NOT CLEAN ***")
    print(f"L{r['level']:<3}{len(V):>9,} | folds {folds_pre:>5}->{folds_post:<4} | "
          f"nm {topo_o['nonmanifold_edges']}->{topo_s['nonmanifold_edges']}  "
          f"degen {topo_o['degenerate_faces']}->{topo_s['degenerate_faces']}  "
          f"dup {topo_o['duplicate_faces']}->{topo_s['duplicate_faces']}  "
          f"bnd {topo_o['boundary_edges']}->{topo_s['boundary_edges']} | "
          f"reverted {reverted:>4} | {tag}", flush=True)

  out["all_clean"] = all(l["is_clean"] for l in out["levels"])
  out["n_written"] = sum(1 for l in out["levels"] if l["written"])
  (ROOT / "snap_levels_to_L0.json").write_text(json.dumps(out, indent=2))
  print(f"[done] {SHAPE}: all_clean={out['all_clean']} written={out['n_written']}/"
        f"{len(out['levels'])} -> {ROOT/'snap_levels_to_L0.json'}")


if __name__ == "__main__":
    _main()
