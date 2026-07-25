"""Experiment: what happens if we SNAP each level vertex to its closest point on
L0?  Answers two questions the validator can't:

 (1) WRONG-SIDE risk (option-1): for each level vertex, is the closest-L0 face
     normal anti-aligned with the vertex normal?  dot<0 => the nearest point is on
     the OPPOSITE surface sheet (thin-feature wrong-side) -> a snap (and the
     existing barycentric geodesic transfer) would be geometrically wrong there.
 (2) SNAP QUALITY: replace each vertex by its L0 projection (same faces) and
     measure triangle quality (min angle, <10deg frac, non-manifold, FLIPPED
     faces) vs the original level -> does the mesh "stay good"?

Usage: python -m GenerateData.tosca_mesh._snap_to_L0_experiment <shape>
Writes <shape>/snap_to_L0_experiment.json + prints a table.
"""
import json, sys
import numpy as np
import trimesh
from pathlib import Path
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal)

SHAPE = sys.argv[1]
ROOT = Path("TrainData/TOSCA/mesh_multilevel") / SHAPE


def face_normals(V, F):
    tv = V[F]
    n = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.clip(ln, 1e-20, None)


def min_angles_deg(V, F):
    return np.degrees(trimesh.Trimesh(V, F, process=False).face_angles).min(1)


def nonmanifold(F):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return int((c > 2).sum())


man = json.loads((ROOT / "manifest.json").read_text())
levels = man["levels"]
l0 = levels[0]
m0 = trimesh.load(str(ROOT / l0["dir"] / "mesh.ply"), process=False)
V0 = np.asarray(m0.vertices, np.float64); F0 = np.asarray(m0.faces, np.int64)
diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
FN0 = face_normals(V0, F0)

out = {"shape": SHAPE, "bbox_diag": diag, "levels": []}
print(f"\n### {SHAPE}  (L0={l0['dir']}, {len(V0):,} v, diag={diag:.2f})")
print(f"{'level':<6}{'verts':>9} | {'orig_minang':>11}{'orig<10':>8} | "
      f"{'snap_minang':>11}{'snap<10':>8}{'flips':>7}{'snap_nm':>8} | "
      f"{'wrongside%':>10}{'ws_maxdev%':>11}")
for r in levels:
    if r["level"] == 0:
        continue
    m = trimesh.load(str(ROOT / r["dir"] / "mesh.ply"), process=False)
    V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
    VN = np.load(ROOT / r["dir"] / "normals.npz")["normals"].astype(np.float64)
    VN = VN / np.clip(np.linalg.norm(VN, axis=1, keepdims=True), 1e-20, None)

    fv, bw, dist, fid = find_closest_mesh_faces_barycentric_cgal(
        V, V0, F0, return_distances=True, return_face_ids=True)
    fid = np.asarray(fid).ravel().astype(np.int64)
    dist = np.asarray(dist).ravel()
    Vproj = (bw[:, :, None] * V0[fv]).sum(1)          # snapped positions

    # (1) wrong-side: vertex normal vs closest-L0-face normal
    dotn = (VN * FN0[fid]).sum(1)
    ws = dotn < 0.0
    ws_pct = float(ws.mean() * 100)
    ws_maxdev = float((dist[ws].max() / diag * 100) if ws.any() else 0.0)

    # (2) snap quality
    ang_o = min_angles_deg(V, F)
    ang_s = min_angles_deg(Vproj, F)
    # flipped faces: snapped face normal opposes original face normal
    fno = face_normals(V, F); fns = face_normals(Vproj, F)
    flips = int(((fno * fns).sum(1) < 0).sum())
    snap_nm = nonmanifold(F)  # connectivity unchanged, but report anyway

    row = {"level": r["level"], "family": r.get("family"), "verts": int(len(V)),
           "orig_min_angle": float(ang_o.min()),
           "orig_frac_below10": float((ang_o < 10).mean() * 100),
           "snap_min_angle": float(ang_s.min()),
           "snap_frac_below10": float((ang_s < 10).mean() * 100),
           "snap_flipped_faces": flips,
           "snap_nonmanifold": snap_nm,
           "wrongside_pct": ws_pct, "wrongside_maxdev_pct": ws_maxdev,
           "proj_max_dev_pct": float(dist.max() / diag * 100)}
    out["levels"].append(row)
    print(f"L{r['level']:<5}{len(V):>9,} | {ang_o.min():>11.3f}{(ang_o<10).mean()*100:>7.2f}% | "
          f"{ang_s.min():>11.3f}{(ang_s<10).mean()*100:>7.2f}%{flips:>7}{snap_nm:>8} | "
          f"{ws_pct:>9.3f}%{ws_maxdev:>10.3f}%", flush=True)

(ROOT / "snap_to_L0_experiment.json").write_text(json.dumps(out, indent=2))
print(f"[done] -> {ROOT/'snap_to_L0_experiment.json'}")
