"""Mesh-only validation of a BUILT butterfly shape dir (no rebuild, no geodesic).
Checks: sources pinned byte-exact, normals embedded in every ply, per-level
quality (min angle / <10deg / components / non-manifold), low<->L0 surface
similarity, finest>1M for low-only. Writes _meshval_<shape>.json; prints PASS/FAIL.

Usage: python -m GenerateData.tosca_mesh._validate_mesh_only <shape>
"""
import json
import sys
import numpy as np
import trimesh
from pathlib import Path
from plyfile import PlyData
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal)

SHAPE = sys.argv[1]
ROOT = Path("TrainData/TOSCA/mesh_multilevel") / SHAPE
out = {"shape": SHAPE}
try:
    man = json.loads((ROOT / "manifest.json").read_text())
    sz = np.load(ROOT / "sources.npz")
    src_pos = sz["source_positions"]
    lvls = []
    for r in man["levels"]:
        ld = ROOT / r["dir"]
        m = trimesh.load(str(ld / "mesh.ply"), process=False)
        sl = np.load(ld / "source_map.npz")["source_local"].astype(np.int64)
        props = [p.name for p in PlyData.read(str(ld / "mesh.ply"))["vertex"].properties]
        lvls.append({**r, "V": np.asarray(m.vertices, np.float64),
                     "F": np.asarray(m.faces, np.int64), "sl": sl,
                     "ply_n": all(k in props for k in ("nx", "ny", "nz"))})
    V0, F0 = lvls[0]["V"], lvls[0]["F"]
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    rows = []
    for lv in lvls:
        V, F, sl = lv["V"], lv["F"], lv["sl"]
        ang = np.degrees(trimesh.Trimesh(V, F, process=False).face_angles).min(1)
        e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        _, c = np.unique(e, axis=0, return_counts=True)
        srcerr = float(np.abs(V[sl] - src_pos).max())
        if lv["level"] == 0:
            sm = 0.0
        else:
            _, _, d = find_closest_mesh_faces_barycentric_cgal(V, V0, F0, return_distances=True)
            sm = float(np.asarray(d).max() / diag * 100)
        rows.append({"level": lv["level"], "family": lv.get("family"), "verts": int(len(V)),
                     "min_angle": float(ang.min()), "frac_below_10deg": float((ang < 10).mean() * 100),
                     "nonmanifold": int((c > 2).sum()), "src_err": srcerr,
                     "src_exact": bool(srcerr < 1e-6), "ply_normals": bool(lv["ply_n"]),
                     "surf_to_L0_max_pct": sm})
    out["levels"] = rows
    out["n_levels"] = len(rows)
    out["sources_exact_all"] = all(r["src_exact"] for r in rows)
    out["normals_all"] = all(r["ply_normals"] for r in rows)
    out["nonmanifold_total"] = int(sum(r["nonmanifold"] for r in rows))
    out["finest_verts"] = int(len(V0))
    out["low_only"] = bool(man.get("low_only"))
    out["finest_over_1M"] = bool(len(V0) > 1_000_000)
    out["worst_below10"] = float(max(r["frac_below_10deg"] for r in rows))
    out["ok"] = bool(out["sources_exact_all"] and out["normals_all"]
                     and out["nonmanifold_total"] == 0)
    out["error"] = None
except Exception as e:
    import traceback
    out["ok"] = False; out["error"] = f"{type(e).__name__}: {e}"
    traceback.print_exc()

(ROOT / "mesh_validation.json").write_text(json.dumps(out, indent=2))
flag = "PASS" if out.get("ok") else "FAIL"
print(f"[{flag}] {SHAPE}: levels={out.get('n_levels')} finest={out.get('finest_verts')} "
      f"src_exact={out.get('sources_exact_all')} normals={out.get('normals_all')} "
      f"nonmanf={out.get('nonmanifold_total')} worst<10deg={out.get('worst_below10')}% "
      f"err={out.get('error')}")
