"""Generic per-shape butterfly pipeline validation (build -> validate meshes ->
parallel geodesic -> validate). Auto-detects low-only vs high+low.

Usage: python -m GenerateData.tosca_mesh._shape_pipeline_validate <shape> [n_current]
"""
import json
import sys
import time
import numpy as np
import trimesh
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import cKDTree

from GenerateData.tosca_mesh import mesh_levels_lib as mll
from GenerateData.tosca_mesh import mesh_geodesic_lib as mgl
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal)

SHAPE = sys.argv[1] if len(sys.argv) > 1 else "cat1"
N_CURRENT = int(sys.argv[2]) if len(sys.argv) > 2 else 4
MROOT = Path("TrainData/TOSCA/mesh_multilevel")
ROOT = MROOT / SHAPE
report = {"shape": SHAPE}

_W = {}
def _winit(ply):
    m = trimesh.load(ply, process=False)
    _W["V"] = np.asarray(m.vertices, np.float64); _W["F"] = np.asarray(m.faces, np.int64)
def _vtp_one(src):
    from distance.dist import exact_geodesic_via_vtp_vertex_distance
    return np.asarray(exact_geodesic_via_vtp_vertex_distance(
        _W["V"], _W["F"], np.array([int(src)], np.int64), True), np.float64)[0]

def dih(V, F):
    m = trimesh.Trimesh(V, F, process=False); fa = m.face_adjacency
    if len(fa) == 0: return 0.0
    n = m.face_normals
    return float(np.degrees(np.arccos(np.clip((n[fa[:, 0]] * n[fa[:, 1]]).sum(1), -1, 1))).mean())

# detect low-only
ms = mll.list_shape_meshes(SHAPE, "TrainData/TOSCA")
low_only = not any(m["kind"] == "raw_high" for m in ms)
report["low_only"] = low_only
print(f"=== {SHAPE}: low_only={low_only} ===", flush=True)

# === BUILD ===
import shutil
if ROOT.exists():
    shutil.rmtree(ROOT)
t0 = time.time()
kw = dict(builder="butterfly", omega=0.4, low_omega=0.5, num_sources=64,
          source_seed=0, overwrite=True, verbose=True)
if low_only:
    kw.update(low_only_steps=5)
else:
    kw.update(high_steps=3, high_skip=(2,), low_steps=3)
mll.process_shape(SHAPE, "TrainData/TOSCA", str(MROOT), **kw)
report["build_s"] = round(time.time() - t0, 1)

man = json.loads((ROOT / "manifest.json").read_text())
sz = np.load(ROOT / "sources.npz"); src_pos = sz["source_positions"]; src_l0 = sz["source_l0_indices"].astype(np.int64)
from plyfile import PlyData
levels = []
ply_normals_ok = True
for r in man["levels"]:
    ld = ROOT / r["dir"]; m = trimesh.load(str(ld / "mesh.ply"), process=False)
    sl = np.load(ld / "source_map.npz")["source_local"].astype(np.int64)
    props = [p.name for p in PlyData.read(str(ld / "mesh.ply"))["vertex"].properties]
    has_n = all(k in props for k in ("nx", "ny", "nz"))
    ply_normals_ok = ply_normals_ok and has_n
    levels.append({**r, "V": np.asarray(m.vertices, np.float64), "F": np.asarray(m.faces, np.int64),
                   "sl": sl, "ply_has_normals": has_n})
report["ply_normals_all"] = bool(ply_normals_ok)
print(f"mesh.ply has normals (all levels): {ply_normals_ok}", flush=True)
V0, F0 = levels[0]["V"], levels[0]["F"]
diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
report["L0_verts"] = int(len(V0))

# === MESH VALIDATION ===
print("\n=== MESH VALIDATION ===", flush=True)
mrows = []
for lv in levels:
    V, F, sl = lv["V"], lv["F"], lv["sl"]
    ang = np.degrees(trimesh.Trimesh(V, F, process=False).face_angles).min(1)
    src_err = float(np.abs(V[sl] - src_pos).max())          # vs the canonical source positions
    if lv["level"] == 0:
        surf_max = surf_mean = 0.0
    else:
        # distance of this level to the L0 surface. For high+low shapes L0 = the
        # HIGH finest, so for low-family levels this IS the low<->high similarity.
        _, _, d = find_closest_mesh_faces_barycentric_cgal(V, V0, F0, return_distances=True)
        d = np.asarray(d, np.float64)
        surf_max = float(d.max() / diag * 100); surf_mean = float(d.mean() / diag * 100)
    row = {"level": lv["level"], "family": lv["family"], "verts": int(len(V)),
           "min_angle": float(ang.min()), "frac_below_10deg": float((ang < 10).mean() * 100),
           "dihedral_mean": dih(V, F), "src_err": src_err, "src_exact": bool(src_err < 1e-6),
           "surf_to_L0_max_pct": surf_max, "surf_to_L0_mean_pct": surf_mean,
           "ply_has_normals": lv["ply_has_normals"]}
    mrows.append(row)
    print(f"  L{row['level']} {row['family']:>4} V={row['verts']:>9,} min_ang={row['min_angle']:6.2f} "
          f"<10deg={row['frac_below_10deg']:5.2f}% dih={row['dihedral_mean']:5.2f} "
          f"srcErr={row['src_err']:.1e} exact={row['src_exact']} "
          f"surf_to_L0(max/mean)={surf_max:.3f}/{surf_mean:.3f}% ply_n={row['ply_has_normals']}", flush=True)
report["mesh"] = mrows
report["sources_exact_all"] = all(r["src_exact"] for r in mrows)

# === GEODESIC (parallel VTP) ===
print(f"\n=== GEODESIC {N_CURRENT} sources, parallel VTP on L0 ({len(V0):,}) ===", flush=True)
cur = np.asarray(mgl.farthest_point_sample(src_pos, N_CURRENT, seed=0), np.int64)
cur_l0 = src_l0[cur]
ply0 = str(ROOT / man["levels"][0]["dir"] / "mesh.ply")
t0 = time.time()
with ProcessPoolExecutor(max_workers=min(N_CURRENT, 16), initializer=_winit, initargs=(ply0,)) as ex:
    rows = list(ex.map(_vtp_one, [int(s) for s in cur_l0]))
D0 = np.stack(rows)
report["geodesic_vtp_s"] = round(time.time() - t0, 1)
print(f"  VTP {report['geodesic_vtp_s']}s for {N_CURRENT} src ({report['geodesic_vtp_s']/N_CURRENT:.1f}s/src wall)", flush=True)

pool_of = {int(s): p for p, s in enumerate(src_l0)}
cur_pool = np.array([pool_of[int(s)] for s in cur_l0], np.int64)
grows = []
for lv in levels:
    if lv["level"] == 0:
        dvert = D0; sloc = lv["sl"][cur_pool]
    else:
        fv, bw = mgl.level_bary_map(lv["V"], V0, F0, None, verbose=False)
        dvert = mgl.barycentric_transfer(D0, fv, bw); dvert[:, lv["sl"]] = D0[:, src_l0]; sloc = lv["sl"][cur_pool]
    fin = np.isfinite(dvert); self_d = float(np.abs(dvert[np.arange(N_CURRENT), sloc]).max())
    g = {"level": lv["level"], "self0": self_d, "nonneg": bool((dvert[fin] >= -1e-4).all()),
         "frac_inf": float((~fin).mean() * 100)}
    grows.append(g)
    print(f"  L{g['level']}: self0={g['self0']:.1e} nonneg={g['nonneg']} inf={g['frac_inf']:.2f}%", flush=True)
report["geodesic"] = grows
report["geodesic_ok"] = all(g["self0"] < 1e-4 and g["nonneg"] and g["frac_inf"] == 0 for g in grows)

Path(f"GenerateData/tosca_mesh/_pipe_{SHAPE}.json").write_text(json.dumps(report, indent=2))
print(f"\nSUMMARY {SHAPE}: build {report['build_s']}s L0={report['L0_verts']:,} "
      f"sources_exact_all={report['sources_exact_all']} VTP {report['geodesic_vtp_s']}s "
      f"geodesic_ok={report['geodesic_ok']}")
print("DONE")
