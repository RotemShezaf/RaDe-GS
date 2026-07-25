"""cat0 butterfly pipeline + validation (build -> validate meshes -> parallel
16-source geodesic -> validate geodesic -> report JSON).

Builds cat0 with the corrected config (bary_lo=0.2 sources, high_steps=3 + drop
446k so L0=1.78M, low family for coarse levels), validates the SAVED meshes
(sources pinned byte-exact, cross-level surface similarity, mesh quality), then
runs VTP for 16 FPS sources in PARALLEL on L0 and validates the barycentric
transfer + exact pinned-source override.
"""
import json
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

ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")
N_CURRENT = 16
report = {}

# ---- worker for parallel VTP (loads L0 once per process) ----
_W = {}
def _winit(ply):
    m = trimesh.load(ply, process=False)
    _W["V"] = np.asarray(m.vertices, np.float64)
    _W["F"] = np.asarray(m.faces, np.int64)
def _vtp_one(src):
    from distance.dist import exact_geodesic_via_vtp_vertex_distance
    D = exact_geodesic_via_vtp_vertex_distance(_W["V"], _W["F"], np.array([int(src)], np.int64), True)
    return np.asarray(D, np.float64)[0]


def dihedral_mean(V, F):
    m = trimesh.Trimesh(V, F, process=False); fa = m.face_adjacency
    if len(fa) == 0:
        return 0.0
    n = m.face_normals
    return float(np.degrees(np.arccos(np.clip((n[fa[:, 0]] * n[fa[:, 1]]).sum(1), -1, 1))).mean())


# === 1. BUILD ===
t0 = time.time()
mll.process_shape("cat0", "TrainData/TOSCA", "TrainData/TOSCA/mesh_multilevel",
                  builder="butterfly", omega=0.4, high_steps=3, high_skip=(2,),
                  low_steps=1, num_sources=64, source_seed=0, overwrite=True, verbose=True)
report["build_s"] = round(time.time() - t0, 1)

man = json.loads((ROOT / "manifest.json").read_text())
sz = np.load(ROOT / "sources.npz")
src_pos = sz["source_positions"]; src_l0 = sz["source_l0_indices"].astype(np.int64)
levels = []
for r in man["levels"]:
    ld = ROOT / r["dir"]
    m = trimesh.load(str(ld / "mesh.ply"), process=False)
    sl = np.load(ld / "source_map.npz")["source_local"].astype(np.int64)
    levels.append({**r, "V": np.asarray(m.vertices, np.float64),
                   "F": np.asarray(m.faces, np.int64), "sl": sl})
V0, F0 = levels[0]["V"], levels[0]["F"]
diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
report["bbox_diag"] = round(diag, 2)
report["L0_verts"] = int(len(V0))

# === 2. VALIDATE MESHES ===
print("\n=== MESH VALIDATION ===", flush=True)
mrows = []
for lv in levels:
    V, F, sl = lv["V"], lv["F"], lv["sl"]
    ang = np.degrees(trimesh.Trimesh(V, F, process=False).face_angles).min(1)
    src_err = float(np.abs(V[sl] - src_pos).max())
    # surface similarity: distance of this level's verts to the L0 (finest) surface
    if lv["level"] == 0:
        surf_max = surf_mean = 0.0
    else:
        _, _, _ = (None, None, None)
        fv, bw, dist = find_closest_mesh_faces_barycentric_cgal(V, V0, F0, return_distances=True)
        d = np.asarray(dist, np.float64)
        surf_max = float(d.max() / diag * 100); surf_mean = float(d.mean() / diag * 100)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    row = {"level": lv["level"], "family": lv["family"], "verts": int(len(V)),
           "min_angle": float(ang.min()), "frac_below_10deg": float((ang < 10).mean() * 100),
           "dihedral_mean": dihedral_mean(V, F),
           "src_pinned_err": src_err, "src_pinned_exact": bool(src_err < 1e-6),
           "surf_to_L0_max_pct": surf_max, "surf_to_L0_mean_pct": surf_mean,
           "nonmanifold": int((c > 2).sum())}
    mrows.append(row)
    print(f"  L{row['level']} {row['family']:>4} V={row['verts']:>9,} min_ang={row['min_angle']:6.2f} "
          f"<10deg={row['frac_below_10deg']:5.2f}% dih={row['dihedral_mean']:5.2f} "
          f"srcPin={row['src_pinned_err']:.1e} surfL0(max/mean)={surf_max:.3f}/{surf_mean:.3f}% "
          f"nonmanf={row['nonmanifold']}", flush=True)
report["mesh"] = mrows
report["mesh_sources_pinned_all"] = all(r["src_pinned_exact"] for r in mrows)
report["mesh_surf_sim_max_pct"] = max(r["surf_to_L0_max_pct"] for r in mrows)

# === 3. GEODESIC (16 sources, PARALLEL VTP on L0) ===
print(f"\n=== GEODESIC: {N_CURRENT} sources, parallel VTP on L0 ({len(V0):,}) ===", flush=True)
cur = np.asarray(mgl.farthest_point_sample(src_pos, N_CURRENT, seed=0), np.int64)  # subselect 16/64
cur_l0 = src_l0[cur]
ply0 = str(ROOT / man["levels"][0]["dir"] / "mesh.ply")
t0 = time.time()
with ProcessPoolExecutor(max_workers=min(16, N_CURRENT), initializer=_winit, initargs=(ply0,)) as ex:
    rows = list(ex.map(_vtp_one, [int(s) for s in cur_l0]))
D0 = np.stack(rows)            # (16, V0)
report["geodesic_vtp_s"] = round(time.time() - t0, 1)
print(f"  parallel VTP done in {report['geodesic_vtp_s']}s for {N_CURRENT} sources "
      f"({report['geodesic_vtp_s']/N_CURRENT:.1f}s/src wall)", flush=True)

# === 4. VALIDATE GEODESIC (transfer to each level + checks) ===
print("\n=== GEODESIC VALIDATION (barycentric transfer + pinned override) ===", flush=True)
pool_of = {int(s): p for p, s in enumerate(src_l0)}
cur_pool = np.array([pool_of[int(s)] for s in cur_l0], np.int64)
grows = []
for lv in levels:
    if lv["level"] == 0:
        dvert = D0.astype(np.float32); src_local_cur = lv["sl"][cur_pool]
    else:
        fv, bw = mgl.level_bary_map(lv["V"], V0, F0, None, verbose=False)
        dvert = mgl.barycentric_transfer(D0, fv, bw)
        sl = lv["sl"]
        dvert[:, sl] = D0[:, src_l0]          # exact override at pinned sources
        dvert = dvert.astype(np.float32); src_local_cur = sl[cur_pool]
    fin = np.isfinite(dvert)
    self_d = dvert[np.arange(N_CURRENT), src_local_cur]
    eucl = np.linalg.norm(lv["V"][None] - lv["V"][src_local_cur][:, None], axis=2)
    slack = (dvert - eucl)[fin]
    g = {"level": lv["level"], "family": lv["family"], "verts": int(len(lv["V"])),
         "frac_inf": float((~fin).mean() * 100),
         "self_dist_max": float(np.abs(self_d).max()),
         "nonneg_ok": bool((dvert[fin] >= -1e-4).all()),
         "euclid_lb_min_slack": float(slack.min()),
         "dmax": float(np.nanmax(np.where(fin, dvert, np.nan)))}
    g["ok"] = bool(g["self_dist_max"] < 1e-4 and g["nonneg_ok"] and g["euclid_lb_min_slack"] > -1e-2)
    grows.append(g)
    print(f"  L{g['level']} {g['family']:>4}: self0={g['self_dist_max']:.1e} nonneg={g['nonneg_ok']} "
          f"eLB_slack={g['euclid_lb_min_slack']:+.4f} inf={g['frac_inf']:.2f}% dmax={g['dmax']:.2f} ok={g['ok']}",
          flush=True)
report["geodesic"] = grows
report["geodesic_all_ok"] = all(g["ok"] for g in grows)

(Path("GenerateData/tosca_mesh/_cat0_pipeline_report.json")).write_text(json.dumps(report, indent=2))
print("\n=== SUMMARY ===")
print(f"build {report['build_s']}s | sources_pinned_all={report['mesh_sources_pinned_all']} | "
      f"surf_sim_max={report['mesh_surf_sim_max_pct']:.3f}%bbox | "
      f"geodesic VTP {report['geodesic_vtp_s']}s | geodesic_all_ok={report['geodesic_all_ok']}")
print("report -> GenerateData/tosca_mesh/_cat0_pipeline_report.json")
print("DONE")
