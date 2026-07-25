"""Sweep low-family butterfly omega for low->high L0 surface similarity +
smoothness/slivers (no Taubin). cat0 (high+low), low_steps=2 (3.4k->13.6k->54k).
Measures the finest low level (54k) vs the high L0 surface."""
import json
import numpy as np
import trimesh
from pathlib import Path
from GenerateData.tosca_mesh import mesh_levels_lib as mll
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal)

ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")
h = trimesh.load(str(ROOT / "level_0_v1783088" / "mesh.ply"), process=False)
Vh0 = np.asarray(h.vertices, np.float64); Fh0 = np.asarray(h.faces, np.int64)
diag = float(np.linalg.norm(Vh0.max(0) - Vh0.min(0)))
ms = mll.list_shape_meshes("cat0", "TrainData/TOSCA")
low = min([m for m in ms if m["kind"] == "raw_low"], key=lambda m: m["n_verts"])
lo = trimesh.load(str(low["path"]), process=False)
Vl = np.asarray(lo.vertices, np.float64); Fl = np.asarray(lo.faces, np.int64)
src_pos = np.load(ROOT / "sources.npz")["source_positions"]
Vl_e, Fl_e, src_lo = mll.embed_points_in_mesh(Vl, Fl, src_pos, verbose=False)


def haus(Vf):
    _, _, d = find_closest_mesh_faces_barycentric_cgal(Vf, Vh0, Fh0, return_distances=True)
    d = np.asarray(d, np.float64); return d.max() / diag * 100, d.mean() / diag * 100


def stats(V, F):
    ang = np.degrees(trimesh.Trimesh(V, F, process=False).face_angles).min(1)
    mm = trimesh.Trimesh(V, F, process=False); fa = mm.face_adjacency
    dih = float(np.degrees(np.arccos(np.clip((mm.face_normals[fa[:, 0]] *
                mm.face_normals[fa[:, 1]]).sum(1), -1, 1))).mean()) if len(fa) else 0.0
    return float(ang.min()), float((ang < 10).mean() * 100), dih


print(f"high L0 V={len(Vh0):,} low base V={len(Vl):,} bbox={diag:.1f}", flush=True)
print(f"\n{'omega':>6} | finest 54k: {'haus_max%':>9} {'haus_mean%':>10} {'min_ang':>7} {'<10deg%':>7} {'dihed':>6} {'srcErr':>8}")
rows = []
for om in (0.0, 0.2, 0.4, 0.6, 0.8):
    fam = mll._butterfly_family_pinned(Vl_e, Fl_e, 2, om, src_lo, src_pos)
    Vf, Ff = fam[-1]
    hmax, hmean = haus(Vf); mn, p10, dih = stats(Vf, Ff)
    se = float(np.abs(Vf[src_lo] - src_pos).max())
    rows.append(dict(omega=om, haus_max=hmax, haus_mean=hmean, min_angle=mn,
                     frac_below_10deg=p10, dihedral=dih, src_err=se))
    print(f"{om:>6.1f} |             {hmax:>9.3f} {hmean:>10.4f} {mn:>7.2f} {p10:>7.2f} {dih:>6.2f} {se:>8.1e}", flush=True)

best_sim = min(rows, key=lambda r: r["haus_mean"])
best_smooth = min(rows, key=lambda r: r["frac_below_10deg"])
print(f"\nbest similarity-to-high: omega={best_sim['omega']} haus_mean={best_sim['haus_mean']:.4f}%")
print(f"best smoothness (<10deg): omega={best_smooth['omega']} <10deg={best_smooth['frac_below_10deg']:.2f}% dih={best_smooth['dihedral']:.2f}")
Path("GenerateData/tosca_mesh/_low_omega_sweep.json").write_text(json.dumps(rows, indent=2))
print("DONE -> _low_omega_sweep.json")
