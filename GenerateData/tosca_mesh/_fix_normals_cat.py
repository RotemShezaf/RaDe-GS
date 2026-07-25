"""By-hand normal fix for already-built CAT meshes: recompute per-vertex normals
with the fixed (geometric) `cotangent_vertex_normals`, then re-write each level's
mesh.ply (normals embedded) + normals.npz. GEOMETRY (V,F) is untouched.
"""
import sys
import glob
import numpy as np
import trimesh
from pathlib import Path
from GenerateData.tosca_mesh import mesh_levels_lib as mll

pat = sys.argv[1] if len(sys.argv) > 1 else "cat*"
dirs = sorted(glob.glob(f"TrainData/TOSCA/mesh_multilevel/{pat}/"))
print(f"fixing normals for {len(dirs)} shape dirs matching '{pat}'", flush=True)
for sd in dirs:
    sd = Path(sd)
    lvls = sorted(sd.glob("level_*_v*"))
    if not lvls:
        continue
    worst_adj = 0.0
    for ld in lvls:
        m = trimesh.load(str(ld / "mesh.ply"), process=False)
        V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
        N = mll.cotangent_vertex_normals(V, F)                  # fixed = geometric
        mll.save_mesh(ld / "mesh.ply", V, F, normals=N)         # re-write ply (with nx,ny,nz)
        np.savez_compressed(ld / "normals.npz", normals=np.asarray(N, np.float32))
        # spike check: adjacent-vertex normal angle
        e = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
        a = np.degrees(np.arccos(np.clip((N[e[:, 0]] * N[e[:, 1]]).astype(np.float64).sum(1), -1, 1)))
        worst_adj = max(worst_adj, float((a > 90).mean() * 100))
    print(f"  {sd.name}: {len(lvls)} levels re-normaled  (worst level: {worst_adj:.2f}% adj-normals>90deg)", flush=True)
print("DONE")
