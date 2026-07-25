"""Test whether gdist (exact MMP) fixes the per-source Inf that VTP left, and agrees with
VTP where both are finite. Loads L0 + the saved VTP D0, finds the 'corrupted' sources
(rows with any Inf), recomputes ONLY those sources with gdist, and reports inf-before/after
+ max abs distance diff on commonly-finite vertices. No data modified.
Usage: python -m GenerateData.tosca_mesh._test_gdist_fix <shape>
"""
import sys, glob
import numpy as np, trimesh
from GenerateData.tosca_mesh.mesh_geodesic_lib import compute_geodesic

SHAPE = sys.argv[1]
base = f"/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/mesh_multilevel/{SHAPE}"
l0g = sorted(glob.glob(f"{base}/level_0*/"))[0]
m0 = trimesh.load(f"{l0g}/mesh.ply", process=False)
V0 = np.asarray(m0.vertices, np.float64); F0 = np.asarray(m0.faces, np.int64)
diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
z = np.load(f"{l0g}/gt_geodesic.npz")
Dvtp = np.asarray(z["dvert"], np.float64)                     # (S, V0)
sl0 = np.asarray(z["source_level0_indices"], np.int64)        # (S,) L0 vertex idx of sources
corrupt = np.where(np.isinf(Dvtp).any(1))[0]
print(f"### {SHAPE}  L0 {len(V0):,}v  sources={len(sl0)}  corrupted(VTP-Inf) sources: {len(corrupt)} -> {corrupt.tolist()}")
if len(corrupt) == 0:
    print("  no corrupted sources."); raise SystemExit
Dg = compute_geodesic(V0, F0, sl0[corrupt], method="gdist", verbose=False)  # (len(corrupt), V0)
for k, s in enumerate(corrupt):
    v = Dvtp[s]; g = Dg[k]
    nin_v = int(np.isinf(v).sum()); nin_g = int(np.isinf(g).sum())
    both = np.isfinite(v) & np.isfinite(g)
    md = float(np.abs(v[both] - g[both]).max()) if both.any() else float("nan")
    # of the verts VTP marked Inf, how many gdist made finite?
    fixed = int((np.isinf(v) & np.isfinite(g)).sum())
    print(f"  src{int(s):>3} (L0v {int(sl0[s])}): vtp_inf={nin_v:>4} gdist_inf={nin_g:>4}  "
          f"fixed={fixed:>4}  max|vtp-gdist|@finite={md:.4e} ({100*md/diag:.4f}%bbox)")
print("VERDICT: gdist fixes VTP-Inf if gdist_inf=0 (or << vtp_inf) and max-diff is float-small.")
