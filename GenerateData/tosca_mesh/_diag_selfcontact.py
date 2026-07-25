"""Test the SELF-CONTACT hypothesis for the edge-Lipschitz anomalies: at the worst
violating level edge, take the high-d endpoint and look at all L0 vertices within a small
3D ball around it. If that tiny ball contains L0 points with very different geodesic
values D0 (two surface sheets co-located in 3D but geodesically far), the closest-point
barycentric transfer is ambiguous there -> adjacent level verts can grab different sheets.
Read-only.  Usage: python -m GenerateData.tosca_mesh._diag_selfcontact <shape> [n_edges=5]
"""
import sys, glob, json
import numpy as np, trimesh
from scipy.spatial import cKDTree

SHAPE = sys.argv[1]
NE = int(sys.argv[2]) if len(sys.argv) > 2 else 5
base = f"/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/mesh_multilevel/{SHAPE}"
l0g = sorted(glob.glob(f"{base}/level_0*/"))[0]
m0 = trimesh.load(f"{l0g}/mesh.ply", process=False)
V0 = np.asarray(m0.vertices, np.float64)
diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
D0 = np.asarray(np.load(f"{l0g}/gt_geodesic.npz")["dvert"], np.float64)[0]
kdt0 = cKDTree(V0)

rep = json.load(open(f"{base}/geodesic_validation_report.json"))
lvl = max((l for l in rep["levels"] if "error" not in l), key=lambda l: l.get("lip_max_ratio", 1))["level"]
ld = f"{base}/{lvl}"
m = trimesh.load(f"{ld}/mesh.ply", process=False)
V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
d = np.asarray(np.load(f"{ld}/gt_geodesic.npz")["dvert"], np.float64)[0]
E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
fin = np.isfinite(d); E = E[fin[E[:, 0]] & fin[E[:, 1]]]
elen = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
dd = np.abs(d[E[:, 0]] - d[E[:, 1]])
worst = np.argsort(-(dd / np.clip(elen, 1e-20, None)))[:NE]
print(f"### {SHAPE} {lvl}  bbox={diag:.3f}  (self-contact test on worst {NE} edges)")
print(f"{'elen':>9}{'|dd|':>9} | {'ball_r':>9}{'#L0_in_ball':>12}{'D0 min..max in ball':>22}{'D0 spread':>11}  verdict")
for i in worst:
    a, b = int(E[i, 0]), int(E[i, 1])
    hi = a if d[a] > d[b] else b                    # high-d endpoint
    r = max(3 * elen[i], 0.002 * diag)              # small 3D ball
    idx = kdt0.query_ball_point(V[hi], r)
    if not idx:
        print(f"{elen[i]:>9.2e}{dd[i]:>9.3f} | empty ball"); continue
    dv = D0[idx]; dv = dv[np.isfinite(dv)]
    spread = float(dv.max() - dv.min())
    verdict = "SELF-CONTACT (two sheets co-located)" if spread > 0.5 * dd[i] else "single sheet"
    print(f"{elen[i]:>9.2e}{dd[i]:>9.3f} | {r:>9.3f}{len(idx):>12}{dv.min():>11.2f}..{dv.max():<9.2f}{spread:>11.2f}  {verdict}")
