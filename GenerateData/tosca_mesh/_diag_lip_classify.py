"""Decisive check: are the edge-Lipschitz 'violations' benign thin-gap geometry or real
wrong-transfer bugs? For a shape's worst violating level edges (a,b), compute the ACTUAL
geodesic distance on L0 between a's and b's L0 positions (Dijkstra on the L0 edge graph)
and compare to |d(a)-d(b)|. If |Δd| <= d_geo_L0(a,b) (within slack), the GT is CORRECT
(the points are genuinely geodesically far on L0); the short mesh edge just bridges a thin
gap. If |Δd| >> d_geo_L0(a,b), it's a real transfer error. Read-only.

Usage: python -m GenerateData.tosca_mesh._diag_lip_classify <shape> [n_edges=8]
"""
import sys, glob, json
import numpy as np, trimesh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

SHAPE = sys.argv[1]
NE = int(sys.argv[2]) if len(sys.argv) > 2 else 8
base = f"/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/mesh_multilevel/{SHAPE}"

# L0
l0g = sorted(glob.glob(f"{base}/level_0*/"))[0]
m0 = trimesh.load(f"{l0g}/mesh.ply", process=False)
V0 = np.asarray(m0.vertices, np.float64); F0 = np.asarray(m0.faces, np.int64)
diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
kdt0 = cKDTree(V0)
# L0 weighted edge graph (edge length)
E0 = np.unique(np.sort(np.concatenate([F0[:, [0, 1]], F0[:, [1, 2]], F0[:, [2, 0]]]), axis=1), axis=0)
w0 = np.linalg.norm(V0[E0[:, 0]] - V0[E0[:, 1]], axis=1)
n0 = len(V0)
G = csr_matrix((np.concatenate([w0, w0]),
               (np.concatenate([E0[:, 0], E0[:, 1]]), np.concatenate([E0[:, 1], E0[:, 0]]))),
              shape=(n0, n0))

# pick the level with the worst ratio from the report
rep = json.load(open(f"{base}/geodesic_validation_report.json"))
lvl = max((l for l in rep["levels"] if "error" not in l), key=lambda l: l.get("lip_max_ratio", 1))
ld = f"{base}/{lvl['level']}"
m = trimesh.load(f"{ld}/mesh.ply", process=False)
V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
z = np.load(f"{ld}/gt_geodesic.npz"); d = np.asarray(z["dvert"], np.float64)[0]
E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
fin = np.isfinite(d); E = E[fin[E[:, 0]] & fin[E[:, 1]]]
elen = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
dd = np.abs(d[E[:, 0]] - d[E[:, 1]])
ratio = dd / np.clip(elen, 1e-20, None)
worst = np.argsort(-ratio)[:NE]

# closest L0 vertices of the endpoints
ab = np.unique(E[worst].ravel())
l0idx = {int(v): int(kdt0.query(V[v])[1]) for v in ab}
sources = sorted(set(l0idx[int(E[i, 0])] for i in worst))
dmat = dijkstra(G, directed=False, indices=sources)   # (len(sources), n0)
srow = {s: r for s, r in zip(sources, range(len(sources)))}

print(f"### {SHAPE}  {lvl['level']}  bbox={diag:.3f}  (worst {NE} edge-Lipschitz edges)")
print(f"{'elen':>9}{'|dd|':>10}{'ratio':>8} | {'d_geo_L0(a,b)':>13} | {'|dd|/d_geoL0':>12}  verdict")
n_benign = n_real = 0
for i in worst:
    a, b = int(E[i, 0]), int(E[i, 1])
    la, lb = l0idx[a], l0idx[b]
    dgeo = float(dmat[srow[la], lb])
    rr = dd[i] / max(dgeo, 1e-9)
    verdict = "BENIGN (|dd|<=d_geoL0)" if dd[i] <= dgeo * 1.05 + 1e-6 else "** REAL (|dd|>d_geoL0) **"
    if dd[i] <= dgeo * 1.05 + 1e-6: n_benign += 1
    else: n_real += 1
    print(f"{elen[i]:>9.3e}{dd[i]:>10.3f}{ratio[i]:>8.0f} | {dgeo:>13.3f} | {rr:>12.3f}  {verdict}")
print(f"\nverdict: {n_benign} benign (|dd| <= L0 geodesic), {n_real} real-error of {NE} worst edges")
