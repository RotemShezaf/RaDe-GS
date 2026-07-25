"""Diagnose the Inf vertices in the L0 geodesic GT: are they isolated/disconnected
(no exact method can reach -> MMP won't help) or reachable-but-VTP-failed (MMP/gdist
can fix)? Reports, for L0 verts that are Inf for ALL sources: vertex degree (# incident
faces), and whether they belong to the mesh's main connected component.
Usage: python -m GenerateData.tosca_mesh._diag_inf_verts <shape>
"""
import sys, glob
import numpy as np, trimesh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

SHAPE = sys.argv[1]
base = f"/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/mesh_multilevel/{SHAPE}"
l0g = sorted(glob.glob(f"{base}/level_0*/"))[0]
m0 = trimesh.load(f"{l0g}/mesh.ply", process=False)
V0 = np.asarray(m0.vertices, np.float64); F0 = np.asarray(m0.faces, np.int64)
D = np.asarray(np.load(f"{l0g}/gt_geodesic.npz")["dvert"], np.float64)   # (S, V0)
inf_all = np.isinf(D).all(0)            # Inf for ALL sources
inf_any = np.isinf(D).any(0)
n_inf = int(inf_all.sum())
# vertex degree (# incident faces)
deg = np.bincount(F0.ravel(), minlength=len(V0))
# connected components (vertex graph from faces)
E = np.concatenate([F0[:, [0, 1]], F0[:, [1, 2]], F0[:, [2, 0]]])
G = csr_matrix((np.ones(len(E) * 2), (np.concatenate([E[:, 0], E[:, 1]]),
              np.concatenate([E[:, 1], E[:, 0]]))), shape=(len(V0), len(V0)))
nc, lab = connected_components(G, directed=False)
sizes = np.bincount(lab); main = int(np.argmax(sizes))
inf_idx = np.where(inf_all)[0]
print(f"### {SHAPE}  L0 {len(V0):,}v  components={nc} (main={100*sizes[main]/len(V0):.4f}%)")
print(f"  Inf-for-ALL-sources verts: {n_inf}   (Inf-for-any: {int(inf_any.sum())})")
if n_inf:
    d_inf = deg[inf_idx]
    print(f"  degree (incident faces) of Inf verts: 0->{int((d_inf==0).sum())}  "
          f"1-2->{int(((d_inf>=1)&(d_inf<=2)).sum())}  >=3->{int((d_inf>=3).sum())}")
    in_main = lab[inf_idx] == main
    print(f"  Inf verts IN main component: {int(in_main.sum())}/{n_inf}  "
          f"(in small components: {int((~in_main).sum())})")
    # the ones that are degree>=1 AND in main component = candidates MMP could fix
    fixable = (d_inf >= 1) & in_main
    print(f"  => MMP-fixable candidates (deg>=1 & in main comp): {int(fixable.sum())}")
    print(f"  => isolated/degenerate (deg==0 or off-main): {int((~fixable).sum())}")
    # sample sizes of components hosting off-main inf verts
    offc = lab[inf_idx][~in_main]
    if len(offc):
        import collections
        cc = collections.Counter(offc.tolist())
        print(f"  off-main host component sizes: {sorted(set(sizes[c] for c in cc), )[:10]}")
