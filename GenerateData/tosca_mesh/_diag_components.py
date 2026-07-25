"""Test the multi-component hypothesis for the edge-Lipschitz anomalies. Reports the
connected-component structure of L0 and of the worst-ratio level mesh, and for the worst
violating edges whether the two endpoints sit in the same or different LEVEL-mesh
components (and the component sizes). Read-only.

Usage: python -m GenerateData.tosca_mesh._diag_components <shape> [n_edges=8]
"""
import sys, glob, json
import numpy as np, trimesh
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

SHAPE = sys.argv[1]
NE = int(sys.argv[2]) if len(sys.argv) > 2 else 8
base = f"/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/mesh_multilevel/{SHAPE}"


def comps(V, F):
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n = len(V)
    G = csr_matrix((np.ones(len(E) * 2),
                    (np.concatenate([E[:, 0], E[:, 1]]), np.concatenate([E[:, 1], E[:, 0]]))),
                   shape=(n, n))
    ncomp, lab = connected_components(G, directed=False)
    sizes = np.bincount(lab)
    return ncomp, lab, sizes


# L0
l0g = sorted(glob.glob(f"{base}/level_0*/"))[0]
m0 = trimesh.load(f"{l0g}/mesh.ply", process=False)
V0 = np.asarray(m0.vertices, np.float64); F0 = np.asarray(m0.faces, np.int64)
nc0, _, sz0 = comps(V0, F0)
top0 = np.sort(sz0)[::-1][:5]
print(f"### {SHAPE}")
print(f"L0 ({len(V0):,}v): components={nc0}  top sizes={top0.tolist()}  "
      f"largest={100*top0[0]/len(V0):.3f}% of verts")

# worst-ratio level
rep = json.load(open(f"{base}/geodesic_validation_report.json"))
lvl = max((l for l in rep["levels"] if "error" not in l), key=lambda l: l.get("lip_max_ratio", 1))["level"]
ld = f"{base}/{lvl}"
m = trimesh.load(f"{ld}/mesh.ply", process=False)
V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
nc, lab, sz = comps(V, F)
d = np.asarray(np.load(f"{ld}/gt_geodesic.npz")["dvert"], np.float64)[0]
print(f"{lvl} ({len(V):,}v): components={nc}  top sizes={np.sort(sz)[::-1][:5].tolist()}  "
      f"largest={100*sz.max()/len(V):.3f}%")
# n finite/inf per component
fin = np.isfinite(d)
print(f"  finite d: {fin.sum():,}  inf d: {(~fin).sum():,}")
for c in np.argsort(sz)[::-1][:5]:
    mask = lab == c
    print(f"    comp {c}: size={sz[c]:,} finite_frac={100*fin[mask].mean():.1f}% "
          f"d_range=[{np.nanmin(np.where(fin[mask], d[mask], np.nan)) if fin[mask].any() else float('nan'):.2f},"
          f"{np.nanmax(np.where(fin[mask], d[mask], np.nan)) if fin[mask].any() else float('nan'):.2f}]")

# worst edges: same or different component?
E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
Ef = E[fin[E[:, 0]] & fin[E[:, 1]]]
elen = np.linalg.norm(V[Ef[:, 0]] - V[Ef[:, 1]], axis=1)
dd = np.abs(d[Ef[:, 0]] - d[Ef[:, 1]])
worst = np.argsort(-(dd / np.clip(elen, 1e-20, None)))[:NE]
print(f"  worst {NE} edges (elen, |dd|, compA/compB, sizeA/sizeB):")
n_cross = 0
for i in worst:
    a, b = int(Ef[i, 0]), int(Ef[i, 1])
    ca, cb = lab[a], lab[b]
    cross = ca != cb
    n_cross += cross
    print(f"    elen={elen[i]:.2e} |dd|={dd[i]:.3f}  comp {ca}/{cb}  size {sz[ca]:,}/{sz[cb]:,}  {'CROSS-COMP' if cross else 'same-comp'}")
print(f"  => {n_cross}/{NE} worst edges cross components")
