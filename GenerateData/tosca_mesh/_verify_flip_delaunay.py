"""Prove the edge-flip works AND that subset-QEM output is already Delaunay
(so flips are a no-op there). (a) sanity: a hand-built non-Delaunay quad must
flip. (b) count Delaunay-violating edges in a cat0 subset mesh."""
import numpy as np, trimesh
from pathlib import Path
from scipy.spatial import cKDTree
import openmesh as om
from GenerateData.tosca_mesh._test_edgeflip import (
    delaunay_edge_flip, _interior_edges, _angle_at, subset_decimate)

# (a) sanity: two triangles sharing the LONG diagonal of a thin quad -> must flip
# quad vertices (near-flat), the (0-1) diagonal is bad, (2-3) is good
V = np.array([[0,0,0],[4,0,0],[2,0.3,0],[2,-0.3,0]], float)
F = np.array([[0,1,2],[1,0,3]], np.int64)      # shared edge 0-1 (long)
a,b,c,d,f1,f2 = _interior_edges(F)
angsum = _angle_at(V[c],V[a],V[b]) + _angle_at(V[d],V[a],V[b])
print(f"(a) sanity quad: shared-edge apex-angle-sum={angsum[0]:.1f} deg "
      f"(>180 => non-Delaunay, should flip)")
Ff = delaunay_edge_flip(V, F, passes=3, verbose=False)
print(f"    faces before={F.tolist()}  after={Ff.tolist()}  "
      f"flipped={not np.array_equal(np.sort(F),np.sort(Ff))}")

# (b) Delaunay-violation count on a real cat0 subset mesh
ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")
ld = max(ROOT.glob("level_0_v*"), key=lambda p: p.stat().st_mtime)
m = trimesh.load(str(ld/"mesh.ply"), process=False)
V0 = np.asarray(m.vertices, np.float64); F0 = np.asarray(m.faces, np.int32)
src = np.load(ROOT/"sources.npz")["source_l0_indices"].astype(np.int64)
for target in (5000, 160032):
    Vo, Fo, _ = subset_decimate(V0, F0, target, src)
    a,b,c,d,f1,f2 = _interior_edges(Fo)
    angsum = _angle_at(Vo[c],Vo[a],Vo[b]) + _angle_at(Vo[d],Vo[a],Vo[b])
    viol = angsum > 180.0
    # how many of those, if flipped, would actually raise the pair's min angle?
    print(f"\n(b) subset {target}: interior_edges={len(a):,}  "
          f"Delaunay-violating (apex sum>180)={viol.sum():,} ({viol.mean()*100:.3f}%)")
    print(f"    max apex-angle-sum={angsum.max():.1f} deg")
print("\nDONE")
