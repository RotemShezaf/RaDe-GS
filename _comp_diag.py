import numpy as np, trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from GenerateData.tosca_mesh.mesh_validation import load_saved_levels

lv = load_saved_levels("TrainData/TOSCA/mesh_multilevel/cat0")[-1]  # L6
V, F = lv["V"], np.asarray(lv["F"], np.int64)
n = len(V)

# vertex-graph components (what my keep_largest used)
e = np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]])
A = coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n,n)).tocsr(); A=A+A.T
nv, vlab = connected_components(A, directed=False)
print("VERTEX-graph components:", nv)

# face-adjacency components (what trimesh.split / validation uses)
m = trimesh.Trimesh(V, F, process=False)
fc = m.split(only_watertight=False)
print("FACE-adjacency components:", len(fc), "sizes:", sorted([len(c.faces) for c in fc], reverse=True)[:8])

# duplicate faces? (same vertex triple)
sf = np.sort(F, axis=1)
uq, cnt = np.unique(sf, axis=0, return_counts=True)
print("duplicate-face groups:", int((cnt>1).sum()))

# Are the small face-components' vertices shared with the big one?
fa = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(F))
big = np.argmax(np.bincount(fa))
small_faces = np.where(fa != big)[0]
small_verts = np.unique(F[small_faces])
big_verts = np.unique(F[fa == big])
shared = np.intersect1d(small_verts, big_verts)
print("small-comp faces:", len(small_faces), "their verts:", len(small_verts),
      "shared-with-main:", len(shared), "/", len(small_verts))
# show a few small faces and whether their edges are non-manifold
ed = np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1)
euq, ecnt = np.unique(ed, axis=0, return_counts=True)
print("boundary edges:", int((ecnt==1).sum()), "nonmanifold edges:", int((ecnt>2).sum()))
