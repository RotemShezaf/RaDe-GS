import glob, numpy as np, trimesh
from GenerateData.tosca_mesh.mesh_validation import load_saved_levels

def edge_stats(F):
    F=np.asarray(F,np.int64)
    e=np.sort(np.vstack([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1)
    uniq,counts=np.unique(e,axis=0,return_counts=True)
    return dict(faces=len(F), edges=len(uniq),
                boundary=int((counts==1).sum()),
                manifold=int((counts==2).sum()),
                nonmanifold=int((counts>2).sum()))

bf=sorted(glob.glob("TrainData/TOSCA/processed/cat0/*subdivide_butterfly_3*.ply"))[0]
print("butterfly_3:", bf.split("/")[-1])
m=trimesh.load(bf, process=False)
print("  ", edge_stats(np.asarray(m.faces)), "watertight=", m.is_watertight)

lv0=load_saved_levels("TrainData/TOSCA/mesh_multilevel/cat0")[0]
print("cat0 L0 (remeshed):")
print("  ", edge_stats(lv0["F"]))
