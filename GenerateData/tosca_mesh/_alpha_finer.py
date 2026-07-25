import numpy as np
from GenerateData.tosca_mesh import mesh_levels_lib as mll
from GenerateData.tosca_mesh._alpha_blend_sweep import alpha_wrap_once, haus
for shape in ["lioness2","gorilla7","gorilla2"]:
    ms=mll.list_shape_meshes(shape,"TrainData/TOSCA"); rl=[m for m in ms if m["kind"]=="raw_low"]
    V,F=mll.load_mesh(min(rl,key=lambda m:m["n_verts"])["path"])
    print(f"\n=== {shape}: V={len(V):,} comps={mll.count_face_components(V,F)} ===",flush=True)
    for ad in (150,120,100,80):
        Vo,Fo,diag=alpha_wrap_once(V,F,ad); nc=mll.count_face_components(Vo,Fo)
        dow=haus(Vo,Fo,V)
        print(f"  alpha_div={ad:>4} wrapV={len(Vo):>7,} comps={nc} orig->wrap max={dow.max()/diag*100:.3f}% mean={dow.mean()/diag*100:.4f}%",flush=True)
print("DONE")
