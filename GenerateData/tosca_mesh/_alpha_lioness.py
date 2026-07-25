import numpy as np
from GenerateData.tosca_mesh import mesh_levels_lib as mll
from GenerateData.tosca_mesh._alpha_blend_sweep import alpha_wrap_once, haus
for shape in ["lioness2","lioness15"]:
    ms=mll.list_shape_meshes(shape,"TrainData/TOSCA"); rl=[m for m in ms if m["kind"]=="raw_low"]
    V,F=mll.load_mesh(min(rl,key=lambda m:m["n_verts"])["path"])
    print(f"\n=== {shape}: V={len(V):,} comps={mll.count_face_components(V,F)} frac={mll.largest_component_fraction(V,F):.3f} ===",flush=True)
    print(f"{'alpha_div':>9} {'wrapV':>8} {'comps':>6} {'orig->wrap max/mean%':>22} {'wrap->orig max/mean%':>22}")
    for ad in (80,60,50,40,30,22,16,12):
        try:
            Vo,Fo,diag=alpha_wrap_once(V,F,ad); nc=mll.count_face_components(Vo,Fo)
            dow=haus(Vo,Fo,V); dwo=haus(V,F,Vo)
            print(f"{ad:>9} {len(Vo):>8,} {nc:>6} {dow.max()/diag*100:>10.3f}/{dow.mean()/diag*100:<10.4f} {dwo.max()/diag*100:>10.3f}/{dwo.mean()/diag*100:<10.4f}",flush=True)
        except Exception as e: print(f"{ad:>9}  ERR {type(e).__name__}",flush=True)
print("DONE")
