"""One-off diagnostic: component sizes + nesting + geodesic transfer for cat0."""
import numpy as np
import trimesh
from GenerateData.tosca_mesh.mesh_validation import load_saved_levels, check_nesting
from GenerateData.tosca_mesh import mesh_geodesic_lib as mgl

root = "TrainData/TOSCA/mesh_multilevel/cat0"
levels = load_saved_levels(root)
V0 = levels[0]["V"]

print("=== (1) COMPONENT SIZES per level (why >1 component?) ===")
for lv in levels:
    m = trimesh.Trimesh(lv["V"], lv["F"], process=False)
    comps = m.split(only_watertight=False)
    sizes = sorted([len(c.vertices) for c in comps], reverse=True)
    lvl = lv["level"]
    frac = (sizes[0] / len(lv["V"])) if sizes else 0.0
    print("L%d: V=%9d comps=%2d largest=%9d largest_frac=%.6f other_sizes=%s" % (
        lvl, len(lv["V"]), len(sizes), sizes[0], frac, sizes[1:8]))

print("\n=== (2) NESTING: each level's vertices contained in the level above ===")
nest = check_nesting(levels)
print("nesting_ok =", nest["ok"])
for r in nest["levels"]:
    print("L%d: contained_in_above=%s unique=%s in_range=%s pos_max_err=%.2e" % (
        r["level"], r["contained_in_above"], r["unique"], r["in_range"], r["pos_max_err"]))
for lv in levels:
    ok = np.array_equal(lv["V"], V0[lv["to_level0"]])
    print("L%d: V_Lk == V_L0[to_level0] -> %s" % (lv["level"], ok))

print("\n=== (3) GEODESIC TRANSFER to lower resolutions (saved VTP D0) ===")
gc = np.load("%s/geodesic_check/vtp.npz" % root)
D0 = gc["D0"].astype(np.float64)
src0 = gc["source_level0_indices"]
records = mgl.build_level_geodesic(levels, D0, src0, V0[src0])
for rec, lv in zip(records, levels):
    to0 = lv["to_level0"]
    dv = rec["dvert"]
    sl = rec["source_vertex_indices"]
    trans_ok = bool(np.allclose(dv[0], D0[0, to0].astype(np.float32)))
    src_l0_ok = bool(lv["to_level0"][sl[0]] == src0[0])
    self0 = float(dv[0, sl[0]])
    fin = np.isfinite(dv)
    print("L%d: translation_exact=%s source_maps_to_L0=%s self_dist=%.2e min=%.3f max=%.3f frac_inf=%.2e" % (
        lv["level"], trans_ok, src_l0_ok, self0, dv[fin].min(), dv[fin].max(), (~fin).mean()))
