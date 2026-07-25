"""Triangle-inequality + source-source symmetry check on the multi-source geodesic GT
(L0). For the 32 sources: D_ss[i,j] = dist(src_i -> src_j) read from VTP run i.
  - symmetry: |D_ss[i,j]-D_ss[j,i]| must be ~0 (exact geodesic is symmetric). Large
    asymmetry => the VTP run of source i or j is CORRUPTED (this is NOT a self-contact
    artifact; source-source distance is a single well-defined geodesic).
  - reverse triangle inequality: |d(i,v)-d(j,v)| <= D_ss[i,j] for sampled (i,j,v).
Identifies corrupted source indices. Writes triangle_ineq.json in the shape dir.
Usage: python -m GenerateData.tosca_mesh._diag_triangle_ineq <shape> [n_triples=1000000]
"""
import sys, glob, json
import numpy as np, trimesh

SHAPE = sys.argv[1]
NTRI = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
base = f"/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/mesh_multilevel/{SHAPE}"
l0g = sorted(glob.glob(f"{base}/level_0*/"))[0]
m0 = trimesh.load(f"{l0g}/mesh.ply", process=False)
V0 = np.asarray(m0.vertices, np.float64)
diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
z = np.load(f"{l0g}/gt_geodesic.npz")
D = np.asarray(z["dvert"], np.float64)                 # (S, V0)
sidx = np.asarray(z["source_vertex_indices"], np.int64).ravel()  # (S,) local L0 idx
S, V = D.shape
finite = np.isfinite(D)
# source-source matrix (mask inf)
Dss = D[:, sidx]                                        # (S,S): Dss[i,j]=dist src_i->src_j
asym = np.abs(Dss - Dss.T)
np.fill_diagonal(asym, 0.0)
asym_ok = np.isfinite(asym)
tol = 1e-3 * diag
asym_max = float(np.nanmax(np.where(asym_ok, asym, 0.0)))
asym_pairs = int((np.where(asym_ok, asym, 0.0) > tol).sum() // 2)
# per-source corruption score = max asymmetry of that source's row
row_asym = np.nanmax(np.where(asym_ok, asym, np.nan), axis=1)
corrupt = [int(i) for i in np.where(row_asym > tol)[0]]
# reverse triangle inequality sampling on finite entries
rng_i = np.arange(NTRI) % S
rng_j = (np.arange(NTRI) * 7 + 3) % S
rng_v = (np.arange(NTRI) * 1315423911 + 12345) % V
ii, jj, vv = rng_i, rng_j, rng_v
m = (ii != jj) & finite[ii, vv] & finite[jj, vv] & np.isfinite(Dss[ii, jj])
lhs = np.abs(D[ii[m], vv[m]] - D[jj[m], vv[m]])
rhs = Dss[ii[m], jj[m]]
viol = lhs - rhs
nv = int((viol > tol).sum())
out = {"shape": SHAPE, "n_sources": S, "bbox_diag": diag,
       "src_src_symmetry": {"max_asym_abs": asym_max, "max_asym_pct_bbox": 100 * asym_max / diag,
                            "n_pairs_asym_gt_1e-3bbox": asym_pairs,
                            "corrupted_source_indices": corrupt,
                            "self_dist_max": float(np.nanmax(np.abs(np.diag(Dss))))},
       "reverse_triangle": {"n_sampled": int(m.sum()), "n_viol_gt_1e-3bbox": nv,
                            "max_viol_abs": float(viol.max()) if len(viol) else 0.0,
                            "max_viol_pct_bbox": 100 * (float(viol.max()) if len(viol) else 0.0) / diag}}
json.dump(out, open(f"{base}/triangle_ineq.json", "w"), indent=2)
st = "FAIL" if (corrupt or nv > 0) else "PASS"
print(f"[{st}] {SHAPE:13s} S={S} asym_max={asym_max:.3f}({100*asym_max/diag:.3f}%bbox) "
      f"asym_pairs={asym_pairs} corrupt_src={corrupt} | tri_viol={nv} max={out['reverse_triangle']['max_viol_pct_bbox']:.3f}%bbox",
      flush=True)
