"""Fix per-source VTP-Inf by recomputing the corrupted sources with gdist (exact MMP) and
OVERRIDING their full rows. For each shape:
  1. find corrupted sources on L0 (rows with any Inf), snapshot their pre-fix L0 rows.
  2. recompute those sources with gdist on L0 -> override D0[corrupt] (full row).
  3. re-transfer the fixed rows to every non-L0 level via that level's bary_map, re-pin
     source self-distance to 0, and save.
Reports Inf before/after. Self-verifying: prints residual Inf (if gdist also can't reach a
vertex it stays Inf). Usage: python -m GenerateData.tosca_mesh._fix_inf_gdist <shape>
"""
import sys, glob, json, os
import numpy as np, trimesh
from GenerateData.tosca_mesh.mesh_geodesic_lib import compute_geodesic

SHAPE = sys.argv[1]
base = f"/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/mesh_multilevel/{SHAPE}"
l0dir = sorted(glob.glob(f"{base}/level_0*/"))[0].rstrip("/")
m0 = trimesh.load(f"{l0dir}/mesh.ply", process=False)
V0 = np.asarray(m0.vertices, np.float64); F0 = np.asarray(m0.faces, np.int64)

zl0 = dict(np.load(f"{l0dir}/gt_geodesic.npz"))
D0 = np.asarray(zl0["dvert"], np.float64)                       # (S, V0)
src_l0 = np.asarray(zl0["source_level0_indices"], np.int64)     # (S,) L0 vertex idx
corrupt = np.where(np.isinf(D0).any(1))[0]
print(f"### {SHAPE}  L0={len(V0):,}v  S={len(src_l0)}  corrupted sources: {corrupt.tolist()}", flush=True)
if len(corrupt) == 0:
    print("  nothing to fix."); raise SystemExit

# 1. snapshot pre-fix corrupted L0 rows (reversible)
np.savez_compressed(f"{l0dir}/gt_geodesic.vtp_corrupt_backup.npz",
                    corrupt_src=corrupt, dvert_corrupt=D0[corrupt].astype(np.float32),
                    source_level0_indices=src_l0[corrupt])

# 2. recompute corrupted sources with gdist (exact MMP), override full rows
Dg = compute_geodesic(V0, F0, src_l0[corrupt], method="gdist", verbose=True)  # (C, V0)
inf_before = int(np.isinf(D0[corrupt]).sum())
inf_after = int(np.isinf(Dg).sum())
print(f"  L0 corrupt-row Inf: before={inf_before}  after(gdist)={inf_after}  "
      f"fixed={inf_before - inf_after}", flush=True)
D0[corrupt] = Dg
# pin source self-distance exact 0 on L0
sv0 = np.asarray(zl0["source_vertex_indices"], np.int64)
for k, s in enumerate(corrupt):
    D0[s, sv0[s]] = 0.0
zl0["dvert"] = D0.astype(np.float32)
np.savez_compressed(f"{l0dir}/gt_geodesic.npz", **zl0)

# 3. re-transfer fixed rows to every non-L0 level via bary_map
report = {"shape": SHAPE, "corrupt_src": corrupt.tolist(),
          "L0_inf_before": inf_before, "L0_inf_after": inf_after, "levels": []}
for gt in sorted(glob.glob(f"{base}/level_*/gt_geodesic.npz")):
    ld = os.path.dirname(gt)
    if "level_0" in os.path.basename(ld):
        report["levels"].append({"level": os.path.basename(ld), "L0": True})
        continue
    bm = f"{ld}/bary_map.npz"
    if not os.path.exists(bm):
        print(f"  WARN no bary_map for {ld}; skipping"); continue
    b = np.load(bm); fv = np.asarray(b["face_vertices"], np.int64); bw = np.asarray(b["bary_weights"], np.float64)
    zl = dict(np.load(gt)); dv = np.asarray(zl["dvert"], np.float64)
    inf_b = int(np.isinf(dv[corrupt]).sum())
    # transfer: dv[s,v] = sum_k bw[v,k] * D0[s, fv[v,k]]
    newrows = (D0[corrupt][:, fv] * bw[None]).sum(-1)          # (C, V_level)
    dv[corrupt] = newrows
    svl = np.asarray(zl["source_vertex_indices"], np.int64)
    for k, s in enumerate(corrupt):
        dv[s, svl[s]] = 0.0                                    # exact source pin
    inf_a = int(np.isinf(dv[corrupt]).sum())
    zl["dvert"] = dv.astype(np.float32)
    np.savez_compressed(gt, **zl)
    report["levels"].append({"level": os.path.basename(ld), "inf_before": inf_b, "inf_after": inf_a})
    print(f"  {os.path.basename(ld):20s} corrupt-row Inf {inf_b}->{inf_a}", flush=True)
json.dump(report, open(f"{base}/inf_fix_gdist.json", "w"), indent=2)
status = "FIXED" if inf_after == 0 else f"RESIDUAL_INF={inf_after}"
print(f"[{status}] {SHAPE}", flush=True)
