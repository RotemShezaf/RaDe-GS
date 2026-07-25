"""FMM local-patch repair of per-source Inf in the mesh-vertex geodesic GT, REUSING the
existing repair code (scripts/.../compute_fmm_sentinel_repair_v3.py). The whole repair
algorithm — 3-hop BFS patches, union-find merge of overlapping patches, unified sub-mesh,
timeout-protected warm-start FMM — is `v3.repair_one_source`; mesh adjacency/components come
from `v3.load_mesh_and_components`. This module is only the thin GT glue for the mesh-vertex
format: feed each corrupted L0 source row to `repair_one_source`, apply the returned repairs,
and re-transfer the fixed rows to all non-L0 levels via bary_map. Surgical (only Inf entries
change); pre-fix rows snapshotted; reversible.

Usage: python -m GenerateData.tosca_mesh._fix_inf_fmm <shape> [buffer_hops=3] [timeout_s=60]
"""
import sys, glob, os, json, time, logging, importlib.util, tempfile
from pathlib import Path
import numpy as np
import trimesh

_V3 = "/home/rotem.shezaf/RaDe-GS/scripts/tosca/subdivide/geodesic/compute_fmm_sentinel_repair_v3.py"
_spec = importlib.util.spec_from_file_location("fmm_repair_v3", _V3)
v3 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(v3)

logging.basicConfig(level=logging.WARNING, format="%(message)s")
LOG = logging.getLogger("fix_inf_fmm")


def main():
    SHAPE = sys.argv[1]
    BUF = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    TIMEOUT = float(sys.argv[3]) if len(sys.argv) > 3 else 60.0
    MAXPV = 500_000
    base = f"/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/mesh_multilevel/{SHAPE}"
    l0dir = sorted(glob.glob(f"{base}/level_0*/"))[0].rstrip("/")
    m0 = trimesh.load(f"{l0dir}/mesh.ply", process=False)
    V0 = np.ascontiguousarray(m0.vertices, np.float64); F0 = np.ascontiguousarray(m0.faces, np.int32)
    n_v = len(V0)
    zl0 = dict(np.load(f"{l0dir}/gt_geodesic.npz"))
    D0 = np.asarray(zl0["dvert"], np.float64)
    sv0 = np.asarray(zl0["source_vertex_indices"], np.int64)
    corrupt = np.where(np.isinf(D0).any(1))[0]
    print(f"### {SHAPE} L0={n_v:,}v corrupted sources={len(corrupt)} buffer_hops={BUF}", flush=True)
    if len(corrupt) == 0:
        print("  nothing to repair."); return
    bpath = f"{l0dir}/gt_geodesic.inf_backup.npz"
    if not os.path.exists(bpath):
        np.savez_compressed(bpath, corrupt_src=corrupt, dvert_corrupt=D0[corrupt].astype(np.float32))

    # Build adjacency/components via v3's own loader (temp npz; all verts marked "gaussian"
    # so v3's no-gaussian group filter keeps EVERY patch).
    tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
    np.savez(tmp.name, vertices=V0, faces=F0, gaussian_vertex_indices=np.arange(n_v, dtype=np.int64))
    mi = v3.load_mesh_and_components(Path(tmp.name))
    os.unlink(tmp.name)

    rep = {"shape": SHAPE, "buffer_hops": BUF, "sources": []}
    t0 = time.time()
    for s in corrupt:
        nb = int(np.isinf(D0[s]).sum())
        r = v3.repair_one_source(int(s), D0[s], mi["vertices"], mi["faces"],
                                 mi["adj_indptr"], mi["adj_indices"], mi["vf_indptr"], mi["vf_indices"],
                                 mi["in_main"], mi["gaussian_vert_mask"], BUF, MAXPV, LOG, TIMEOUT)
        ridx = np.asarray(r["repaired_vert_indices"], np.int64)
        D0[s, ridx] = np.asarray(r["repaired_distances"], np.float64)
        D0[s, sv0[s]] = 0.0
        still = int(np.isinf(D0[s]).sum())
        rep["sources"].append({"src": int(s), "inf_before": nb,
                               "repaired": int(len(ridx)), "still_inf": still})
        print(f"  src{int(s):>3}: inf {nb} -> repaired {len(ridx)}, still_inf {still}", flush=True)
    zl0["dvert"] = D0.astype(np.float32)
    np.savez_compressed(f"{l0dir}/gt_geodesic.npz", **zl0)

    # re-transfer fixed rows to every non-L0 level via bary_map
    for gt in sorted(glob.glob(f"{base}/level_*/gt_geodesic.npz")):
        ld = os.path.dirname(gt)
        if "level_0" in os.path.basename(ld):
            continue
        bm = f"{ld}/bary_map.npz"
        if not os.path.exists(bm):
            print(f"  WARN no bary_map {ld}"); continue
        b = np.load(bm); fv = np.asarray(b["face_vertices"], np.int64); bw = np.asarray(b["bary_weights"], np.float64)
        zl = dict(np.load(gt)); dv = np.asarray(zl["dvert"], np.float64)
        dv[corrupt] = (D0[corrupt][:, fv] * bw[None]).sum(-1)
        svl = np.asarray(zl["source_vertex_indices"], np.int64)
        for s in corrupt:
            dv[s, svl[s]] = 0.0
        zl["dvert"] = dv.astype(np.float32)
        np.savez_compressed(gt, **zl)

    tot_still = sum(s["still_inf"] for s in rep["sources"])
    rep["total_still_inf_L0"] = tot_still
    rep["elapsed_s"] = time.time() - t0
    json.dump(rep, open(f"{base}/inf_fmm_repair.json", "w"), indent=2)
    print(f"[{'ALL_FIXED' if tot_still == 0 else f'RESIDUAL={tot_still}'}] {SHAPE} ({rep['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
