"""Deep validation of mesh-vertex single-source geodesic GT (TOSCA mesh_multilevel).
Per shape, per level: non-negativity, self-zero, finiteness/Inf-fraction, Euclidean
lower bound (geo >= ||v-src||), and edge-Lipschitz (|d(a)-d(b)| <= edge_len = the
single-source analog of triangle inequality). Writes geodesic_validation_report.json
in the shape dir and prints a PASS/WARN/FAIL line."""
import sys, json, glob, os
import numpy as np, trimesh

SHAPE = sys.argv[1]
ROOT = f"/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/mesh_multilevel/{SHAPE}"
EUCL_TOL_REL = 1e-4         # geo >= eucl - (rel*eucl + abs)
LIP_SLACK = 1e-3            # |dd| <= elen*(1+slack)

def level_check(mesh_ply, gt_npz):
    m = trimesh.load(mesh_ply, process=False)
    V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
    bbox = float(np.linalg.norm(V.max(0) - V.min(0)))
    z = np.load(gt_npz)
    d = np.asarray(z["dvert"], np.float64)[0]                  # (V,) single source
    sidx = int(np.asarray(z["source_vertex_indices"]).ravel()[0])
    spos = np.asarray(z["source_positions"], np.float64).reshape(-1, 3)[0]
    n = len(V)
    n_nan = int(np.isnan(d).sum()); n_inf = int(np.isinf(d).sum())
    finite = np.isfinite(d)
    r = {"verts": n, "n_nan": n_nan, "n_inf": n_inf,
         "inf_frac": n_inf / max(n, 1),
         "min": float(np.nanmin(d[finite])) if finite.any() else None,
         "self_dist": float(abs(d[sidx])) if finite[sidx] else None,
         "max": float(np.nanmax(d[finite])) if finite.any() else None}
    # non-negativity
    r["n_negative"] = int((d[finite] < -1e-6).sum())
    # Euclidean lower bound: geo >= ||v - src|| (3D straight line <= surface geodesic)
    eu = np.linalg.norm(V - spos, axis=1)
    tol = EUCL_TOL_REL * eu + 1e-7 * bbox
    viol = finite & (d < eu - tol)
    r["eucl_lb_viol"] = int(viol.sum())
    r["eucl_lb_max_mag"] = float((eu - d)[viol].max()) if viol.any() else 0.0
    r["eucl_lb_max_pct_bbox"] = 100 * r["eucl_lb_max_mag"] / bbox
    # edge-Lipschitz: |d(a)-d(b)| <= edge_len*(1+slack)
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    ef = finite[E[:, 0]] & finite[E[:, 1]]
    Ef = E[ef]
    elen = np.linalg.norm(V[Ef[:, 0]] - V[Ef[:, 1]], axis=1)
    dd = np.abs(d[Ef[:, 0]] - d[Ef[:, 1]])
    lv = dd > elen * (1 + LIP_SLACK) + 1e-9
    r["lip_edges"] = int(len(Ef)); r["lip_viol"] = int(lv.sum())
    r["lip_viol_frac"] = lv.mean().item() if len(Ef) else 0.0
    r["lip_max_ratio"] = float((dd[lv] / np.clip(elen[lv], 1e-20, None)).max()) if lv.any() else 1.0
    return r

def main():
    levels = sorted(glob.glob(f"{ROOT}/level_*/gt_geodesic.npz"))
    rep = {"shape": SHAPE, "n_src": 1, "levels": []}
    warns = []; fails = []
    for gt in levels:
        ld = os.path.dirname(gt); lvl = os.path.basename(ld)
        try:
            r = level_check(f"{ld}/mesh.ply", gt); r["level"] = lvl
        except Exception as e:
            r = {"level": lvl, "error": str(e)}; fails.append(f"{lvl}:{e}")
            rep["levels"].append(r); continue
        rep["levels"].append(r)
        if r["n_nan"] > 0: fails.append(f"{lvl}:nan={r['n_nan']}")
        if r["n_negative"] > 0: fails.append(f"{lvl}:neg={r['n_negative']}")
        if r["self_dist"] is not None and r["self_dist"] > 1e-6: fails.append(f"{lvl}:self={r['self_dist']:.1e}")
        if r["inf_frac"] > 1e-4: warns.append(f"{lvl}:inf={r['inf_frac']:.4f}")
        if r["eucl_lb_viol"] > 0 and r["eucl_lb_max_pct_bbox"] > 0.05: warns.append(f"{lvl}:euclLB={r['eucl_lb_viol']}({r['eucl_lb_max_pct_bbox']:.3f}%)")
        if r["lip_viol_frac"] > 1e-4: warns.append(f"{lvl}:lip={r['lip_viol']}({100*r['lip_viol_frac']:.3f}%)")
    rep["warnings"] = warns; rep["fails"] = fails
    rep["status"] = "FAIL" if fails else ("WARN" if warns else "PASS")
    json.dump(rep, open(f"{ROOT}/geodesic_validation_report.json", "w"), indent=2)
    # compact aggregate across levels
    inf = max((l.get("inf_frac", 0) for l in rep["levels"] if "error" not in l), default=0)
    elb = sum(l.get("eucl_lb_viol", 0) for l in rep["levels"] if "error" not in l)
    lip = sum(l.get("lip_viol", 0) for l in rep["levels"] if "error" not in l)
    print(f"[{rep['status']}] {SHAPE:13s} lvls={len(rep['levels'])} maxInf%={100*inf:.4f} "
          f"euclLB_viol={elb} lip_viol={lip} warn={len(warns)} fail={len(fails)}"
          + (f" :: {(warns+fails)[:3]}" if (warns or fails) else ""), flush=True)

if __name__ == "__main__":
    main()
