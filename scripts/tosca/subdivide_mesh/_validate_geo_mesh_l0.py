"""Deep geodesic validation for the mesh-vertex track L0 gt_geodesic (dvert format).

Adapts the validate-geodesic skill's deep checks to the (n_sources, V) `dvert` layout:
  * non-negativity, NaN/Inf, self-distance ~ 0
  * source-source symmetry  |D[a,src_b] - D[b,src_a]|
  * DEEP triangle inequality on N random (src_a, src_b, vertex) triples:
        |D[a,v] - D[b,v]| <= D_ss[a,b] (+tol)   [1-Lipschitz-in-source lower bound]
        D[a,v] <= D[b,v] + D_ss[a,b] (+tol)     [triangle inequality]
  * Euclidean lower bound on M random (src, vertex) pairs:  D[s,v] >= ||V[v]-V[src]||
"""
import argparse, json, time
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo_dir", required=True)   # level_0_v* dir
    ap.add_argument("--shape", required=True)
    ap.add_argument("--n_triples", type=int, default=1_000_000)
    ap.add_argument("--n_eucl", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from pathlib import Path
    gd = Path(a.geo_dir)
    t0 = time.time()

    z = np.load(gd / "gt_geodesic.npz")
    D = z["dvert"].astype(np.float64)                       # (S, V)
    src = z["source_vertex_indices"].astype(np.int64)       # (S,) local L0 idx (==source_level0_indices on L0)
    S, V = D.shape
    # load L0 vertices for Euclidean lower bound
    import trimesh
    m = trimesh.load(gd / "mesh.ply", process=False)
    Vxyz = np.asarray(m.vertices, np.float64)
    rng = np.random.default_rng(a.seed)
    res = {"shape": a.shape, "geo_dir": str(gd), "n_sources": int(S), "n_verts": int(V)}

    finite = np.isfinite(D)
    res["n_nan"] = int(np.isnan(D).sum())
    res["n_inf"] = int(np.isinf(D).sum())
    res["inf_fraction"] = float((~finite).mean())
    res["min"] = float(np.nanmin(np.where(finite, D, np.nan)))
    res["max"] = float(np.nanmax(np.where(finite, D, np.nan)))
    res["n_negative"] = int((D[finite] < -1e-6).sum())
    # self distance
    self_d = D[np.arange(S), src]
    res["self_dist_max"] = float(np.max(np.abs(self_d)))

    # source-source matrix + symmetry
    Dss = D[:, src]                                          # (S, S): D[a, src_b]
    asym = np.abs(Dss - Dss.T)
    res["src_src_max_asym"] = float(asym.max())
    res["src_src_n_asym_gt_1e-3"] = int((asym > 1e-3).sum())

    # DEEP triangle inequality: random (a, b, v)
    aidx = rng.integers(0, S, a.n_triples)
    bidx = rng.integers(0, S, a.n_triples)
    vidx = rng.integers(0, V, a.n_triples)
    Dav = D[aidx, vidx]; Dbv = D[bidx, vidx]; dss = Dss[aidx, bidx]
    good = np.isfinite(Dav) & np.isfinite(Dbv) & np.isfinite(dss)
    # triangle:  D[a,v] <= D[b,v] + D_ss(a,b)
    tri = Dav - (Dbv + dss)
    # lower bound: |D[a,v]-D[b,v]| <= D_ss(a,b)
    lb = np.abs(Dav - Dbv) - dss
    tri_v = tri[good]; lb_v = lb[good]
    res["deep_triangle"] = {
        "n_triples": int(good.sum()),
        "tri_max_viol": float(tri_v.max()) if tri_v.size else 0.0,
        "tri_n_gt_1e-3": int((tri_v > 1e-3).sum()),
        "tri_n_gt_1e-4": int((tri_v > 1e-4).sum()),
        "lb_max_viol": float(lb_v.max()) if lb_v.size else 0.0,
        "lb_n_gt_1e-3": int((lb_v > 1e-3).sum()),
        "lb_n_gt_1e-4": int((lb_v > 1e-4).sum()),
    }

    # Euclidean lower bound: D[s,v] >= ||V[v] - V[src_s]||
    sidx = rng.integers(0, S, a.n_eucl)
    widx = rng.integers(0, V, a.n_eucl)
    dsv = D[sidx, widx]
    eucl = np.linalg.norm(Vxyz[widx] - Vxyz[src[sidx]], axis=1)
    ok = np.isfinite(dsv)
    slack = (dsv - eucl)[ok]
    res["euclid_lb"] = {
        "n_samples": int(ok.sum()),
        "min_slack": float(slack.min()) if slack.size else 0.0,
        "n_viol_gt_1e-3": int((slack < -1e-3).sum()),
    }

    # status
    warn, fail = [], []
    if res["n_nan"] > 0: fail.append("NaN present")
    if res["n_negative"] > 0: fail.append("negative distances")
    if res["self_dist_max"] > 1e-4: fail.append(f"self-dist {res['self_dist_max']:.2e}")
    if res["inf_fraction"] > 0: warn.append(f"inf_fraction {res['inf_fraction']:.2e}")
    if res["src_src_max_asym"] > 1e-3: warn.append(f"src-src asym {res['src_src_max_asym']:.2e}")
    if res["deep_triangle"]["tri_max_viol"] > 0.1: fail.append("triangle viol > 0.1")
    elif res["deep_triangle"]["tri_n_gt_1e-3"] > 0: warn.append("triangle viol > 1e-3")
    if res["deep_triangle"]["lb_n_gt_1e-3"] > 0: warn.append("lower-bound viol > 1e-3")
    if res["euclid_lb"]["n_viol_gt_1e-3"] > 0: warn.append("euclid LB viol")
    res["overall_status"] = "FAIL" if fail else ("WARN" if warn else "PASS")
    res["warnings"] = warn; res["failures"] = fail
    res["elapsed_s"] = round(time.time() - t0, 1)

    (gd / "geodesic_validation_deep.json").write_text(json.dumps(res, indent=1))
    print(f"[{a.shape}] {res['overall_status']}  S={S} V={V:,}  inf={res['inf_fraction']:.1e} "
          f"selfMax={res['self_dist_max']:.1e} srcAsym={res['src_src_max_asym']:.1e}\n"
          f"    tri: max={res['deep_triangle']['tri_max_viol']:.2e} "
          f">1e-3={res['deep_triangle']['tri_n_gt_1e-3']} (n={res['deep_triangle']['n_triples']:,})\n"
          f"    lb:  max={res['deep_triangle']['lb_max_viol']:.2e} "
          f">1e-3={res['deep_triangle']['lb_n_gt_1e-3']}\n"
          f"    euclidLB: min_slack={res['euclid_lb']['min_slack']:.2e} "
          f"viol={res['euclid_lb']['n_viol_gt_1e-3']}  ({res['elapsed_s']}s)", flush=True)
    if warn: print("    WARN:", "; ".join(warn), flush=True)
    if fail: print("    FAIL:", "; ".join(fail), flush=True)


if __name__ == "__main__":
    main()
