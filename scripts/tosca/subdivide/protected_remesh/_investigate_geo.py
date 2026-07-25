#!/usr/bin/env python3
"""Investigate geodesic GT quality on the complete-64 TOSCA sweeps.

Per sweep:
  GATE   self-distance of sources (D_ss diagonal) ~ 0
  GATE   64 sources == deterministic seeded FPS-64 (positional bidir match) + NO double
  CAP    detect Inf->finite_max*2 capping in gt_partial (the suspected triangle culprit)
  MBC    raw mesh_batch_cache Inf: total, BAD (main-comp non-orphan reachable verts),
         orphan, and n VTP-Inf AT gaussian vertices (== # capped/spurious gaussian dists)
  LINK   are the worst-triangle-triple far gaussians exactly these capped VTP-Inf points?
"""
import sys, os, json, glob, argparse
ROOT = "/home/rotem.shezaf/RaDe-GS"
sys.path.insert(0, ROOT)
import numpy as np
from scipy.spatial import cKDTree
from utils.misc import fps_gs


def load_partial(gd):
    files = sorted(glob.glob(os.path.join(gd, "gt_partial", "sources_batch_*.npz")))
    B = [np.load(f) for f in files]
    return files, B


def _shape_of(sw):
    parts = sw.rstrip("/").split("/")
    if "ncc_3d_texture" in parts:
        return parts[parts.index("ncc_3d_texture") + 1]
    return parts[-4] if len(parts) >= 4 else parts[0]


def check(sw):
    shape = _shape_of(sw); sweep = os.path.basename(sw)
    gd = os.path.join(sw, "geodesic_distance")
    r = {"shape": shape, "sweep": sweep}
    files, B = load_partial(gd)
    sgi = np.concatenate([b["source_gaussian_indices"] for b in B]).astype(np.int64)
    si  = np.concatenate([b["source_indices"] for b in B]).astype(np.int64)
    sp  = np.concatenate([b["source_positions"] for b in B], axis=0).astype(np.float64)
    geo = np.concatenate([b["geodesic_distances"] for b in B], axis=0)

    # NO-DOUBLE
    ov = 0
    for i in range(len(B)):
        for j in range(i+1, len(B)):
            ov += len(set(B[i]["source_gaussian_indices"].tolist()) &
                      set(B[j]["source_gaussian_indices"].tolist()))
    r["batch_overlap"] = ov
    r["n_sources"] = int(np.unique(sgi).size)
    r["n_rows"] = int(sgi.size)

    # SELF-DISTANCE (gaussian-level D_ss diagonal)
    Dss = geo[:, sgi]
    diag = np.diag(Dss)
    fin = np.isfinite(diag)
    r["self_dist_max"] = float(np.max(np.abs(diag[fin]))) if fin.any() else None

    # mesh + FPS recompute
    md = np.load(os.path.join(gd, "embedded_mesh", "geodesic_mesh_data.npz"), allow_pickle=True)
    V = md["vertices"]; gvi = md["gaussian_vertex_indices"].astype(np.int64)
    main_mask = md["main_component_vertex_mask"].astype(bool)
    orphan_mask = (md["orphan_gaussian_mask"].astype(bool)
                   if "orphan_gaussian_mask" in md.files else np.zeros(gvi.size, bool))
    r["n_orphans"] = int(orphan_mask.sum())
    cand = np.unique(gvi[main_mask[gvi]])
    if cand.size > 64:
        sel = cand[np.asarray(fps_gs(positions=V[cand], n=64, attributes=["xyz"],
                                     device="cpu", seed=0))]
    else:
        sel = cand
    fps_pos = V[sel]
    diag_bbox = float(np.linalg.norm(V.max(0) - V.min(0)))
    d1, _ = cKDTree(fps_pos).query(sp)
    d2, _ = cKDTree(sp).query(fps_pos)
    r["fps_match_rel_max"] = float(max(d1.max(), d2.max()) / diag_bbox)
    # bit-exact match is impossible: stored sources are remapped through raw
    # Gaussian centres (~0.2% bbox). <1% positional match == the seeded FPS-64 set.
    r["fps_is_seeded_fps64"] = bool(r["fps_match_rel_max"] < 0.01)
    r["bbox_diag"] = diag_bbox

    # CAP detection in gt_partial (per-row, since cap is per-batch = row-batch finite_max*2)
    gmax = float(np.nanmax(geo[np.isfinite(geo)])) if np.isfinite(geo).any() else None
    r["gt_max"] = gmax
    # capped entries: equal to their row's max AND row-max >> row 99.9pct (the *2 gap)
    n_capped_rows_entries = 0
    capped_cols = set()
    cap_values = set()
    for rrow in range(geo.shape[0]):
        row = geo[rrow]
        rf = row[np.isfinite(row)]
        if rf.size == 0:
            continue
        rmax = rf.max()
        below = rf[rf < 0.9 * rmax]
        true_max = below.max() if below.size else rmax
        if rmax > 1.5 * true_max:           # a >=1.5x gap => the *2 cap
            cap_hits = np.where(np.isclose(row, rmax, rtol=1e-6))[0]
            n_capped_rows_entries += len(cap_hits)
            capped_cols.update(cap_hits.tolist())
            cap_values.add(round(float(rmax), 3))
    r["n_capped_entries"] = int(n_capped_rows_entries)
    r["n_distinct_capped_gaussians"] = int(len(capped_cols))
    r["cap_values"] = sorted(cap_values)[:6]

    # MBC raw Inf
    cfiles = sorted(glob.glob(os.path.join(gd, "mesh_batch_cache", "mesh_batch_*.npz")))
    Vn = V.shape[0]
    inf_per_vert = np.zeros(Vn, np.int64)
    n_rows = 0
    n_inf_at_gauss = 0
    for cf in cfiles:
        a = np.load(cf, mmap_mode="r")
        dist = a["distances"]
        b = dist.shape[0]; n_rows += b
        for s in range(0, b, 4):
            e = min(s+4, b)
            chunk = np.isinf(dist[s:e])
            inf_per_vert += chunk.sum(axis=0).astype(np.int64)
            n_inf_at_gauss += int(chunk[:, gvi].sum())
    any_inf = inf_per_vert > 0
    orphan_verts = np.zeros(Vn, bool)
    if orphan_mask.any():
        orphan_verts[np.unique(gvi[orphan_mask])] = True
    r["mbc_total_inf"] = int(inf_per_vert.sum())
    r["mbc_n_verts_any_inf"] = int(any_inf.sum())
    r["mbc_n_bad_verts"] = int((any_inf & main_mask).sum())          # reachable VTP-Inf -> capped
    r["mbc_bad_inf_entries"] = int(inf_per_vert[any_inf & main_mask].sum())
    r["mbc_n_orphan_verts_inf"] = int((any_inf & orphan_verts).sum())
    r["mbc_n_inf_at_gaussian_verts"] = int(n_inf_at_gauss)           # == capped gaussian dists

    # LINK: worst-triple far gaussians from the skill report
    jp = os.path.join(gd, "geodesic_validation_report.json")
    r["worst_k_are_capped"] = None
    if os.path.exists(jp):
        rep = json.load(open(jp))
        tri = rep.get("deep", {}).get("triangle", {})
        ks = [e["k_gauss"] for e in tri.get("top10_worst", [])[:8] if e.get("abs_viol", 0) > 1e-3]
        if ks:
            r["worst_k_are_capped"] = int(sum(1 for k in ks if k in capped_cols))
            r["worst_k_count"] = len(ks)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    try:
        r = check(a.sweep)
    except Exception as e:
        import traceback
        r = {"shape": _shape_of(a.sweep), "sweep": os.path.basename(a.sweep),
             "error": repr(e), "trace": traceback.format_exc()}
    json.dump(r, open(a.out, "w"), indent=2, default=float)
    print(f"{r.get('shape')}/{r.get('sweep')}: "
          f"selfd={r.get('self_dist_max')} fps64={r.get('fps_is_seeded_fps64')} "
          f"dbl={r.get('batch_overlap')} capEnt={r.get('n_capped_entries')} "
          f"badInf={r.get('mbc_n_bad_verts')} infAtG={r.get('mbc_n_inf_at_gaussian_verts')} "
          f"worstKcapped={r.get('worst_k_are_capped')}/{r.get('worst_k_count')}")


if __name__ == "__main__":
    main()
