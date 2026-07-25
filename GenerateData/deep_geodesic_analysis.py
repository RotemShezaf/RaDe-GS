#!/usr/bin/env python3
"""Deep-dive analyzer for the two open buckets:

  A. "no_real_violation" \u2014 re-test with 1M triplets sampled like the bulk
     validator (gauss_c from ALL gaussians), then check whether any
     violations cluster on a few specific gaussians (local) or scatter
     (global numerical noise).

  B. "SINGLE_BAD_SOURCE" \u2014 for each shape, list the bad source's gaussian
     index and check whether the new fps pipeline (fpsample + fps_seed=0)
     would re-pick the same gaussian (which would re-introduce the bug).
"""

from __future__ import annotations
import argparse, json, sys
from collections import Counter
from pathlib import Path

import numpy as np

from GenerateData.validate_all_geodesics_tosca import (
    _load_finished, _load_partial, _try_load_mesh, _short_path,
)


# ─────────────────────────────────────────────────────────────────────────
# Bucket A : deep TI/symmetry test on the "no_real_violation" shapes
# ─────────────────────────────────────────────────────────────────────────

def deep_ti_test(geo_dir: Path, n_samples: int = 1_000_000) -> dict:
    finished = geo_dir / "gt_geodesic.npz"
    partial = geo_dir / "gt_partial"
    if finished.exists():
        data = _load_finished(finished); kind = "finished"
    elif partial.exists():
        data = _load_partial(partial); kind = "partial"
        if data is None: return {"error": "no_batch_files"}
    else:
        return {"error": "no_data"}

    D = data["geodesic_distances"]
    src_gauss = data["source_gaussian_indices"]
    g_pos = data["gaussian_positions"]
    S, G = D.shape
    if S < 2: return {"error": "fewer_than_2_sources"}

    self_dists = np.array([D[i, src_gauss[i]] for i in range(S)], dtype=np.float64)

    rng = np.random.RandomState(42)
    src_a = rng.randint(0, S, size=n_samples)
    src_b = rng.randint(0, S, size=n_samples)
    gauss_c = rng.randint(0, G, size=n_samples)
    d_ac = D[src_a, gauss_c]
    d_ab = D[src_a, src_gauss[src_b]]
    d_bc = D[src_b, gauss_c]
    slack = self_dists[src_b]
    finite = np.isfinite(d_ac) & np.isfinite(d_ab) & np.isfinite(d_bc)
    excess = d_ac - d_ab - d_bc - slack - 1e-5
    viol = (excess > 0) & finite
    n_viol = int(viol.sum())

    res: dict = {
        "kind": kind, "n_sources": S, "n_gaussians": G,
        "ti_n_samples": int(finite.sum()),
        "ti_n_violations": n_viol,
        "ti_rate": n_viol / max(int(finite.sum()), 1),
        "ti_max_excess": float(excess[viol].max()) if n_viol else 0.0,
        "ti_mean_excess": float(excess[viol].mean()) if n_viol else 0.0,
    }
    if n_viol:
        # Localize the violation columns (gauss_c) \u2014 which gaussians appear most often?
        bad_c = gauss_c[viol]
        c_counts = Counter(bad_c.tolist())
        top10 = c_counts.most_common(10)
        n_unique_c = len(c_counts)
        # geometric clustering: do top-10 c's cluster spatially?
        top_pts = g_pos[np.array([c for c, _ in top10])]
        # diag of all gaussian bounding box
        diag = float(np.linalg.norm(g_pos.max(0) - g_pos.min(0)))
        # mean pairwise dist among top-10
        if len(top_pts) > 1:
            dpw = np.linalg.norm(top_pts[:, None] - top_pts[None, :], axis=-1)
            mean_pw = float(dpw[np.triu_indices(len(top_pts), 1)].mean())
        else:
            mean_pw = 0.0
        res["ti_n_unique_gauss_c"] = n_unique_c
        res["ti_top10_counts"] = [(int(c), int(k)) for c, k in top10]
        res["ti_top10_mean_pw_dist"] = mean_pw
        res["ti_bbox_diag"] = diag
        res["ti_cluster_ratio"] = mean_pw / max(diag, 1e-9)
    return res


# ─────────────────────────────────────────────────────────────────────────
# Bucket B : would the new fps pipeline re-pick the bad source?
# ─────────────────────────────────────────────────────────────────────────

def fps_check(geo_dir: Path, bad_src_row: int, n_sources_new: int = 56, fps_seed: int = 0) -> dict:
    finished = geo_dir / "gt_geodesic.npz"
    partial = geo_dir / "gt_partial"
    if finished.exists():
        data = _load_finished(finished)
    elif partial.exists():
        data = _load_partial(partial)
    else:
        return {"error": "no_data"}

    src_gauss = data["source_gaussian_indices"]
    g_pos = data["gaussian_positions"]
    G = len(g_pos)
    bad_gid = int(src_gauss[bad_src_row])

    # Run fpsample with seeded start_idx matching new pipeline
    import fpsample
    start_idx = int(np.random.default_rng(fps_seed).integers(0, G))
    picked = fpsample.fps_npdu_kdtree_sampling(g_pos.astype(np.float64), n_sources_new, start_idx=start_idx)
    picked = np.asarray(picked, dtype=np.int64)
    return {
        "bad_src_row": int(bad_src_row),
        "bad_gaussian_id": bad_gid,
        "n_sources_new": int(n_sources_new),
        "fps_seed": int(fps_seed),
        "fps_start_idx": start_idx,
        "fps_picks_bad_gid": bool(bad_gid in picked.tolist()),
        "fps_first10": picked[:10].tolist(),
    }


# ─────────────────────────────────────────────────────────────────────────

NO_REAL_VIOLATION = [
    "TrainData/TOSCA/SyntheticColmapData/blue_texture_old/cat2/high_res/decoupled_appearance/output/geodesic_distance",
    "TrainData/TOSCA/SyntheticColmapData/blue_texture_old/david0/high_res/decoupled_appearance/output/geodesic_distance",
    "TrainData/TOSCA/SyntheticColmapData/blue_texture_old/michael0/high_res/decoupled_appearance/output/geodesic_distance",
    "TrainData/TOSCA/SyntheticColmapData/blue_texture_old/michael2/high_res/decoupled_appearance/output/geodesic_distance",
    "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17/geodesic_distance",
    "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/centaur0/high_res_subdivide_butterfly_3/light_0/sweep_u8/geodesic_distance",
    "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/david0/high_res_subdivide_butterfly_3/light_0/sweep_u17/geodesic_distance",
    "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/horse10/high_res_subdivide_butterfly_3/light_0/sweep_u15/geodesic_distance",
    "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/michael0/high_res_subdivide_butterfly_3/light_0/sweep_u15/geodesic_distance",
    "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/michael16/high_res_subdivide_butterfly_3/light_0/sweep_u17/geodesic_distance",
    "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/wolf0/high_res_subdivide_butterfly_4/light_0/sweep_u8/geodesic_distance",
]

# (path, bad_src_row, total_sources_new)
SINGLE_BAD_SOURCE = [
    ("TrainData/TOSCA/SyntheticColmapData/blue_texture_old/cat0/high_res/decoupled_appearance/output_old/geodesic_distance", 4, 64),
    ("TrainData/TOSCA/SyntheticColmapData/blue_texture_old/victoria0/high_res/decoupled_appearance/output/geodesic_distance", 0, 64),
    ("TrainData/TOSCA/SyntheticColmapData/blue_texture_old/victoria2/high_res/decoupled_appearance/output/geodesic_distance", 7, 64),
    ("TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/dog0/high_res_subdivide_butterfly_3/light_0/sweep_u15/geodesic_distance", 6, 56),
    ("TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/gorilla5/high_res_subdivide_butterfly_3/light_0/sweep_u14/geodesic_distance", 3, 56),
]


def main():
    out = {"bucket_A_no_real_violation": [], "bucket_B_single_bad_source": []}

    print(f"\n=== Bucket A : deep TI test (1M triplets, bulk-validator-style) ===")
    print(f"{'shape':<60} {'n_viol':>8} {'rate':>10} {'max_excess':>12} {'unique_c':>10} {'cluster':>10}")
    print("-" * 130)
    for p in NO_REAL_VIOLATION:
        d = Path(p)
        r = deep_ti_test(d, n_samples=1_000_000)
        r["path"] = p
        out["bucket_A_no_real_violation"].append(r)
        if "error" in r:
            print(f"{_short_path(p)[:60]:<60} ERROR {r['error']}")
            continue
        nu = r.get("ti_n_unique_gauss_c", 0)
        cr = r.get("ti_cluster_ratio", 0)
        local = "LOCAL" if (nu <= 50 and cr < 0.1) else "GLOBAL" if nu > 0 else "-"
        print(f"{_short_path(p)[:60]:<60} {r['ti_n_violations']:>8d} {r['ti_rate']:>10.2e} "
              f"{r['ti_max_excess']:>12.2e} {nu:>10d} {local:>10}")

    print(f"\n=== Bucket B : would new fps re-pick the bad source's gaussian? ===")
    print(f"{'shape':<60} {'bad_row':>8} {'bad_gid':>10} {'new_picks_bad':>14}")
    print("-" * 100)
    for p, bsr, ns in SINGLE_BAD_SOURCE:
        d = Path(p)
        try:
            r = fps_check(d, bsr, ns, fps_seed=0)
        except Exception as e:
            r = {"error": str(e)}
        r["path"] = p
        out["bucket_B_single_bad_source"].append(r)
        if "error" in r:
            print(f"{_short_path(p)[:60]:<60} ERROR {r['error']}")
            continue
        print(f"{_short_path(p)[:60]:<60} {r['bad_src_row']:>8d} {r['bad_gaussian_id']:>10d} "
              f"{('YES' if r['fps_picks_bad_gid'] else 'no'):>14}")

    Path("/tmp/tosca_deep_analysis.json").write_text(json.dumps(out, indent=2))
    print(f"\nWrote /tmp/tosca_deep_analysis.json")


if __name__ == "__main__":
    sys.exit(main() or 0)
