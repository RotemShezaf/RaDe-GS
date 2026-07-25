"""Ring-2/3/4 neighbourhood-size statistics on the cascade_ladder_rf_v2 mesh dataset.

Ring membership is pure mesh-topology BFS (compute_mesh_geodesic_neighbors has the SAME
membership as get_neighborhood_by_ring — it only sorts by geodesic), so the SIZE stats
need no geodesic solver. Used to pick:
  * patch_max_neighbors[ring]     = the ABSOLUTE max (save everything, no cull)
  * model_ring_size_mapping[ring] = a TIGHT model cap (seq-len) after dropout

Outputs a JSON with per-ring max / percentiles + the truncation rate at candidate caps.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")
from GenerateData.utils.data_generation_utils import (
    mesh_topology_ring1, get_neighborhood_by_ring,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2")
    ap.add_argument("--shapes", nargs="+", required=True)
    ap.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--rings", nargs="+", type=int, default=[2, 3, 4])
    ap.add_argument("--n_sample", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import trimesh
    root = Path(a.root)
    rng = np.random.default_rng(a.seed)
    per_ring = {r: [] for r in a.rings}
    rows = []

    for shape in a.shapes:
        for lv in a.levels:
            ds = sorted((root / shape).glob(f"level_{lv}_v*"))
            if not ds:
                continue
            mp = ds[0] / "mesh.ply"
            m = trimesh.load(mp, process=False)
            F = np.asarray(m.faces, np.int64); V = len(m.vertices)
            ring1 = mesh_topology_ring1(F, V)
            idx = rng.choice(V, size=min(a.n_sample, V), replace=False)
            for r in a.rings:
                sizes = np.array([len(get_neighborhood_by_ring(int(i), r, ring1)) for i in idx])
                per_ring[r].append(sizes)
                rows.append({"shape": shape, "level": lv, "V": V, "ring": r,
                             "max": int(sizes.max()), "p99": float(np.percentile(sizes, 99)),
                             "p50": float(np.percentile(sizes, 50)),
                             "mean": float(sizes.mean())})
            print(f"{shape} L{lv} V={V:,}: " + "  ".join(
                f"r{r} max={per_ring[r][-1].max()} p99={np.percentile(per_ring[r][-1],99):.0f} "
                f"p50={np.percentile(per_ring[r][-1],50):.0f}" for r in a.rings), flush=True)

    summary = {"root": a.root, "shapes": a.shapes, "levels": a.levels,
               "n_sample_per_level": a.n_sample, "per_ring": {}, "rows": rows}
    for r in a.rings:
        allv = np.concatenate(per_ring[r])
        cand = [20, 24, 28, 32, 36, 40, 46, 50, 56, 60, 64, 70, 80, 90, 100, 110, 120, 140]
        summary["per_ring"][str(r)] = {
            "n": int(allv.size), "max": int(allv.max()), "min": int(allv.min()),
            "mean": float(allv.mean()), "std": float(allv.std()),
            "p50": float(np.percentile(allv, 50)), "p90": float(np.percentile(allv, 90)),
            "p95": float(np.percentile(allv, 95)), "p99": float(np.percentile(allv, 99)),
            "p99.9": float(np.percentile(allv, 99.9)),
            # fraction of patches that would LOSE neighbours at each candidate model cap
            "trunc_rate_at_cap": {str(c): float((allv > c).mean()) for c in cand},
            # mean fraction of neighbours kept at each cap
            "mean_frac_kept_at_cap": {str(c): float(np.minimum(allv, c).mean() / allv.mean())
                                      for c in cand},
        }
    Path(a.out).write_text(json.dumps(summary, indent=1))
    print("\n===== AGGREGATE =====")
    for r in a.rings:
        s = summary["per_ring"][str(r)]
        print(f"ring {r}: n={s['n']:,} max={s['max']} p99.9={s['p99.9']:.0f} p99={s['p99']:.0f} "
              f"p95={s['p95']:.0f} p90={s['p90']:.0f} p50={s['p50']:.0f} mean={s['mean']:.1f}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
