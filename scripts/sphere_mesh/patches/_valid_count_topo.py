"""VALID-neighbour-count distribution for the sphere mesh track (PRE-generation).

The load-time geo-cap (`_model_cap_indices`) sorts invalid/padding rows LAST and keeps
the closest `model_cap` by geodesic-from-center, so it only ever discards a VALID
neighbour when valid_count > model_cap.  =>  the MODEL cap (`model_ring_size_mapping`)
must be chosen from the VALID-count distribution, NOT the ring-size distribution.

A neighbour is VALID for a (target, source) patch iff it is within the FM wavefront:
    dvert[source, nbr] <= dvert[source, target].
This is exactly the generation test (`neighborhood[:, -1] <= p_u`), and because the
SAVED cap = full ring (0 culling) every such neighbour survives into the patch.

Computed directly from the SAME ring membership generation uses
(`get_neighborhood_by_ring` on `mesh_topology_ring1`) + the 128-source `dvert`, over a
representative sample of shapes × all levels × sampled points × all sources.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import trimesh

sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")
from GenerateData.utils.data_generation_utils import (
    mesh_topology_ring1, get_neighborhood_by_ring)

MAXBIN = 256


def one_level(ld: Path, rings, n_points, seed):
    m = trimesh.load(str(ld / "mesh.ply"), process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    faces = np.asarray(m.faces, dtype=np.int64); V = len(m.vertices)
    dvert = np.load(ld / "gt_geodesic.npz")["dvert"].astype(np.float64)  # (S, V)
    r1 = mesh_topology_ring1(faces, V)
    rng = np.random.RandomState(seed)
    pts = rng.choice(V, min(n_points, V), replace=False)
    out = {}
    for r in rings:
        mem = [np.asarray(get_neighborhood_by_ring(int(p), r, r1), dtype=np.int64)
               for p in pts]
        K = max((len(x) for x in mem), default=1)
        mat = np.zeros((len(pts), K), np.int64); msk = np.zeros((len(pts), K), bool)
        for i, nb in enumerate(mem):
            mat[i, :len(nb)] = nb; msk[i, :len(nb)] = True
        ptd = dvert[:, pts]                       # (S, P)
        nbd = dvert[:, mat]                        # (S, P, K)
        vc = ((nbd <= ptd[:, :, None]) & msk[None]).sum(2).ravel()  # (S*P,)
        out[r] = np.bincount(np.clip(vc, 0, MAXBIN - 1), minlength=MAXBIN)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="TrainData/Sphere/mesh_multilevel")
    ap.add_argument("--shapes", default="0,5,8,20,30,40,42,48,55,64,73,79")
    ap.add_argument("--rings", default="2,3,4")
    ap.add_argument("--n_points", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="scratch_valid_count.json")
    a = ap.parse_args()
    root = Path(a.root)
    rings = [int(x) for x in a.rings.split(",")]
    shapes = [f"sphere{i.strip()}" for i in a.shapes.split(",")]
    hist = {r: np.zeros(MAXBIN, np.int64) for r in rings}
    t0 = time.time(); nlev = 0
    for sh in shapes:
        for ld in sorted((root / sh).glob("level_*_v*"),
                         key=lambda p: int(p.name.split("_")[1])):
            if not (ld / "gt_geodesic.npz").exists():
                continue
            res = one_level(ld, rings, a.n_points, a.seed)
            for r in rings:
                hist[r] += res[r]
            nlev += 1
            print(f"  {sh}/{ld.name}: "
                  + " ".join(f"r{r} mean={ (res[r]*np.arange(MAXBIN)).sum()/max(res[r].sum(),1):.1f}"
                             for r in rings), flush=True)
    print(f"\n{nlev} levels, {time.time()-t0:.0f}s\n")

    cands = [8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80]
    report = {"shapes": shapes, "n_points": a.n_points, "n_levels": nlev, "per_ring": {}}
    vals = np.arange(MAXBIN)
    for r in rings:
        h = hist[r]; tot = int(h.sum()); c = np.cumsum(h)
        pct = lambda q: int(np.searchsorted(c, q / 100 * tot))
        nz = np.nonzero(h)[0]
        s = {"n": tot, "mean": float((h * vals).sum() / tot), "max": int(nz.max()),
             "p50": pct(50), "p90": pct(90), "p95": pct(95), "p99": pct(99),
             "p99.9": pct(99.9), "p99.99": pct(99.99), "trunc": {}, "kept": {}}
        for mcap in [x for x in cands if x <= int(nz.max()) + 8]:
            s["trunc"][str(mcap)] = float(h[mcap + 1:].sum() / tot)          # % patches losing a valid nbr
            s["kept"][str(mcap)] = float((h * np.minimum(vals, mcap)).sum()
                                         / max((h * vals).sum(), 1))          # mean frac valid kept
        report["per_ring"][str(r)] = s

    Path(a.out).write_text(json.dumps(report, indent=1))
    print("=" * 78)
    print(f"  SPHERE VALID-neighbour-count distribution ({nlev} levels, "
          f"{a.n_points} pts/level × 128 sources)")
    print("=" * 78)
    print(f"{'ring':>4} {'mean':>6} {'p50':>5} {'p90':>5} {'p95':>5} {'p99':>5} "
          f"{'p99.9':>6} {'p99.99':>7} {'MAX':>5}   (saved cap)")
    saved = {2: 38, 3: 71, 4: 108}
    for r in rings:
        s = report["per_ring"][str(r)]
        print(f"{r:>4} {s['mean']:>6.1f} {s['p50']:>5} {s['p90']:>5} {s['p95']:>5} "
              f"{s['p99']:>5} {s['p99.9']:>6} {s['p99.99']:>7} {s['max']:>5}   ({saved.get(r,'?')})")
    print("\n=== truncation at candidate MODEL caps (% patches losing >=1 valid nbr / "
          "mean % of valid nbrs kept) ===")
    for r in rings:
        s = report["per_ring"][str(r)]
        print(f"\nring{r} (max valid={s['max']}):")
        print("   model_cap :  %patches_truncated :  mean%_valid_kept")
        for mcap, tr in s["trunc"].items():
            print(f"   {int(mcap):>9} : {tr*100:16.4f}% : {s['kept'][mcap]*100:14.3f}%")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
