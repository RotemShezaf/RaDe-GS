#!/usr/bin/env python3
"""Compute per-shape bad-Gaussian masks from triangle-inequality violations.

For each TOSCA shape/sweep, samples random triples (i, j, k) from
``gt_geodesic_filtered.npz`` and collects the Gaussian indices k that appear
in any violation d(i,k) - d(j,k) - d(i,src_g[j]) > VIOLATION_THRESH.

Writes ``geodesic_distance/gt_geodesic_bad_mask.npz`` alongside each filtered
NPZ file with the following fields:

  bad_gaussian_indices : int64 (B,)   — Gaussian IDs with severe violations
  violation_threshold  : float64 ()   — the threshold used (default 1.0)
  n_triples_sampled    : int64 ()     — number of triples sampled
  n_violations         : int64 ()     — number of triples exceeding threshold

Usage:
    python compute_bad_mask.py [--violation_thresh 1.0] [--n_triples 5000000]
"""
import sys, argparse
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
from pathlib import Path

REPO = Path("/home/rotem.shezaf/RaDe-GS")
BASE = REPO / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"

SHAPES = [
    ("cat0",      "high_res_subdivide_butterfly_3/light_0/sweep_u16"),
    ("cat0",      "high_res_subdivide_butterfly_3/light_0/sweep_u17"),
    ("cat2",      "high_res_subdivide_butterfly_3/light_0/sweep_u20"),
    ("centaur0",  "high_res_subdivide_butterfly_3/light_0/sweep_u8"),
    ("centaur0",  "high_res_subdivide_butterfly_3/light_0/sweep_u17"),
    ("centaur5",  "high_res_subdivide_butterfly_3/light_0/sweep_u14"),
    ("centaur5",  "high_res_subdivide_butterfly_3/light_0/sweep_u19"),
    ("david0",    "high_res_subdivide_butterfly_3/light_0/sweep_u17"),
    ("dog0",      "high_res_subdivide_butterfly_3/light_0/sweep_u15"),
    ("dog0",      "high_res_subdivide_butterfly_3/light_0/sweep_u17"),
    ("horse0",    "high_res_subdivide_butterfly_3/light_0/sweep_u8"),
    ("horse10",   "high_res_subdivide_butterfly_3/light_0/sweep_u14"),
    ("michael2",  "high_res_subdivide_butterfly_3/light_0/sweep_u14"),
    ("michael2",  "high_res_subdivide_butterfly_3/light_0/sweep_u17"),
    ("victoria0", "high_res_subdivide_butterfly_3/light_0/sweep_u15"),
    ("wolf0",     "high_res_subdivide_butterfly_4/light_0/sweep_u8"),
]


def compute_bad_mask_for_shape(
    geo_dir: Path,
    violation_thresh: float,
    n_triples: int,
    seed: int,
) -> dict:
    """Return bad_gaussian_indices and stats for one shape."""
    npz_path = geo_dir / "gt_geodesic_filtered.npz"
    if not npz_path.exists():
        return {"status": "missing"}

    d = np.load(str(npz_path))
    geo   = d["geodesic_distances"]   # (S, G)
    src_g = d["source_gaussian_indices"]
    S, G = geo.shape

    rng = np.random.default_rng(seed)
    ii = rng.integers(0, S, n_triples)
    jj = rng.integers(0, S, n_triples)
    kk = rng.integers(0, G, n_triples)

    dik = geo[ii, kk]
    djk = geo[jj, kk]
    dij = geo[ii, src_g[jj]]
    finite = np.isfinite(dik) & np.isfinite(djk) & np.isfinite(dij)
    viol   = np.maximum(dik[finite] - djk[finite] - dij[finite], 0.0)

    viol_mask = viol > violation_thresh
    bad_k     = np.unique(kk[finite][viol_mask]).astype(np.int64)
    n_viol    = int(viol_mask.sum())
    max_viol  = float(viol.max()) if len(viol) else 0.0

    return {
        "status":              "ok",
        "S": S, "G": G,
        "n_finite": int(finite.sum()),
        "n_violations": n_viol,
        "max_viol": max_viol,
        "bad_gaussian_indices": bad_k,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--violation_thresh", type=float, default=1.0,
                    help="Violation magnitude above which Gaussian k is flagged as bad.")
    ap.add_argument("--n_triples", type=int, default=5_000_000,
                    help="Number of random triples to sample per shape.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print(f"violation_thresh={args.violation_thresh}  n_triples={args.n_triples:,}\n")

    summary_rows = []
    for shape, sweep_rel in SHAPES:
        sweep_tag = sweep_rel.split("/")[-1]
        geo_dir   = BASE / shape / sweep_rel / "geodesic_distance"

        print(f"{shape}/{sweep_tag} ...", end=" ", flush=True)
        res = compute_bad_mask_for_shape(geo_dir, args.violation_thresh, args.n_triples, args.seed)

        if res["status"] == "missing":
            print("MISSING gt_geodesic_filtered.npz")
            continue

        n_bad = len(res["bad_gaussian_indices"])
        pct   = 100.0 * n_bad / res["G"]
        print(f"S={res['S']} G={res['G']}  violations={res['n_violations']}  "
              f"bad_gaussians={n_bad} ({pct:.3f}%)  max_viol={res['max_viol']:.3f}")

        out_path = geo_dir / "gt_geodesic_bad_mask.npz"
        np.savez_compressed(
            str(out_path),
            bad_gaussian_indices=res["bad_gaussian_indices"],
            violation_threshold=np.array(args.violation_thresh, dtype=np.float64),
            n_triples_sampled=np.array(args.n_triples, dtype=np.int64),
            n_violations=np.array(res["n_violations"], dtype=np.int64),
        )
        print(f"  → {out_path}", flush=True)

        summary_rows.append((shape, sweep_tag, res["S"], res["G"], n_bad, res["n_violations"], res["max_viol"]))

    print("\n=== Summary ===")
    print(f"{'Shape':12s} {'Sweep':10s}  {'S':4s}  {'G':7s}  {'BadG':5s}  {'Viols':6s}  {'max_viol':8s}")
    for shape, tag, S, G, n_bad, n_viol, mx in summary_rows:
        print(f"  {shape:12s}/{tag:8s}  {S:4d}  {G:7d}  {n_bad:5d}  {n_viol:6d}  {mx:.3f}")
    print("\nDone.")


if __name__ == "__main__":
    main()
