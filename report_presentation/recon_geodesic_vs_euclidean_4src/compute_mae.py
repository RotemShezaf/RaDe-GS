#!/usr/bin/env python3
"""
4-source-min MAE: geodesic (on reconstructed mesh) vs Euclidean baseline.

For every TOSCA shape that has a gt_geodesic_recon.npz, this samples 100 random
combinations of 4 sources.  For each combination it builds two per-Gaussian
distance fields by taking the element-wise MIN over the 4 chosen sources:

  geo_min[g] = min_s  geodesic_distances[s, g]              (recon-mesh geodesic)
  euc_min[g] = min_s  || gaussian_positions[g]
                          - gaussian_positions[src_gauss[s]] ||   (Euclidean)

Both fields are ~0 at each source Gaussian, so they are directly comparable.
MAE for a combination = mean(|geo_min - euc_min|) over Gaussians where geo_min
is finite (the ~0.4% of Gaussians outside the mesh main component are dropped,
i.e. "ignore infs").

Outputs (written next to this script):
  per_shape_summary.csv      one row per shape: mean/std/median/min/max MAE
  per_combination_mae.csv    one row per (shape, combination)
and prints a summary table.
"""
from __future__ import annotations

import csv
from itertools import combinations
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
N_COMBOS = 100
K_SOURCES = 4
SEED = 1234

TOSCA_ROOT = Path(
    "/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"
)
OUT_DIR = Path(__file__).resolve().parent
# ---------------------------------------------------------------------------


def find_recon_files() -> list[Path]:
    return sorted(TOSCA_ROOT.glob(
        "*/high_res_subdivide_butterfly_*/light_*/sweep_*/"
        "geodesic_distance/gt_geodesic_recon.npz"
    ))


def shape_sweep(path: Path) -> tuple[str, str]:
    # .../ncc_3d_texture/<shape>/.../light_X/<sweep>/geodesic_distance/file.npz
    parts = path.parts
    i = parts.index("ncc_3d_texture")
    return parts[i + 1], parts[i + 4]


def combo_mae(geo: np.ndarray, euc: np.ndarray, combo: tuple[int, ...]) -> tuple[float, int]:
    """Return (MAE, n_valid) for one source combination."""
    geo_min = geo[list(combo)].min(axis=0)          # (G,)
    euc_min = euc[list(combo)].min(axis=0)          # (G,)
    valid = ~np.isinf(geo_min)                      # drop ONLY infs; no other filtering
    diff = np.abs(geo_min[valid] - euc_min[valid])
    return float(diff.mean()), int(valid.sum())


def process_shape(path: Path, rng: np.random.Generator):
    d = np.load(str(path), allow_pickle=True)
    geo = d["geodesic_distances"].astype(np.float64)          # (S, G)
    gpos = d["gaussian_positions"].astype(np.float64)         # (G, 3)
    src_gi = d["source_gaussian_indices"].astype(np.int64)    # (S,)
    S, G = geo.shape

    # Per-source Euclidean field: distance from the source Gaussian to all Gaussians.
    src_pos = gpos[src_gi]                                    # (S, 3)
    euc = np.linalg.norm(gpos[None, :, :] - src_pos[:, None, :], axis=2)  # (S, G)

    # Sample N_COMBOS distinct combinations of K_SOURCES out of S.
    all_combos = list(combinations(range(S), K_SOURCES))
    n_take = min(N_COMBOS, len(all_combos))
    sel = rng.choice(len(all_combos), size=n_take, replace=False)
    combos = [all_combos[i] for i in sel]

    maes, nvalids = [], []
    for c in combos:
        m, nv = combo_mae(geo, euc, c)
        maes.append(m)
        nvalids.append(nv)
    maes = np.asarray(maes)

    inf_frac = float(np.isinf(geo).mean())
    return {
        "n_sources": S,
        "n_gaussians": G,
        "n_combos": n_take,
        "inf_frac": inf_frac,
        "mae_mean": float(maes.mean()),
        "mae_std": float(maes.std()),
        "mae_median": float(np.median(maes)),
        "mae_min": float(maes.min()),
        "mae_max": float(maes.max()),
        "mean_n_valid": float(np.mean(nvalids)),
        "_combos": combos,
        "_maes": maes,
        "_nvalids": nvalids,
    }


def main() -> None:
    files = find_recon_files()
    if not files:
        raise SystemExit(f"No gt_geodesic_recon.npz found under {TOSCA_ROOT}")

    print(f"Found {len(files)} reconstructed-geodesic file(s).")
    print(f"Sampling {N_COMBOS} combinations of {K_SOURCES} sources "
          f"(seed={SEED}); MAE = geodesic_min vs euclidean_min, ignoring infs.\n")

    rng = np.random.default_rng(SEED)
    summary_rows = []
    per_combo_rows = []

    for f in files:
        shape, sweep = shape_sweep(f)
        res = process_shape(f, rng)
        summary_rows.append({
            "shape": shape, "sweep": sweep,
            "n_sources": res["n_sources"], "n_gaussians": res["n_gaussians"],
            "n_combos": res["n_combos"], "inf_frac": res["inf_frac"],
            "mae_mean": res["mae_mean"], "mae_std": res["mae_std"],
            "mae_median": res["mae_median"], "mae_min": res["mae_min"],
            "mae_max": res["mae_max"], "mean_n_valid": res["mean_n_valid"],
        })
        for ci, (combo, mae, nv) in enumerate(
                zip(res["_combos"], res["_maes"], res["_nvalids"])):
            per_combo_rows.append({
                "shape": shape, "sweep": sweep, "combo_id": ci,
                "src0": combo[0], "src1": combo[1],
                "src2": combo[2], "src3": combo[3],
                "mae": float(mae), "n_valid": nv,
            })

    # ---- write CSVs --------------------------------------------------------
    summary_csv = OUT_DIR / "per_shape_summary.csv"
    with open(summary_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    combo_csv = OUT_DIR / "per_combination_mae.csv"
    with open(combo_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_combo_rows[0].keys()))
        w.writeheader()
        w.writerows(per_combo_rows)

    # ---- printed summary table --------------------------------------------
    hdr = (f"{'shape':<10} {'sweep':<10} {'#src':>4} {'#gauss':>8} "
           f"{'#cmb':>4} {'MAE mean':>9} {'± std':>8} {'median':>8} "
           f"{'min':>7} {'max':>7} {'inf%':>6}")
    print(hdr)
    print("-" * len(hdr))
    for r in summary_rows:
        print(f"{r['shape']:<10} {r['sweep']:<10} {r['n_sources']:>4} "
              f"{r['n_gaussians']:>8} {r['n_combos']:>4} "
              f"{r['mae_mean']:>9.4f} {r['mae_std']:>8.4f} "
              f"{r['mae_median']:>8.4f} {r['mae_min']:>7.4f} "
              f"{r['mae_max']:>7.4f} {100*r['inf_frac']:>5.2f}%")

    overall = np.array([r["mae_mean"] for r in summary_rows])
    print("-" * len(hdr))
    print(f"Overall mean MAE across {len(summary_rows)} shapes: "
          f"{overall.mean():.4f} (std {overall.std():.4f})")
    print(f"\nWrote:\n  {summary_csv}\n  {combo_csv}")


if __name__ == "__main__":
    main()
