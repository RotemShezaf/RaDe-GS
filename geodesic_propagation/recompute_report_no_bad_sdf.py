#!/usr/bin/env python3
"""
Post-process existing run_eval_propagation.py outputs to exclude points with
inf/nan SDF from the report.

Walks every propagation_debug.npz under a root directory, locates the matching
SDF PLY in the source Gaussian dir, overwrites `distances[bad_sdf] = inf`,
re-saves the NPZ with `bad_sdf_mask`, and regenerates propagation_debug.csv
and propagation_debug_plots.png with the same layout as run_eval_propagation.py.

A per-shape `propagation_summary.txt` is also written and a top-level
`recompute_summary.csv` is appended to the root.

Usage:
    python geodesic_propagation/recompute_report_no_bad_sdf.py \
        --root geodesic_propagation/eval_propagation_debug/tosca_subdivide_sdf \
        --train_data_root TrainData
"""
from __future__ import annotations
import argparse
import csv
import sys
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_sdf_from_ply(ply_path: Path) -> np.ndarray:
    from plyfile import PlyData
    pd = PlyData.read(str(ply_path))
    return np.asarray(pd['vertex']['sdf']).reshape(-1)


def resolve_gaussian_dir(npz_path: Path, root: Path, train_data_root: Path) -> Path:
    """
    Map e.g.
      {root}/{model_name}/{texture}/{shape}/{resolution}/{light}/{sweep}/propagation_debug.npz
    to
      {train_data_root}/TOSCA/SyntheticColmapData/{texture}/{shape}/{resolution}/{light}/{sweep}/output
    Polynomial paths use a different middle segment; we try both.
    """
    rel = npz_path.parent.relative_to(root)
    parts = rel.parts
    # Expect at least: model_name / texture / shape / resolution / light / sweep
    if len(parts) < 6:
        raise ValueError(f"Unexpected path depth: {npz_path}")
    _model_name, *tail = parts
    candidates = [
        train_data_root / 'TOSCA' / 'SyntheticColmapData' / Path(*tail),
        train_data_root / 'TOSCA' / 'SyntheticColmapData' / Path(*tail) / 'output',
        train_data_root / 'Polynomial' / 'SyntheticColmapData' / Path(*tail),
        train_data_root / 'Polynomial' / 'SyntheticColmapData' / Path(*tail) / 'output',
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not resolve gaussian_dir for {npz_path}. Tried: {[str(c) for c in candidates]}"
    )


def find_sdf_ply(gaussian_dir: Path, filename: str) -> Path:
    """Search common iteration folders for the SDF PLY."""
    iter_dirs = sorted((gaussian_dir / 'point_cloud').glob('iteration_*'),
                       key=lambda p: int(p.name.split('_')[1]))
    if not iter_dirs:
        raise FileNotFoundError(f"No point_cloud/iteration_* under {gaussian_dir}")
    for it in reversed(iter_dirs):  # try newest first
        candidate = it / filename
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No {filename} found under {gaussian_dir}")


def regenerate_plots(out_dir: Path, gaussian_dir: Path,
                     pred_v: np.ndarray, gt_v: np.ndarray,
                     n_visited_nbrs_arr: np.ndarray,
                     abs_err: np.ndarray, mae: float, r2: float,
                     model_name: str, N: int, visited_count: int) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    signed_err = pred_v - gt_v

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(
        f"FM Propagation (recomputed, bad-SDF excluded): {model_name}\n"
        f"Scene: {gaussian_dir.name} | N={N:,} | visited={visited_count} | "
        f"MAE={mae:.6f} | R²={r2:.4f}",
        fontsize=13,
    )

    ax = axes[0, 0]
    vmax = max(int(n_visited_nbrs_arr.max()) if len(n_visited_nbrs_arr) else 1, 1)
    sc = ax.scatter(gt_v, pred_v, s=4, alpha=0.3, c=n_visited_nbrs_arr,
                    cmap="viridis", vmin=0, vmax=vmax)
    lim = [min(gt_v.min(), pred_v.min()) * 0.95, max(gt_v.max(), pred_v.max()) * 1.05]
    ax.plot(lim, lim, "k--", linewidth=0.8, label="y=x")
    ax.set_title("Predicted vs GT (color = #visited nbrs)")
    ax.set_xlabel("GT distance"); ax.set_ylabel("FM predicted distance")
    ax.legend(fontsize=8)
    plt.colorbar(sc, ax=ax, label="#vis nbrs")

    ax = axes[0, 1]
    ax.scatter(n_visited_nbrs_arr, abs_err, s=4, alpha=0.3, c="coral")
    ax.set_title("Absolute error vs #visited neighbors")
    ax.set_xlabel("#visited neighbors"); ax.set_ylabel("|pred - GT|")

    ax = axes[1, 0]
    ax.scatter(gt_v, signed_err, s=4, alpha=0.3, c="darkred")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_title("Signed error (pred - GT) vs GT distance")
    ax.set_xlabel("GT distance"); ax.set_ylabel("pred - GT")

    ax = axes[1, 1]
    ax.hist(abs_err, bins=80, color="coral", edgecolor="black", alpha=0.8)
    ax.axvline(mae, color="red", linestyle="--", label=f"MAE={mae:.4f}")
    ax.axvline(np.median(abs_err), color="green", linestyle=":",
               label=f"med={np.median(abs_err):.4f}")
    ax.set_title("Absolute error distribution")
    ax.set_xlabel("|pred - GT|"); ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_dir / "propagation_debug_plots.png", dpi=150)
    plt.close()


def process_one(npz_path: Path, root: Path, train_data_root: Path,
                sdf_filename: str, n_bins: int = 15) -> dict:
    out_dir = npz_path.parent
    print(f"\n=== {npz_path.relative_to(root)} ===", flush=True)

    gaussian_dir = resolve_gaussian_dir(npz_path, root, train_data_root)
    sdf_ply = find_sdf_ply(gaussian_dir, sdf_filename)
    print(f"  gaussian_dir = {gaussian_dir}")
    print(f"  sdf_ply      = {sdf_ply}")

    d = np.load(npz_path, allow_pickle=True)
    distances = np.array(d['distances'], dtype=np.float64)
    gt_dists = np.array(d['gt_dists'], dtype=np.float64)
    source_indices = np.array(d['source_indices']).tolist()
    N = len(distances)

    sdf = load_sdf_from_ply(sdf_ply)
    if len(sdf) != N:
        raise ValueError(f"SDF length {len(sdf)} != distances length {N} for {npz_path}")
    bad_sdf_mask = ~np.isfinite(sdf)
    n_bad = int(bad_sdf_mask.sum())
    n_visited_bad = int((bad_sdf_mask & np.isfinite(distances)).sum())
    print(f"  bad-SDF: {n_bad}/{N} ({100*n_bad/N:.2f}%); "
          f"of those, {n_visited_bad} had been visited by FM")

    distances[bad_sdf_mask] = np.inf
    visited_mask = np.isfinite(distances)
    visited_count = int(visited_mask.sum())

    # ── Recompute report (mirrors steps 8-13 of run_eval_propagation.py) ──
    valid = visited_mask & np.isfinite(gt_dists) & (gt_dists > 0)
    for si in source_indices:
        if 0 <= si < N:
            valid[si] = False
    valid_idx = np.where(valid)[0]

    if len(valid_idx) == 0:
        print("  WARNING: no valid comparison points after filtering")
        return {'npz': str(npz_path), 'N': N, 'bad_sdf': n_bad, 'visited': visited_count,
                'valid': 0, 'mae': float('nan'), 'rmse': float('nan'), 'r2': float('nan')}

    pred_v = distances[valid_idx].astype(np.float64)
    gt_v = gt_dists[valid_idx]
    abs_err = np.abs(pred_v - gt_v)
    rel_err = abs_err / np.maximum(gt_v, 1e-10)
    signed_err = pred_v - gt_v

    # n_visited_nbrs / n_ring_nbrs: we don't have ring_neighbors here, so we
    # carry the values from the original CSV. Fall back to zeros if absent.
    csv_path_orig = out_dir / "propagation_debug.csv"
    n_vis = np.zeros(N, dtype=np.int32)
    n_ring = np.zeros(N, dtype=np.int32)
    if csv_path_orig.exists():
        try:
            import pandas as pd
            df = pd.read_csv(csv_path_orig)
            idx = df['point_idx'].to_numpy().astype(np.int64)
            n_vis[idx] = df['n_visited_nbrs'].to_numpy().astype(np.int32)
            n_ring[idx] = df['n_ring_nbrs'].to_numpy().astype(np.int32)
        except Exception as e:
            print(f"  WARN: could not read original CSV for nbr counts: {e}")
    n_visited_nbrs_arr = n_vis[valid_idx]
    n_ring_nbrs_arr = n_ring[valid_idx]

    # Save CSV (same columns as run_eval_propagation.py)
    csv_path = out_dir / "propagation_debug.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point_idx", "gt_dist", "pred_dist", "abs_err", "rel_err",
                    "signed_err", "n_visited_nbrs", "n_ring_nbrs"])
        for i, pid in enumerate(valid_idx):
            w.writerow([int(pid), float(gt_v[i]), float(pred_v[i]),
                        float(abs_err[i]), float(rel_err[i]), float(signed_err[i]),
                        int(n_visited_nbrs_arr[i]), int(n_ring_nbrs_arr[i])])
    print(f"  wrote {len(valid_idx)} rows -> {csv_path}")

    # Summary stats
    mae = float(abs_err.mean())
    rmse = float(np.sqrt(np.mean((pred_v - gt_v) ** 2)))
    med_ae = float(np.median(abs_err))
    p90 = float(np.percentile(abs_err, 90))
    p95 = float(np.percentile(abs_err, 95))
    p99 = float(np.percentile(abs_err, 99))
    ss_res = float(np.sum((pred_v - gt_v) ** 2))
    ss_tot = float(np.sum((gt_v - gt_v.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-10)
    corr = float(np.corrcoef(gt_v, pred_v)[0, 1]) if len(gt_v) > 2 else float('nan')
    bias = float(signed_err.mean())

    summary_lines = [
        f"Recomputed FM propagation report (bad-SDF excluded)",
        f"NPZ:           {npz_path}",
        f"Gaussian dir:  {gaussian_dir}",
        f"SDF PLY:       {sdf_ply}",
        f"N total:       {N}",
        f"Bad SDF:       {n_bad} ({100*n_bad/N:.2f}%) — set to inf",
        f"Visited:       {visited_count} ({100*visited_count/N:.2f}%)",
        f"Valid points:  {len(valid_idx)}",
        f"MAE:           {mae:.8f}",
        f"RMSE:          {rmse:.8f}",
        f"Median AE:     {med_ae:.8f}",
        f"P90 AE:        {p90:.8f}",
        f"P95 AE:        {p95:.8f}",
        f"P99 AE:        {p99:.8f}",
        f"Mean bias:     {bias:+.8f}",
        f"Mean rel err:  {rel_err.mean():.4%}",
        f"Pearson corr:  {corr:.6f}",
        f"R² score:      {r2:.6f}",
    ]
    (out_dir / "propagation_summary.txt").write_text("\n".join(summary_lines) + "\n")
    print("  " + " | ".join(summary_lines[8:13]))

    # NPZ: overwrite with masked distances + bad_sdf_mask
    np.savez(
        npz_path,
        distances=distances,
        gt_dists=gt_dists,
        visited_mask=visited_mask,
        source_indices=np.array(source_indices),
        bad_sdf_mask=bad_sdf_mask,
    )

    # Plots
    try:
        model_name = npz_path.parent.relative_to(root).parts[0]
        regenerate_plots(out_dir, gaussian_dir, pred_v, gt_v,
                         n_visited_nbrs_arr, abs_err, mae, r2,
                         model_name, N, visited_count)
        print(f"  wrote plots -> {out_dir / 'propagation_debug_plots.png'}")
    except Exception as e:
        print(f"  WARN: plot generation failed: {e}")

    return {'npz': str(npz_path.relative_to(root)), 'N': N, 'bad_sdf': n_bad,
            'visited': visited_count, 'valid': len(valid_idx),
            'mae': mae, 'rmse': rmse, 'r2': r2, 'p90': p90, 'p95': p95}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True,
                    help='Root dir containing model_name/.../propagation_debug.npz files')
    ap.add_argument('--train_data_root', type=Path,
                    default=Path('/home/rotem.shezaf/RaDe-GS/TrainData'))
    ap.add_argument('--sdf_filename', type=str, default='centers_sdf_mode_a_k2_rec.ply')
    ap.add_argument('--dry_run', action='store_true',
                    help='List NPZs and resolve paths but do not write files')
    args = ap.parse_args()

    root = args.root.resolve()
    if not root.exists():
        raise SystemExit(f"root does not exist: {root}")
    npzs = sorted(root.rglob('propagation_debug.npz'))
    print(f"Found {len(npzs)} propagation_debug.npz under {root}")

    if args.dry_run:
        for n in npzs:
            try:
                gd = resolve_gaussian_dir(n, root, args.train_data_root.resolve())
                print(f"  OK   {n.relative_to(root)} -> {gd}")
            except Exception as e:
                print(f"  FAIL {n.relative_to(root)}: {e}")
        return

    rows = []
    for n in npzs:
        try:
            rows.append(process_one(n, root, args.train_data_root.resolve(),
                                    args.sdf_filename))
        except Exception as e:
            print(f"  ERROR processing {n}: {e}")
            rows.append({'npz': str(n.relative_to(root)), 'error': str(e)})

    out_csv = root / 'recompute_summary.csv'
    if rows:
        keys = sorted({k for r in rows for k in r.keys()})
        with open(out_csv, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"\nWrote summary -> {out_csv}")


if __name__ == '__main__':
    main()
