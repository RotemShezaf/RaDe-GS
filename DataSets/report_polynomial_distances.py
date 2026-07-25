#!/usr/bin/env python3
"""
Report Euclidean distances of Gaussians and geodesic sources from the polynomial
surface for all Gaussian outputs under blue_texture.

For each of the 45 outputs (3 surfaces × 3 levels × 5 lights) the script:
  1. Loads Gaussian positions via load_gaussian_data_cpu.
  2. Loads gt_geodesic.npz to obtain source Gaussian indices.
  3. Projects Gaussian positions onto the analytical polynomial surface using
     project_gaussians_to_surface() and computes Euclidean distances.
  4. Separates source-Gaussian distances from all-Gaussian distances.

Outputs saved to <blue_texture_root>/distance_report/:
  blue_texture_distance_report.csv   — per-output statistics
  blue_texture_distance_histograms.png — histogram grid (3 surfaces × 2 distance types)
  blue_texture_distance_summary.json  — aggregate statistics per surface

Usage:
    python DataSets/report_polynomial_distances.py
    python DataSets/report_polynomial_distances.py --blue_texture_root <path>
    python DataSets/report_polynomial_distances.py --output_dir <path>
"""

import os
import sys
import json
import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
script_dir = str(Path(__file__).resolve().parent)
if script_dir in sys.path:
    sys.path.remove(script_dir)
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from GenerateData.utils.load_utils import (
    load_gaussian_data_cpu,
    find_available_iterations,
)
from GenerateData.utils.geodesic_mesh_utils import project_gaussians_to_surface


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SURFACES = ['Paraboloid', 'Saddle', 'HyperbolicParaboloid']
LEVELS = ['level_02', 'level_03', 'level_04']
LIGHTS = ['light_0', 'light_1', 'light_2', 'light_3', 'light_4']

DEFAULT_BLUE_TEXTURE = (
    'TrainData/Polynomial/SyntheticColmapData/blue_texture'
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compute_surface_dists(positions: np.ndarray, surface_type: str) -> np.ndarray:
    """Euclidean distance of each position from the polynomial surface."""
    proj = project_gaussians_to_surface(positions.astype(np.float64), surface_type)
    return np.linalg.norm(positions.astype(np.float64) - proj, axis=1)


def _percentiles(arr: np.ndarray) -> Dict:
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return {k: None for k in ['mean', 'median', 'p90', 'p95', 'p99', 'max', 'n_finite', 'n_inf']}
    return {
        'mean':     float(np.mean(finite)),
        'median':   float(np.median(finite)),
        'p90':      float(np.percentile(finite, 90)),
        'p95':      float(np.percentile(finite, 95)),
        'p99':      float(np.percentile(finite, 99)),
        'max':      float(np.max(finite)),
        'n_finite': int(len(finite)),
        'n_inf':    int(np.sum(~np.isfinite(arr))),
    }


def process_output(
    output_dir: Path,
    surface_type: str,
    level: str,
    light: str,
) -> Optional[Dict]:
    """
    Process one Gaussian output folder.

    Returns a dict with statistics, or None if the output cannot be loaded.
    """
    if not output_dir.exists():
        return None

    # Load Gaussian positions
    try:
        iters = find_available_iterations(output_dir)
        if not iters:
            warnings.warn(f"No iterations found in {output_dir}, skipping.")
            return None
        iteration = max(iters)
        gaussian_data = load_gaussian_data_cpu(output_dir, iteration, load_sh_features=False)
        positions = gaussian_data.get_xyz().astype(np.float64)
    except Exception as exc:
        warnings.warn(f"Could not load Gaussian data from {output_dir}: {exc}")
        return None

    # Load geodesic data
    geo_path = output_dir / 'geodesic_distance' / 'gt_geodesic.npz'
    source_dists = None
    n_sources = 0
    n_sources_inf = 0
    if geo_path.exists():
        try:
            geo = np.load(str(geo_path), allow_pickle=True)
            src_gauss_idx = geo['source_gaussian_indices'].astype(int)
            n_sources = len(src_gauss_idx)
            # Clamp indices within range (safety guard for stale files)
            valid_src = src_gauss_idx[src_gauss_idx < len(positions)]
            if len(valid_src) < n_sources:
                warnings.warn(
                    f"{output_dir}: {n_sources - len(valid_src)} source indices "
                    "out of range — they will be skipped."
                )
            if len(valid_src):
                source_positions = positions[valid_src]
                source_dists = _compute_surface_dists(source_positions, surface_type)
        except Exception as exc:
            warnings.warn(f"Could not load geodesic data from {geo_path}: {exc}")
    else:
        warnings.warn(f"No gt_geodesic.npz found at {geo_path}.")

    # Compute all-Gaussian distances
    gauss_dists = _compute_surface_dists(positions, surface_type)

    row = {
        'surface': surface_type,
        'level': level,
        'light': light,
        'output_dir': str(output_dir),
        'iteration': iteration,
        'n_gaussians': len(positions),
        'n_sources': n_sources,
        # Gaussian distances
        'gauss_dist_mean':   float(np.mean(gauss_dists)),
        'gauss_dist_median': float(np.median(gauss_dists)),
        'gauss_dist_p90':    float(np.percentile(gauss_dists, 90)),
        'gauss_dist_p95':    float(np.percentile(gauss_dists, 95)),
        'gauss_dist_p99':    float(np.percentile(gauss_dists, 99)),
        'gauss_dist_max':    float(np.max(gauss_dists)),
        'gauss_dist_above_0.05': int(np.sum(gauss_dists > 0.05)),
        'gauss_dist_above_0.08': int(np.sum(gauss_dists > 0.08)),
        'gauss_dist_above_0.10': int(np.sum(gauss_dists > 0.10)),
        # Source distances
        'src_dist_mean':   float(np.mean(source_dists)) if source_dists is not None else None,
        'src_dist_median': float(np.median(source_dists)) if source_dists is not None else None,
        'src_dist_p95':    float(np.percentile(source_dists, 95)) if source_dists is not None else None,
        'src_dist_max':    float(np.max(source_dists)) if source_dists is not None else None,
        'src_above_0.05':  int(np.sum(source_dists > 0.05)) if source_dists is not None else None,
        'src_above_0.08':  int(np.sum(source_dists > 0.08)) if source_dists is not None else None,
        'src_above_0.10':  int(np.sum(source_dists > 0.10)) if source_dists is not None else None,
    }

    # Attach raw arrays for histogram plotting (not saved to CSV)
    row['_gauss_dists'] = gauss_dists
    row['_source_dists'] = source_dists

    return row


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Report surface distances for blue_texture Gaussian outputs."
    )
    parser.add_argument(
        '--blue_texture_root',
        type=str,
        default=None,
        help=(
            f"Root directory of blue_texture dataset "
            f"(default: <project_root>/{DEFAULT_BLUE_TEXTURE})"
        ),
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default=None,
        help=(
            "Directory to save the report files "
            "(default: <blue_texture_root>/distance_report)"
        ),
    )
    return parser.parse_args()


def main():
    args = parse_args()

    blue_root = Path(args.blue_texture_root) if args.blue_texture_root else (
        project_root / DEFAULT_BLUE_TEXTURE
    )
    out_dir = Path(args.output_dir) if args.output_dir else (
        blue_root / 'distance_report'
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Blue texture root : {blue_root}")
    print(f"Report output dir : {out_dir}")
    print()

    rows: List[Dict] = []

    for surface in SURFACES:
        for level in LEVELS:
            for light in LIGHTS:
                output_path = blue_root / surface / level / light / 'output'
                print(f"  Processing {surface}/{level}/{light} ...", end=' ', flush=True)
                row = process_output(output_path, surface, level, light)
                if row is None:
                    print("SKIPPED (missing)")
                    continue
                print(
                    f"N={row['n_gaussians']}, "
                    f"gauss_median={row['gauss_dist_median']:.4f}, "
                    f"src_median="
                    + (f"{row['src_dist_median']:.4f}" if row['src_dist_median'] is not None else "n/a")
                )
                rows.append(row)

    if not rows:
        print("\nNo outputs found. Check blue_texture_root path.")
        return

    # ── CSV ────────────────────────────────────────────────────────
    csv_fields = [k for k in rows[0].keys() if not k.startswith('_')]
    csv_path = out_dir / 'blue_texture_distance_report.csv'
    with open(csv_path, 'w') as f:
        f.write(','.join(csv_fields) + '\n')
        for row in rows:
            vals = []
            for k in csv_fields:
                v = row[k]
                vals.append('' if v is None else str(v))
            f.write(','.join(vals) + '\n')
    print(f"\nCSV saved to: {csv_path}")

    # ── Histograms ─────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(
            3, 2, figsize=(14, 12),
            constrained_layout=True,
        )
        fig.suptitle(
            'Euclidean Distance from Polynomial Surface — blue_texture',
            fontsize=14, fontweight='bold',
        )

        for row_idx, surface in enumerate(SURFACES):
            surface_rows = [r for r in rows if r['surface'] == surface]

            # Gaussian distances
            all_gauss = np.concatenate([r['_gauss_dists'] for r in surface_rows])
            ax_gauss = axes[row_idx, 0]
            ax_gauss.hist(all_gauss, bins=80, color='steelblue', edgecolor='none', alpha=0.8)
            ax_gauss.axvline(0.05, color='orange', linestyle='--', linewidth=1.2, label='0.05')
            ax_gauss.axvline(0.08, color='red',    linestyle='--', linewidth=1.2, label='0.08')
            ax_gauss.axvline(0.10, color='darkred', linestyle=':',  linewidth=1.2, label='0.10')
            ax_gauss.set_title(f'{surface} — All Gaussians')
            ax_gauss.set_xlabel('Distance from surface')
            ax_gauss.set_ylabel('Count')
            ax_gauss.legend(fontsize=8)
            pct_above_008 = 100.0 * np.mean(all_gauss > 0.08)
            ax_gauss.text(
                0.98, 0.95, f'>{0.08:.2f}: {pct_above_008:.1f}%',
                transform=ax_gauss.transAxes, ha='right', va='top', fontsize=8,
                color='red',
            )

            # Source distances
            src_dists_list = [r['_source_dists'] for r in surface_rows if r['_source_dists'] is not None]
            ax_src = axes[row_idx, 1]
            if src_dists_list:
                all_src = np.concatenate(src_dists_list)
                ax_src.hist(all_src, bins=60, color='seagreen', edgecolor='none', alpha=0.8)
                ax_src.axvline(0.05, color='orange', linestyle='--', linewidth=1.2, label='0.05')
                ax_src.axvline(0.08, color='red',    linestyle='--', linewidth=1.2, label='0.08')
                ax_src.axvline(0.10, color='darkred', linestyle=':',  linewidth=1.2, label='0.10')
                pct_src_above_008 = 100.0 * np.mean(all_src > 0.08)
                ax_src.text(
                    0.98, 0.95, f'>{0.08:.2f}: {pct_src_above_008:.1f}%',
                    transform=ax_src.transAxes, ha='right', va='top', fontsize=8,
                    color='red',
                )
            else:
                ax_src.text(0.5, 0.5, 'No geodesic data', ha='center', va='center',
                            transform=ax_src.transAxes)
            ax_src.set_title(f'{surface} — Source Gaussians')
            ax_src.set_xlabel('Distance from surface')
            ax_src.set_ylabel('Count')
            ax_src.legend(fontsize=8)

        png_path = out_dir / 'blue_texture_distance_histograms.png'
        fig.savefig(str(png_path), dpi=150)
        plt.close(fig)
        print(f"Histograms saved to: {png_path}")

    except ImportError:
        print("matplotlib not available — skipping histograms.")

    # ── JSON summary ───────────────────────────────────────────────
    summary = {}
    for surface in SURFACES:
        surface_rows = [r for r in rows if r['surface'] == surface]
        if not surface_rows:
            continue
        all_gauss = np.concatenate([r['_gauss_dists'] for r in surface_rows])
        src_rows = [r['_source_dists'] for r in surface_rows if r['_source_dists'] is not None]
        all_src = np.concatenate(src_rows) if src_rows else np.array([])

        summary[surface] = {
            'n_outputs': len(surface_rows),
            'total_gaussians': int(sum(r['n_gaussians'] for r in surface_rows)),
            'total_sources': int(sum(r['n_sources'] for r in surface_rows)),
            'gaussian_distances': _percentiles(all_gauss),
            'source_distances': _percentiles(all_src) if len(all_src) else None,
            'fraction_gauss_above': {
                '0.05': float(np.mean(all_gauss > 0.05)),
                '0.08': float(np.mean(all_gauss > 0.08)),
                '0.10': float(np.mean(all_gauss > 0.10)),
            },
            'fraction_src_above': {
                '0.05': float(np.mean(all_src > 0.05)) if len(all_src) else None,
                '0.08': float(np.mean(all_src > 0.08)) if len(all_src) else None,
                '0.10': float(np.mean(all_src > 0.10)) if len(all_src) else None,
            },
        }

    json_path = out_dir / 'blue_texture_distance_summary.json'
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"JSON summary saved to: {json_path}")

    # Brief console summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for surface, info in summary.items():
        gd = info['gaussian_distances']
        sd = info['source_distances']
        print(f"\n{surface}:")
        print(f"  Gaussians  — median={gd['median']:.4f}  p95={gd['p95']:.4f}  "
              f"max={gd['max']:.4f}  >0.08: {info['fraction_gauss_above']['0.08']*100:.1f}%")
        if sd:
            print(f"  Sources    — median={sd['median']:.4f}  p95={sd['p95']:.4f}  "
                  f"max={sd['max']:.4f}  >0.08: {info['fraction_src_above']['0.08']*100:.1f}%")


if __name__ == '__main__':
    main()
