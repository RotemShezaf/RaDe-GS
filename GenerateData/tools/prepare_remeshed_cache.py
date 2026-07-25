#!/usr/bin/env python3
"""Pre-pass utility: build the CGAL/pymeshlab isotropic-remesh cache once per
unique (shape, subdivide_steps, butterfly) tuple referenced by a Gaussian-
sources txt file.

Run sequentially *before* the parallel embedded-mesh build to avoid races
where multiple sweeps of the same shape would otherwise concurrently rebuild
the same ``*_remeshed_*.ply`` cache entry.

Usage:
    python -m GenerateData.tools.prepare_remeshed_cache \
        --sources_txt DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt \
        --data_root TrainData/TOSCA/processed
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make the project importable when run as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from GenerateData.compute_gaussian_geodesic_distances_tosca import (  # noqa: E402
    detect_subdivide_steps_from_path,
    find_subdivided_gt_mesh,
)
from GenerateData.utils.mesh_subdivision import (  # noqa: E402
    find_cached_remeshed_mesh,
    load_or_create_remeshed_mesh,
)


def _extract_shape(gauss_out: str) -> str | None:
    """Mirror the shell launcher's regex: ``*_texture/<shape>/``."""
    import re
    m = re.search(r"[^/]+_texture/([a-z]+\d+)/", gauss_out)
    return m.group(1) if m else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sources_txt", required=True)
    ap.add_argument("--data_root", default="TrainData/TOSCA/processed")
    ap.add_argument("--mesh_resolution", default="high_res")
    ap.add_argument("--target_edge_length", type=float, default=None)
    ap.add_argument("--max_hausdorff", type=float, default=None)
    ap.add_argument("--feature_angle_deg", type=float, default=30.0)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    sources_txt = Path(args.sources_txt)
    if not sources_txt.is_file():
        print(f"ERROR: sources_txt not found: {sources_txt}", file=sys.stderr)
        return 2

    # Collect unique (shape, subdivide_steps, butterfly) tuples that actually
    # have a subdivided source mesh on disk.
    seen: set[tuple[str, int, bool]] = set()
    for line in sources_txt.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        shape = _extract_shape(line)
        if not shape:
            print(f"  [skip] cannot extract shape from: {line}")
            continue
        steps, butterfly = detect_subdivide_steps_from_path(Path(line))
        if steps <= 0:
            # No subdivision step → nothing to remesh.
            continue
        seen.add((shape, steps, butterfly))

    if not seen:
        print("No (shape, subdivide_steps, butterfly) tuples to remesh — done.")
        return 0

    print(f"Found {len(seen)} unique (shape, subdivide_steps, butterfly) tuple(s).")
    if args.target_edge_length is None and args.max_hausdorff is None:
        print("Remesh params: AUTO (te = 0.9 * mean_edge, h = 5% * te)")
    else:
        print(f"Remesh params: te={args.target_edge_length}, h={args.max_hausdorff}")
    print(f"Force rebuild: {args.force}")
    print()

    n_built = 0
    n_cache_hit = 0
    n_fail = 0
    t_start = time.time()

    for shape, steps, butterfly in sorted(seen):
        kind = "butterfly" if butterfly else "sqrt3"
        cached = find_subdivided_gt_mesh(
            data_root, shape, args.mesh_resolution, steps, butterfly=butterfly
        )
        if cached is None:
            print(f"  [missing] {shape} {kind}_{steps}: no subdivided source mesh on disk")
            n_fail += 1
            continue

        existing = find_cached_remeshed_mesh(
            cached, args.target_edge_length, args.max_hausdorff
        )
        if existing is not None and not args.force:
            print(f"  [cached] {shape} {kind}_{steps}: {existing.name}")
            n_cache_hit += 1
            continue

        print(f"  [build]  {shape} {kind}_{steps}: remeshing {cached.name}")
        t0 = time.time()
        try:
            _, _, out_path, stats = load_or_create_remeshed_mesh(
                source_mesh_path=cached,
                target_edge_length=args.target_edge_length,
                max_hausdorff=args.max_hausdorff,
                feature_angle_deg=args.feature_angle_deg,
                iterations=args.iterations,
                force=args.force,
                verbose=False,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"           FAILED: {exc}")
            n_fail += 1
            continue
        dt = time.time() - t0
        n_built += 1
        print(
            f"           done in {dt:.0f}s "
            f"(F: {stats.get('n_faces_in')} -> {stats.get('n_faces_out')}, "
            f"min_ang: {stats.get('min_angle_deg_in'):.2f}° -> "
            f"{stats.get('min_angle_deg_out'):.2f}°)"
        )
        print(f"           {out_path}")

    elapsed = time.time() - t_start
    print()
    print(f"Remesh pre-pass complete in {elapsed:.0f}s "
          f"({elapsed/60:.1f}m): built={n_built}, cache_hit={n_cache_hit}, failed={n_fail}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
