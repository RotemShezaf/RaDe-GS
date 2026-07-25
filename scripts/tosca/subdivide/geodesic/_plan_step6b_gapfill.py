#!/usr/bin/env python
"""Build a gap-fill plan for Step-6b MMP relaunch.

Scans every shape listed in DataSets/configs/.../tosca_all_ncc_3d.txt, derives
the canonical FPS pool (num_sources=64, fps_seed=0) → final source mesh-vertex
indices for slots 0..31, compares against partial files in
``<base>/geodesic_distance_mmp_debug/gt_partial/`` and reports the missing
slots per shape.

Writes JSON to --out:
  [
    {
      "shape": "cat0",
      "sweep": "sweep_u17",
      "base":  "<absolute path>",
      "have":  27,
      "missing_slots":   [3, 7, 19, 23, 30]
    },
    ...
  ]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
SOURCES_TXT = ROOT / "DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"
N_SLOTS = 32
NUM_SOURCES = 64
FPS_SEED = 0


def _load_validator_module():
    spec = importlib.util.spec_from_file_location(
        "validator_step5_step6",
        ROOT / "scripts/tosca/subdivide/geodesic/validate_step5_step6_2026-05-22.py",
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["validator_step5_step6"] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _fps_slots_ordered(embedded_dir: Path, gaussian_positions: np.ndarray) -> np.ndarray | None:
    """Return ordered array (length N_SLOTS) of mesh vertex indices for slots 0..N_SLOTS-1."""
    npz = embedded_dir / "geodesic_mesh_data.npz"
    if not npz.exists():
        return None
    d = np.load(npz, allow_pickle=True)
    V = d["vertices"]
    gvi = d["gaussian_vertex_indices"]
    mcm = d["main_component_vertex_mask"] if "main_component_vertex_mask" in d.files else None

    sys.path.insert(0, str(ROOT))
    from GenerateData.compute_gaussian_geodesic_distances_tosca import (  # noqa: E402
        select_sources_near_gaussians,
    )
    from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (  # noqa: E402
        find_closest_mesh_vertices,
    )
    from scipy.spatial import KDTree  # noqa: E402

    _, src_pos = select_sources_near_gaussians(
        mesh_vertices=V,
        gaussian_positions=gaussian_positions,
        num_sources=NUM_SOURCES,
        gaussian_vertex_indices=gvi,
        gaussian_main_component_mask=mcm,
        fps_seed=FPS_SEED,
    )
    _, gauss_idx = KDTree(gaussian_positions).query(src_pos)
    final_idx, _ = find_closest_mesh_vertices(
        gaussian_centers=gaussian_positions[gauss_idx.astype(np.intp)],
        mesh_vertices=V,
    )
    return np.asarray(final_idx)[:N_SLOTS]


def _gaussian_positions_from_partial(partial_dir: Path) -> np.ndarray | None:
    if not partial_dir.exists():
        return None
    for f in sorted(partial_dir.glob("sources_batch_*.npz")):
        try:
            d = np.load(f, allow_pickle=True)
            if "gaussian_positions" in d.files:
                return np.asarray(d["gaussian_positions"], dtype=np.float64)
        except Exception:
            continue
    return None


def _gaussian_positions_from_pcd(base: Path) -> np.ndarray | None:
    """Fallback: read gaussian_positions from the colmap point cloud if no partial exists."""
    # geodesic_mesh_data.npz embeds gaussian_vertex_indices → V[idx] *is* the
    # gaussian position (with embedded-mode snap). Use that as last resort.
    npz = base / "geodesic_distance/embedded_mesh/geodesic_mesh_data.npz"
    if not npz.exists():
        return None
    d = np.load(npz, allow_pickle=True)
    V = d["vertices"]
    gvi = d["gaussian_vertex_indices"]
    return np.asarray(V[gvi.astype(np.intp)], dtype=np.float64)


def _observed_source_vertices(partial_dir: Path) -> set[int]:
    obs: set[int] = set()
    if not partial_dir.exists():
        return obs
    for f in sorted(partial_dir.glob("sources_batch_*.npz")):
        try:
            d = np.load(f, allow_pickle=True)
            for v in d["source_indices"]:
                obs.add(int(v))
        except Exception:
            continue
    return obs


def _iter_bases(shapes_filter: set[str] | None):
    for line in SOURCES_TXT.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        base = Path(line)
        parts = base.parts
        try:
            shape = parts[parts.index("ncc_3d_texture") + 1]
        except (ValueError, IndexError):
            continue
        sweep = base.name
        key = f"{shape}|{sweep}"
        if shapes_filter is not None and key not in shapes_filter:
            continue
        yield shape, sweep, base


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--shapes", default="",
                    help="comma-separated 'shape|sweep' filter; empty = all")
    args = ap.parse_args()

    shapes_filter = set(s for s in args.shapes.split(",") if s) or None

    plan = []
    for shape, sweep, base in _iter_bases(shapes_filter):
        embedded_dir = base / "geodesic_distance/embedded_mesh"
        mmp_partial = base / "geodesic_distance_mmp_debug/gt_partial"

        g_pos = _gaussian_positions_from_partial(mmp_partial)
        if g_pos is None:
            g_pos = _gaussian_positions_from_pcd(base)
        if g_pos is None:
            print(f"  [skip] {shape}/{sweep}: no gaussian_positions source")
            continue

        try:
            slot_vertices = _fps_slots_ordered(embedded_dir, g_pos)
        except Exception as e:
            print(f"  [skip] {shape}/{sweep}: FPS pool failed: {e}")
            continue
        if slot_vertices is None:
            print(f"  [skip] {shape}/{sweep}: no embedded mesh")
            continue

        observed = _observed_source_vertices(mmp_partial)
        missing_slots = [k for k in range(N_SLOTS) if int(slot_vertices[k]) not in observed]
        have = N_SLOTS - len(missing_slots)
        plan.append({
            "shape": shape,
            "sweep": sweep,
            "base":  str(base),
            "have":  have,
            "missing_slots": missing_slots,
        })
        flag = "OK " if have == N_SLOTS else "GAP"
        print(f"  {flag} {shape}/{sweep:<14}  have={have:>2}/{N_SLOTS}  missing={len(missing_slots)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2))
    total_missing = sum(len(p["missing_slots"]) for p in plan)
    print(f"\ntotal missing slots across {len(plan)} shapes: {total_missing}")
    print(f"plan written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
