#!/usr/bin/env python3
"""Compute ground-truth per-Gaussian SDF for polynomial surfaces.

For every Gaussian center in ``point_cloud.ply`` the GT signed distance to the
analytic polynomial surface ``z = f(x, y)`` is computed by:

1. Projecting the center onto the closest point of the surface using the exact
   analytical solver ``project_gaussians_to_surface`` (Cardano / degree-5 roots
   / Newton, depending on surface).
2. Evaluating the surface outward normal at the projected point.
3. Signing the Euclidean distance by ``sign((center - proj) . normal)``:
   positive => center is on the outward side, negative => inside.

This is the same recipe used by ``sdf_analysis/test_sdf_accuracy.py`` for its
analytic GT, factored out here to write a standalone ``gt_sdf.ply`` next to each
``point_cloud.ply``.

The result is written as ``gt_sdf.ply`` (x, y, z, sdf  -- all float32, same
layout as ``centers_sdf.ply``) inside each ``iteration_<N>/`` folder.

Usage::

    # All polynomial iteration_30000 folders (default):
    python GenerateData/compute_gt_sdf_polynomial.py

    # A single model output dir:
    python GenerateData/compute_gt_sdf_polynomial.py \
        -m TrainData/Polynomial/SyntheticColmapData/blue_texture/Saddle/level_02/light_0/output

    # Different iteration / overwrite existing:
    python GenerateData/compute_gt_sdf_polynomial.py --iteration 30000 --overwrite
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

# Make GenerateData/utils importable regardless of CWD.
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from utils.geodesic_mesh_utils import project_gaussians_to_surface  # noqa: E402

SURFACE_TYPES = ("Paraboloid", "Saddle", "HyperbolicParaboloid")
DEFAULT_ROOT = _HERE.parent / "TrainData" / "Polynomial" / "SyntheticColmapData"


# ---------------------------------------------------------------------------
# Surface geometry
# ---------------------------------------------------------------------------

def surface_outward_normal(proj: np.ndarray, surface_type: str) -> np.ndarray:
    """Outward unit normal of z = f(x, y) at projected points (N, 3).

    Normal of z - f(x, y) = 0 is (-f_x, -f_y, 1), normalised. The +z convention
    makes it the outward normal (matches test_sdf_accuracy.py)."""
    px, py = proj[:, 0], proj[:, 1]
    if surface_type == "Paraboloid":          # f = x^2 + y^2
        nx, ny = -2.0 * px, -2.0 * py
    elif surface_type == "Saddle":            # f = x^2 - y^2
        nx, ny = -2.0 * px, 2.0 * py
    elif surface_type == "HyperbolicParaboloid":  # f = x^2 - y^2 + xy
        nx = -(2.0 * px + py)
        ny = -(px - 2.0 * py)
    else:
        raise ValueError(f"Unknown surface_type: {surface_type!r}")
    nz = np.ones(len(px), dtype=np.float64)
    n = np.stack([np.asarray(nx, np.float64), np.asarray(ny, np.float64), nz], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return n


def gt_sdf_polynomial(xyz: np.ndarray, surface_type: str) -> np.ndarray:
    """Analytical signed distance to a polynomial surface (N,) float32."""
    projected = project_gaussians_to_surface(xyz, surface_type)
    diff = xyz.astype(np.float64) - projected.astype(np.float64)
    dist = np.linalg.norm(diff, axis=1)
    normal = surface_outward_normal(projected, surface_type)
    dot = np.einsum("ij,ij->i", diff, normal)
    sign = np.sign(dot)
    sign[sign == 0] = 1.0
    return (sign * dist).astype(np.float32)


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------

def load_xyz(ply_path: Path) -> np.ndarray:
    p = PlyData.read(str(ply_path))
    v = p["vertex"]
    return np.stack([np.array(v["x"]), np.array(v["y"]), np.array(v["z"])], axis=1)


def save_sdf_ply(out_path: Path, xyz: np.ndarray, sdf: np.ndarray) -> None:
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("sdf", "f4")]
    elements = np.empty(xyz.shape[0], dtype=dtype)
    elements["x"] = xyz[:, 0].astype(np.float32, copy=False)
    elements["y"] = xyz[:, 1].astype(np.float32, copy=False)
    elements["z"] = xyz[:, 2].astype(np.float32, copy=False)
    elements["sdf"] = sdf.astype(np.float32, copy=False)
    el = PlyElement.describe(elements, "vertex")
    PlyData([el]).write(str(out_path))


def infer_surface_type(path: Path) -> str:
    parts = set(path.parts)
    matches = [s for s in SURFACE_TYPES if s in parts]
    if len(matches) != 1:
        raise ValueError(
            f"Could not infer a unique surface type from path {path} "
            f"(found {matches}). Expected exactly one of {SURFACE_TYPES}."
        )
    return matches[0]


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def find_iteration_dirs(root: Path, iteration: int) -> list[Path]:
    name = f"iteration_{iteration}"
    dirs = [d for d in root.rglob(name) if d.is_dir() and (d / "point_cloud.ply").exists()]
    return sorted(dirs)


def process_one(iter_dir: Path, overwrite: bool) -> str:
    pc = iter_dir / "point_cloud.ply"
    out = iter_dir / "gt_sdf.ply"
    if out.exists() and not overwrite:
        return f"SKIP (exists): {out}"
    surface_type = infer_surface_type(iter_dir)
    xyz = load_xyz(pc)
    sdf = gt_sdf_polynomial(xyz, surface_type)
    save_sdf_ply(out, xyz, sdf)
    a = np.abs(sdf)
    return (f"OK [{surface_type:>20}] N={len(sdf):>7}  "
            f"|sdf| min={a.min():.5f} med={np.median(a):.5f} max={a.max():.5f}  "
            f"inside={int((sdf < 0).sum())} outside={int((sdf > 0).sum())}  -> {out}")


def main():
    ap = argparse.ArgumentParser(description="Compute GT polynomial SDF -> gt_sdf.ply")
    ap.add_argument("-m", "--model_path", default=None,
                    help="A single model output dir (containing point_cloud/). "
                         "If omitted, scans --root for all iteration_<N> dirs.")
    ap.add_argument("--root", default=str(DEFAULT_ROOT),
                    help=f"Root to scan for polynomial data (default: {DEFAULT_ROOT}).")
    ap.add_argument("--iteration", type=int, default=30000,
                    help="Iteration folder to target (default: 30000).")
    ap.add_argument("--overwrite", action="store_true",
                    help="Recompute even if gt_sdf.ply already exists.")
    args = ap.parse_args()

    if args.model_path:
        iter_dir = Path(args.model_path) / "point_cloud" / f"iteration_{args.iteration}"
        if not (iter_dir / "point_cloud.ply").exists():
            print(f"ERROR: {iter_dir/'point_cloud.ply'} not found.")
            sys.exit(1)
        iter_dirs = [iter_dir]
    else:
        iter_dirs = find_iteration_dirs(Path(args.root), args.iteration)

    if not iter_dirs:
        print(f"No iteration_{args.iteration} dirs with point_cloud.ply found.")
        sys.exit(1)

    print(f"Found {len(iter_dirs)} target folder(s).\n")
    n_ok = n_skip = n_err = 0
    for d in iter_dirs:
        try:
            msg = process_one(d, args.overwrite)
        except Exception as e:  # noqa: BLE001 - report and continue
            n_err += 1
            print(f"FAIL: {d}\n      {type(e).__name__}: {e}")
            continue
        if msg.startswith("SKIP"):
            n_skip += 1
        else:
            n_ok += 1
        print(msg)

    print(f"\nDone. ok={n_ok}  skipped={n_skip}  failed={n_err}  total={len(iter_dirs)}")


if __name__ == "__main__":
    main()
