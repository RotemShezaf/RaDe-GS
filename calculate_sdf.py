#!/usr/bin/env python3
"""Calculate signed distance function (SDF) values for the centers of a
trained 3D Gaussian Splatting model.

This script re-uses the volumetric SDF estimator from
:mod:`mesh_extract_tetrahedra` (see :func:`evaluage_alpha`) and applies it
directly to the Gaussian centers ``gaussians.get_xyz`` instead of to a
tetrahedral grid.

For each Gaussian center the script computes::

    sdf_i = 0.5 - min_v alpha_integrated(center_i, view_v)   if any view sees it
    sdf_i = 0.5                                              otherwise (always outside)

The result is saved as a PLY file alongside the trained ``point_cloud.ply``
so that downstream patch generation can load the per-Gaussian SDF without
any heavy recomputation.

Output PLY structure (one row per Gaussian, in the same order as
``point_cloud.ply``):

    x, y, z (float32) - center positions
    sdf      (float32) - estimated SDF value (negative => inside surface)

Usage (mirrors mesh_extract_tetrahedra.py)::

    python calculate_sdf.py -s <source_dir> -m <model_dir> [--iteration N]
"""

from __future__ import annotations

import os
import random
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement

from arguments import ModelParams, PipelineParams, get_combined_args
from calculate_centers_sdf import calculate_centers_sdf
from gaussian_renderer import GaussianModel
from scene import Scene


def _infer_surface_type_from_path(path_str: str | None) -> str | None:
    """Infer polynomial surface type from a dataset/model path."""
    if not path_str:
        return None
    for name in ("HyperbolicParaboloid", "Paraboloid", "Saddle"):
        if name in path_str:
            return name
    return None


def _resolve_iteration(model_path: str, iteration: int) -> int:
    """Resolve ``-1`` (or non-existent) iteration to the highest available one."""
    pc_dir = Path(model_path) / "point_cloud"
    if not pc_dir.exists():
        raise FileNotFoundError(f"Could not find point_cloud directory: {pc_dir}")
    iters = []
    for d in pc_dir.iterdir():
        if d.is_dir() and d.name.startswith("iteration_"):
            try:
                iters.append(int(d.name.split("_", 1)[1]))
            except ValueError:
                continue
    if not iters:
        raise FileNotFoundError(f"No iteration_* sub-folders under {pc_dir}")
    if iteration is None or iteration < 0:
        return max(iters)
    if iteration not in iters:
        raise FileNotFoundError(
            f"Requested iteration {iteration} not found in {pc_dir} (have {sorted(iters)})"
        )
    return iteration


def _save_sdf_ply(out_path: Path, xyz: np.ndarray, sdf: np.ndarray) -> None:
    """Write a PLY file with x,y,z and an `sdf` scalar property per vertex."""
    assert xyz.ndim == 2 and xyz.shape[1] == 3
    assert sdf.ndim == 1 and sdf.shape[0] == xyz.shape[0]

    out_path.parent.mkdir(parents=True, exist_ok=True)

    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("sdf", "f4")]
    elements = np.empty(xyz.shape[0], dtype=dtype)
    elements["x"] = xyz[:, 0].astype(np.float32, copy=False)
    elements["y"] = xyz[:, 1].astype(np.float32, copy=False)
    elements["z"] = xyz[:, 2].astype(np.float32, copy=False)
    elements["sdf"] = sdf.astype(np.float32, copy=False)

    el = PlyElement.describe(elements, "vertex")
    PlyData([el]).write(str(out_path))


@torch.no_grad()
def calculate_sdf(
    dataset: ModelParams,
    iteration: int,
    pipeline: PipelineParams,
    surface_type: str | None = None,
    mesh_path: str | None = None,
    raw_data_path: str | None = None,
    filter_centers: bool = False,
    n_extra_views: int = 0,
    tau: float = 0.5,
    use_all_cameras: bool = False,
    off_normal_eps: float = 0.0,
    hemisphere: str = 'full',
    side_override: str | None = None,
    output_suffix: str = '',
    search_mode: str | None = None,
    floater_max_pred_over_scale: float | None = None,
) -> Path:
    """Compute SDF values for all Gaussian centers and save them to disk.

    Uses geometric binary search along the Gaussian normal axis to compute
    signed distance; floaters are marked as inf.

    Parameters
    ----------
    surface_type:
        Polynomial surface type (``'Paraboloid'``, ``'HyperbolicParaboloid'``,
        ``'Saddle'``).  Used for camera/center side filtering.
    mesh_path:
        Path to a GT triangle mesh (e.g. TOSCA .off file).  Used for
        camera/center side filtering.
    raw_data_path:
        Root of the raw polynomial data tree (e.g. ``'TrainData/Polynomial/raw'``).
        When given with ``surface_type``, ``mesh_level2_*.ply`` is loaded for
        camera side detection via trimesh.
    filter_centers:
        If True, also restrict alpha updates to Gaussian centers on the
        outside of the surface (rarely used).

    Returns the path of the written PLY file.
    """
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    kernel_size = dataset.kernel_size

    cams = scene.getTrainCameras()
    if len(cams) == 0:
        raise RuntimeError("No training cameras found - cannot integrate alpha for SDF.")

    # Optionally augment with synthetic Fibonacci-sphere viewpoints (rendering only)
    if n_extra_views > 0:
        from sdf_analysis.extra_views import make_extra_fibonacci_views
        extra = make_extra_fibonacci_views(n_extra_views, list(cams), hemisphere=hemisphere)
        cams = list(cams) + extra
        print(f"  Total views after augmentation: {len(cams)} (real + synthetic)")

    centers = gaussians.get_xyz.detach().contiguous()  # (N, 3) on cuda
    _mode_parts = ["binary_search"]
    if mesh_path: _mode_parts.append("mesh-aware")
    elif surface_type: _mode_parts.append(f"surface-aware({surface_type})")
    if raw_data_path: _mode_parts.append("trimesh-cam")
    if filter_centers: _mode_parts.append("filter-centers")
    print(f"Computing SDF for {centers.shape[0]} Gaussian centers using {len(cams)} views  [{', '.join(_mode_parts)}]...")
    inferred_surface_type = _infer_surface_type_from_path(getattr(dataset, "source_path", None))
    if inferred_surface_type is None:
        inferred_surface_type = _infer_surface_type_from_path(getattr(dataset, "model_path", None))
    resolved_surface_type = surface_type if surface_type is not None else inferred_surface_type
    use_surface_aware = (not use_all_cameras) and (bool(resolved_surface_type or mesh_path) or side_override is not None)
    if surface_type is None and inferred_surface_type is not None:
        print(f"Auto-detected surface_type='{inferred_surface_type}' from dataset path")
    if use_all_cameras:
        print("  use_all_cameras=True → bypassing side filtering, using ALL views")
    if side_override is not None:
        print(f"  side_override='{side_override}' → forcing side filter")

    sdf_cpu = calculate_centers_sdf(
        gaussians, cams, pipeline, background, kernel_size,
        n_binary_steps=12,
        surface_type=resolved_surface_type,
        mesh_path=mesh_path,
        raw_data_path=raw_data_path,
        force_surface_aware=use_surface_aware,
        tau=tau,
        off_normal_eps=off_normal_eps,
        side_override=side_override,
        search_mode=search_mode,
    )
    sdf_np = sdf_cpu.numpy().reshape(-1)
    centers_np = centers.cpu().numpy()

    if floater_max_pred_over_scale is not None:
        max_scale_cpu = gaussians.get_scaling.max(dim=1).values.cpu().numpy()
        outlier_pred = np.isfinite(sdf_np) & (
            np.abs(sdf_np) > floater_max_pred_over_scale * max_scale_cpu
        )
        n_outlier = int(outlier_pred.sum())
        if n_outlier > 0:
            print(f"  Post-filter (|sdf|>{floater_max_pred_over_scale}×max_scale): "
                  f"{n_outlier} predictions marked inf")
            sdf_np[outlier_pred] = np.inf

    resolved_iter = _resolve_iteration(dataset.model_path, iteration)
    ply_name = f"centers_sdf{'_' + output_suffix if output_suffix else ''}.ply"
    out_path = (
        Path(dataset.model_path) / "point_cloud" / f"iteration_{resolved_iter}" / ply_name
    )
    _save_sdf_ply(out_path, centers_np, sdf_np)

    finite = np.isfinite(sdf_np)
    n_inf = (~finite).sum()
    if n_inf > 0:
        print(f"  Floaters (inf): {n_inf} / {len(sdf_np)} ({100*n_inf/len(sdf_np):.1f}%)")
    if finite.any():
        print(
            f"  SDF range (finite): [{sdf_np[finite].min():.4f}, {sdf_np[finite].max():.4f}]"
            f"  mean={sdf_np[finite].mean():.4f}"
        )
    print(f"  Saved -> {out_path}")
    return out_path


def main() -> None:
    parser = ArgumentParser(description="Compute SDF values for Gaussian centers")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int,
                        help="Iteration to load (default: highest available)")
    parser.add_argument("--surface_type", default=None,
                        help="Polynomial surface type for surface-aware SDF "
                             "(e.g. Paraboloid, HyperbolicParaboloid). "
                             "Omit to use standard all-view integration.")
    parser.add_argument("--mesh_path", default=None,
                        help="Path to GT triangle mesh for mesh-based surface-aware SDF "
                             "(e.g. TrainData/TOSCA/matlab/high_res_off_files/cat0.off).")
    parser.add_argument("--raw_data_path", default=None,
                        help="Root of raw polynomial data (e.g. TrainData/Polynomial/raw). "
                             "If given with --surface_type, loads mesh_level2_*.ply via "
                             "trimesh for camera side detection instead of analytical normal.")
    parser.add_argument("--filter_centers", action="store_true",
                        help="Also restrict alpha updates to Gaussian centers on the "
                             "outside of the surface (rarely used).")
    parser.add_argument("--n_extra_views", type=int, default=0,
                        help="Number of synthetic Fibonacci-sphere viewpoints to add "
                             "for alpha probing (rendering only, not training).")
    parser.add_argument("--tau", type=float, default=0.5,
                        help="Alpha iso-level for surface (default 0.5).")
    parser.add_argument("--use_all_cameras", action="store_true",
                        help="Bypass surface-aware side filtering; use ALL views.")
    parser.add_argument("--off_normal_eps", type=float, default=0.0,
                        help="Search direction d = normalize(n + eps*tangent), then "
                            "project recovered surface point onto n.")
    parser.add_argument("--hemisphere", type=str, default='full',
                        choices=['full', 'below', 'above'],
                        help="Hemisphere for synthetic Fibonacci views (used with --n_extra_views).")
    parser.add_argument("--side_override", type=str, default=None,
                        choices=['above', 'below', 'all_cameras'],
                        help="Force a specific camera side for alpha integration. "
                             "'above'/'below': cone cameras on that side. "
                             "'all_cameras': all cameras + derivative zero-crossing search.")
    parser.add_argument("--output_suffix", type=str, default='',
                        help="Suffix for output PLY: centers_sdf_{suffix}.ply")
    parser.add_argument("--search_mode", type=str, default=None,
                        choices=['alpha', 'derivative', 'laplacian', 'binary'],
                        help="Surface-search mode (decoupled from --side_override): "
                             "'alpha' = α=τ crossing (Mode A); "
                             "'derivative' = dα/dt = 0 peak (Mode B); "
                             "'laplacian' = d²α/dt² = 0 inflection (Mode C); "
                             "'binary' = vanilla α=τ two-interval refinement (no fork). "
                             "Omit to keep current behaviour: 'derivative' when "
                             "side_override=all_cameras, else 'alpha'.")
    parser.add_argument("--floater_max_pred_over_scale", default=None, type=float,
                        help="Post-filter: mark predicted SDF as inf if |pred_sdf| > K * "
                             "max_scale. Applied at save time so downstream code sees inf, "
                             "not spuriously large values. Recommended 5.0 for TOSCA Mode A.")
    parser.add_argument("--quiet", action="store_true")

    # Parse our new args directly from cmdline BEFORE get_combined_args, because
    # get_combined_args only merges non-None values and would drop None defaults.
    _pre, _ = parser.parse_known_args()
    _surface_type    = _pre.surface_type
    _mesh_path       = _pre.mesh_path
    _raw_data_path   = _pre.raw_data_path
    _filter_centers  = _pre.filter_centers
    _iteration       = _pre.iteration
    _n_extra_views   = _pre.n_extra_views
    _tau             = _pre.tau
    _use_all_cameras = _pre.use_all_cameras
    _off_normal_eps  = _pre.off_normal_eps
    _hemisphere      = _pre.hemisphere
    _side_override               = _pre.side_override
    _output_suffix               = _pre.output_suffix
    _search_mode                 = _pre.search_mode
    _floater_max_pred_over_scale = _pre.floater_max_pred_over_scale

    args = get_combined_args(parser)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if torch.cuda.is_available():
        torch.cuda.set_device(torch.device("cuda:0"))
    else:
        raise RuntimeError("calculate_sdf.py requires a CUDA-capable GPU.")

    calculate_sdf(model.extract(args), _iteration, pipeline.extract(args),
                  surface_type=_surface_type,
                  mesh_path=_mesh_path,
                  raw_data_path=_raw_data_path,
                  filter_centers=_filter_centers,
                  n_extra_views=_n_extra_views,
                  tau=_tau,
                  use_all_cameras=_use_all_cameras,
                  off_normal_eps=_off_normal_eps,
                  hemisphere=_hemisphere,
                  side_override=_side_override,
                  output_suffix=_output_suffix,
                  search_mode=_search_mode,
                  floater_max_pred_over_scale=_floater_max_pred_over_scale)


if __name__ == "__main__":
    main()
