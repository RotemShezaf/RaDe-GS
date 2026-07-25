#!/usr/bin/env python
"""Save raw alpha profiles for offline inflection analysis.

This script performs the expensive GPU rendering step once and saves:
- alpha profiles along Gaussian normals
- world-space t grid per Gaussian
- GT signed t values
- selected Gaussian indices

Then a separate CPU script can process many threshold/smoothing variants quickly.
"""
from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from mesh_extract_tetrahedra_polynum_dataset import evaluage_alpha_surface_aware
from scene import Scene
from utils.general_utils import build_rotation


def _infer_surface_type(p: str | None) -> str | None:
    if not p:
        return None
    for n in ("HyperbolicParaboloid", "Paraboloid", "Saddle"):
        if n in p:
            return n
    return None


def _resolve_iteration(model_path: str, iteration: int = -1) -> int:
    pc = Path(model_path) / "point_cloud"
    iters = [
        int(d.name.split("_", 1)[1])
        for d in pc.iterdir()
        if d.is_dir() and d.name.startswith("iteration_")
    ]
    if not iters:
        raise FileNotFoundError(f"No iteration_* under {pc}")
    return max(iters) if iteration < 0 else iteration


@torch.no_grad()
def get_gaussian_normals(gaussians: GaussianModel) -> torch.Tensor:
    R = build_rotation(gaussians.get_rotation)
    min_idx = gaussians.get_scaling.argmin(dim=1)
    n = R.shape[0]
    return R.gather(2, min_idx[:, None, None].expand(n, 3, 1)).squeeze(2)


def gt_signed_t_polynomial(centers: np.ndarray, normals: np.ndarray, surface_type: str) -> np.ndarray:
    from GenerateData.utils.geodesic_mesh_utils import project_gaussians_to_surface

    proj = project_gaussians_to_surface(centers.astype(np.float32), surface_type)
    return np.einsum(
        "ij,ij->i",
        proj.astype(np.float64) - centers.astype(np.float64),
        normals.astype(np.float64),
    )


def gt_signed_t_mesh(centers: np.ndarray, normals: np.ndarray, mesh_path: str) -> np.ndarray:
    import trimesh

    m = trimesh.load(mesh_path, process=False)
    out = np.full(len(centers), np.nan, dtype=np.float64)
    batch = 4096
    for s in range(0, len(centers), batch):
        cb = centers[s : s + batch]
        nb = normals[s : s + batch]
        origs = np.repeat(cb, 2, axis=0)
        dirs = np.empty_like(origs)
        dirs[0::2] = nb
        dirs[1::2] = -nb
        locs, idxr, _ = m.ray.intersects_location(
            ray_origins=origs, ray_directions=dirs, multiple_hits=False
        )
        per_ray_t = np.full(len(origs), np.inf)
        if len(locs):
            d = np.linalg.norm(locs - origs[idxr], axis=1)
            per_ray_t[idxr] = d
        t_pos = per_ray_t[0::2]
        t_neg = per_ray_t[1::2]
        chosen = np.where(t_pos <= t_neg, t_pos, -t_neg)
        chosen[~np.isfinite(t_pos) & ~np.isfinite(t_neg)] = np.nan
        out[s : s + batch] = chosen
    return out


@torch.no_grad()
def main() -> None:
    parser = ArgumentParser(description="Save raw alpha profiles for offline processing.")
    mp = ModelParams(parser, sentinel=True)
    pp = PipelineParams(parser)

    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--n_gaussians", type=int, default=500)
    parser.add_argument("--n_points", type=int, default=1000)
    parser.add_argument("--t_range", type=float, default=4.0,
                        help="Profile range = +/- t_range * max_scale")
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--side_override", type=str, default="all_cameras",
                        choices=["above", "below", "all_cameras"])
    parser.add_argument("--surface_type", type=str, default=None)
    parser.add_argument("--mesh_path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk_gaussians", type=int, default=50,
                        help="Gaussians per render chunk (memory/perf tradeoff).")
    parser.add_argument("--out_npz", type=str,
                        default="analysis_output/raw_alpha_profiles_s500_p1000_all_cameras/raw_alpha.npz")

    args = get_combined_args(parser)
    if not hasattr(args, "mesh_path"):
        args.mesh_path = None

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required.", file=sys.stderr)
        sys.exit(1)
    torch.cuda.set_device(torch.device("cuda:0"))

    dataset = mp.extract(args)
    pipeline = pp.extract(args)

    surface_type = args.surface_type or _infer_surface_type(dataset.source_path) or _infer_surface_type(dataset.model_path)
    if surface_type is None and args.mesh_path is None:
        print("ERROR: provide --surface_type or --mesh_path", file=sys.stderr)
        sys.exit(1)

    out_npz = Path(args.out_npz)
    out_npz.parent.mkdir(parents=True, exist_ok=True)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(
        dataset,
        gaussians,
        load_iteration=_resolve_iteration(dataset.model_path, args.iteration),
        shuffle=False,
    )
    views = list(scene.getTrainCameras())
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    centers_all = gaussians.get_xyz.detach()
    normals_all = get_gaussian_normals(gaussians)
    max_scale_all = gaussians.get_scaling.max(dim=1).values

    if surface_type is not None:
        flip = normals_all[:, 2] < 0
        normals_all = torch.where(flip[:, None], -normals_all, normals_all)

    n_total = centers_all.shape[0]
    s_count = min(int(args.n_gaussians), n_total)
    rng = np.random.default_rng(int(args.seed))
    pick = rng.choice(n_total, size=s_count, replace=False)
    pick_t = torch.as_tensor(pick, device="cuda", dtype=torch.long)

    centers = centers_all[pick_t]
    normals = normals_all[pick_t]
    max_scale = max_scale_all[pick_t]

    p_count = int(args.n_points)
    t_mult = torch.linspace(-args.t_range, args.t_range, p_count, device="cuda")

    alpha_profiles = np.empty((s_count, p_count), dtype=np.float32)
    print(f"Evaluating alpha profiles: S={s_count}, P={p_count}, total={s_count * p_count} points")

    for s in range(0, s_count, int(args.chunk_gaussians)):
        e = min(s_count, s + int(args.chunk_gaussians))
        c = centers[s:e]
        n = normals[s:e]
        mx = max_scale[s:e]

        pts = c[:, None, :] + (t_mult[None, :, None] * mx[:, None, None] * n[:, None, :])
        pts_flat = pts.reshape(-1, 3)

        esdf_flat = evaluage_alpha_surface_aware(
            pts_flat,
            views,
            gaussians,
            pipeline,
            background,
            dataset.kernel_size,
            surface_type=surface_type,
            mesh_path=args.mesh_path,
            side_override=args.side_override,
            tau=args.tau,
        )
        alpha_flat = (args.tau - esdf_flat).clamp(0.0, 1.0)
        alpha_profiles[s:e, :] = alpha_flat.reshape(e - s, p_count).cpu().numpy().astype(np.float32)
        print(f"  chunk {s}:{e} done")

    t_world = (t_mult.cpu().numpy()[None, :] * max_scale.cpu().numpy()[:, None]).astype(np.float32)

    c_np = centers.cpu().numpy().astype(np.float64)
    n_np = normals.cpu().numpy().astype(np.float64)
    if surface_type is not None and args.mesh_path is None:
        gt_t = gt_signed_t_polynomial(c_np, n_np, surface_type).astype(np.float32)
    else:
        gt_t = gt_signed_t_mesh(c_np, n_np, args.mesh_path).astype(np.float32)

    meta = {
        "surface_type": surface_type,
        "mesh_path": args.mesh_path,
        "side_override": args.side_override,
        "tau": float(args.tau),
        "n_gaussians": int(s_count),
        "n_points": int(p_count),
        "t_range": float(args.t_range),
        "seed": int(args.seed),
        "source_path": dataset.source_path,
        "model_path": dataset.model_path,
        "iteration": int(_resolve_iteration(dataset.model_path, args.iteration)),
    }

    np.savez_compressed(
        out_npz,
        alpha_profiles=alpha_profiles,
        t_world=t_world,
        gt_t=gt_t,
        gauss_idx=pick.astype(np.int64),
        tau=np.array([float(args.tau)], dtype=np.float32),
        meta_json=np.array([json.dumps(meta)], dtype=object),
    )

    meta_path = out_npz.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print("\nRaw alpha export complete.")
    print(f"Saved NPZ:  {out_npz}")
    print(f"Saved meta: {meta_path}")


if __name__ == "__main__":
    main()
