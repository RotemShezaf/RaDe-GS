"""Phase 5 — sweep (K_LAP, K_EPS_LAP) for the Mode-C Laplacian search.

Two metrics per (K_LAP, K_EPS_LAP) pair, evaluated on a random sample of
Gaussians from a trained model:

  • **valid_pct** — fraction of Gaussians whose Mode-C bracket (in α-Laplacian
    sign convention `E(p) = esdf(p−ε·n) + esdf(p+ε·n) − 2·esdf(p)`) is valid:
        E(center) > 0   AND   E(center + K_LAP·max_scale·n) < 0.
  • **rmse_t**   — RMSE of the inflection t-coordinate (located via root-finding
    on the interpolated profile) vs the GT signed t along the normal.

Because both metrics depend only on α along the normal at points that fall
inside `±(K_LAP + K_EPS_LAP) × max_scale`, a single fine profile per Gaussian
suffices to evaluate the entire grid — no re-rendering per grid point.

Saves a heatmap PNG (one per metric) plus a JSON with the full grid.

Runtime: GPU-only (`geo_splat` env).

Usage::

    /home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python \\
        sweep_laplacian_intervals.py \\
        -s <source>  -m <model>  --iteration -1 \\
        --n_sample 3000  --tau 0.5  --side_override all_cameras \\
        --K_LAP_grid 0.25 0.5 0.75 1.0 1.5 \\
        --K_EPS_LAP_grid 0.1 0.25 0.5 0.75 1.0 \\
        --out_dir analysis_output/phase5_sweep_lap
"""
from __future__ import annotations

import json
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from mesh_extract_tetrahedra_polynum_dataset import evaluage_alpha_surface_aware
from scene import Scene
from utils.general_utils import build_rotation


def _infer_surface_type(p):
    if not p: return None
    for n in ("HyperbolicParaboloid", "Paraboloid", "Saddle"):
        if n in p: return n
    return None


def _resolve_iteration(model_path, iteration=-1):
    pc = Path(model_path) / "point_cloud"
    iters = [int(d.name.split("_", 1)[1]) for d in pc.iterdir()
             if d.is_dir() and d.name.startswith("iteration_")]
    if not iters: raise FileNotFoundError(f"No iteration_* under {pc}")
    return max(iters) if iteration < 0 else iteration


@torch.no_grad()
def get_gaussian_normals(gaussians):
    R = build_rotation(gaussians.get_rotation)
    min_idx = gaussians.get_scaling.argmin(dim=1)
    N = R.shape[0]
    return R.gather(2, min_idx[:, None, None].expand(N, 3, 1)).squeeze(2)


def gt_signed_t_polynomial(centers, normals, surface_type):
    from GenerateData.utils.geodesic_mesh_utils import project_gaussians_to_surface
    proj = project_gaussians_to_surface(centers.astype(np.float32), surface_type)
    return np.einsum("ij,ij->i",
                      proj.astype(np.float64) - centers.astype(np.float64),
                      normals.astype(np.float64))


def gt_signed_t_mesh(centers, normals, mesh_path):
    import trimesh
    m = trimesh.load(mesh_path, process=False)
    out = np.full(len(centers), np.nan, dtype=np.float64)
    BATCH = 4096
    for s in range(0, len(centers), BATCH):
        cb = centers[s:s+BATCH]; nb = normals[s:s+BATCH]
        origs = np.repeat(cb, 2, axis=0)
        dirs  = np.empty_like(origs); dirs[0::2] = nb; dirs[1::2] = -nb
        locs, idxr, _ = m.ray.intersects_location(
            ray_origins=origs, ray_directions=dirs, multiple_hits=False)
        per_ray_t = np.full(len(origs), np.inf)
        if len(locs):
            d = np.linalg.norm(locs - origs[idxr], axis=1)
            per_ray_t[idxr] = d
        t_pos = per_ray_t[0::2]; t_neg = per_ray_t[1::2]
        chosen = np.where(t_pos <= t_neg, t_pos, -t_neg)
        chosen[~np.isfinite(t_pos) & ~np.isfinite(t_neg)] = np.nan
        out[s:s+BATCH] = chosen
    return out


def _interp1d(t_src: np.ndarray, y_src: np.ndarray,
              t_query: np.ndarray) -> np.ndarray:
    """Vectorised linear interp of y_src(t_src) at t_query (1-D each)."""
    return np.interp(t_query, t_src, y_src,
                     left=np.nan, right=np.nan)


def _root_in_bracket(t_src, esdf_src, t_lo, t_hi, eps, n_iter=15):
    """Bisect for E(t) = 0 in [t_lo, t_hi] using interpolated esdf along the
    normal axis.  E(t) = esdf(t−ε) + esdf(t+ε) − 2·esdf(t)."""
    a, b = t_lo, t_hi
    Ea = (_interp1d(t_src, esdf_src, np.array([a - eps]))[0]
          + _interp1d(t_src, esdf_src, np.array([a + eps]))[0]
          - 2.0 * _interp1d(t_src, esdf_src, np.array([a]))[0])
    Eb = (_interp1d(t_src, esdf_src, np.array([b - eps]))[0]
          + _interp1d(t_src, esdf_src, np.array([b + eps]))[0]
          - 2.0 * _interp1d(t_src, esdf_src, np.array([b]))[0])
    if not (np.isfinite(Ea) and np.isfinite(Eb)):
        return float("nan")
    if Ea * Eb > 0:
        return float("nan")
    for _ in range(n_iter):
        m = 0.5 * (a + b)
        Em = (_interp1d(t_src, esdf_src, np.array([m - eps]))[0]
              + _interp1d(t_src, esdf_src, np.array([m + eps]))[0]
              - 2.0 * _interp1d(t_src, esdf_src, np.array([m]))[0])
        if not np.isfinite(Em):
            return float("nan")
        if Ea * Em <= 0:
            b, Eb = m, Em
        else:
            a, Ea = m, Em
    return 0.5 * (a + b)


@torch.no_grad()
def main():
    parser = ArgumentParser()
    mp = ModelParams(parser, sentinel=True); pp = PipelineParams(parser)
    parser.add_argument("--iteration",     type=int,   default=-1)
    parser.add_argument("--n_sample",      type=int,   default=3000)
    parser.add_argument("--n_profile_pts", type=int,   default=401,
                        help="Fine profile resolution (drives interp accuracy).")
    parser.add_argument("--t_range",       type=float, default=4.0)
    parser.add_argument("--tau",           type=float, default=0.5)
    parser.add_argument("--side_override", type=str,   default="all_cameras",
                        choices=["above", "below", "all_cameras"])
    parser.add_argument("--surface_type",  type=str,   default=None)
    parser.add_argument("--mesh_path",     type=str,   default=None)
    parser.add_argument("--gauss_chunk",   type=int,   default=512)
    parser.add_argument("--seed",          type=int,   default=0)
    parser.add_argument("--K_LAP_grid",    type=float, nargs="+",
                        default=[0.25, 0.5, 0.75, 1.0, 1.5])
    parser.add_argument("--K_EPS_LAP_grid", type=float, nargs="+",
                        default=[0.1, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--out_dir",       type=str,
                        default="analysis_output/phase5_sweep_lap")
    args = get_combined_args(parser)
    # Re-inject CLI defaults that get_combined_args drops when value is None
    if not hasattr(args, 'mesh_path'): args.mesh_path = None

    if not torch.cuda.is_available():
        print("ERROR: GPU required (geo_splat env, CUDA)."); sys.exit(1)
    torch.cuda.set_device(torch.device("cuda:0"))
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    dataset  = mp.extract(args); pipeline = pp.extract(args)
    surface_type = args.surface_type or _infer_surface_type(dataset.source_path) \
                                     or _infer_surface_type(dataset.model_path)
    if surface_type is None and args.mesh_path is None:
        print("ERROR: provide --surface_type or --mesh_path."); sys.exit(1)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    print(f"surface={surface_type}  side={args.side_override}  tau={args.tau}")
    print(f"K_LAP_grid={args.K_LAP_grid}  K_EPS_LAP_grid={args.K_EPS_LAP_grid}")

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians,
                  load_iteration=_resolve_iteration(dataset.model_path, args.iteration),
                  shuffle=False)
    bg_color   = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    kernel_size = dataset.kernel_size
    views = list(scene.getTrainCameras())

    centers_all = gaussians.get_xyz.detach()
    normals_all = get_gaussian_normals(gaussians)
    max_scale_all = gaussians.get_scaling.max(dim=1).values
    if surface_type is not None:
        flip = normals_all[:, 2] < 0
        normals_all = torch.where(flip[:, None], -normals_all, normals_all)

    N_all = centers_all.shape[0]
    n_sample = min(args.n_sample, N_all)
    g = torch.Generator(device="cuda").manual_seed(args.seed)
    idx = torch.randperm(N_all, device="cuda", generator=g)[:n_sample]
    c = centers_all[idx]; n_ = normals_all[idx]; mx = max_scale_all[idx]

    P = int(args.n_profile_pts)
    t_mult = torch.linspace(-args.t_range, args.t_range, P, device="cuda")
    print(f"Profiling {n_sample}×{P}...")
    esdf_2d = np.empty((n_sample, P), dtype=np.float32)
    for s in range(0, n_sample, args.gauss_chunk):
        e = min(s + args.gauss_chunk, n_sample)
        cb = c[s:e]; nb = n_[s:e]; mb = mx[s:e]
        pts = cb[:, None, :] + (t_mult[None, :, None] *
                                 mb[:, None, None] * nb[:, None, :])
        esdf = evaluage_alpha_surface_aware(
            pts.reshape((e-s)*P, 3).contiguous(),
            views, gaussians, pipeline, background, kernel_size,
            surface_type=surface_type, mesh_path=args.mesh_path,
            side_override=args.side_override, tau=args.tau,
        )
        esdf_2d[s:e] = esdf.reshape(e-s, P).cpu().numpy()
        print(f"  chunk {s}-{e}")

    t_world = (t_mult.cpu().numpy()[None, :] *
               mx.cpu().numpy()[:, None])         # (S, P)

    # ---- GT --------------------------------------------------------------
    c_np = c.cpu().numpy().astype(np.float64)
    n_np = n_.cpu().numpy().astype(np.float64)
    print("Computing GT signed t...")
    if surface_type is not None and args.mesh_path is None:
        gt_t = gt_signed_t_polynomial(c_np, n_np, surface_type)
    else:
        gt_t = gt_signed_t_mesh(c_np, n_np, args.mesh_path)
    mx_np = mx.cpu().numpy().astype(np.float64)

    # ---- Sweep -----------------------------------------------------------
    K_LAP_grid     = np.asarray(args.K_LAP_grid)
    K_EPS_LAP_grid = np.asarray(args.K_EPS_LAP_grid)
    valid_pct = np.zeros((len(K_LAP_grid), len(K_EPS_LAP_grid)))
    rmse_t    = np.full ((len(K_LAP_grid), len(K_EPS_LAP_grid)), np.nan)
    mae_t     = np.full ((len(K_LAP_grid), len(K_EPS_LAP_grid)), np.nan)
    n_used    = np.zeros((len(K_LAP_grid), len(K_EPS_LAP_grid)), dtype=int)

    for i, kL in enumerate(K_LAP_grid):
        for j, kE in enumerate(K_EPS_LAP_grid):
            n_valid = 0; errs = []
            for s in range(n_sample):
                eps = kE * mx_np[s]
                t_hi = kL * mx_np[s]              # bracket [0, t_hi]
                t_lo = 0.0
                if (t_hi + eps) > args.t_range * mx_np[s]: continue
                # Validity: E(0) > 0  AND  E(t_hi) < 0
                E_lo = (_interp1d(t_world[s], esdf_2d[s],
                                  np.array([t_lo - eps]))[0]
                        + _interp1d(t_world[s], esdf_2d[s],
                                    np.array([t_lo + eps]))[0]
                        - 2.0 * _interp1d(t_world[s], esdf_2d[s],
                                          np.array([t_lo]))[0])
                E_hi = (_interp1d(t_world[s], esdf_2d[s],
                                  np.array([t_hi - eps]))[0]
                        + _interp1d(t_world[s], esdf_2d[s],
                                    np.array([t_hi + eps]))[0]
                        - 2.0 * _interp1d(t_world[s], esdf_2d[s],
                                          np.array([t_hi]))[0])
                if not (E_lo > 0 and E_hi < 0):
                    continue
                n_valid += 1
                root = _root_in_bracket(t_world[s], esdf_2d[s],
                                        t_lo, t_hi, eps, n_iter=15)
                if np.isfinite(root) and np.isfinite(gt_t[s]):
                    errs.append(root - gt_t[s])
            valid_pct[i, j] = n_valid / n_sample
            n_used[i, j]    = n_valid
            if errs:
                arr = np.asarray(errs)
                rmse_t[i, j] = float(np.sqrt((arr ** 2).mean()))
                mae_t[i, j]  = float(np.abs(arr).mean())
            print(f"  K_LAP={kL:.3f} K_EPS_LAP={kE:.3f}: "
                  f"valid={valid_pct[i,j]:.1%}  rmse={rmse_t[i,j]:.5f}")

    # ---- Heatmaps --------------------------------------------------------
    def _heat(arr, title, fname, fmt=".3f"):
        fig, ax = plt.subplots(1, 1, figsize=(7, 5))
        im = ax.imshow(arr, origin="lower", aspect="auto",
                        extent=[K_EPS_LAP_grid[0]-0.5*(K_EPS_LAP_grid[1]-K_EPS_LAP_grid[0]),
                                K_EPS_LAP_grid[-1]+0.5*(K_EPS_LAP_grid[-1]-K_EPS_LAP_grid[-2]),
                                K_LAP_grid[0]-0.5*(K_LAP_grid[1]-K_LAP_grid[0]),
                                K_LAP_grid[-1]+0.5*(K_LAP_grid[-1]-K_LAP_grid[-2])])
        ax.set_xticks(K_EPS_LAP_grid); ax.set_yticks(K_LAP_grid)
        ax.set_xlabel("K_EPS_LAP (×max_scale)")
        ax.set_ylabel("K_LAP (×max_scale)")
        for i, kL in enumerate(K_LAP_grid):
            for j, kE in enumerate(K_EPS_LAP_grid):
                v = arr[i, j]
                if not np.isnan(v):
                    ax.text(kE, kL, f"{v:{fmt}}", ha="center", va="center",
                            fontsize=8, color="white"
                            if v < (np.nanmin(arr) + np.nanmax(arr)) / 2 else "black")
        fig.colorbar(im, ax=ax)
        ax.set_title(title); fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=120); plt.close(fig)

    _heat(valid_pct, "Mode-C valid bracket fraction",
          "heatmap_valid_pct.png", fmt=".2%")
    _heat(rmse_t,    "Mode-C RMSE(inflection − GT) [world]",
          "heatmap_rmse_t.png",    fmt=".4f")
    _heat(mae_t,     "Mode-C MAE(inflection − GT)  [world]",
          "heatmap_mae_t.png",     fmt=".4f")

    # ---- Pick optimum (min RMSE × valid_pct trade-off) -------------------
    score = np.where(np.isfinite(rmse_t), rmse_t / np.maximum(valid_pct, 0.01), np.inf)
    bi, bj = np.unravel_index(np.argmin(score), score.shape)
    best_K_LAP     = float(K_LAP_grid[bi])
    best_K_EPS_LAP = float(K_EPS_LAP_grid[bj])
    print(f"\nBest (min RMSE / max(valid_pct,1%)):  "
          f"K_LAP={best_K_LAP}  K_EPS_LAP={best_K_EPS_LAP}  "
          f"valid_pct={valid_pct[bi,bj]:.2%}  rmse={rmse_t[bi,bj]:.5f}")

    json_path = out_dir / "sweep_results.json"
    with json_path.open("w") as f:
        json.dump(dict(
            surface_type=surface_type, mesh_path=args.mesh_path,
            side_override=args.side_override, tau=args.tau,
            n_sample=n_sample, n_profile_pts=P, t_range=args.t_range,
            K_LAP_grid=K_LAP_grid.tolist(),
            K_EPS_LAP_grid=K_EPS_LAP_grid.tolist(),
            valid_pct=valid_pct.tolist(),
            rmse_t=rmse_t.tolist(),
            mae_t=mae_t.tolist(),
            n_used=n_used.tolist(),
            best=dict(K_LAP=best_K_LAP, K_EPS_LAP=best_K_EPS_LAP,
                       valid_pct=float(valid_pct[bi,bj]),
                       rmse_t=float(rmse_t[bi,bj])),
        ), f, indent=2)
    print(f"Saved {json_path}")


if __name__ == "__main__":
    main()
