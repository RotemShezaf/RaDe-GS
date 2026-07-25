"""Phase 2 — Laplacian validation study (large-sample, GPU-batched).

For a random sample of Gaussians, profiles α(t) along the outward normal at
high resolution (single batched GPU render) and:

  • Locates the bell PEAK   (Mode B target  — argmax of α).
  • Locates the two INFLECTIONS (Mode C target — sign changes of d²α/dt²).
  • Compares each against the GT surface point along the normal.

Reports per-method signed-error histogram + RMSE / MAE / sign-accuracy and
the % of Gaussians where the near-side inflection (or |inflection_avg|)
beats the peak.

Runtime: GPU-only (`geo_splat` env).

Usage::

    /home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python \\
        validate_laplacian_sdf.py \\
        -s <source> -m <model> --iteration -1 \\
        --n_sample 4000 --n_profile_pts 121 --t_range 4.0 \\
        --side_override above --tau 0.6 \\
        --out_dir analysis_output/phase2_laplacian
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


def _infer_surface_type(p: str | None) -> str | None:
    if not p:
        return None
    for n in ("HyperbolicParaboloid", "Paraboloid", "Saddle"):
        if n in p:
            return n
    return None


def _resolve_iteration(model_path: str, iteration: int = -1) -> int:
    pc = Path(model_path) / "point_cloud"
    iters = [int(d.name.split("_", 1)[1]) for d in pc.iterdir()
             if d.is_dir() and d.name.startswith("iteration_")]
    if not iters:
        raise FileNotFoundError(f"No iteration_* under {pc}")
    return max(iters) if iteration < 0 else iteration


@torch.no_grad()
def get_gaussian_normals(gaussians) -> torch.Tensor:
    R = build_rotation(gaussians.get_rotation)
    min_idx = gaussians.get_scaling.argmin(dim=1)
    N = R.shape[0]
    idx = min_idx[:, None, None].expand(N, 3, 1)
    return R.gather(2, idx).squeeze(2)


# ---------------------------------------------------------------------------
# Vectorised candidate extraction on a (S, P) grid
# ---------------------------------------------------------------------------

def peak_t(t_world: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Mode B target: t coordinate of argmax(α) per Gaussian.  (S,)"""
    j = alpha.argmax(axis=1)
    return t_world[np.arange(len(alpha)), j]


def inflection_t(t_world: np.ndarray, alpha: np.ndarray
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Find the two inflections per Gaussian (the sign-changes of d²α/dt²
    immediately surrounding the peak).

    Returns (t_inf_lo, t_inf_hi) — NaN if not found.  Convention:
      t_inf_lo : sign change closest to peak on the LOW (-n) side
      t_inf_hi : sign change closest to peak on the HIGH (+n) side
    """
    S, P = alpha.shape
    # 3-point stencil along axis 1
    d2 = np.zeros_like(alpha)
    d2[:, 1:-1] = alpha[:, :-2] - 2.0 * alpha[:, 1:-1] + alpha[:, 2:]
    d2[:, 0]  = d2[:, 1]
    d2[:, -1] = d2[:, -2]
    sgn = np.sign(d2)
    sgn[sgn == 0] = 1.0
    diff = np.diff(sgn, axis=1)             # (S, P-1)  nonzero at sign change
    peak_j = alpha.argmax(axis=1)            # (S,)

    t_lo = np.full(S, np.nan)
    t_hi = np.full(S, np.nan)
    for i in range(S):
        crossings = np.where(diff[i] != 0)[0]
        if len(crossings) == 0:
            continue
        # linear-interp t at each crossing
        j0 = crossings; j1 = crossings + 1
        f0 = d2[i, j0]; f1 = d2[i, j1]
        t0 = t_world[i, j0]; t1 = t_world[i, j1]
        t_cross = t0 + (0.0 - f0) * (t1 - t0) / (f1 - f0 + 1e-30)
        # Split by side relative to peak
        peak_t_i = t_world[i, peak_j[i]]
        below = t_cross[t_cross <  peak_t_i]
        above = t_cross[t_cross >= peak_t_i]
        if len(below): t_lo[i] = below.max()      # closest below
        if len(above): t_hi[i] = above.min()      # closest above
    return t_lo, t_hi


# ---------------------------------------------------------------------------
# GT
# ---------------------------------------------------------------------------

def gt_signed_t_polynomial(centers: np.ndarray, normals: np.ndarray,
                           surface_type: str) -> np.ndarray:
    from GenerateData.utils.geodesic_mesh_utils import project_gaussians_to_surface
    proj = project_gaussians_to_surface(centers.astype(np.float32), surface_type)
    diff = proj.astype(np.float64) - centers.astype(np.float64)
    return np.einsum("ij,ij->i", diff, normals.astype(np.float64))


def gt_signed_t_mesh(centers: np.ndarray, normals: np.ndarray,
                     mesh_path: str) -> np.ndarray:
    import trimesh
    m = trimesh.load(mesh_path, process=False)
    out = np.full(len(centers), np.nan, dtype=np.float64)
    # batched in chunks to keep trimesh happy
    BATCH = 4096
    for s in range(0, len(centers), BATCH):
        cb = centers[s:s+BATCH]
        nb = normals[s:s+BATCH]
        # Combine +n / −n in a single ray cast
        origs = np.repeat(cb, 2, axis=0)
        dirs  = np.empty_like(origs)
        dirs[0::2] = nb
        dirs[1::2] = -nb
        locs, idxr, _ = m.ray.intersects_location(
            ray_origins=origs, ray_directions=dirs, multiple_hits=False
        )
        # locs / idxr ordered by ray
        per_ray_t = np.full(len(origs), np.inf)
        if len(locs):
            d = np.linalg.norm(locs - origs[idxr], axis=1)
            per_ray_t[idxr] = d
        t_pos = per_ray_t[0::2]
        t_neg = per_ray_t[1::2]
        chosen = np.where(t_pos <= t_neg, t_pos, -t_neg)
        chosen[~np.isfinite(t_pos) & ~np.isfinite(t_neg)] = np.nan
        out[s:s+BATCH] = chosen
    return out


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

def _stats(err: np.ndarray, name: str) -> dict:
    err = err[np.isfinite(err)]
    if len(err) == 0:
        return dict(name=name, n=0)
    abs_err = np.abs(err)
    return dict(
        name=name,
        n=int(len(err)),
        rmse=float(np.sqrt((err ** 2).mean())),
        mae=float(abs_err.mean()),
        median_abs=float(np.median(abs_err)),
        bias=float(err.mean()),
        sign_acc=float((np.sign(err) == 0).sum()) / len(err),  # not super useful
    )


def _hist_png(out_path: Path, errs: dict[str, np.ndarray]) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    finite_concat = np.concatenate([e[np.isfinite(e)] for e in errs.values()
                                    if len(e[np.isfinite(e)])])
    if len(finite_concat) == 0:
        plt.close(fig); return
    lo, hi = np.quantile(finite_concat, [0.005, 0.995])
    bins = np.linspace(lo, hi, 80)
    for name, e in errs.items():
        ef = e[np.isfinite(e)]
        if len(ef) == 0: continue
        ax.hist(ef, bins=bins, histtype="step", lw=1.5,
                label=f"{name}  (RMSE={np.sqrt((ef**2).mean()):.4f}  "
                      f"MAE={np.abs(ef).mean():.4f})")
    ax.axvline(0, color="grey", ls=":", lw=1)
    ax.set_xlabel("signed error (t-coord, world units): t_method − t_GT")
    ax.set_ylabel("count")
    ax.set_title("Phase 2 — peak vs inflection vs GT surface")
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@torch.no_grad()
def main() -> None:
    parser = ArgumentParser()
    mp = ModelParams(parser, sentinel=True)
    pp = PipelineParams(parser)
    parser.add_argument("--iteration",     type=int,   default=-1)
    parser.add_argument("--n_sample",      type=int,   default=4000,
                        help="Random subsample of Gaussians.")
    parser.add_argument("--n_profile_pts", type=int,   default=121)
    parser.add_argument("--t_range",       type=float, default=4.0,
                        help="Profile range = ±t_range × max_scale.")
    parser.add_argument("--tau",           type=float, default=0.5)
    parser.add_argument("--side_override", type=str,   default="all_cameras",
                        choices=["above", "below", "all_cameras"])
    parser.add_argument("--surface_type",  type=str,   default=None)
    parser.add_argument("--mesh_path",     type=str,   default=None)
    parser.add_argument("--gauss_chunk",   type=int,   default=512,
                        help="Gaussians per α-eval batch (controls VRAM).")
    parser.add_argument("--out_dir",       type=str,
                        default="analysis_output/phase2_laplacian")
    parser.add_argument("--seed",          type=int,   default=0)
    args = get_combined_args(parser)
    # Re-inject CLI defaults that get_combined_args drops when value is None
    if not hasattr(args, 'mesh_path'): args.mesh_path = None

    if not torch.cuda.is_available():
        print("ERROR: GPU required (geo_splat env, CUDA).", file=sys.stderr)
        sys.exit(1)
    torch.cuda.set_device(torch.device("cuda:0"))
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    dataset  = mp.extract(args)
    pipeline = pp.extract(args)

    surface_type = args.surface_type or _infer_surface_type(dataset.source_path) \
                                     or _infer_surface_type(dataset.model_path)
    if surface_type is None and args.mesh_path is None:
        print("ERROR: provide --surface_type or --mesh_path for GT.", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    print(f"surface_type={surface_type}  side={args.side_override}  "
          f"tau={args.tau}  out={out_dir}")

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians,
                  load_iteration=_resolve_iteration(dataset.model_path, args.iteration),
                  shuffle=False)
    bg_color   = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    kernel_size = dataset.kernel_size
    views = list(scene.getTrainCameras())
    print(f"{len(views)} cameras, {gaussians.get_xyz.shape[0]} Gaussians")

    centers_all = gaussians.get_xyz.detach()
    normals_all = get_gaussian_normals(gaussians)
    max_scale_all = gaussians.get_scaling.max(dim=1).values

    if surface_type is not None:
        flip = normals_all[:, 2] < 0
        normals_all = torch.where(flip[:, None], -normals_all, normals_all)

    N_all = centers_all.shape[0]
    n_sample = min(args.n_sample, N_all)
    perm = torch.randperm(N_all, device="cuda", generator=torch.Generator(device="cuda").manual_seed(args.seed))
    idx = perm[:n_sample]
    c   = centers_all[idx]
    n_  = normals_all[idx]
    mx  = max_scale_all[idx]

    P = int(args.n_profile_pts)
    t_mult = torch.linspace(-args.t_range, args.t_range, P, device="cuda")
    print(f"Profiling {n_sample} Gaussians × {P} points along normal "
          f"(chunk={args.gauss_chunk})...")

    alpha_2d = np.empty((n_sample, P), dtype=np.float32)
    for s in range(0, n_sample, args.gauss_chunk):
        e = min(s + args.gauss_chunk, n_sample)
        cb = c[s:e]; nb = n_[s:e]; mb = mx[s:e]
        pts = cb[:, None, :] + (t_mult[None, :, None] *
                                 mb[:, None, None] * nb[:, None, :])
        pts_flat = pts.reshape((e - s) * P, 3).contiguous()
        esdf = evaluage_alpha_surface_aware(
            pts_flat, views, gaussians, pipeline, background, kernel_size,
            surface_type=surface_type, mesh_path=args.mesh_path,
            side_override=args.side_override, tau=args.tau,
        )
        alpha = (args.tau - esdf).clamp(0, 1).reshape(e - s, P).cpu().numpy()
        alpha_2d[s:e] = alpha
        print(f"  chunk {s}-{e} done")

    t_world_all = (t_mult.cpu().numpy()[None, :] *
                   mx.cpu().numpy()[:, None])     # (S, P)

    # ---- GT --------------------------------------------------------------
    c_np = c.cpu().numpy().astype(np.float64)
    n_np = n_.cpu().numpy().astype(np.float64)
    print("Computing GT signed t...")
    if surface_type is not None and args.mesh_path is None:
        gt_t = gt_signed_t_polynomial(c_np, n_np, surface_type)
    else:
        gt_t = gt_signed_t_mesh(c_np, n_np, args.mesh_path)
    print(f"  GT |t| stats: median={np.nanmedian(np.abs(gt_t)):.5f}  "
          f"max={np.nanmax(np.abs(gt_t)):.5f}")

    # ---- Method t* per Gaussian ------------------------------------------
    print("Extracting candidate t* per method...")
    tB = peak_t(t_world_all, alpha_2d)
    tC_lo, tC_hi = inflection_t(t_world_all, alpha_2d)
    tC_avg = (tC_lo + tC_hi) / 2.0

    # Near-side = inflection on the side closer to GT surface (per plan §"a")
    # operationalised as "inflection on the same side as gt_t":
    near_side = np.where(gt_t >= 0, tC_hi, tC_lo)

    # ---- Errors ----------------------------------------------------------
    eB        = tB        - gt_t
    eC_lo     = tC_lo     - gt_t
    eC_hi     = tC_hi     - gt_t
    eC_avg    = tC_avg    - gt_t
    eC_near   = near_side - gt_t

    summary = dict(
        peak_B          = _stats(eB,      "B (peak)"),
        infl_lo_C       = _stats(eC_lo,   "C (lower inflection)"),
        infl_hi_C       = _stats(eC_hi,   "C (upper inflection)"),
        infl_avg_C      = _stats(eC_avg,  "C (avg of inflections)"),
        infl_near_C     = _stats(eC_near, "C (near-side inflection)"),
    )
    # Pairwise: % Gaussians where near-side beats peak in |error|
    mask = np.isfinite(eB) & np.isfinite(eC_near)
    if mask.any():
        better = (np.abs(eC_near[mask]) < np.abs(eB[mask])).mean()
        summary["pct_C_near_beats_B"] = float(better)
    mask = np.isfinite(eB) & np.isfinite(eC_avg)
    if mask.any():
        better = (np.abs(eC_avg[mask]) < np.abs(eB[mask])).mean()
        summary["pct_C_avg_beats_B"] = float(better)

    # ---- Output ----------------------------------------------------------
    print("\n=== Phase 2 summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    _hist_png(out_dir / "errors_hist.png", dict(
        peak_B=eB, infl_near_C=eC_near, infl_avg_C=eC_avg,
    ))

    json_path = out_dir / "laplacian_validation.json"
    with json_path.open("w") as f:
        json.dump(dict(
            surface_type=surface_type, mesh_path=args.mesh_path,
            side_override=args.side_override, tau=args.tau,
            n_sample=n_sample, n_profile_pts=P, t_range=args.t_range,
            summary=summary,
        ), f, indent=2)
    np.savez_compressed(
        out_dir / "raw_errors.npz",
        gt_t=gt_t, eB=eB, eC_lo=eC_lo, eC_hi=eC_hi,
        eC_avg=eC_avg, eC_near=eC_near,
    )
    print(f"\nSaved: {json_path}")


if __name__ == "__main__":
    main()
