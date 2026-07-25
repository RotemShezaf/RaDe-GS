"""Phase 3 verification — Real-α "furthest crossing is closer to surface" test.

For the refactored three-way / fork helper to be correct, we need empirical
evidence that **when both T0 and T2 are valid sub-intervals (multi-crossing
case), the converged crossing further from the Gaussian center is also the
crossing closer to the GT surface**.

This script (per plan §Verification 1):

  • Profiles α(t) along the outward normal for a random sample of Gaussians
    on the trained model (real α via `evaluage_alpha_surface_aware`).
  • Identifies Gaussians whose profile contains **at least 2 sign changes**
    of either:
        (Mode A predicate) g(t) = τ − α(t)         — multiple α=τ crossings
        (Mode B predicate) h(t) = dα/dt            — multiple peaks
  • For those Gaussians, computes the GT signed t* (analytic poly / mesh
    raycast) and reports whether the **furthest** crossing (largest |t|) has
    smaller |t − t*| than the **nearest** crossing.

Pass criterion: a clear majority (≥70 %) of multi-crossing Gaussians satisfy
the furthest > nearest "closer to surface" rule.  If not, the picker rule
must be revisited before relying on Phases 4-6 results.

Runtime: GPU-only (`geo_splat` env).

Usage::

    /home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python \\
        verify_furthest_crossing.py \\
        -s <source>  -m <model>  --iteration -1 \\
        --n_sample 4000 --n_profile_pts 201 --t_range 4.0 \\
        --tau 0.6 --side_override above \\
        --out_dir analysis_output/phase3_furthest_verify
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


# Re-use helpers (same shape as Phase 1 / Phase 2)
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


def _zero_crossings_t(t, f):
    sgn = np.sign(f); sgn[sgn == 0] = 1.0
    idx = np.where(np.diff(sgn) != 0)[0]
    if len(idx) == 0:
        return np.empty(0, dtype=np.float64)
    return t[idx] + (0.0 - f[idx]) * (t[idx+1] - t[idx]) / (f[idx+1] - f[idx] + 1e-30)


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


@torch.no_grad()
def main():
    parser = ArgumentParser()
    mp = ModelParams(parser, sentinel=True); pp = PipelineParams(parser)
    parser.add_argument("--iteration",     type=int,   default=-1)
    parser.add_argument("--n_sample",      type=int,   default=4000)
    parser.add_argument("--n_profile_pts", type=int,   default=201)
    parser.add_argument("--t_range",       type=float, default=4.0)
    parser.add_argument("--tau",           type=float, default=0.5)
    parser.add_argument("--side_override", type=str,   default="above",
                        choices=["above", "below", "all_cameras"])
    parser.add_argument("--surface_type",  type=str,   default=None)
    parser.add_argument("--mesh_path",     type=str,   default=None)
    parser.add_argument("--gauss_chunk",   type=int,   default=512)
    parser.add_argument("--seed",          type=int,   default=0)
    parser.add_argument("--out_dir",       type=str,
                        default="analysis_output/phase3_furthest_verify")
    args = get_combined_args(parser)
    # Re-inject CLI defaults that get_combined_args drops when value is None
    if not hasattr(args, 'mesh_path'): args.mesh_path = None

    if not torch.cuda.is_available():
        print("ERROR: GPU required (geo_splat env, CUDA).", file=sys.stderr)
        sys.exit(1)
    torch.cuda.set_device(torch.device("cuda:0"))
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    dataset  = mp.extract(args); pipeline = pp.extract(args)
    surface_type = args.surface_type or _infer_surface_type(dataset.source_path) \
                                     or _infer_surface_type(dataset.model_path)
    if surface_type is None and args.mesh_path is None:
        print("ERROR: provide --surface_type or --mesh_path."); sys.exit(1)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    print(f"surface={surface_type}  side={args.side_override}  tau={args.tau}")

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
    print(f"Profiling {n_sample}×{P} pts...")
    alpha_2d = np.empty((n_sample, P), dtype=np.float32)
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
        alpha_2d[s:e] = (args.tau - esdf).clamp(0,1).reshape(e-s, P).cpu().numpy()
        print(f"  chunk {s}-{e}")

    t_world = (t_mult.cpu().numpy()[None, :] *
               mx.cpu().numpy()[:, None])     # (S, P)

    # ---- GT --------------------------------------------------------------
    c_np = c.cpu().numpy().astype(np.float64)
    n_np = n_.cpu().numpy().astype(np.float64)
    print("Computing GT signed t...")
    if surface_type is not None and args.mesh_path is None:
        gt_t = gt_signed_t_polynomial(c_np, n_np, surface_type)
    else:
        gt_t = gt_signed_t_mesh(c_np, n_np, args.mesh_path)

    # ---- Per-Gaussian crossings ------------------------------------------
    # For each Gaussian:  collect Mode A crossings (g = τ−α) and Mode B
    # crossings (h = dα/dt).  For each predicate, find rows with >= 2
    # crossings (multi-crossing rows) and compare nearest-from-center vs
    # furthest-from-center against gt_t.
    def _eval_predicate(label, predicate_fn):
        nearest_e  = []
        furthest_e = []
        n_multi = 0
        for i in range(n_sample):
            if not np.isfinite(gt_t[i]): continue
            f = predicate_fn(alpha_2d[i], t_world[i])
            crosses = _zero_crossings_t(t_world[i], f)
            if len(crosses) < 2:
                continue
            n_multi += 1
            # |t| from center is just |crosses| (center is t=0 in our coord)
            order_by_abs_t = np.argsort(np.abs(crosses))
            nearest = crosses[order_by_abs_t[0]]
            furthest = crosses[order_by_abs_t[-1]]
            nearest_e.append(abs(nearest  - gt_t[i]))
            furthest_e.append(abs(furthest - gt_t[i]))
        nearest_e  = np.asarray(nearest_e)
        furthest_e = np.asarray(furthest_e)
        if len(nearest_e) == 0:
            return dict(label=label, n_multi=0)
        win = (furthest_e < nearest_e)
        tie = (furthest_e == nearest_e)
        return dict(
            label=label,
            n_multi=int(n_multi),
            pct_furthest_closer = float(win.mean()),
            pct_nearest_closer  = float((~win & ~tie).mean()),
            pct_tie             = float(tie.mean()),
            mean_abs_err_furthest=float(furthest_e.mean()),
            mean_abs_err_nearest =float(nearest_e.mean()),
            median_abs_err_furthest=float(np.median(furthest_e)),
            median_abs_err_nearest =float(np.median(nearest_e)),
            nearest_e_arr  = nearest_e,
            furthest_e_arr = furthest_e,
        )

    print("Evaluating Mode A predicate (α = τ)...")
    res_A = _eval_predicate("A: α=τ", lambda a, t: args.tau - a)
    print("Evaluating Mode B predicate (dα/dt = 0)...")
    res_B = _eval_predicate("B: dα/dt=0", lambda a, t: np.gradient(a, t))

    # ---- Plot ------------------------------------------------------------
    for tag, res in [("modeA", res_A), ("modeB", res_B)]:
        if res.get("n_multi", 0) == 0: continue
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        n_e = res["nearest_e_arr"]; f_e = res["furthest_e_arr"]
        bins = np.linspace(0, np.quantile(np.r_[n_e, f_e], 0.99), 60)
        ax.hist(n_e, bins=bins, histtype="step", lw=1.5,
                label=f"|nearest−GT|  median={np.median(n_e):.4f}")
        ax.hist(f_e, bins=bins, histtype="step", lw=1.5,
                label=f"|furthest−GT|  median={np.median(f_e):.4f}")
        ax.set_xlabel("|t_method − t_GT|  (world units)")
        ax.set_ylabel("count")
        ax.set_title(f"Phase 3 — {res['label']}  "
                     f"(n_multi={res['n_multi']}, "
                     f"pct_furthest_closer={res['pct_furthest_closer']:.1%})")
        ax.legend(); fig.tight_layout()
        fig.savefig(out_dir / f"furthest_vs_nearest_{tag}.png", dpi=120)
        plt.close(fig)

    # Strip arrays for JSON
    def _strip(d):
        return {k: v for k, v in d.items() if not k.endswith("_arr")}

    print("\n=== Phase 3 verification summary ===")
    for r in (res_A, res_B):
        print(f"  {r.get('label','?')}: {_strip(r)}")
    pass_A = res_A.get("pct_furthest_closer", 0.0) >= 0.70
    pass_B = res_B.get("pct_furthest_closer", 0.0) >= 0.70
    print(f"\n  PASS criterion (≥70% of multi-crossing rows): "
          f"Mode A → {'PASS' if pass_A else 'FAIL'}  "
          f"Mode B → {'PASS' if pass_B else 'FAIL'}")

    json_path = out_dir / "verify_furthest_crossing.json"
    with json_path.open("w") as f:
        json.dump(dict(
            surface_type=surface_type, mesh_path=args.mesh_path,
            side_override=args.side_override, tau=args.tau,
            n_sample=n_sample, n_profile_pts=P, t_range=args.t_range,
            mode_A=_strip(res_A), mode_B=_strip(res_B),
            pass_A=bool(pass_A), pass_B=bool(pass_B),
        ), f, indent=2)
    print(f"Saved {json_path}")


if __name__ == "__main__":
    main()
