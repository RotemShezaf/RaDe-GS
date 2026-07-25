"""Sweep Mode C (Laplacian / dα²/dt² inflection) over K_LAP × K_EPS_LAP × heuristic.

Loads scene once, mutates the K_LAP / K_EPS_LAP module globals in
``calculate_centers_sdf`` between runs, and compares each result against
analytic polynomial GT.

Usage::

    /home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python \\
        sweep_mode_c.py -s <scene> -m <model> --iteration -1 \\
        --surface_type Saddle --tau 0.5 --side_override all_cameras \\
        --out_dir /tmp/sweep_C
"""
from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from scene import Scene
import calculate_centers_sdf as ccs
from calculate_centers_sdf import calculate_centers_sdf, get_gaussian_normals
from GenerateData.utils.geodesic_mesh_utils import project_gaussians_to_surface


def _resolve_iteration(model_path, iteration=-1):
    pc = Path(model_path) / "point_cloud"
    iters = [int(d.name.split("_", 1)[1]) for d in pc.iterdir()
             if d.is_dir() and d.name.startswith("iteration_")]
    return max(iters) if iteration < 0 else iteration


@torch.no_grad()
def main():
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline_p = PipelineParams(parser)
    parser.add_argument("--iteration",     type=int,   default=-1)
    parser.add_argument("--surface_type",  type=str,   default=None)
    parser.add_argument("--tau",           type=float, default=0.5)
    parser.add_argument("--side_override", type=str,   default="all_cameras",
                        choices=["above", "below", "all_cameras"])
    parser.add_argument("--out_dir",       type=str,   required=True)
    parser.add_argument("--k_lap_grid",    type=str,
                        default="0.5,1.0,1.5,2.0,3.0")
    parser.add_argument("--k_eps_grid",    type=str,
                        default="0.1,0.25,0.5")
    parser.add_argument("--heuristic_grid", type=str,
                        default="max_grad")
    parser.add_argument("--n_binary_steps", type=int, default=12)

    pre, _ = parser.parse_known_args()
    surface_type   = pre.surface_type
    tau            = pre.tau
    side_override  = pre.side_override
    out_dir        = Path(pre.out_dir)
    iteration      = pre.iteration
    K_LAP_grid     = [float(x) for x in pre.k_lap_grid.split(",")]
    K_EPS_grid     = [float(x) for x in pre.k_eps_grid.split(",")]
    H_grid         = pre.heuristic_grid.split(",")
    n_binary_steps = pre.n_binary_steps

    args = get_combined_args(parser)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.cuda.set_device(torch.device("cuda:0"))
    np.random.seed(0); torch.manual_seed(0)

    dataset = model.extract(args)
    pipeline = pipeline_p.extract(args)
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    kernel_size = dataset.kernel_size

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    cams = list(scene.getTrainCameras())
    print(f"{len(cams)} cameras, {gaussians.get_xyz.shape[0]} Gaussians")

    centers_np = gaussians.get_xyz.detach().cpu().numpy()
    normals_t = get_gaussian_normals(gaussians)
    normals_np = normals_t.detach().cpu().numpy()

    # GT signed t = (proj - center)·n   ; SDF_GT = -t  (matches return convention).
    proj = project_gaussians_to_surface(centers_np.astype(np.float32), surface_type)
    t_gt = np.einsum("ij,ij->i",
                     proj.astype(np.float64) - centers_np.astype(np.float64),
                     normals_np.astype(np.float64))
    sdf_gt = -t_gt   # convention: SDF = -t (outward t positive → inside)
    print(f"GT |sdf| stats: median={np.median(np.abs(sdf_gt)):.4f}  "
          f"mean={np.mean(np.abs(sdf_gt)):.4f}  max={np.max(np.abs(sdf_gt)):.4f}")

    results = []
    total = len(K_LAP_grid) * len(K_EPS_grid) * len(H_grid)
    idx = 0
    for k_lap in K_LAP_grid:
        for k_eps in K_EPS_grid:
            for heur in H_grid:
                idx += 1
                ccs.K_LAP = float(k_lap)
                ccs.K_EPS_LAP = float(k_eps)
                tag = f"KLAP{k_lap}_KEPS{k_eps}_{heur}"
                print(f"\n=== [{idx}/{total}] {tag} ===")
                sdf_t = calculate_centers_sdf(
                    gaussians, cams, pipeline, background, kernel_size,
                    n_binary_steps=n_binary_steps,
                    surface_type=surface_type,
                    force_surface_aware=True,
                    tau=tau,
                    side_override=side_override,
                    search_mode="laplacian",
                    fork_heuristic=heur,
                )
                sdf_np = sdf_t.numpy().reshape(-1)
                finite = np.isfinite(sdf_np)
                n_total = sdf_np.size
                n_floater = (~finite).sum()
                err = sdf_np[finite] - sdf_gt[finite]
                abs_err = np.abs(err)
                # Restrict mean/median to "near-surface" points where GT is meaningful
                # (filter out gaussians whose projected t exceeds 5x that of typical).
                row = {
                    "tag": tag,
                    "K_LAP": float(k_lap),
                    "K_EPS_LAP": float(k_eps),
                    "heuristic": heur,
                    "n_total": int(n_total),
                    "n_floater": int(n_floater),
                    "pct_floater": float(n_floater) / n_total,
                    "n_finite": int(finite.sum()),
                    "mean_abs_err": float(abs_err.mean()) if abs_err.size else float("nan"),
                    "median_abs_err": float(np.median(abs_err)) if abs_err.size else float("nan"),
                    "p90_abs_err": float(np.quantile(abs_err, 0.9)) if abs_err.size else float("nan"),
                    "rmse": float(np.sqrt((err ** 2).mean())) if err.size else float("nan"),
                    "sign_correct_pct": float(((np.sign(sdf_np[finite]) == np.sign(sdf_gt[finite])) | (sdf_gt[finite] == 0)).mean()) if finite.any() else float("nan"),
                }
                # combined score: penalize floaters + median error
                # lower is better.
                row["score"] = (
                    row["pct_floater"]
                    + 50.0 * row["median_abs_err"]
                )
                results.append(row)
                print(f"  floater={row['pct_floater']*100:.1f}%  "
                      f"median|err|={row['median_abs_err']:.5f}  "
                      f"mean|err|={row['mean_abs_err']:.5f}  "
                      f"sign_ok={row['sign_correct_pct']*100:.1f}%  "
                      f"score={row['score']:.4f}")
                # Save sdf array per config for later
                np.savez(out_dir / f"sdf_{tag}.npz", sdf=sdf_np, finite=finite)

    # Sort by score
    results.sort(key=lambda r: r["score"])
    with open(out_dir / "sweep_results.json", "w") as f:
        json.dump({
            "scene": str(dataset.source_path),
            "surface_type": surface_type,
            "tau": tau,
            "side_override": side_override,
            "n_binary_steps": n_binary_steps,
            "results_sorted_by_score": results,
        }, f, indent=2)

    print("\n\n=== SWEEP RESULTS (best → worst by score) ===")
    print(f"{'tag':<35} {'flt%':>6} {'med|e|':>10} {'mean|e|':>10} {'sgn%':>6} {'score':>8}")
    for r in results:
        print(f"{r['tag']:<35} {r['pct_floater']*100:>5.1f}% "
              f"{r['median_abs_err']:>10.5f} {r['mean_abs_err']:>10.5f} "
              f"{r['sign_correct_pct']*100:>5.1f}% {r['score']:>8.4f}")
    print(f"\nSaved -> {out_dir/'sweep_results.json'}")


if __name__ == "__main__":
    main()
