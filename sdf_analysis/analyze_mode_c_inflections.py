"""Mode C inflection analysis on polynomial/mesh scenes.

Computes alpha profiles along Gaussian normals for a random subset and compares
inflection-based candidates against GT signed distance along the normal.

Requested analysis:
- 500 Gaussians x 500 profile points (defaults).
- Inflection points from robust detector (Savitzky-Golay smoothing + thresholding).
- Distances between inflection points.
- Distances of candidate picks to GT projection distance.
- Candidate comparison:
  1) max derivative inflection
  2) min derivative inflection
  3) max absolute derivative inflection
  4) mean of max/min derivative inflections
"""
from __future__ import annotations

import csv
import json
import math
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


def _zero_crossings_t(t: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Find t-values where f crosses zero via linear interpolation."""
    sgn = np.sign(f.copy())
    sgn[sgn == 0] = 1.0
    idx = np.where(np.diff(sgn) != 0)[0]
    if len(idx) == 0:
        return np.empty(0, dtype=np.float64)
    t0, t1 = t[idx], t[idx + 1]
    f0, f1 = f[idx], f[idx + 1]
    return t0 + (0.0 - f0) * (t1 - t0) / (f1 - f0 + 1e-30)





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
    N = R.shape[0]
    return R.gather(2, min_idx[:, None, None].expand(N, 3, 1)).squeeze(2)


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


def _safe_stats(x: np.ndarray) -> dict[str, float | int]:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"count": 0, "mean": math.nan, "median": math.nan, "p90": math.nan, "max": math.nan}
    return {
        "count": int(x.size),
        "mean": float(np.mean(x)),
        "median": float(np.median(x)),
        "p90": float(np.percentile(x, 90)),
        "max": float(np.max(x)),
    }


@torch.no_grad()
def main() -> None:
    parser = ArgumentParser(description="Analyze Mode C inflection points vs GT signed distance.")
    mp = ModelParams(parser, sentinel=True)
    pp = PipelineParams(parser)

    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--n_gaussians", type=int, default=500)
    parser.add_argument("--n_points", type=int, default=500)
    parser.add_argument("--t_range", type=float, default=4.0,
                        help="Profile range = ±t_range * max_scale")
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--side_override", type=str, default="all_cameras",
                        choices=["above", "below", "all_cameras"])
    parser.add_argument("--surface_type", type=str, default=None)
    parser.add_argument("--mesh_path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk_gaussians", type=int, default=50,
                        help="Gaussians per render chunk (memory/perf tradeoff).")
    parser.add_argument("--out_dir", type=str, default="analysis_output/mode_c_inflection_report")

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

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    N = centers_all.shape[0]
    S = min(int(args.n_gaussians), N)
    rng = np.random.default_rng(int(args.seed))
    pick = rng.choice(N, size=S, replace=False)
    pick_t = torch.as_tensor(pick, device="cuda", dtype=torch.long)

    centers = centers_all[pick_t]
    normals = normals_all[pick_t]
    max_scale = max_scale_all[pick_t]

    P = int(args.n_points)
    t_mult = torch.linspace(-args.t_range, args.t_range, P, device="cuda")

    alpha_profiles = np.empty((S, P), dtype=np.float64)
    print(f"Evaluating alpha profiles: S={S}, P={P}, total={S * P} points")

    for s in range(0, S, int(args.chunk_gaussians)):
        e = min(S, s + int(args.chunk_gaussians))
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
        alpha_profiles[s:e, :] = alpha_flat.reshape(e - s, P).cpu().numpy().astype(np.float64)
        print(f"  chunk {s}:{e} done")

    t_world = t_mult.cpu().numpy()[None, :] * max_scale.cpu().numpy()[:, None]

    c_np = centers.cpu().numpy().astype(np.float64)
    n_np = normals.cpu().numpy().astype(np.float64)
    if surface_type is not None and args.mesh_path is None:
        gt_t = gt_signed_t_polynomial(c_np, n_np, surface_type)
    else:
        gt_t = gt_signed_t_mesh(c_np, n_np, args.mesh_path)

    rows: list[dict[str, float | int]] = []
    wins = {"max_deriv": 0, "min_deriv": 0, "max_abs_deriv": 0, "mean_max_min": 0}
    win_pool = 0

    for i in range(S):
        t = t_world[i]
        a = alpha_profiles[i]
        dadt = np.gradient(a, t)

        # Filter to only points where alpha > 0.1 (signal-rich region)
        mask = args.tau -a  >= 0.1
        t_filtered = t[mask]
        a_filtered = a[mask]
        
        # Compute inflections on filtered profile using raw Laplacian (no smoothing)
        if len(t_filtered) >= 3:
            lap_filtered = np.zeros_like(a_filtered)
            lap_filtered[1:-1] = a_filtered[:-2] - 2.0 * a_filtered[1:-1] + a_filtered[2:]
            lap_filtered[0] = lap_filtered[1]
            lap_filtered[-1] = lap_filtered[-2]
            inflect = _zero_crossings_t(t_filtered, lap_filtered)
        else:
            inflect = np.array([], dtype=np.float64)
        
        gt = float(gt_t[i])

        t_max = math.nan
        t_min = math.nan
        t_abs = math.nan
        t_mean = math.nan
        d_max = math.nan
        d_min = math.nan
        d_abs = math.nan

        if inflect.size > 0:
            d_inf = np.interp(inflect, t, dadt)
            imax = int(np.argmax(d_inf))
            imin = int(np.argmin(d_inf))
            iabs = int(np.argmax(np.abs(d_inf)))
            t_max = float(inflect[imax])
            t_min = float(inflect[imin])
            t_abs = float(inflect[iabs])
            d_max = float(d_inf[imax])
            d_min = float(d_inf[imin])
            d_abs = float(d_inf[iabs])
            if np.isfinite(t_max) and np.isfinite(t_min):
                t_mean = 0.5 * (t_max + t_min)

        err_max = abs(t_max - gt) if np.isfinite(t_max) and np.isfinite(gt) else math.nan
        err_min = abs(t_min - gt) if np.isfinite(t_min) and np.isfinite(gt) else math.nan
        err_abs = abs(t_abs - gt) if np.isfinite(t_abs) and np.isfinite(gt) else math.nan
        err_mean = abs(t_mean - gt) if np.isfinite(t_mean) and np.isfinite(gt) else math.nan
        dist_between = abs(t_max - t_min) if np.isfinite(t_max) and np.isfinite(t_min) else math.nan

        cand = {
            "max_deriv": err_max,
            "min_deriv": err_min,
            "max_abs_deriv": err_abs,
            "mean_max_min": err_mean,
        }
        finite_cand = {k: v for k, v in cand.items() if np.isfinite(v)}
        winner = "none"
        if finite_cand:
            winner = min(finite_cand, key=finite_cand.get)
            wins[winner] += 1
            win_pool += 1

        rows.append(
            {
                "gauss_idx": int(pick[i]),
                "gt_t": gt,
                "n_inflections": int(inflect.size),
                "t_max_deriv": t_max,
                "t_min_deriv": t_min,
                "t_max_abs_deriv": t_abs,
                "t_mean_max_min": t_mean,
                "dadt_at_t_max": d_max,
                "dadt_at_t_min": d_min,
                "dadt_at_t_abs": d_abs,
                "dist_between_inflections": dist_between,
                "abs_err_max_deriv": err_max,
                "abs_err_min_deriv": err_min,
                "abs_err_max_abs_deriv": err_abs,
                "abs_err_mean_max_min": err_mean,
                "winner": winner,
            }
        )

    arr = {
        "err_max": np.array([r["abs_err_max_deriv"] for r in rows], dtype=np.float64),
        "err_min": np.array([r["abs_err_min_deriv"] for r in rows], dtype=np.float64),
        "err_abs": np.array([r["abs_err_max_abs_deriv"] for r in rows], dtype=np.float64),
        "err_mean": np.array([r["abs_err_mean_max_min"] for r in rows], dtype=np.float64),
        "dist_between": np.array([r["dist_between_inflections"] for r in rows], dtype=np.float64),
        "n_inflections": np.array([r["n_inflections"] for r in rows], dtype=np.int32),
    }

    summary = {
        "config": {
            "surface_type": surface_type,
            "mesh_path": args.mesh_path,
            "side_override": args.side_override,
            "tau": float(args.tau),
            "n_gaussians": int(S),
            "n_points": int(P),
            "t_range": float(args.t_range),
            "seed": int(args.seed),
        },
        "coverage": {
            "n_with_inflections": int(np.sum(arr["n_inflections"] >= 1)),
            "n_with_two_or_more_inflections": int(np.sum(arr["n_inflections"] >= 2)),
        },
        "distance_between_inflections": _safe_stats(arr["dist_between"]),
        "abs_error_to_gt": {
            "max_deriv": _safe_stats(arr["err_max"]),
            "min_deriv": _safe_stats(arr["err_min"]),
            "max_abs_deriv": _safe_stats(arr["err_abs"]),
            "mean_max_min": _safe_stats(arr["err_mean"]),
        },
        "winner_counts": wins,
        "winner_rates": {k: (v / win_pool if win_pool > 0 else math.nan) for k, v in wins.items()},
        "winner_pool": int(win_pool),
    }

    csv_path = out_dir / "per_gaussian.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["gauss_idx"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    json_path = out_dir / "summary.json"
    with json_path.open("w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)

    report_path = out_dir / "report.txt"
    lines: list[str] = []
    lines.append("Mode C Inflection Analysis Report")
    lines.append("=" * 80)
    lines.append("")
    lines.append("Run configuration")
    for k, v in summary["config"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("Coverage")
    lines.append(f"- with >=1 inflection: {summary['coverage']['n_with_inflections']}/{S}")
    lines.append(f"- with >=2 inflections: {summary['coverage']['n_with_two_or_more_inflections']}/{S}")
    lines.append("")
    db = summary["distance_between_inflections"]
    lines.append("Distance between max-deriv and min-deriv inflections")
    lines.append(f"- count:  {db['count']}")
    lines.append(f"- mean:   {db['mean']:.6f}")
    lines.append(f"- median: {db['median']:.6f}")
    lines.append(f"- p90:    {db['p90']:.6f}")
    lines.append(f"- max:    {db['max']:.6f}")
    lines.append("")

    lines.append("Absolute error to GT signed projection distance |t_candidate - t_gt|")
    for key in ("max_deriv", "min_deriv", "max_abs_deriv", "mean_max_min"):
        s = summary["abs_error_to_gt"][key]
        lines.append(f"- {key}:")
        lines.append(f"  count={s['count']} mean={s['mean']:.6f} median={s['median']:.6f} p90={s['p90']:.6f} max={s['max']:.6f}")
    lines.append("")

    lines.append("Which candidate is closest to GT (winner rates)")
    for k, v in summary["winner_counts"].items():
        r = summary["winner_rates"][k]
        lines.append(f"- {k}: {v}/{summary['winner_pool']} ({100.0 * r:.2f}%)")

    report_path.write_text("\n".join(lines) + "\n")

    print("\nAnalysis complete.")
    print(f"Saved: {report_path}")
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
