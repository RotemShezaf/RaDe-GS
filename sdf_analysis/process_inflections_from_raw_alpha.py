#!/usr/bin/env python
"""Process saved raw alpha profiles with threshold/mask and smoothing variants.

This is a CPU-only postprocessing script intended to run many experiments quickly
without repeating GPU rendering.
"""
from __future__ import annotations

import csv
import json
import math
from argparse import ArgumentParser
from pathlib import Path

import numpy as np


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


def _zero_crossings_t(t: np.ndarray, f: np.ndarray) -> np.ndarray:
    sgn = np.sign(f.copy())
    sgn[sgn == 0] = 1.0
    idx = np.where(np.diff(sgn) != 0)[0]
    if len(idx) == 0:
        return np.empty(0, dtype=np.float64)
    t0, t1 = t[idx], t[idx + 1]
    f0, f1 = f[idx], f[idx + 1]
    return t0 + (0.0 - f0) * (t1 - t0) / (f1 - f0 + 1e-30)


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    pad = window // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    ker = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(xp, ker, mode="valid")


def _gaussian_smooth(x: np.ndarray, window: int, sigma: float) -> np.ndarray:
    if window <= 1:
        return x
    pad = window // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    idx = np.arange(window, dtype=np.float64) - (window - 1) / 2.0
    ker = np.exp(-0.5 * (idx / max(sigma, 1e-6)) ** 2)
    ker /= np.sum(ker)
    return np.convolve(xp, ker, mode="valid")


def _smooth_profile(
    a: np.ndarray,
    method: str,
    window: int,
    polyorder: int,
    sigma: float,
) -> np.ndarray:
    if method == "none":
        return a
    if method == "moving_avg":
        return _moving_average(a, window)
    if method == "gaussian":
        return _gaussian_smooth(a, window, sigma)
    if method == "savgol":
        try:
            from scipy.signal import savgol_filter
        except ImportError as exc:
            raise RuntimeError("savgol requested but scipy is not installed") from exc
        w = window
        if w % 2 == 0:
            w += 1
        w = min(w, len(a) - (1 - len(a) % 2))
        if w < 3:
            return a
        p = min(polyorder, w - 1)
        return savgol_filter(a, w, p)
    raise ValueError(f"Unknown smoothing method: {method}")


def _segment_indices(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return contiguous True segments as [start, end) index pairs."""
    segs: list[tuple[int, int]] = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif (not v) and start is not None:
            segs.append((start, i))
            start = None
    if start is not None:
        segs.append((start, len(mask)))
    return segs


def _second_derivative_stencil(a: np.ndarray, stencil: str) -> np.ndarray:
    """Compute unscaled second derivative proxy using a chosen finite-difference stencil.

    Note: We omit division by h^2 because we only use zero-crossing locations.
    """
    d2 = np.zeros_like(a)
    n = len(a)

    if stencil == "3pt" or n < 5:
        d2[1:-1] = a[:-2] - 2.0 * a[1:-1] + a[2:]
    elif stencil == "5pt" or (stencil == "7pt" and n < 7):
        # 5-point central stencil: (-f[i+2] + 16f[i+1] - 30f[i] + 16f[i-1] - f[i-2]) / 12
        d2[2:-2] = (-a[4:] + 16.0 * a[3:-1] - 30.0 * a[2:-2] + 16.0 * a[1:-3] - a[:-4]) / 12.0
        # Fallback near boundaries.
        d2[1] = a[0] - 2.0 * a[1] + a[2]
        d2[-2] = a[-3] - 2.0 * a[-2] + a[-1]
    elif stencil == "7pt":
        # 7-point central stencil:
        # (2f[i-3] - 27f[i-2] + 270f[i-1] - 490f[i] + 270f[i+1] - 27f[i+2] + 2f[i+3]) / 180
        d2[3:-3] = (
            2.0 * a[:-6]
            - 27.0 * a[1:-5]
            + 270.0 * a[2:-4]
            - 490.0 * a[3:-3]
            + 270.0 * a[4:-2]
            - 27.0 * a[5:-1]
            + 2.0 * a[6:]
        ) / 180.0
        # Fallback near boundaries.
        d2[1:-1] = np.where(
            d2[1:-1] == 0.0,
            a[:-2] - 2.0 * a[1:-1] + a[2:],
            d2[1:-1],
        )
    else:
        raise ValueError(f"Unknown stencil: {stencil}")

    if n >= 3:
        d2[0] = d2[1]
        d2[-1] = d2[-2]
    return d2


def _inflections_on_masked_segments(
    t: np.ndarray,
    a: np.ndarray,
    mask: np.ndarray,
    lap_stencil: str,
) -> np.ndarray:
    inflections: list[np.ndarray] = []
    for s, e in _segment_indices(mask):
        if (e - s) < 3:
            continue
        ts = t[s:e]
        as_ = a[s:e]
        lap = _second_derivative_stencil(as_, lap_stencil)
        inflections.append(_zero_crossings_t(ts, lap))
    if not inflections:
        return np.empty(0, dtype=np.float64)
    return np.concatenate(inflections)


def _mask_from_mode(a_ref: np.ndarray, tau: float, mode: str, threshold: float) -> np.ndarray:
    if mode == "alpha_gt":
        return a_ref > threshold
    if mode == "alpha_ge":
        return a_ref >= threshold
    if mode == "tau_minus_alpha_gt":
        return (tau - a_ref) > threshold
    if mode == "tau_minus_alpha_ge":
        return (tau - a_ref) >= threshold
    raise ValueError(f"Unknown mask mode: {mode}")


def _merge_inflections_by_k_dt(
    inflect: np.ndarray,
    dadt: np.ndarray,
    t: np.ndarray,
    k_dt: float,
) -> np.ndarray:
    """Merge nearby inflections so kept points are at least k_dt * delta_t apart.

    Within each cluster, keep the point with largest |dalpha/dt|.
    """
    if inflect.size <= 1 or k_dt <= 0:
        return inflect

    dt = np.diff(t)
    if dt.size == 0:
        return inflect
    min_spacing = float(k_dt) * float(np.median(dt))
    if min_spacing <= 0:
        return inflect

    d_inf = np.interp(inflect, t, dadt)
    kept: list[float] = []

    i = 0
    n = inflect.size
    while i < n:
        cluster = [i]
        j = i + 1
        while j < n and (inflect[j] - inflect[i]) < min_spacing:
            cluster.append(j)
            j += 1
        c = np.array(cluster, dtype=np.int64)
        best = int(c[np.argmax(np.abs(d_inf[c]))])
        kept.append(float(inflect[best]))
        i = j

    return np.array(kept, dtype=np.float64)


def main() -> None:
    parser = ArgumentParser(description="Process raw alpha NPZ with threshold/smoothing variants.")
    parser.add_argument("--raw_npz", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)

    parser.add_argument("--mask_mode", type=str, default="tau_minus_alpha_ge",
                        choices=["alpha_gt", "alpha_ge", "tau_minus_alpha_gt", "tau_minus_alpha_ge"])
    parser.add_argument("--threshold", type=float, default=0.1)

    parser.add_argument("--smoothing", type=str, default="none",
                        choices=["none", "moving_avg", "gaussian", "savgol"])
    parser.add_argument("--smooth_window", type=int, default=11)
    parser.add_argument("--smooth_polyorder", type=int, default=3)
    parser.add_argument("--smooth_sigma", type=float, default=2.0)
    parser.add_argument("--mask_on", type=str, default="raw", choices=["raw", "smoothed"],
                        help="Use raw or smoothed alpha values to build mask.")
    parser.add_argument("--lap_stencil", type=str, default="3pt", choices=["3pt", "5pt", "7pt"],
                        help="Finite-difference stencil for second derivative (Laplacian proxy).")
    parser.add_argument("--merge_k_dt", type=float, default=0.0,
                        help="Merge inflections within k * delta_t (0 disables merge).")

    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(args.raw_npz, allow_pickle=True) as z:
        alpha_profiles = z["alpha_profiles"].astype(np.float64)
        t_world = z["t_world"].astype(np.float64)
        gt_t = z["gt_t"].astype(np.float64)
        gauss_idx = z["gauss_idx"].astype(np.int64)
        tau = float(z["tau"][0]) if "tau" in z else 0.5
        meta_json = str(z["meta_json"][0]) if "meta_json" in z else "{}"

    s_count, _ = alpha_profiles.shape

    rows: list[dict[str, float | int | str]] = []
    wins = {"max_deriv": 0, "min_deriv": 0, "max_abs_deriv": 0, "mean_max_min": 0}
    win_pool = 0

    for i in range(s_count):
        t = t_world[i]
        a_raw = alpha_profiles[i]
        a_smooth = _smooth_profile(
            a_raw,
            args.smoothing,
            args.smooth_window,
            args.smooth_polyorder,
            args.smooth_sigma,
        )

        a_for_mask = a_raw if args.mask_on == "raw" else a_smooth
        mask = _mask_from_mode(a_for_mask, tau, args.mask_mode, args.threshold)

        dadt = np.gradient(a_smooth, t)
        inflect = _inflections_on_masked_segments(t, a_smooth, mask, args.lap_stencil)
        inflect = _merge_inflections_by_k_dt(inflect, dadt, t, args.merge_k_dt)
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
                "gauss_idx": int(gauss_idx[i]),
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
            "raw_npz": str(args.raw_npz),
            "tau": float(tau),
            "mask_mode": args.mask_mode,
            "threshold": float(args.threshold),
            "smoothing": args.smoothing,
            "smooth_window": int(args.smooth_window),
            "smooth_polyorder": int(args.smooth_polyorder),
            "smooth_sigma": float(args.smooth_sigma),
            "mask_on": args.mask_on,
            "lap_stencil": args.lap_stencil,
            "merge_k_dt": float(args.merge_k_dt),
            "n_gaussians": int(s_count),
        },
        "source_meta": json.loads(meta_json),
        "coverage": {
            "n_with_inflections": int(np.sum(arr["n_inflections"] >= 1)),
            "n_with_two_or_more_inflections": int(np.sum(arr["n_inflections"] >= 2)),
        },
        "inflection_count": _safe_stats(arr["n_inflections"].astype(np.float64)),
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
    lines.append("Mode C Inflection Analysis (from raw alpha cache)")
    lines.append("=" * 80)
    lines.append("")
    lines.append("Run configuration")
    for k, v in summary["config"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("Coverage")
    lines.append(f"- with >=1 inflection: {summary['coverage']['n_with_inflections']}/{s_count}")
    lines.append(f"- with >=2 inflections: {summary['coverage']['n_with_two_or_more_inflections']}/{s_count}")
    lines.append("")

    ic = summary["inflection_count"]
    lines.append("Inflection count stats")
    lines.append(f"- count:  {ic['count']}")
    lines.append(f"- mean:   {ic['mean']:.6f}")
    lines.append(f"- median: {ic['median']:.6f}")
    lines.append(f"- p90:    {ic['p90']:.6f}")
    lines.append(f"- max:    {ic['max']:.6f}")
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

    print("\nProcessing complete.")
    print(f"Saved: {report_path}")
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
