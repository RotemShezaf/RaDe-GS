#!/usr/bin/env python3
"""
Bulk-validate TOSCA geodesic outputs (finished + partial).

For each ``geodesic_distance/`` directory under ``TrainData/TOSCA/`` this
script

  * loads either ``gt_geodesic.npz`` (finished) or concatenates all
    ``gt_partial/sources_batch_*.npz`` files (partial run);
  * runs the existing single-shape checks from
    :pyfile:`GenerateData/verify_geodesic_distances.py` (non-negativity,
    self-distance, triangle inequality, Euclidean lower bound, symmetry,
    distance statistics, closest-mesh mapping, gaussian-vertex-indices
    sanity);
  * adds two extra checks requested by the user:
      - **Inf-leniency**: Inf entries are tolerated as long as they make up
        less than ``--inf_frac_threshold`` of the matrix (default 0.5%).
        Inf usually means the gaussian sits in a different connected
        component than the source (e.g. gorilla teeth → 38 components).
      - **Per-shape max-distance histogram**: 20-bin histogram of the
        per-source maximum distance (helps spot one source that blew up).
  * writes a per-shape JSON report alongside the geodesic file
    (``geodesic_distance/bulk_validation_report.json``) and one ranked
    table (``--out_table``) plus one aggregate JSON (``--out_json``).

Usage::

    python -m GenerateData.validate_all_geodesics_tosca \
        --root ./TrainData/TOSCA \
        --out_json /tmp/tosca_validation.json \
        --out_table /tmp/tosca_validation.txt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Optional

import numpy as np

# Reuse existing check functions
from GenerateData.verify_geodesic_distances import (
    INF_THRESHOLD,
    check_closest_mesh_mapping,
    check_distance_statistics,
    check_euclidean_lower_bound,
    check_non_negativity,
    check_self_distance,
    check_symmetry,
    check_triangle_inequality,
)


# ── data loaders ────────────────────────────────────────────────────────────


def _load_finished(npz_path: Path) -> dict:
    a = np.load(npz_path)
    return {k: a[k] for k in a.files}


def _load_partial(partial_dir: Path) -> Optional[dict]:
    """Concatenate every ``sources_batch_*.npz`` in ``partial_dir``.

    Returns ``None`` if no batch files exist.
    """
    files = sorted(partial_dir.glob("sources_batch_*.npz"))
    if not files:
        return None

    src_idx: list[np.ndarray] = []
    src_gauss_idx: list[np.ndarray] = []
    src_pos: list[np.ndarray] = []
    geo: list[np.ndarray] = []
    gpos: Optional[np.ndarray] = None
    cm_idx: Optional[np.ndarray] = None
    cm_dist: Optional[np.ndarray] = None

    for f in files:
        a = np.load(f)
        src_idx.append(a["source_indices"])
        src_gauss_idx.append(a["source_gaussian_indices"])
        src_pos.append(a["source_positions"])
        geo.append(a["geodesic_distances"])
        if gpos is None:
            gpos = a["gaussian_positions"]
            cm_idx = a["closest_mesh_indices"]
            cm_dist = a["closest_mesh_distances"]

    # Deduplicate sources (some shapes were re-run; first wins).
    src_idx_arr = np.concatenate(src_idx)
    src_gauss_arr = np.concatenate(src_gauss_idx)
    src_pos_arr = np.concatenate(src_pos, axis=0)
    geo_arr = np.concatenate(geo, axis=0)

    _, keep = np.unique(src_idx_arr, return_index=True)
    keep.sort()
    return {
        "gaussian_positions": gpos,
        "closest_mesh_indices": cm_idx,
        "closest_mesh_distances": cm_dist,
        "source_indices": src_idx_arr[keep],
        "source_gaussian_indices": src_gauss_arr[keep],
        "source_positions": src_pos_arr[keep],
        "geodesic_distances": geo_arr[keep],
    }


def _try_load_mesh(geo_dir: Path):
    """Load embedded mesh from ``geo_dir/embedded_mesh/geodesic_mesh_data.npz``.

    Returns ``(V, F, gvi)`` or ``(None, None, None)``.
    """
    npz = geo_dir / "embedded_mesh" / "geodesic_mesh_data.npz"
    if not npz.exists():
        return None, None, None
    d = np.load(npz, allow_pickle=True)
    return d["vertices"], d["faces"], d["gaussian_vertex_indices"]


# ── extra checks ────────────────────────────────────────────────────────────


def check_per_source_max_histogram(
    distances: np.ndarray, n_bins: int = 20
) -> dict:
    """20-bin histogram of per-source max(distance), Inf treated as NaN."""
    finite = np.where(np.isfinite(distances), distances, np.nan)
    per_src_max = np.nanmax(finite, axis=1)
    # Drop sources with all-Inf rows (their max is NaN).
    good = per_src_max[np.isfinite(per_src_max)]
    if good.size == 0:
        return {"n_sources": int(distances.shape[0]), "n_finite": 0}
    counts, edges = np.histogram(good, bins=n_bins)
    return {
        "n_sources": int(distances.shape[0]),
        "n_finite_sources": int(good.size),
        "per_source_max_min": float(good.min()),
        "per_source_max_max": float(good.max()),
        "per_source_max_mean": float(good.mean()),
        "per_source_max_median": float(np.median(good)),
        "per_source_max_std": float(good.std()),
        "histogram_counts": counts.tolist(),
        "histogram_edges": edges.tolist(),
    }


def check_inf_leniency(
    distances: np.ndarray, max_frac: float
) -> dict:
    """Pass when Inf entries make up less than ``max_frac`` of the matrix."""
    n_inf = int(np.sum(np.isinf(distances)))
    n_total = int(distances.size)
    frac = n_inf / max(n_total, 1)
    # Distribution of Inf across gaussians (columns) — tells us whether the
    # Infs are concentrated on a small set of (likely OOC) gaussians.
    per_gauss_inf = np.isinf(distances).sum(axis=0)
    n_gauss_with_inf = int((per_gauss_inf > 0).sum())
    return {
        "passed": frac <= max_frac,
        "n_inf": n_inf,
        "n_total": n_total,
        "inf_fraction": float(frac),
        "max_allowed_fraction": float(max_frac),
        "n_gaussians_with_any_inf": n_gauss_with_inf,
        "n_gaussians_total": int(distances.shape[1]),
    }


# ── per-dir runner ──────────────────────────────────────────────────────────


def validate_one(
    geo_dir: Path, inf_frac_threshold: float
) -> dict:
    finished = geo_dir / "gt_geodesic.npz"
    partial = geo_dir / "gt_partial"
    if finished.exists():
        kind = "finished"
        try:
            data = _load_finished(finished)
        except Exception as e:
            return {"path": str(geo_dir), "kind": kind, "error": f"load_finished: {e!r}"}
    elif partial.exists():
        kind = "partial"
        try:
            data = _load_partial(partial)
        except Exception as e:
            return {"path": str(geo_dir), "kind": kind, "error": f"load_partial: {e!r}"}
        if data is None:
            return {"path": str(geo_dir), "kind": kind, "error": "no_batch_files"}
    else:
        return {"path": str(geo_dir), "kind": "missing", "error": "no_data"}

    distances = data["geodesic_distances"]
    src_pos = data["source_positions"]
    src_idx = data["source_indices"]
    src_gauss_idx = data["source_gaussian_indices"]
    g_pos = data["gaussian_positions"]
    cm_idx = data["closest_mesh_indices"]
    cm_dist = data["closest_mesh_distances"]

    V, F, gvi = _try_load_mesh(geo_dir)
    has_mesh = V is not None

    n_src, n_g = distances.shape
    report = {
        "path": str(geo_dir),
        "kind": kind,
        "n_sources": int(n_src),
        "n_gaussians": int(n_g),
        "has_mesh": has_mesh,
        "checks": {},
    }

    try:
        report["checks"]["non_negativity"] = check_non_negativity(distances)
        report["checks"]["self_distance"] = check_self_distance(
            distances, src_gauss_idx, src_idx, V, gvi,
        )
        report["checks"]["triangle_inequality"] = check_triangle_inequality(
            distances, src_gauss_idx,
        )
        report["checks"]["euclidean_lower_bound"] = check_euclidean_lower_bound(
            distances, src_idx, V, gvi,
        )
        report["checks"]["symmetry"] = check_symmetry(
            distances, src_gauss_idx, src_idx, V, gvi,
        )
        report["checks"]["distance_statistics"] = check_distance_statistics(distances)
        report["checks"]["closest_mesh_mapping"] = check_closest_mesh_mapping(
            cm_idx, cm_dist,
        )
        # Extra checks
        report["checks"]["inf_leniency"] = check_inf_leniency(
            distances, inf_frac_threshold,
        )
        report["checks"]["per_source_max_hist"] = check_per_source_max_histogram(
            distances,
        )
    except Exception as e:
        report["error"] = f"check_failed: {e!r}\n{traceback.format_exc()}"
        return report

    # Aggregate pass/fail.  Note: distance_statistics ‘fails’ on Inf, but we
    # consider the soft inf_leniency the authoritative Inf verdict.
    hard_fails: list[str] = []
    soft_warns: list[str] = []
    for name, c in report["checks"].items():
        passed = c.get("passed")
        if passed is True:
            continue
        if passed is None:
            continue
        if name == "distance_statistics":
            # Demote pure-Inf failure to a warning; surface NaN or
            # above-threshold as hard fails.
            if c.get("n_nan", 0) > 0 or c.get("n_above_threshold", 0) - c.get("n_inf", 0) > 0:
                hard_fails.append(name)
            else:
                soft_warns.append(name)
        else:
            hard_fails.append(name)
    report["hard_fails"] = hard_fails
    report["soft_warns"] = soft_warns
    report["all_passed"] = len(hard_fails) == 0
    return report


# ── CLI ─────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="./TrainData/TOSCA",
                   help="Directory tree to walk.")
    p.add_argument("--out_json", default="/tmp/tosca_geodesic_validation.json")
    p.add_argument("--out_table", default="/tmp/tosca_geodesic_validation.txt")
    p.add_argument("--inf_frac_threshold", type=float, default=5e-3,
                   help="Maximum fraction of Inf entries allowed (default 0.5%%).")
    p.add_argument("--write_per_shape", action="store_true", default=True,
                   help="Also write bulk_validation_report.json under each shape.")
    return p.parse_args()


def _short_path(p: str) -> str:
    """Compact a long output path to '<shape>/<variant>'."""
    parts = Path(p).parts
    # Drop leading ./TrainData/TOSCA/SyntheticColmapData/<class>
    if "SyntheticColmapData" in parts:
        i = parts.index("SyntheticColmapData") + 1
        parts = parts[i:]
    # Drop trailing 'geodesic_distance'
    if parts and parts[-1] == "geodesic_distance":
        parts = parts[:-1]
    return "/".join(parts)


def main() -> int:
    args = parse_args()
    root = Path(args.root)
    if not root.exists():
        print(f"root not found: {root}", file=sys.stderr)
        return 2

    geo_dirs = sorted(d for d in root.rglob("geodesic_distance") if d.is_dir())
    if not geo_dirs:
        print(f"No geodesic_distance/ dirs found under {root}", file=sys.stderr)
        return 2

    print(f"Found {len(geo_dirs)} geodesic_distance/ dirs.  Validating…")
    all_reports: list[dict] = []
    t0 = time.time()
    for i, d in enumerate(geo_dirs, 1):
        print(f"  [{i:2d}/{len(geo_dirs)}] {_short_path(str(d))} ... ",
              end="", flush=True)
        r = validate_one(d, args.inf_frac_threshold)
        all_reports.append(r)
        if "error" in r:
            print(f"ERROR ({r['error'].splitlines()[0][:80]})")
        else:
            hf = r.get("hard_fails", [])
            sw = r.get("soft_warns", [])
            tag = "PASS" if not hf else "FAIL"
            extra = []
            if hf:
                extra.append(f"fails={','.join(hf)}")
            if sw:
                extra.append(f"warns={','.join(sw)}")
            print(f"{tag} [{r['kind']} n_src={r['n_sources']} n_g={r['n_gaussians']}]"
                  + (f"  {' '.join(extra)}" if extra else ""))
        if args.write_per_shape:
            try:
                (d / "bulk_validation_report.json").write_text(json.dumps(r, indent=2))
            except OSError as exc:
                print(f"      (could not write per-shape report: {exc})")
    print(f"Done in {time.time()-t0:.1f}s.")

    # ── ranked table ────────────────────────────────────────────────────
    rows: list[tuple[int, int, str, dict]] = []
    for r in all_reports:
        if "error" in r:
            rows.append((0, 0, r["path"], r))
            continue
        rows.append((
            -len(r.get("hard_fails", [])),
            -len(r.get("soft_warns", [])),
            r["path"],
            r,
        ))
    # Sort worst first
    rows.sort(key=lambda t: (t[0], t[1]))

    lines: list[str] = []
    lines.append(
        f"{'shape/variant':<60} {'kind':<8} {'n_src':>5} {'n_g':>7} "
        f"{'hard_fail':<40} {'soft_warn':<25} {'inf%':>6}"
    )
    lines.append("-" * 160)
    for _, _, _, r in rows:
        sp = _short_path(r["path"])[:60]
        if "error" in r:
            lines.append(f"{sp:<60} ERROR    {'':>5} {'':>7} {r['error'].splitlines()[0][:40]:<40}")
            continue
        inf_pct = r["checks"]["inf_leniency"]["inf_fraction"] * 100
        lines.append(
            f"{sp:<60} {r['kind']:<8} {r['n_sources']:>5d} {r['n_gaussians']:>7d} "
            f"{','.join(r.get('hard_fails', []))[:40]:<40} "
            f"{','.join(r.get('soft_warns', []))[:25]:<25} "
            f"{inf_pct:>5.2f}%"
        )

    table_text = "\n".join(lines)
    Path(args.out_table).write_text(table_text + "\n")
    Path(args.out_json).write_text(json.dumps(all_reports, indent=2))

    print(f"\nWrote per-shape JSON to:   {args.out_json}")
    print(f"Wrote ranked table to:     {args.out_table}\n")
    print(table_text)

    n_fail = sum(1 for r in all_reports if r.get("hard_fails"))
    n_err = sum(1 for r in all_reports if "error" in r)
    n_pass = len(all_reports) - n_fail - n_err
    print(f"\nSummary: {n_pass} PASS, {n_fail} FAIL, {n_err} ERROR")
    return 0 if (n_fail == 0 and n_err == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
