#!/usr/bin/env python3
"""
Validate FMM sentinel repair quality for one sweep.

Checks:
  1. Repair coverage   — for each source: n_inf_in_main, n_repaired, n_still_inf,
                         repair fraction, and any still-inf in main component.
  2. Repair consistency — sample repaired vertices; verify their distance is
                         locally consistent with their MMP-finite neighbors:
                         d_repaired[v] ≤ d_finite[nbr] + edge_len(v, nbr)  (for each nbr).
  3. Global inf check  — after overlaying repairs on mesh_batch_cache:
                         n_inf remaining in main component (should be 0 or very small).
  4. Self-distance     — for the source vertex: distance should be 0 exactly.

Output: printed summary + JSON report at <base>/geodesic_distance_mmp_debug/repair_validation_report.json

Usage:
  python validate_repair_quality.py --base <abs_path_to_sweep_dir>
  python validate_repair_quality.py --base <sweep> --only-source <src_v>
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))


def load_mesh(mesh_npz: Path) -> dict:
    m = np.load(str(mesh_npz), allow_pickle=True)
    verts = np.ascontiguousarray(m["vertices"], dtype=np.float64)
    faces = np.ascontiguousarray(m["faces"], dtype=np.int32)
    n_v = len(verts)
    # Build adjacency
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    A = sp.coo_matrix(
        (np.ones(len(e), dtype=np.float32), (e[:, 0], e[:, 1])),
        shape=(n_v, n_v),
    ).tocsr()
    A = A + A.T
    # Edge lengths (using average for undirected edges)
    diffs = verts[e[:, 0]] - verts[e[:, 1]]
    elen = np.linalg.norm(diffs, axis=1).astype(np.float64)
    W = sp.coo_matrix(
        (elen, (e[:, 0], e[:, 1])), shape=(n_v, n_v)
    ).tocsr()
    W = (W + W.T) * 0.5  # symmetrize
    # Main component
    nc, labels = cg.connected_components(A, directed=False)
    sizes = np.bincount(labels)
    main_label = int(np.argmax(sizes))
    in_main = labels == main_label
    return {
        "vertices": verts,
        "adj_indptr": A.indptr,
        "adj_indices": A.indices,
        "edge_len_indptr": W.indptr,
        "edge_len_indices": W.indices,
        "edge_len_data": W.data,
        "in_main": in_main,
        "n_components": nc,
        "main_size": int(sizes[main_label]),
    }


def validate_one_source(
    src_v: int,
    cache_f: Path,
    repair_f: Path | None,
    mesh: dict,
    n_consistency_samples: int,
    log: logging.Logger,
) -> dict:
    d = np.load(str(cache_f))
    dmesh = d["distances"][0].astype(np.float64)
    in_main = mesh["in_main"]

    inf_mask = np.isinf(dmesh)
    n_inf_total = int(inf_mask.sum())
    n_inf_main = int((inf_mask & in_main).sum())

    # Self-distance
    self_dist = float(dmesh[src_v]) if src_v < len(dmesh) else float("nan")

    result = {
        "src_v": src_v,
        "self_dist": self_dist,
        "n_inf_total": n_inf_total,
        "n_inf_main": n_inf_main,
        "n_repaired": 0,
        "n_still_inf": 0,
        "repair_fraction": 0.0,
        "n_consistency_violations": 0,
        "worst_consistency_violation": 0.0,
        "n_inf_main_after_repair": n_inf_main,
    }

    if repair_f is None or not repair_f.exists():
        result["repair_file"] = "missing"
        return result

    r = np.load(str(repair_f), allow_pickle=True)
    vi = np.asarray(r["repaired_vert_indices"], dtype=np.int64)
    vd = np.asarray(r["repaired_distances"], dtype=np.float64)
    still_inf = np.asarray(r["still_inf_vert_indices"], dtype=np.int64)

    n_repaired = len(vi)
    n_still = len(still_inf)
    result["n_repaired"] = n_repaired
    result["n_still_inf"] = n_still
    result["repair_fraction"] = float(n_repaired / n_inf_main) if n_inf_main > 0 else 1.0
    result["repair_file"] = "ok"

    # Apply repair overlay
    dmesh_rep = dmesh.copy()
    if n_repaired > 0:
        dmesh_rep[vi] = vd

    # Inf remaining in main component after repair
    inf_after = np.isinf(dmesh_rep) & in_main
    result["n_inf_main_after_repair"] = int(inf_after.sum())

    # Consistency check: for each repaired vertex v, check
    #   d_rep[v] <= d_rep[nbr] + edge_len(v, nbr)   for finite nbrs
    # Sample up to n_consistency_samples repaired vertices.
    rng = np.random.default_rng(42)
    if n_repaired > 0:
        sample_idx = rng.choice(n_repaired, min(n_consistency_samples, n_repaired), replace=False)
        sample_v = vi[sample_idx]
        sample_d = vd[sample_idx]

        W_indptr = mesh["edge_len_indptr"]
        W_indices = mesh["edge_len_indices"]
        W_data = mesh["edge_len_data"]

        max_viol = 0.0
        n_viol = 0
        for lv, gv, dv in zip(range(len(sample_v)), sample_v, sample_d):
            s, e = int(W_indptr[gv]), int(W_indptr[gv + 1])
            nbrs = W_indices[s:e]
            elens = W_data[s:e]
            nbr_d = dmesh_rep[nbrs]
            finite_mask = np.isfinite(nbr_d)
            if not finite_mask.any():
                continue
            # d[v] <= d[nbr] + edge_len  ↔  d[v] - edge_len <= d[nbr]
            violations = dv - elens[finite_mask] - nbr_d[finite_mask]
            pos_viol = violations[violations > 1e-6]  # allow tiny float tolerance
            if len(pos_viol) > 0:
                n_viol += 1
                max_viol = max(max_viol, float(pos_viol.max()))

        result["n_consistency_violations"] = n_viol
        result["worst_consistency_violation"] = max_viol

    return result


def validate_sweep(
    base: Path,
    only_source: int | None,
    n_consistency_samples: int,
    log: logging.Logger,
) -> dict:
    mesh_npz = base / "geodesic_distance" / "embedded_mesh" / "geodesic_mesh_data.npz"
    cache_dir = base / "geodesic_distance_mmp_debug" / "mesh_batch_cache"
    repair_dir = base / "geodesic_distance_mmp_debug" / "repair_partial"

    if not mesh_npz.exists():
        raise FileNotFoundError(f"mesh missing: {mesh_npz}")
    if not cache_dir.exists():
        raise FileNotFoundError(f"cache_dir missing: {cache_dir}")

    log.info("loading mesh from %s", mesh_npz)
    t0 = time.time()
    mesh = load_mesh(mesh_npz)
    log.info("mesh loaded in %.1fs  V=%d main_component=%d (%.1f%%)",
             time.time() - t0, len(mesh["vertices"]),
             mesh["main_size"],
             100.0 * mesh["main_size"] / len(mesh["vertices"]))

    cache_files = sorted(cache_dir.glob("mesh_batch_*.npz"))
    if only_source is not None:
        cache_files = [f for f in cache_files
                       if int(f.stem.split("_")[-1]) == only_source]

    results = []
    for cf in cache_files:
        src_v = int(cf.stem.split("_")[-1])
        repair_f = repair_dir / f"repair_{src_v}.npz" if repair_dir.exists() else None
        r = validate_one_source(src_v, cf, repair_f, mesh, n_consistency_samples, log)
        results.append(r)
        status = "✓" if r["n_inf_main_after_repair"] == 0 else "⚠"
        log.info("%s src=%d  self=%.4f  inf_main=%d→%d  repaired=%d  still_inf=%d  "
                 "consist_viol=%d  worst_viol=%.4f",
                 status, src_v, r["self_dist"],
                 r["n_inf_main"], r["n_inf_main_after_repair"],
                 r["n_repaired"], r["n_still_inf"],
                 r["n_consistency_violations"], r["worst_consistency_violation"])

    # Summary
    n_sources = len(results)
    n_repair_missing = sum(1 for r in results if r.get("repair_file") == "missing")
    total_inf_before = sum(r["n_inf_main"] for r in results)
    total_repaired = sum(r["n_repaired"] for r in results)
    total_still_inf = sum(r["n_still_inf"] for r in results)
    total_inf_after = sum(r["n_inf_main_after_repair"] for r in results)
    n_consist_viol = sum(r["n_consistency_violations"] for r in results)
    self_dist_ok = all(abs(r["self_dist"]) < 1e-6 for r in results if not np.isnan(r["self_dist"]))

    summary = {
        "base": str(base),
        "n_sources": n_sources,
        "n_repair_files_missing": n_repair_missing,
        "total_inf_main_before_repair": total_inf_before,
        "total_repaired": total_repaired,
        "total_still_inf_in_repair_files": total_still_inf,
        "total_inf_main_after_repair": total_inf_after,
        "repair_coverage_pct": 100.0 * total_repaired / total_inf_before if total_inf_before else 100.0,
        "n_consistency_violations": n_consist_viol,
        "self_dist_all_zero": self_dist_ok,
        "overall_pass": (
            n_repair_missing == 0
            and total_inf_after == 0
            and n_consist_viol == 0
            and self_dist_ok
        ),
        "per_source": results,
    }

    log.info("═══ SUMMARY ═══")
    log.info("sources: %d  repair_missing: %d  self_dist_ok: %s",
             n_sources, n_repair_missing, self_dist_ok)
    log.info("inf_main before: %d  repaired: %d (%.1f%%)  still_inf: %d  after: %d",
             total_inf_before, total_repaired,
             summary["repair_coverage_pct"],
             total_still_inf, total_inf_after)
    log.info("consistency violations: %d", n_consist_viol)
    log.info("overall_pass: %s", summary["overall_pass"])

    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--only-source", type=int, default=None)
    ap.add_argument("--n-consistency-samples", type=int, default=500,
                    help="Repaired vertices to spot-check for local consistency.")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("validate_repair")

    summary = validate_sweep(args.base, args.only_source, args.n_consistency_samples, log)

    out_path = args.base / "geodesic_distance_mmp_debug" / "repair_validation_report.json"
    out_path.write_text(json.dumps(summary, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else int(x) if isinstance(x, np.integer) else x))
    log.info("report written to %s", out_path)
    return 0 if summary["overall_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
