#!/usr/bin/env python3
"""Full deep validation on gt_geodesic_filtered.npz for one TOSCA shape.
Usage: python validate_filtered_geo.py --shape <name> --sweep_path <abs_path>
"""
import sys, json, time, argparse
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
from pathlib import Path

REPO = Path("/home/rotem.shezaf/RaDe-GS")
sys.path.insert(0, str(REPO))

from GenerateData.verify_geodesic_distances import (
    check_non_negativity, check_self_distance, check_triangle_inequality,
    check_symmetry, check_distance_statistics,
)
from GenerateData.validate_all_geodesics_tosca import _try_load_mesh


def _load_npz(path):
    d = np.load(str(path))
    return {k: d[k] for k in d.files}


def check_triangle_ineq_finite(geo, src_g, n_samples=1_000_000, seed=42):
    """Triangle inequality on finite-only triples (skip any triple with inf)."""
    rng = np.random.default_rng(seed)
    S, G = geo.shape
    n = min(n_samples, S * S * G)
    i = rng.integers(0, S, n)
    j = rng.integers(0, S, n)
    k = rng.integers(0, G, n)
    dik = geo[i, k]
    djk = geo[j, k]
    dij = geo[i, src_g[j]]  # dist from source i to source j (Gaussian)
    # Keep only fully-finite triples
    finite = np.isfinite(dik) & np.isfinite(djk) & np.isfinite(dij)
    dik_f, djk_f, dij_f = dik[finite], djk[finite], dij[finite]
    if len(dik_f) == 0:
        return {"passed": True, "n_finite_triples": 0, "note": "no finite triples"}
    viol = dik_f - (djk_f + dij_f)  # should be <= 0
    viol_abs = np.maximum(viol, 0.0)
    n_viol_1e3 = int((viol_abs > 1e-3).sum())
    n_viol_01  = int((viol_abs > 0.1).sum())
    max_viol   = float(viol_abs.max())
    return {
        "passed": max_viol <= 0.1,
        "n_finite_triples": int(finite.sum()),
        "n_viol_abs>1e-3": n_viol_1e3,
        "n_viol_abs>0.1": n_viol_01,
        "max_abs_viol": max_viol,
        "top5_worst": sorted(viol_abs.tolist(), reverse=True)[:5],
    }


def check_symmetry_finite(geo, src_g, src_vi):
    """Symmetry on finite src-src pairs only."""
    d_ss = geo[:, src_g]  # (S, S)
    diff = np.abs(d_ss - d_ss.T)
    finite = np.isfinite(d_ss) & np.isfinite(d_ss.T)
    diff_f = diff[finite]
    max_asym = float(diff_f.max()) if len(diff_f) > 0 else 0.0
    n_big = int((diff_f > 1e-3).sum() // 2)
    return {
        "passed": max_asym <= 1e-3,
        "max_asym_finite": max_asym,
        "n_pairs_gt_1e-3": n_big,
        "n_finite_pairs": int(finite.sum() // 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True)
    ap.add_argument("--sweep_path", required=True, type=Path)
    ap.add_argument("--geo_subdir", default="geodesic_distance")
    ap.add_argument("--n_triples", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sweep_tag = args.sweep_path.name
    geo_dir = args.sweep_path / args.geo_subdir
    filtered_npz = geo_dir / "gt_geodesic_filtered.npz"

    t0 = time.time()
    print(f"[{args.shape}/{sweep_tag}] Loading {filtered_npz} ...", flush=True)

    if not filtered_npz.exists():
        print(f"ERROR: {filtered_npz} not found", flush=True)
        sys.exit(2)

    d = _load_npz(filtered_npz)
    geo    = d["geodesic_distances"]       # (S, G) — bad sources removed
    src_g  = d["source_gaussian_indices"]  # (S,)
    src_vi = d["source_indices"]           # (S,) mesh vertex IDs
    gauss_pos = d["gaussian_positions"]
    orig_S = int(d.get("original_n_sources", np.array(-1)))
    bad_rows = d.get("bad_source_rows", np.array([], dtype=np.int64))

    S, G = geo.shape
    total_inf = int(np.isinf(geo).sum())
    total_nan = int(np.isnan(geo).sum())
    inf_frac = total_inf / (S * G)

    print(f"  shape=({S},{G})  orig_sources={orig_S}  bad_removed={len(bad_rows)}", flush=True)
    print(f"  total_inf={total_inf}  inf%={inf_frac*100:.4f}%  total_nan={total_nan}", flush=True)

    # Load mesh for self-dist / symmetry
    V, F, gvi = _try_load_mesh(geo_dir)
    mesh_avail = V is not None
    print(f"  mesh available={mesh_avail}", flush=True)

    checks = {}

    # 1. Non-negativity
    checks["non_negativity"] = check_non_negativity(geo)
    print(f"  non_negativity: passed={checks['non_negativity']['passed']}", flush=True)

    # 2. Self-distance
    if mesh_avail:
        checks["self_distance"] = check_self_distance(geo, src_g, src_vi, V, gvi)
    else:
        checks["self_distance"] = {"passed": None, "note": "no mesh"}
    sd = checks["self_distance"]
    print(f"  self_distance: passed={sd.get('passed')}  max={sd.get('max', 'N/A')}", flush=True)

    # 3. Triangle inequality (finite triples only)
    checks["triangle_inequality"] = check_triangle_ineq_finite(geo, src_g, args.n_triples, args.seed)
    tri = checks["triangle_inequality"]
    print(f"  triangle_ineq: passed={tri['passed']}  max_viol={tri.get('max_abs_viol',0):.6f}"
          f"  n_viol>1e-3={tri.get('n_viol_abs>1e-3',0)}", flush=True)

    # 4. Symmetry (finite pairs)
    checks["symmetry"] = check_symmetry_finite(geo, src_g, src_vi)
    sym = checks["symmetry"]
    print(f"  symmetry: passed={sym['passed']}  max_asym={sym['max_asym_finite']:.2e}"
          f"  n_pairs_gt_1e-3={sym['n_pairs_gt_1e-3']}", flush=True)

    # 5. Distance statistics
    fin = geo[np.isfinite(geo)]
    checks["distance_statistics"] = {
        "passed": total_nan == 0,
        "n_nan": total_nan,
        "n_inf": total_inf,
        "inf_fraction": float(inf_frac),
        "min": float(fin.min()) if len(fin) else float("nan"),
        "p50": float(np.median(fin)) if len(fin) else float("nan"),
        "p95": float(np.percentile(fin, 95)) if len(fin) else float("nan"),
        "max": float(fin.max()) if len(fin) else float("nan"),
    }
    ds = checks["distance_statistics"]
    print(f"  dist_stats: min={ds['min']:.3f} p50={ds['p50']:.3f} p95={ds['p95']:.3f} max={ds['max']:.3f}", flush=True)

    # 6. Inf leniency (< 0.5%)
    INF_THRESH = 0.005
    checks["inf_leniency"] = {
        "passed": inf_frac <= INF_THRESH,
        "inf_fraction": float(inf_frac),
        "n_inf": total_inf,
        "threshold": INF_THRESH,
    }

    # 7. Per-source inf distribution
    inf_per_src = np.isinf(geo).sum(axis=1)
    checks["per_source_inf"] = {
        "max_per_src": int(inf_per_src.max()),
        "mean_per_src": float(inf_per_src.mean()),
        "n_sources_with_any_inf": int((inf_per_src > 0).sum()),
        "n_sources_with_gt50_inf": int((inf_per_src > 50).sum()),
    }

    # Determine overall status
    warnings, fails = [], []
    if not checks["non_negativity"]["passed"]:
        fails.append("non_negativity")
    if total_nan > 0:
        fails.append("nan_values")
    if not tri["passed"]:
        fails.append(f"triangle_ineq max_viol={tri.get('max_abs_viol',0):.4g}")
    if not sym["passed"]:
        warnings.append(f"symmetry max_asym={sym['max_asym_finite']:.2e}")
    if not checks["inf_leniency"]["passed"]:
        warnings.append(f"inf_fraction={inf_frac*100:.3f}%>{INF_THRESH*100}%")
    if sd.get("passed") is False:
        warnings.append(f"self_dist max={sd.get('max','?')}")

    overall = "FAIL" if fails else ("WARN" if warnings else "PASS")

    report = {
        "shape": args.shape,
        "sweep": sweep_tag,
        "geo_subdir": args.geo_subdir,
        "validated_file": "gt_geodesic_filtered.npz",
        "n_sources_validated": int(S),
        "n_sources_original": int(orig_S),
        "n_bad_removed": int(len(bad_rows)),
        "bad_source_rows": bad_rows.tolist(),
        "n_gaussians": int(G),
        "checks": checks,
        "warnings": warnings,
        "fails": fails,
        "overall_status": overall,
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_json = geo_dir / "geodesic_validation_filtered_report.json"
    out_json.write_text(json.dumps(report, indent=2, default=str))

    print(f"\n{'='*60}", flush=True)
    print(f"RESULT: {overall}   {args.shape}/{sweep_tag}", flush=True)
    print(f"  sources: {S}/{orig_S} ({len(bad_rows)} bad removed)", flush=True)
    print(f"  inf%={inf_frac*100:.4f}%  tri_max={tri.get('max_abs_viol',0):.4g}"
          f"  sym_max={sym['max_asym_finite']:.2e}", flush=True)
    for f in fails:  print(f"  FAIL: {f}", flush=True)
    for w in warnings: print(f"  WARN: {w}", flush=True)
    print(f"  Report: {out_json}", flush=True)
    print(f"{'='*60}", flush=True)
    return 0 if overall != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())
