#!/usr/bin/env python3
"""Fast validation of wolf0/u8 geodesic_distance/gt_geodesic.npz (post-restore+repair)."""
import sys, json, time, argparse
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")

from GenerateData.verify_geodesic_distances import (
    check_non_negativity, check_self_distance, check_triangle_inequality,
    check_symmetry, check_distance_statistics, check_closest_mesh_mapping,
)
from GenerateData.validate_all_geodesics_tosca import (
    _load_finished, _try_load_mesh,
)

def main():
    geo_dir = Path("/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/wolf0/high_res_subdivide_butterfly_4/light_0/sweep_u8/geodesic_distance")
    npz = geo_dir / "gt_geodesic.npz"

    t0 = time.time()
    print(f"Loading {npz} ...")
    d = _load_finished(npz)
    geo = d["geodesic_distances"]
    src_g = d["source_gaussian_indices"]
    gauss_pos = d["gaussian_positions"]
    cmi = d["closest_mesh_indices"]
    cmd = d["closest_mesh_distances"]
    print(f"  shape={geo.shape}  n_inf={np.sum(np.isinf(geo))}  n_nan={np.sum(np.isnan(geo))}")

    # Completion
    n_sources = geo.shape[0]
    completion = {
        "data_kind": "finished",
        "n_sources_found": int(n_sources),
        "expected_sources": 32,
        "is_complete": n_sources >= 32,
        "partial_files": 0,
        "missing_sources_sample": [],
    }

    # Try load mesh
    V, F, gvi = _try_load_mesh(geo_dir)
    mesh_avail = V is not None
    print(f"  mesh available: {mesh_avail}, V={V.shape[0] if mesh_avail else 'N/A'}")

    basic = {}

    # Non-negativity
    basic["non_negativity"] = check_non_negativity(geo)

    # Self-distance
    src_idx = d["source_indices"]
    basic["self_distance"] = check_self_distance(geo, src_g, src_idx, V if mesh_avail else None, gvi if mesh_avail else None)

    # Triangle inequality (fast: small sample)
    basic["triangle_inequality"] = check_triangle_inequality(geo, src_g, n_samples=50000, seed=42)

    # Symmetry
    basic["symmetry"] = check_symmetry(geo, src_g, src_idx, V if mesh_avail else None, gvi if mesh_avail else None)

    # Distance statistics
    basic["distance_statistics"] = check_distance_statistics(geo)

    # Inf leniency
    total = geo.size
    n_inf = int(np.sum(np.isinf(geo)))
    inf_frac = n_inf / total
    INF_THRESH = 0.005
    basic["inf_leniency"] = {
        "passed": inf_frac <= INF_THRESH,
        "inf_fraction": inf_frac,
        "n_inf": n_inf,
        "threshold": INF_THRESH,
    }

    # Closest mesh mapping
    basic["closest_mesh_mapping"] = check_closest_mesh_mapping(cmi, cmd)

    # Per-source max
    per_src_max = np.array([np.nanmax(geo[i][~np.isinf(geo[i])]) if np.any(~np.isinf(geo[i])) else np.nan for i in range(n_sources)])
    basic["per_source_max"] = {
        "mean": float(np.nanmean(per_src_max)),
        "min": float(np.nanmin(per_src_max)),
        "max": float(np.nanmax(per_src_max)),
        "per_src": per_src_max.tolist(),
    }

    # Determine status
    warnings = []
    fail = False
    if not completion["is_complete"]:
        warnings.append("WARN: incomplete sources")
    if not basic["non_negativity"]["passed"]:
        warnings.append("FAIL: non-negativity"); fail = True
    if basic["distance_statistics"].get("n_nan", 0) > 0:
        warnings.append("FAIL: NaN values"); fail = True
    tri = basic["triangle_inequality"]
    n_viol = tri.get("n_violations", tri.get("n_viol_abs>1e-3", 0))
    max_viol = tri.get("max_violation", tri.get("max_abs_viol", 0))
    if max_viol > 0.1:
        warnings.append(f"FAIL: triangle ineq max_viol={max_viol:.4g}"); fail = True
    elif n_viol > 0:
        warnings.append(f"WARN: triangle ineq n_viol={n_viol}")
    if not basic["inf_leniency"]["passed"]:
        warnings.append(f"WARN: inf_fraction={inf_frac:.4f} > {INF_THRESH}")
    if not basic["symmetry"].get("passed", True):
        warnings.append("WARN: symmetry failed")

    overall = "FAIL" if fail else ("WARN" if warnings else "PASS")

    report = {
        "shape": "wolf0",
        "pipeline": "tosca",
        "subdir": "geodesic_distance",
        "subdir_tag": "vtp",
        "sweep": "sweep_u8",
        "mode": "fast",
        "timestamp": __import__("datetime").datetime.now().isoformat(),
        "completion": completion,
        "basic": basic,
        "warnings": warnings,
        "overall_status": overall,
        "elapsed_s": round(time.time() - t0, 1),
    }

    out_json = geo_dir / "geodesic_validation_report.json"
    out_json.write_text(json.dumps(report, indent=2, default=str))
    print(f"\n{'='*60}")
    print(f"RESULT: {overall}   wolf0/u8  geodesic_distance  (fast mode)")
    print(f"  n_sources={n_sources}  n_inf={n_inf}  inf%={inf_frac*100:.3f}")
    print(f"  triangle_ineq: n_viol={n_viol}  max_viol={max_viol:.4g}")
    print(f"  self_dist_max={basic['self_distance'].get('max', 'N/A'):.5f}")
    for w in warnings:
        print(f"  {w}")
    print(f"  Report: {out_json}")
    print(f"  Elapsed: {time.time()-t0:.1f}s")
    print('='*60)
    return 0 if overall != "FAIL" else 1

if __name__ == "__main__":
    sys.exit(main())
