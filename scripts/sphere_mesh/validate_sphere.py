"""Per-shape validator for the sphere mesh-vertex track.

Hard gate (agreed 2026-07-16, plans/plan_sphere_mesh_track_2026-07-16.md):
  unit-norm max dev < 1e-12 ; vertex count within +-2 % of target ; single
  component ; watertight + winding-consistent (manifold) ; Euler == 2 ;
  0 Inf/NaN in dvert ; source self-distance < 1e-6 ; all dvert <= pi + eps ;
  chord <= arc (Euclidean lower bound, sampled) ; triangle inequality
  (sampled, via source-source distances) ; dvert matches the recomputed
  analytic arccos to float32 rounding ; source_positions == V[idx] exactly;
  normals == positions. Min-angle / sliver stats are WARN-only.

Optionally (--ring_sizes) computes EXACT max ring-k BFS neighborhood sizes
per level (sparse boolean matrix powers over ALL vertices) — needed to set
patch_max_neighbors before patch generation (a sample under-estimates; see
the tosca_mm_clrf_v2_84_mmp lesson).

Usage:
  python scripts/sphere_mesh/validate_sphere.py --shape sphere0 \
      [--root TrainData/Sphere/mesh_multilevel] [--ring_sizes] [--n_samples 200000]
Writes <root>/<shape>/validate_sphere.json ; exit code 1 on FAIL.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

UNIT_NORM_TOL = 1e-12
SELF_DIST_TOL = 1e-6
F32_EPS = 3e-7  # float32 rounding slack for stored-vs-recomputed / bounds


def exact_ring_sizes(F: np.ndarray, V: int, rings=(1, 2, 3, 4)) -> dict:
    """EXACT max/mean BFS ring-neighborhood size over ALL vertices."""
    import scipy.sparse as sp

    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.csr_matrix((np.ones(len(e), bool), (e[:, 0], e[:, 1])),
                      shape=(V, V), dtype=bool)
    A = (A + A.T).astype(bool)
    reach = A.copy()
    out = {}
    for r in range(1, max(rings) + 1):
        if r > 1:
            reach = ((reach @ A) + reach).astype(bool)
        if r in rings:
            sizes = np.asarray(reach.sum(axis=1)).ravel() - 1  # exclude self
            out[r] = {"max": int(sizes.max()), "mean": float(sizes.mean()),
                      "p99": float(np.percentile(sizes, 99))}
    return out


def validate_level(level_dir: Path, targets_by_level: dict, rng: np.random.Generator,
                   n_samples: int, ring_sizes: bool,
                   iso_gates: dict = None) -> dict:
    import trimesh

    name = level_dir.name                     # level_<N>_v<count>
    level_idx = int(name.split("_")[1])
    m = trimesh.load(str(level_dir / "mesh.ply"), process=False)
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces, np.int64)
    gz = np.load(level_dir / "gt_geodesic.npz")
    dvert = gz["dvert"]
    src = gz["source_vertex_indices"].astype(np.int64)
    src_pos = gz["source_positions"]
    S = len(src)

    rep = {"level_dir": name, "level": level_idx,
           "n_vertices": int(len(V)), "n_faces": int(len(F)),
           "n_sources": int(S)}
    checks = {}

    # --- mesh geometry / topology -------------------------------------------
    unit_dev = float(np.abs(np.linalg.norm(V, axis=1) - 1.0).max())
    checks["unit_norm"] = unit_dev < UNIT_NORM_TOL
    rep["unit_norm_max_dev"] = unit_dev

    target = targets_by_level.get(level_idx)
    if target:
        cerr = abs(len(V) - target) / target
        checks["count"] = cerr <= 0.02
        rep["count_rel_err"] = float(cerr)

    n_edges = len(trimesh.Trimesh(vertices=V, faces=F, process=False).edges_unique)
    tm = trimesh.Trimesh(vertices=V, faces=F, process=False)
    checks["euler_2"] = (len(V) - n_edges + len(F)) == 2
    checks["watertight"] = bool(tm.is_watertight)
    checks["winding"] = bool(tm.is_winding_consistent)
    checks["single_component"] = tm.body_count == 1
    checks["dirname_count"] = name.endswith(f"_v{len(V)}")

    from GenerateData.sphere_mesh.sphere_mesh_lib import face_min_angles_deg
    ang = face_min_angles_deg(V, F)
    rep["min_angle_deg"] = float(ang.min())            # WARN-only (uv track)
    rep["frac_angle_lt10"] = float((ang < 10).mean())  # WARN-only

    if iso_gates:  # sphere_iso track (Q14/Q15): CV + min-angle are HARD
        from GenerateData.sphere_mesh.sphere_mesh_lib import edge_length_metrics
        rep.update(edge_length_metrics(V, F))  # all Q3 metrics reported
        checks["edge_cv"] = rep["edge_cv"] <= iso_gates["edge_cv_gate"]
        checks["min_angle"] = (
            rep["min_angle_deg"] >= iso_gates["min_angle_gate_deg"])

    nz = np.load(level_dir / "normals.npz")["normals"]
    checks["normals_are_positions"] = bool(
        np.abs(nz - V.astype(np.float32)).max() < 1e-6)

    # --- geodesic -------------------------------------------------------------
    checks["finite"] = bool(np.isfinite(dvert).all())
    checks["non_negative"] = bool((dvert >= 0).all())
    checks["le_pi"] = bool((dvert <= np.pi + F32_EPS).all())
    checks["self_zero"] = bool(
        np.abs(dvert[np.arange(S), src]).max() < SELF_DIST_TOL)
    checks["source_positions_exact"] = bool((src_pos == V[src]).all())
    sm = np.load(level_dir / "source_map.npz")["source_local"]
    checks["source_map_matches"] = bool((sm == src).all())

    # stored vs recomputed analytic (float32 rounding only)
    ss = rng.choice(S, size=min(S, 16), replace=False)
    vv = rng.choice(len(V), size=min(len(V), 50_000), replace=False)
    recomp = np.arccos(np.clip(V[src[ss]] @ V[vv].T, -1.0, 1.0))
    rep["recompute_max_abs_err"] = float(
        np.abs(dvert[np.ix_(ss, vv)].astype(np.float64) - recomp).max())
    checks["matches_analytic"] = rep["recompute_max_abs_err"] < F32_EPS * 4

    # Euclidean lower bound: chord <= arc
    si = rng.integers(0, S, n_samples)
    vi = rng.integers(0, len(V), n_samples)
    chord = np.linalg.norm(V[src[si]] - V[vi], axis=1)
    viol = chord - dvert[si, vi].astype(np.float64)
    rep["euclid_lb_max_viol"] = float(viol.max())
    checks["euclid_lb"] = rep["euclid_lb_max_viol"] < F32_EPS * 4

    # triangle inequality: d(a,x) <= d(a,b) + d(b,x), a,b sources
    ai = rng.integers(0, S, n_samples)
    bi = rng.integers(0, S, n_samples)
    xi = rng.integers(0, len(V), n_samples)
    dab = dvert[ai, src[bi]].astype(np.float64)
    tri = dvert[ai, xi].astype(np.float64) - dab - dvert[bi, xi].astype(np.float64)
    rep["triangle_max_viol"] = float(tri.max())
    checks["triangle_inequality"] = rep["triangle_max_viol"] < F32_EPS * 4

    # source-source symmetry: d(a, src_b) == d(b, src_a)
    sym = np.abs(dvert[np.ix_(np.arange(S), src)] -
                 dvert[np.ix_(np.arange(S), src)].T).max()
    rep["source_symmetry_max"] = float(sym)
    checks["source_symmetry"] = sym < F32_EPS * 4

    if ring_sizes:
        rep["ring_sizes"] = exact_ring_sizes(F, len(V))

    rep["checks"] = {k: bool(v) for k, v in checks.items()}
    rep["pass"] = all(checks.values())
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True)
    ap.add_argument("--root", default="TrainData/Sphere/mesh_multilevel")
    ap.add_argument("--n_samples", type=int, default=200_000)
    ap.add_argument("--ring_sizes", action="store_true",
                    help="also compute EXACT max ring-k sizes (for caps)")
    ap.add_argument("--levels", default=None,
                    help="comma/space-separated level indices to validate "
                         "(default: ALL levels present). With this flag the "
                         "report goes to validate_sphere_levels_<a_b_c>.json so "
                         "the full-run validate_sphere.json is not clobbered, "
                         "and completeness is judged over the REQUESTED levels.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    want_levels = None
    if args.levels:
        want_levels = sorted({int(t) for t in
                              args.levels.replace(",", " ").split()})

    shape_dir = Path(args.root) / args.shape
    manifest = json.loads((shape_dir / "manifest_sphere.json").read_text())
    targets_by_level = {i + 1: t for i, t in enumerate(manifest["targets"])}
    iso_gates = ({"edge_cv_gate": manifest["edge_cv_gate"],
                  "min_angle_gate_deg": manifest["min_angle_gate_deg"]}
                 if manifest.get("base_mode", "uv") != "uv" else None)
    rng = np.random.default_rng(args.seed)

    levels = sorted(shape_dir.glob("level_*_v*"),
                    key=lambda p: int(p.name.split("_")[1]))
    if want_levels is not None:
        levels = [p for p in levels
                  if int(p.name.split("_")[1]) in want_levels]
    out = {"shape": args.shape, "n_levels": len(levels), "levels": []}
    if want_levels is not None:
        out["requested_levels"] = want_levels
    for ld in levels:
        rep = validate_level(ld, targets_by_level, rng, args.n_samples,
                             args.ring_sizes, iso_gates=iso_gates)
        out["levels"].append(rep)
        status = "PASS" if rep["pass"] else "FAIL"
        print(f"[{args.shape}] {ld.name}: {status} "
              f"(unit {rep['unit_norm_max_dev']:.1e}, "
              f"tri {rep['triangle_max_viol']:.1e}, "
              f"minang {rep['min_angle_deg']:.2f} deg)")
        if not rep["pass"]:
            bad = [k for k, v in rep["checks"].items() if not v]
            print(f"    failed checks: {bad}")

    n_expected = (len(want_levels) if want_levels is not None
                  else len(manifest["targets"]))
    out["n_expected_levels"] = n_expected
    out["all_levels_present"] = len(levels) == n_expected
    out["pass"] = out["all_levels_present"] and all(l["pass"] for l in out["levels"])
    out_name = ("validate_sphere.json" if want_levels is None else
                "validate_sphere_levels_"
                + "_".join(str(l) for l in want_levels) + ".json")
    with open(shape_dir / out_name, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[{args.shape}] OVERALL: {'PASS' if out['pass'] else 'FAIL'}")
    return 0 if out["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
