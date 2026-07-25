#!/usr/bin/env python3
"""
Validate that gaussian_vertex_indices in each embedded mesh cache are correct.

Concept: gaussian_vertex_indices[i] is the index of the mesh vertex that is the
*surface projection* of Gaussian i.  The distance ||mesh_vertex[gvi[i]] -
gaussian_pos[i]|| equals how far that Gaussian is from the mesh surface — this
is expected to be non-zero (often several world units) and is NOT an error.

The correct checks are:
  1. Count: len(gvi) <= G_ply
       (gorilla shapes intentionally drop a small number of orphan Gaussians)
  2. Range: all gvi in [0, V)
  3. Projection correctness (sampled): gvi[i] should be the nearest mesh vertex
       to gaussian_positions[i].  We verify on a random sample of min(1000, G)
       Gaussians.  We allow a tiny "neighbour slip" where gvi[i] may differ from
       the absolute argmin but map to a vertex within edge_length of the argmin.
"""

import sys
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import KDTree

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
BASE = ROOT / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"

# All 28 entries from tosca_all_ncc_3d.txt
ENTRIES = [
    ("cat0",       "sweep_u16",     3),
    ("cat0",       "sweep_u17",     3),
    ("cat2",       "sweep_u20",     3),
    ("centaur0",   "sweep_u17",     3),
    ("centaur0",   "sweep_u8",      3),
    ("centaur1",   "sweep_u14",     3),
    ("centaur5",   "sweep_u14",     3),
    ("centaur5",   "sweep_u19",     3),
    ("david0",     "sweep_u16",     3),
    ("david0",     "sweep_u17",     3),
    ("dog0",       "sweep_u15",     3),
    ("dog0",       "sweep_u17",     3),
    ("gorilla5",   "sweep_u14",     3),
    ("gorilla5",   "sweep_u8",      3),
    ("gorilla8",   "sweep_u27",     3),
    ("horse0",     "sweep_u8",      3),
    ("horse10",    "sweep_u14",     3),
    ("horse10",    "sweep_u15",     3),
    ("michael0",   "sweep_u15",     3),
    ("michael0",   "sweep_u17",     3),
    ("michael16",  "sweep_u16",     3),
    ("michael16",  "sweep_u17",     3),
    ("michael2",   "sweep_u14",     3),
    ("michael2",   "sweep_u17",     3),
    ("victoria0",  "sweep_u15",     3),
    ("victoria2",  "sweep_u15_okd", 3),
    ("victoria2",  "sweep_u17",     3),
    ("wolf0",      "sweep_u8",      4),
]


def find_max_iteration(point_cloud_dir: Path):
    iters = []
    for d in point_cloud_dir.iterdir():
        if d.is_dir() and d.name.startswith("iteration_"):
            try:
                iters.append(int(d.name.split("_")[1]))
            except ValueError:
                pass
    return max(iters) if iters else None


def load_gaussian_xyz(gaussian_output: Path) -> np.ndarray:
    """Return (N,3) float32 array of Gaussian centers."""
    pc_dir = gaussian_output / "point_cloud"
    it = find_max_iteration(pc_dir)
    if it is None:
        raise FileNotFoundError(f"No iteration found in {pc_dir}")
    ply_path = pc_dir / f"iteration_{it}" / "point_cloud.ply"
    plydata = PlyData.read(str(ply_path))
    v = plydata.elements[0]
    xyz = np.stack([
        np.asarray(v["x"], dtype=np.float32),
        np.asarray(v["y"], dtype=np.float32),
        np.asarray(v["z"], dtype=np.float32),
    ], axis=1)
    return xyz


def validate_entry(shape, sweep, butterfly):
    res = f"high_res_subdivide_butterfly_{butterfly}/light_0"
    gauss_dir = BASE / shape / res / sweep
    emb_dir = gauss_dir / "geodesic_distance" / "embedded_mesh"
    npz_path = emb_dir / "geodesic_mesh_data.npz"
    stats_json = emb_dir / "protected_remesh_stats.json"

    result = {
        "shape": shape,
        "sweep": sweep,
        "ok": False,
        "issues": [],
    }

    if not npz_path.exists():
        result["issues"].append("geodesic_mesh_data.npz missing")
        return result

    # Load embedded mesh
    data = np.load(str(npz_path))
    V = len(data["vertices"])
    mesh_verts = data["vertices"]           # (V, 3)  float32
    gvi = data["gaussian_vertex_indices"]   # (G_emb,) int
    result["V"] = int(V)
    result["G_emb"] = int(len(gvi))

    # Load expected orphan-drop count from protected_remesh_stats if present
    expected_drops = 0
    if stats_json.exists():
        stats = json.loads(stats_json.read_text())
        expected_drops = stats.get("n_orphan_gaussians_dropped", 0)

    # Load Gaussian positions from the training PLY
    try:
        gauss_xyz = load_gaussian_xyz(gauss_dir)
    except FileNotFoundError as e:
        result["issues"].append(f"Gaussian PLY not found: {e}")
        return result

    G_ply = len(gauss_xyz)
    result["G_ply"] = int(G_ply)
    result["expected_drops"] = int(expected_drops)

    # ── Check 1: count ────────────────────────────────────────────────
    G_expected = G_ply - expected_drops
    if len(gvi) != G_expected:
        result["issues"].append(
            f"Count mismatch: gvi has {len(gvi)} entries, "
            f"expected {G_expected} (G_ply={G_ply} - drops={expected_drops})"
        )
    result["count_ok"] = len(gvi) == G_expected

    # ── Check 2: index range ──────────────────────────────────────────
    n_oob = int(((gvi < 0) | (gvi >= V)).sum())
    if n_oob > 0:
        result["issues"].append(f"{n_oob} indices out of range [0, {V})")
    result["n_oob"] = n_oob

    # ── Check 3: projection correctness (sampled KD-tree) ────────────
    # gvi[i] should be the nearest mesh vertex to gaussian_positions[i].
    # We sample min(1000, G_emb) to keep runtime < 5 s.
    G_emb = len(gvi)
    # Gaussian PLY may have more entries than gvi if orphans were dropped.
    # Use only the first G_emb Gaussians for the projection check
    # (assuming the orphan-drop preserves order for the retained ones).
    gauss_sample = gauss_xyz[:G_emb]
    n_sample = min(1000, G_emb)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(G_emb, size=n_sample, replace=False)
    sample_gauss = gauss_sample[sample_idx]         # (n_sample, 3)
    sample_gvi   = gvi[sample_idx]                  # (n_sample,)

    tree = KDTree(mesh_verts)
    # Query 2 nearest neighbours to allow one "neighbour slip"
    dists_to_nn, nn_vi = tree.query(sample_gauss, k=2)
    dist_to_argmin = dists_to_nn[:, 0]
    nn_vi_best = nn_vi[:, 0]
    nn_vi_2nd  = nn_vi[:, 1]

    # Exact match
    exact_match = (sample_gvi == nn_vi_best)
    n_exact = int(exact_match.sum())

    # Near-match: gvi is the 2nd-nearest AND only marginally further (within
    # 1% of the nearest distance)
    near_match = (~exact_match) & (sample_gvi == nn_vi_2nd) & \
                 ((dists_to_nn[:, 1] - dist_to_argmin) / (dist_to_argmin + 1e-9) < 0.01)
    n_near = int(near_match.sum())

    n_mismatch = n_sample - n_exact - n_near
    result["sample_n"] = n_sample
    result["sample_exact_match"] = n_exact
    result["sample_near_match"] = n_near
    result["sample_mismatch"] = n_mismatch
    result["sample_match_pct"] = round(100.0 * (n_exact + n_near) / n_sample, 2)

    # Compute lift distances (Gaussian → mapped vertex) for the whole set
    # (informational, NOT a pass/fail criterion)
    all_gauss = gauss_sample
    mapped_v  = mesh_verts[gvi]           # (G_emb, 3)
    lift_dists = np.linalg.norm(all_gauss.astype(np.float64) -
                                 mapped_v.astype(np.float64), axis=1)
    result["lift_dist_max"]    = float(lift_dists.max())
    result["lift_dist_median"] = float(np.median(lift_dists))
    result["lift_dist_mean"]   = float(lift_dists.mean())

    # Fail if >5% of sampled Gaussians are mapped to clearly wrong vertices
    if n_mismatch > n_sample * 0.05:
        result["issues"].append(
            f"Projection mismatch: {n_mismatch}/{n_sample} sampled Gaussians "
            f"NOT mapped to nearest mesh vertex "
            f"({result['sample_match_pct']:.1f}% correct)"
        )

    result["ok"] = len(result["issues"]) == 0
    return result


def main():
    print("=" * 70)
    print("Embedded mesh Gaussian-index validation — all 28 shapes")
    print("=" * 70)

    results = []
    n_ok = 0
    n_fail = 0

    for shape, sweep, butterfly in ENTRIES:
        r = validate_entry(shape, sweep, butterfly)
        results.append(r)
        status = "OK  " if r["ok"] else "FAIL"
        G_str = f"G_ply={r.get('G_ply','?')} G_emb={r.get('G_emb','?')}"
        match_str = (f"  nn_match={r.get('sample_match_pct','?')}%"
                     f"({r.get('sample_exact_match','?')}+{r.get('sample_near_match','?')}near/{r.get('sample_n','?')})"
                     if "sample_match_pct" in r else "")
        lift_str = (f"  lift_median={r.get('lift_dist_median',0):.2f}"
                    f"  lift_max={r.get('lift_dist_max',0):.2f}"
                    if "lift_dist_median" in r else "")
        issues_str = "  ISSUES: " + "; ".join(r["issues"]) if r["issues"] else ""
        print(f"[{status}] {shape}/{sweep:<18}  {G_str}{match_str}{lift_str}{issues_str}")
        if r["ok"]:
            n_ok += 1
        else:
            n_fail += 1

    print()
    print("=" * 70)
    print(f"Summary: {n_ok}/28 OK,  {n_fail} FAIL")
    print("=" * 70)

    # Write JSON report
    report_path = ROOT / "_embedded_mesh_validation_report.json"
    report_path.write_text(json.dumps(results, indent=2))
    print(f"\nFull report written to: {report_path}")

    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
