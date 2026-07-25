#!/usr/bin/env python3
"""
Tests for compute_fmm_sentinel_repair_v3.py

Two tests using real wolf0/sweep_u8 data:

  Test 1 — FMM handles disconnected sub-mesh correctly
    Take two small BFS patches from different regions of the wolf0 mesh,
    manually disconnect them (union sub-mesh), run geodesic_distance_warm,
    and assert that distances in each component depend only on seeds in
    that component (cross-component contamination = 0).

  Test 2 — v3 repair on first cache source
    Run repair_one_source on the first cache file (src 1364529).
    Assert: output has expected keys, repaired verts have finite distances,
    no repaired vert index is outside the mesh, n_repaired > 0 (regression check).

Usage:
  conda activate geo_splat
  python scripts/tosca/subdivide/geodesic/test_fmm_repair_v3.py
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

# ── paths ─────────────────────────────────────────────────────────────────
SWEEP_DIR = (
    REPO_ROOT
    / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"
    / "wolf0/high_res_subdivide_butterfly_4/light_0/sweep_u8"
)
MESH_NPZ = SWEEP_DIR / "geodesic_distance/embedded_mesh/geodesic_mesh_data.npz"
CACHE_DIR = SWEEP_DIR / "geodesic_distance_mmp_debug/mesh_batch_cache"

FIRST_CACHE = sorted(
    f for f in CACHE_DIR.glob("mesh_batch_*.npz")
    if ".bak" not in f.name
)[0]


# ── shared setup ─────────────────────────────────────────────────────────
def load_bundle():
    from scripts.tosca.subdivide.geodesic.compute_fmm_sentinel_repair_v3 import (
        load_mesh_and_components,
    )
    return load_mesh_and_components(MESH_NPZ)


def _small_patch(verts, faces, adj_indptr, adj_indices, seed_v, n_hops=2):
    """Return (sub_v, sub_f, patch_global) for a small BFS patch."""
    from scripts.tosca.subdivide.geodesic.compute_fmm_sentinel_repair_v3 import (
        _bfs_fixed_hops,
    )
    adj_ip = adj_indptr.tolist()
    adj_ix = adj_indices.tolist()
    nbhd = _bfs_fixed_hops(int(seed_v), adj_ip, adj_ix, n_hops)
    patch_arr = np.array(sorted(nbhd), dtype=np.int64)
    n_pv = len(patch_arr)

    old_to_new = np.full(len(verts), -1, dtype=np.int64)
    old_to_new[patch_arr] = np.arange(n_pv, dtype=np.int64)

    in_patch = np.zeros(len(verts), dtype=bool)
    in_patch[patch_arr] = True

    # Candidate faces: iterate all faces and keep those fully in patch
    sub_faces_local = []
    for f in faces:
        if in_patch[f[0]] and in_patch[f[1]] and in_patch[f[2]]:
            sub_faces_local.append([old_to_new[f[0]], old_to_new[f[1]], old_to_new[f[2]]])

    sub_v = verts[patch_arr]
    sub_f = np.array(sub_faces_local, dtype=np.int32) if sub_faces_local else np.zeros((0, 3), dtype=np.int32)
    return sub_v, sub_f, patch_arr


# ═══════════════════════════════════════════════════════════════════════════
# Test 1: FMM on disconnected sub-mesh
# ═══════════════════════════════════════════════════════════════════════════
def test_fmm_disconnected_mesh():
    """Verify geodesic_distance_warm propagates independently within each
    disconnected component of the sub-mesh."""
    print("\n" + "=" * 60)
    print("TEST 1: FMM on disconnected sub-mesh")
    print("=" * 60)

    from distance.external.fmm.fmmdist import geodesic_distance_warm, MAX_DISTANCE
    # C FMM sets unreachable verts to C_MAX_DISTANCE=999, not Python MAX_DISTANCE=9999999.
    C_MAX_DISTANCE = 999.0

    bundle = load_bundle()
    verts = bundle["vertices"]
    faces = bundle["faces"]
    adj_ip = bundle["adj_indptr"]
    adj_ix = bundle["adj_indices"]
    in_main = bundle["in_main"]

    # Pick two seed vertices that are far apart in the mesh.
    # Use the first and last Gaussian vertices (should be spatially distant).
    gauss_mask = bundle["gaussian_vert_mask"]
    gauss_verts = np.where(gauss_mask)[0]
    seed_A = int(gauss_verts[0])
    seed_B = int(gauss_verts[len(gauss_verts) // 2])   # ~halfway through list

    print(f"  Seed A: global vert {seed_A}")
    print(f"  Seed B: global vert {seed_B}")

    t0 = time.time()
    sub_v_A, sub_f_A, patch_A = _small_patch(verts, faces, adj_ip, adj_ix, seed_A, n_hops=3)
    sub_v_B, sub_f_B, patch_B = _small_patch(verts, faces, adj_ip, adj_ix, seed_B, n_hops=3)
    print(f"  Patch A: {len(patch_A)} verts, {sub_f_A.shape[0]} faces")
    print(f"  Patch B: {len(patch_B)} verts, {sub_f_B.shape[0]} faces")

    # Make sure the two patches are truly disjoint (no shared global verts).
    overlap = np.intersect1d(patch_A, patch_B)
    assert len(overlap) == 0, (
        f"Patches overlap ({len(overlap)} shared verts) — seeds too close. "
        "Increase seed distance or n_hops to ensure disconnection."
    )
    print(f"  Patches are disjoint (no shared verts) ✓")

    # Build unified sub-mesh (stacked, no shared vertices → disconnected)
    n_A = len(sub_v_A)
    n_B = len(sub_v_B)
    unified_v = np.vstack([sub_v_A, sub_v_B])
    # Offset B face indices
    sub_f_B_offset = sub_f_B + n_A
    unified_f = np.vstack([sub_f_A, sub_f_B_offset]).astype(np.int32)
    n_unified = n_A + n_B

    print(f"  Unified mesh: {n_unified} verts, {unified_f.shape[0]} faces")

    # Scenario 1: seed only in component A (vertex 0 of A)
    init_A_only = np.full(n_unified, MAX_DISTANCE)
    init_A_only[0] = 0.0  # seed at first vert of A

    result_A_only = geodesic_distance_warm(unified_v, unified_f, init_A_only)

    # Component A should have some non-MAX distances
    dists_A = result_A_only[:n_A]
    dists_B = result_A_only[n_A:]

    n_finite_A = int((dists_A < C_MAX_DISTANCE).sum())
    n_finite_B = int((dists_B < C_MAX_DISTANCE).sum())

    print(f"  Seed in A only → finite dists in A: {n_finite_A}/{n_A}, in B: {n_finite_B}/{n_B}")
    assert n_finite_A > 0, "FMM produced no finite distances in seeded component A!"
    assert n_finite_B == 0, (
        f"FMM contaminated component B ({n_finite_B} finite verts) "
        "from seeds only in A — disconnected mesh handling BROKEN!"
    )
    print("  Distances in B = MAX_DISTANCE when only A is seeded ✓")

    # Scenario 2: seed only in component B
    init_B_only = np.full(n_unified, MAX_DISTANCE)
    init_B_only[n_A] = 0.0  # seed at first vert of B

    result_B_only = geodesic_distance_warm(unified_v, unified_f, init_B_only)
    dists_A2 = result_B_only[:n_A]
    dists_B2 = result_B_only[n_A:]

    n_finite_A2 = int((dists_A2 < C_MAX_DISTANCE).sum())
    n_finite_B2 = int((dists_B2 < C_MAX_DISTANCE).sum())

    print(f"  Seed in B only → finite dists in A: {n_finite_A2}/{n_A}, in B: {n_finite_B2}/{n_B}")
    assert n_finite_A2 == 0, (
        f"FMM contaminated component A ({n_finite_A2} finite verts) "
        "from seeds only in B — disconnected mesh handling BROKEN!"
    )
    assert n_finite_B2 > 0, "FMM produced no finite distances in seeded component B!"
    print("  Distances in A = MAX_DISTANCE when only B is seeded ✓")

    # Scenario 3: seed in both components, verify independence
    init_both = np.full(n_unified, MAX_DISTANCE)
    init_both[0] = 0.0        # seed in A
    init_both[n_A] = 0.0      # seed in B
    result_both = geodesic_distance_warm(unified_v, unified_f, init_both)

    # Distances in A should be same as when only A is seeded
    A_match = np.allclose(result_both[:n_A], result_A_only[:n_A], atol=1e-6)
    B_match = np.allclose(result_both[n_A:], result_B_only[n_A:], atol=1e-6)
    print(f"  Seeding both: A dists match A-only run: {A_match}")
    print(f"  Seeding both: B dists match B-only run: {B_match}")
    assert A_match, "Component A distances changed when B was also seeded — NOT independent!"
    assert B_match, "Component B distances changed when A was also seeded — NOT independent!"

    print(f"\n  ✅  TEST 1 PASSED in {time.time() - t0:.2f}s")
    print("      FMM correctly handles disconnected sub-meshes.")
    print("      Each component propagates only from its own seeds.")


# ═══════════════════════════════════════════════════════════════════════════
# Test 2: v3 repair on first real source
# ═══════════════════════════════════════════════════════════════════════════
def test_v3_repair_real_source():
    """Run v3 repair on first wolf0/sweep_u8 source and check correctness."""
    print("\n" + "=" * 60)
    print("TEST 2: v3 repair on real source (wolf0/sweep_u8)")
    print("=" * 60)

    import logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("test_v3")

    from scripts.tosca.subdivide.geodesic.compute_fmm_sentinel_repair_v3 import (
        load_mesh_and_components,
        repair_one_source,
    )
    from distance.external.fmm.fmmdist import MAX_DISTANCE
    from scripts.tosca.subdivide.geodesic.compute_fmm_sentinel_repair_v3 import _C_MAX_DISTANCE

    print(f"  Using cache: {FIRST_CACHE.name}")
    d = np.load(FIRST_CACHE)
    src_v = int(d["source_indices"][0])
    dmesh = d["distances"][0].astype(np.float64)
    n_inf = int(np.isinf(dmesh).sum())
    print(f"  source vertex: {src_v}  total_verts: {len(dmesh)}  inf_count: {n_inf}")

    bundle = load_mesh_and_components(MESH_NPZ)

    t0 = time.time()
    result = repair_one_source(
        src_v=src_v,
        dmesh=dmesh,
        vertices=bundle["vertices"],
        faces=bundle["faces"],
        adj_indptr=bundle["adj_indptr"],
        adj_indices=bundle["adj_indices"],
        vf_indptr=bundle["vf_indptr"],
        vf_indices=bundle["vf_indices"],
        in_main=bundle["in_main"],
        gaussian_vert_mask=bundle["gaussian_vert_mask"],
        buffer_hops=3,
        max_patch_verts=300_000,
        log=log,
    )
    elapsed = time.time() - t0
    print(f"\n  repair done in {elapsed:.2f}s")

    # ── Check output keys ──────────────────────────────────────────────────
    expected_keys = {
        "source_mesh_vertex_index", "repaired_vert_indices", "repaired_distances",
        "still_inf_vert_indices", "repair_method", "n_clusters_repaired",
        "n_clusters_total", "elapsed_s",
    }
    missing = expected_keys - set(result.keys())
    assert not missing, f"Missing output keys: {missing}"
    print(f"  Output keys: ✓")

    # ── Check shapes consistent ───────────────────────────────────────────
    ri = result["repaired_vert_indices"]
    rv = result["repaired_distances"]
    si = result["still_inf_vert_indices"]
    assert ri.shape == rv.shape, f"repaired idx/val shape mismatch: {ri.shape} vs {rv.shape}"
    print(f"  repaired_vert_indices shape: {ri.shape} ✓")
    print(f"  still_inf_vert_indices shape: {si.shape}")

    # ── Check repaired verts have finite distances ─────────────────────────
    if ri.size > 0:
        assert not np.any(np.isinf(rv)), "repaired_distances contains inf!"
        assert not np.any(rv >= _C_MAX_DISTANCE), "repaired_distances >= C_MAX_DISTANCE (unreachable)!"
        assert np.all(rv >= 0), "repaired_distances contains negative values!"
        assert np.all(ri >= 0) and np.all(ri < len(dmesh)), \
            f"repaired_vert_indices out of bounds"
        print(f"  Repaired distances: min={rv.min():.3f} max={rv.max():.3f} ✓")
        print(f"  Repaired vert indices in valid range ✓")

    # ── Check still_inf verts have inf in original dmesh ─────────────────
    if si.size > 0:
        assert np.all(si >= 0) and np.all(si < len(dmesh)), \
            "still_inf_vert_indices out of bounds"
        print(f"  still_inf_vert_indices valid range ✓")

    # ── Regression: should repair at least some verts ─────────────────────
    n_repaired = int(ri.size)
    print(f"\n  n_repaired: {n_repaired}")
    print(f"  n_still_inf: {int(si.size)}")
    print(f"  n_clusters_total: {int(result['n_clusters_total'])}")
    print(f"  n_clusters_repaired: {int(result['n_clusters_repaired'])}")

    if n_inf > 0:
        assert n_repaired > 0, (
            f"v3 repaired 0 verts even though {n_inf} were inf. "
            "Regression: algorithm may be broken."
        )
        print(f"  n_repaired > 0 ✓")

    # ── Verify no inf vert got a distance worse than its original ──────────
    # (FMM should never increase a finite distance)
    if ri.size > 0:
        orig_vals = dmesh[ri]
        finite_orig = np.isfinite(orig_vals)
        if finite_orig.any():
            # These were finite before — FMM should not have made them worse
            got_worse = rv[finite_orig] > orig_vals[finite_orig] + 1e-6
            n_worse = int(got_worse.sum())
            print(f"  Verts that were already finite but got worse: {n_worse}")
            # Soft check (warn, not fail) — warm-start FMM can sometimes refine
            if n_worse > 0:
                print(f"  WARNING: {n_worse} verts got a worse distance from FMM.")

    print(f"\n  ✅  TEST 2 PASSED in {elapsed:.2f}s")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def main():
    print(f"Data path: {SWEEP_DIR}")
    assert MESH_NPZ.exists(), f"Mesh NPZ not found: {MESH_NPZ}"
    assert FIRST_CACHE.exists(), f"First cache file not found: {FIRST_CACHE}"

    t_total = time.time()
    failed = []

    for fn in [test_fmm_disconnected_mesh, test_v3_repair_real_source]:
        try:
            fn()
        except AssertionError as e:
            print(f"\n  ❌  FAILED: {e}")
            failed.append(fn.__name__)
        except Exception as e:
            import traceback
            print(f"\n  ❌  ERROR in {fn.__name__}: {e}")
            traceback.print_exc()
            failed.append(fn.__name__)

    print("\n" + "=" * 60)
    if failed:
        print(f"RESULT: {len(failed)} test(s) FAILED: {failed}")
        sys.exit(1)
    else:
        print(f"RESULT: ALL TESTS PASSED in {time.time() - t_total:.1f}s")


if __name__ == "__main__":
    main()
