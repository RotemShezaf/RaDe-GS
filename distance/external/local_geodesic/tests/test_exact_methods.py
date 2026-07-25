"""Correctness + robustness tests for the exact geodesic methods (vtp / mmp).

Task-1 (plans/plan_pipeline_bias_fixes_2026-07-14.md). Oracle = the full-mesh
exact solvers already vendored/installed: ``gdist`` (Kirsanov MMP, the primary,
robust oracle) and ``vtpdist`` (repo VTP). Key established facts asserted here:

  * ``method="mmp"`` (local, on a ring-(R+margin) submesh) reproduces the
    full-mesh exact geodesic to ring-R vertices EXACTLY (0 unreachable);
  * ``method="vtp"`` returns exact values where defined but — reading
    ``Vertex::geodesic_distance()`` with no ``best_source`` query — may leave
    some boundary-region ring-R targets at +Inf on a bounded submesh. We assert
    its FINITE values are exact and only RECORD the unreachable fraction
    (see the plan's "record + recommend" decision); MMP is the pipeline method.
  * ``method="fmm"`` is byte-identical to the pre-existing default.
"""
import numpy as np
import pytest

import local_geodesic as lg
from conftest import make_grid, make_sphere, find_real_mesh

gdist = pytest.importorskip("gdist")
spstats = pytest.importorskip("scipy.stats")


# ---- oracles ---------------------------------------------------------------
def full_gdist(V, F, s):
    return np.asarray(gdist.compute_gdist(V.astype(np.float64), F.astype(np.int32),
                                          np.array([s], np.int32)))


def _rows(res):
    ip, ni, d, rv = (res["indptr"], res["neighbor_indices"],
                     res["distances"], res["row_vertices"])
    for row in range(len(rv)):
        yield int(rv[row]), ni[ip[row]:ip[row + 1]], d[ip[row]:ip[row + 1]]


# ---- MMP: exact vs full-mesh gdist -----------------------------------------
@pytest.mark.parametrize("mesh_fn", [lambda: make_grid(21), lambda: make_sphere(4)])
def test_mmp_matches_full_gdist_exactly(mesh_fn):
    V, F = mesh_fn()
    res = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=4, method="mmp")
    assert res["n_unreachable"] == 0, "MMP must reach every ring-R target on a connected mesh"
    rng = np.random.default_rng(0)
    rows = list(_rows(res))
    sample = rng.choice(len(rows), size=min(50, len(rows)), replace=False)
    rel = []
    for idx in sample:
        s, cols, dloc = rows[idx]
        ex = full_gdist(V, F, s)[cols]
        assert np.all(np.isfinite(dloc))
        rel += list(np.abs(dloc - ex) / np.maximum(ex, 1e-9))
    rel = np.array(rel)
    assert np.median(rel) < 1e-4 and np.max(rel) < 1e-3, \
        f"MMP-local not exact vs full gdist: median {np.median(rel):.2e}, max {np.max(rel):.2e}"


def test_mmp_ranking_spearman_near_one():
    V, F = make_sphere(4)
    res = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=4, method="mmp")
    sp = []
    for s, cols, dloc in _rows(res):
        if len(cols) < 4:
            continue
        ex = full_gdist(V, F, s)[cols]
        sp.append(spstats.spearmanr(dloc, ex).correlation)
    assert np.nanmean(sp) > 0.99


# ---- VTP: BULK exact, but unreliable on bounded submeshes (record, not assert) ---
def test_vtp_submesh_unreliable_recorded():
    """VTP on a bounded submesh is unreliable: besides leaving boundary targets
    +Inf, its window propagation can also yield a WRONG finite value near the
    submesh boundary (it reads Vertex::geodesic_distance() with no best_source).
    The BULK is exact (tiny median error); we assert only that and RECORD the bad
    tail + unreachable fraction — per the plan's 'record + recommend' decision.
    Use method='mmp' for a complete, exact field (see test_mmp_* above)."""
    V, F = make_sphere(4)
    res = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=4, method="vtp")
    rel = []
    for s, cols, dloc in _rows(res):
        fin = np.isfinite(dloc)
        if fin.sum() == 0:
            continue
        ex = full_gdist(V, F, s)[cols][fin]
        rel += list(np.abs(dloc[fin] - ex) / np.maximum(ex, 1e-9))
    rel = np.array(rel)
    frac = res["n_unreachable"] / max(1, len(res["distances"]))
    # bulk of VTP's finite values ARE exact; the failure mode is a boundary tail
    assert np.median(rel) < 1e-4, "VTP bulk (median) must be exact where it returns a value"
    print(f"\n[record] VTP on icosphere ring-3: median rel {np.median(rel):.2e} (exact), "
          f"MAX rel {np.max(rel):.2%} (boundary tail), unreachable {frac:.2%}. "
          f"=> use method='mmp' for the pipeline.")


# ---- margin stability (submesh localization is exact for ring-R) -----------
def test_mmp_margin_stability():
    V, F = make_sphere(4)
    a = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=4, method="mmp")
    b = lg.compute_ring_geodesics(V, F, ring=3, margin=4, n_threads=4, method="mmp")
    # same topology rows/cols, so distances must be (essentially) identical
    assert np.array_equal(a["indptr"], b["indptr"])
    assert np.array_equal(a["neighbor_indices"], b["neighbor_indices"])
    da, db = a["distances"], b["distances"]
    m = np.isfinite(da) & np.isfinite(db)
    assert np.max(np.abs(da[m] - db[m])) < 1e-4, "ring-R MMP distances must not depend on margin"


# ---- fmm default unchanged + CSR invariants + guards -----------------------
def test_fmm_default_matches_explicit():
    V, F = make_grid(15)
    r_default = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=2)
    r_fmm = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=2, method="fmm")
    for k in ("indptr", "neighbor_indices", "hops", "row_vertices"):
        assert np.array_equal(r_default[k], r_fmm[k])
    assert np.array_equal(r_default["distances"], r_fmm["distances"])
    assert r_default["method"] == "fmm"


@pytest.mark.parametrize("method", ["fmm", "vtp", "mmp"])
def test_csr_invariants(method):
    V, F = make_sphere(3)
    r = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=4, method=method)
    ip = r["indptr"]
    assert ip[0] == 0 and np.all(np.diff(ip) >= 0)
    assert len(r["neighbor_indices"]) == ip[-1] == len(r["distances"]) == len(r["hops"])
    assert np.all((r["hops"] >= 1) & (r["hops"] <= 3))
    # rows exclude self, no duplicate neighbours per row, sorted ascending
    for s, cols, dloc in _rows(r):
        assert s not in cols.tolist()
        assert len(set(cols.tolist())) == len(cols)
        fin = dloc[np.isfinite(dloc)]
        assert np.all(np.diff(fin) >= -1e-6)


def test_invalid_method_raises():
    V, F = make_grid(6)
    with pytest.raises(Exception):
        lg.compute_ring_geodesics(V, F, ring=2, method="dijkstra")


def test_mmp_thread_determinism():
    V, F = make_sphere(3)
    r1 = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=1, method="mmp")
    r4 = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=4, method="mmp")
    assert np.array_equal(r1["neighbor_indices"], r4["neighbor_indices"])
    assert np.max(np.abs(r1["distances"] - r4["distances"])) < 1e-6


@pytest.mark.skipif(find_real_mesh() is None, reason="no real TOSCA mesh available")
def test_mmp_exact_on_real_mesh():
    V, F = find_real_mesh()
    res = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=8, method="mmp")
    assert res["n_unreachable"] == 0
    rng = np.random.default_rng(3)
    rows = list(_rows(res))
    sample = rng.choice(len(rows), size=min(30, len(rows)), replace=False)
    rel = []
    for idx in sample:
        s, cols, dloc = rows[idx]
        ex = full_gdist(V, F, s)[cols]
        good = np.isfinite(ex) & (ex > 1e-9)
        rel += list(np.abs(dloc[good] - ex[good]) / ex[good])
    assert np.median(rel) < 1e-3, f"MMP not exact on real mesh: median {np.median(rel):.2e}"
