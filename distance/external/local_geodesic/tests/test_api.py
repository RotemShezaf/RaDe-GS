"""API / CSR-invariant tests for local_geodesic."""
import numpy as np
import pytest
import local_geodesic as lg
from conftest import make_grid


def _rows(out):
    ip = out["indptr"]
    return [(ip[i], ip[i + 1]) for i in range(len(ip) - 1)]


def test_csr_shapes_and_invariants():
    V, F = make_grid(21)
    out = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=2)
    ip, ni, ds, hp, rv = (out["indptr"], out["neighbor_indices"],
                          out["distances"], out["hops"], out["row_vertices"])
    assert len(ip) == len(V) + 1
    assert ip[0] == 0 and ip[-1] == len(ni) == len(ds) == len(hp)
    assert np.all(np.diff(ip) >= 0)                      # monotonic
    assert len(rv) == len(V)
    for r, (a, b) in enumerate(_rows(out)):
        nb = ni[a:b]
        assert r not in set(nb.tolist())                 # self excluded
        assert np.all((hp[a:b] >= 1) & (hp[a:b] <= 3))   # hop in 1..R
        assert np.all((nb >= 0) & (nb < len(V)))         # global, in range
        d = ds[a:b]
        assert np.all(np.diff(d) >= -1e-6)               # sorted ascending


def test_no_duplicate_neighbors():
    V, F = make_grid(15)
    out = lg.compute_ring_geodesics(V, F, ring=3, n_threads=2)
    ip, ni = out["indptr"], out["neighbor_indices"]
    for i in range(len(ip) - 1):
        nb = ni[ip[i]:ip[i + 1]]
        assert len(nb) == len(set(nb.tolist()))


def test_subset_matches_full():
    V, F = make_grid(21)
    full = lg.compute_ring_geodesics(V, F, ring=3, n_threads=2)
    subset = np.array([5, 100, 222, 17], dtype=np.int64)
    sub = lg.compute_ring_geodesics(V, F, ring=3, vertex_subset=subset, n_threads=2)
    assert np.array_equal(sub["row_vertices"], subset)
    for row, s in enumerate(subset):
        a0, b0 = full["indptr"][s], full["indptr"][s + 1]
        a1, b1 = sub["indptr"][row], sub["indptr"][row + 1]
        assert np.array_equal(full["neighbor_indices"][a0:b0], sub["neighbor_indices"][a1:b1])
        assert np.allclose(full["distances"][a0:b0], sub["distances"][a1:b1])


def test_thread_determinism():
    V, F = make_grid(25)
    a = lg.compute_ring_geodesics(V, F, ring=3, n_threads=1)
    b = lg.compute_ring_geodesics(V, F, ring=3, n_threads=4)
    assert np.array_equal(a["indptr"], b["indptr"])
    assert np.array_equal(a["neighbor_indices"], b["neighbor_indices"])
    assert np.allclose(a["distances"], b["distances"], atol=1e-6)


def test_ring_monotone_membership():
    """ring-2 neighbour set is a subset of ring-3 (same BFS)."""
    V, F = make_grid(21)
    r2 = lg.compute_ring_geodesics(V, F, ring=2, n_threads=2)
    r3 = lg.compute_ring_geodesics(V, F, ring=3, n_threads=2)
    for i in [5, 100, 222]:
        s2 = set(r2["neighbor_indices"][r2["indptr"][i]:r2["indptr"][i + 1]].tolist())
        s3 = set(r3["neighbor_indices"][r3["indptr"][i]:r3["indptr"][i + 1]].tolist())
        assert s2.issubset(s3)


def test_invalid_args():
    V, F = make_grid(10)
    with pytest.raises(Exception):
        lg.compute_ring_geodesics(V, F, ring=0)
    with pytest.raises(Exception):
        lg.compute_ring_geodesics(V[:, :2], F, ring=3)   # bad vertex shape
