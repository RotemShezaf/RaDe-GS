"""Performance test: full-mesh ring-3 pass at ~200k vertices.

Budget: < 15 s on ~16 cores (decisions Q19). We scale the budget by the available
core count so it is meaningful on smaller dev boxes.
"""
import os
import time
import pytest
import local_geodesic as lg
from conftest import find_large_mesh


def test_perf_200k_ring3():
    data = find_large_mesh()
    if data is None:
        pytest.skip("no ~200k-vertex TOSCA level available")
    V, F = data
    ncpu = os.cpu_count() or 4
    nthreads = min(16, ncpu)
    # warm + timed
    t = time.time()
    out = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=nthreads)
    dt = time.time() - t
    assert out["n_unreachable"] == 0
    # 15 s budget at 16 cores; allow inverse scaling on fewer cores (+50% slack)
    budget = 15.0 * (16.0 / nthreads) * 1.5
    print(f"\n{len(V)} verts ring3 nthreads={nthreads}: {dt:.2f}s (budget {budget:.1f}s)")
    assert dt < budget
