"""Correctness tests: vs exact VTP, vs repo full FMM, planar/sphere closed-form,
and the shortcut (near-self-contact) property."""
import numpy as np
import pytest
import local_geodesic as lg
from conftest import make_grid, make_sphere, find_real_mesh


def test_planar_grid_matches_euclidean_median():
    """On a flat surface, geodesic == Euclidean. FMM is first-order, so check the
    MEDIAN (axis-aligned right-triangle grids are FMM's anisotropy worst case)."""
    V, F = make_grid(31, extent=3.0)
    out = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=2)
    ip, ni, ds = out["indptr"], out["neighbor_indices"], out["distances"]
    rel = []
    for i in range(len(V)):
        nb = ni[ip[i]:ip[i + 1]]
        if len(nb) == 0:
            continue
        eu = np.linalg.norm(V[nb] - V[i], axis=1)
        d = ds[ip[i]:ip[i + 1]]
        ok = eu > 1e-9
        rel.append(np.abs(d[ok] - eu[ok]) / eu[ok])
    rel = np.concatenate(rel)
    assert np.median(rel) < 0.05
    assert np.all(np.isfinite(ds))


def test_sphere_matches_great_circle_median():
    V, F = make_sphere(subdiv=3)
    out = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=2)
    ip, ni, ds = out["indptr"], out["neighbor_indices"], out["distances"]
    rel = []
    for i in range(len(V)):
        nb = ni[ip[i]:ip[i + 1]]
        if len(nb) == 0:
            continue
        cosang = np.clip(V[nb] @ V[i], -1, 1)             # unit sphere
        gc = np.arccos(cosang)                            # great-circle dist
        d = ds[ip[i]:ip[i + 1]]
        ok = gc > 1e-6
        rel.append(np.abs(d[ok] - gc[ok]) / gc[ok])
    rel = np.concatenate(rel)
    assert np.median(rel) < 0.05


def test_matches_repo_full_fmm_exactly():
    """The localized solver must reproduce the repo's full FMM on ring-R targets."""
    data = find_real_mesh()
    if data is None:
        pytest.skip("no real TOSCA mesh available")
    fmmdist = pytest.importorskip("fmmdist")
    V, F = data
    out = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=4)
    ip, ni, ds = out["indptr"], out["neighbor_indices"], out["distances"]
    rng = np.random.default_rng(0)
    for s in rng.choice(len(V), 15, replace=False):
        a, b = ip[s], ip[s + 1]
        nb = ni[a:b].astype(int)
        if len(nb) == 0:
            continue
        ref = np.asarray(fmmdist.geodesic_distance(V, F, np.array([s], np.int32)))[nb]
        mine = ds[a:b]
        ok = np.isfinite(mine)
        assert np.allclose(mine[ok], ref[ok], rtol=1e-4, atol=1e-5)


def test_ranking_agrees_with_exact_vtp():
    """For sorting/culling (the pipeline use), ring-R neighbour ORDER must match
    exact VTP closely (Spearman), even if absolute FMM error is a few percent."""
    data = find_real_mesh()
    if data is None:
        pytest.skip("no real TOSCA mesh available")
    vtpdist = pytest.importorskip("vtpdist")
    spearmanr = pytest.importorskip("scipy.stats").spearmanr
    V, F = data
    out = lg.compute_ring_geodesics(V, F, ring=3, margin=2, n_threads=4)
    ip, ni, ds = out["indptr"], out["neighbor_indices"], out["distances"]
    rng = np.random.default_rng(1)
    sp = []
    for s in rng.choice(len(V), 25, replace=False):
        a, b = ip[s], ip[s + 1]
        nb = ni[a:b].astype(int)
        if len(nb) < 4:
            continue
        dv = np.asarray(vtpdist.geodesic_distance(V, F, int(s)))[nb]
        mine = ds[a:b]
        ok = np.isfinite(mine) & (dv > 1e-9)
        if ok.sum() >= 4:
            sp.append(spearmanr(mine[ok], dv[ok]).correlation)
    sp = np.array(sp)
    assert np.nanmean(sp) > 0.95
    assert np.nanmin(sp) > 0.85


def test_shortcut_geodesic_exceeds_euclidean():
    """Thin tube: ring-R neighbours that wrap around the circumference are CLOSE in
    3-D (chord) but FAR along the surface (arc). The solver must report the arc
    (geodesic), so geodesic/Euclidean is well above 1 across the tube. This is the
    property that fixes the mesh-track shortcut-edge error tail (Q32)."""
    nc = 8                         # circumferential resolution -> opposite at 4 hops
    nl = 30                        # length resolution
    r = 0.1
    theta = np.arange(nc) * (2 * np.pi / nc)
    ring = np.stack([r * np.cos(theta), r * np.sin(theta)], 1)
    zs = np.linspace(0, 2.0, nl)
    V = np.array([[ring[j, 0], ring[j, 1], z] for z in zs for j in range(nc)], np.float64)
    faces = []
    for i in range(nl - 1):
        for j in range(nc):
            jn = (j + 1) % nc
            a = i * nc + j; b = i * nc + jn
            c = (i + 1) * nc + j; d = (i + 1) * nc + jn
            faces.append([a, b, d]); faces.append([a, d, c])
    F = np.asarray(faces, np.int32)
    out = lg.compute_ring_geodesics(V, F, ring=4, margin=2, n_threads=2)
    ip, ni, ds = out["indptr"], out["neighbor_indices"], out["distances"]
    ratios = []
    for i in range(len(V)):
        nb = ni[ip[i]:ip[i + 1]]
        d = ds[ip[i]:ip[i + 1]]
        if len(nb) == 0:
            continue
        eu = np.linalg.norm(V[nb] - V[i], axis=1)
        ok = (eu > 1e-9) & np.isfinite(d)
        if ok.any():
            ratios.append((d[ok] / eu[ok]).max())
    # near-opposite tube vertices: geodesic (half perimeter) >> Euclidean (diameter)
    assert max(ratios) > 1.4
