"""Tests for the ACTIVE butterfly level builder (GenerateData/tosca_mesh).

Fast + self-contained: geometry is synthetic icospheres (high = fine, low =
coarse, both approximating the unit sphere), no disk deps. Covers source-only
pinning (sources byte-exact), the two-family build, the low-only build, and the
FPS-on-high + low-projection source selection.
"""

import numpy as np
import pytest
import trimesh

from GenerateData.tosca_mesh import mesh_levels_lib as mll


@pytest.fixture(scope="module")
def high():
    m = trimesh.creation.icosphere(subdivisions=4, radius=1.0)  # ~2562 v
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


@pytest.fixture(scope="module")
def low():
    m = trimesh.creation.icosphere(subdivisions=2, radius=1.0)  # ~162 v
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


# --------------------------------------------------------------------------- #
#  source-only pinning
# --------------------------------------------------------------------------- #
def test_family_pinning_byte_exact(high):
    V, F = high
    pin = np.array([0, 7, 23, 100], np.int64)
    pin_pos = V[pin].copy()
    fam = mll._butterfly_family_pinned(V, F, steps=2, omega=0.4,
                                       pin_idx=pin, pin_pos=pin_pos)
    assert len(fam) == 3                                   # base + 2 steps
    for v, _f in fam:
        assert np.array_equal(v[pin], pin_pos)            # held BYTE-exact
    # a non-pinned interior vertex DID move (ω>0 is approximating)
    free = 3
    assert free not in pin
    assert np.abs(fam[1][0][free] - V[free]).max() > 1e-9


def test_family_omega0_is_interpolating(high):
    V, F = high
    pin = np.array([0], np.int64)
    fam = mll._butterfly_family_pinned(V, F, steps=1, omega=0.0,
                                       pin_idx=pin, pin_pos=V[pin].copy())
    # at ω=0 ALL original verts are preserved (interpolating), not just pinned
    assert np.array_equal(fam[1][0][:len(V)], V)


# --------------------------------------------------------------------------- #
#  source selection (FPS on high + low-projection barycentric filter)
# --------------------------------------------------------------------------- #
def test_select_sources_distinct_low_faces_and_interior(high, low):
    Vh, Fh = high
    Vl, Fl = low
    n = 8
    src_hi, src_pos, src_proj = mll.select_butterfly_sources(
        Vh, Fh, Vl, Fl, n, seed=0, bary_lo=0.15, pool_factor=20, verbose=False)
    assert len(src_hi) == n
    # sources are real HIGH vertices
    assert np.array_equal(src_pos, Vh[src_hi])
    # projections land in DISTINCT low faces, all interior (min bary ≥ 0.15)
    from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
        find_closest_mesh_faces_barycentric_cgal,
    )
    fv, bary, fids = find_closest_mesh_faces_barycentric_cgal(
        src_proj, Vl, Fl, return_face_ids=True)
    assert len(set(int(x) for x in fids)) == n            # distinct faces → embed-safe
    assert np.asarray(bary).min() >= 0.15 - 1e-6          # interior (sliver-safe)


# --------------------------------------------------------------------------- #
#  two-family build
# --------------------------------------------------------------------------- #
def test_build_two_family_sorted_and_pinned(high, low):
    Vh, Fh = high
    Vl, Fl = low
    levels, V0, F0, src_pos, src_l0 = mll.build_butterfly_levels(
        Vh, Fh, Vl, Fl, num_sources=8, omega=0.4, high_steps=1, low_steps=1,
        seed=0, verbose=False)
    # levels sorted finest (level 0) → coarsest
    sizes = [len(lv["V"]) for lv in levels]
    assert sizes == sorted(sizes, reverse=True)
    assert levels[0]["level"] == 0 and len(V0) == sizes[0]
    assert len(src_l0) == 8
    # both families present
    fams = {lv["family"] for lv in levels}
    assert fams == {"high", "low"}
    # high-family sources are byte-exact at src_pos; L0 (finest) is a high level
    assert levels[0]["family"] == "high"
    for lv in levels:
        sl = lv["source_local"]
        assert sl.min() >= 0 and sl.max() < len(lv["V"])
        if lv["family"] == "high":
            assert np.array_equal(lv["V"][sl], src_pos)
    # src_l0 indexes L0's source vertices
    assert np.array_equal(V0[src_l0], src_pos)


# --------------------------------------------------------------------------- #
#  low-only build (shapes with no high-res mesh)
# --------------------------------------------------------------------------- #
def test_build_low_only(low):
    Vl, Fl = low
    levels, V0, F0, src_pos, src_l0 = mll.build_butterfly_levels(
        None, None, Vl, Fl, num_sources=8, low_steps=2, low_only_omega=0.5,
        seed=0, verbose=False)
    assert len(levels) == 3                                # base + 2 steps
    assert all(lv["family"] == "low" for lv in levels)
    sizes = [len(lv["V"]) for lv in levels]
    assert sizes == sorted(sizes, reverse=True)
    # sources byte-exact (FPS on low, pinned) in EVERY level
    for lv in levels:
        assert np.array_equal(lv["V"][lv["source_local"]], src_pos)
    assert np.array_equal(V0[src_l0], src_pos)
