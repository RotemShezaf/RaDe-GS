"""Tests for mesh geodesic transfer / index translation (no VTP run).

The expensive VTP computation is mocked with Euclidean distances — these tests
exercise the sampling, subset-restriction transfer and index-translation logic,
which is the part most likely to harbour bugs (per the user's emphasis on
"indexes translated correctly for all resolutions"). A real VTP smoke test is
opt-in via the ``RUN_VTP_SMOKE=1`` environment variable.
"""

import os

import numpy as np
import pytest
import trimesh

from GenerateData.tosca_mesh import mesh_levels_lib as mll
from GenerateData.tosca_mesh import mesh_geodesic_lib as mgl


@pytest.fixture(scope="module")
def hierarchy():
    m = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces, np.int64)
    return mll.build_level_hierarchy(V, F, targets=(1000, 500), tol=0.05, verbose=False)


def _mock_D0(V0, src0):
    """Euclidean distance from each source to every level-0 vertex (stand-in)."""
    return np.linalg.norm(V0[None, :, :] - V0[src0][:, None, :], axis=2)


# ---------------------------------------------------------------------------
#  FPS sources
# ---------------------------------------------------------------------------

def test_fps_deterministic_and_distinct():
    pts = np.random.RandomState(0).randn(500, 3)
    a = mgl.farthest_point_sample(pts, 32, seed=7)
    b = mgl.farthest_point_sample(pts, 32, seed=7)
    assert np.array_equal(a, b)            # deterministic
    assert len(np.unique(a)) == 32         # distinct
    assert a.dtype == np.int64


def test_select_sources_maps_to_level0(hierarchy):
    loc, src0 = mgl.select_sources(hierarchy, 8, seed=0)
    low = hierarchy[-1]
    assert len(loc) == 8 and len(src0) == 8
    # level0 index = lowest-level to_level0 at the local FPS index
    assert np.array_equal(low["to_level0"][loc], src0)


# ---------------------------------------------------------------------------
#  Index translation (the critical invariant)
# ---------------------------------------------------------------------------

def test_transfer_is_pure_subset_restriction(hierarchy):
    loc, src0 = mgl.select_sources(hierarchy, 8, seed=0)
    V0 = hierarchy[0]["V"]
    D0 = _mock_D0(V0, src0)
    records = mgl.build_level_geodesic(hierarchy, D0, src0, V0[src0])
    for r, lv in zip(records, hierarchy):
        # dvert_Lk[s, j] == D0[s, to_level0_k[j]]  for every source s, vertex j
        assert np.allclose(r["dvert"], D0[:, lv["to_level0"]].astype(np.float32))
        # source self-distance ≈ 0 in every level's own indexing
        sl = r["source_vertex_indices"]
        self_d = r["dvert"][np.arange(len(sl)), sl]
        assert np.allclose(self_d, 0.0, atol=1e-4)
        # local source index maps back to the correct level-0 source
        assert np.array_equal(lv["to_level0"][sl], src0)


def test_local_source_indices_requires_membership(hierarchy):
    to0 = hierarchy[-1]["to_level0"]
    n0 = len(hierarchy[0]["V"])
    # a level-0 index that is NOT in the lowest level
    missing = int(set(range(n0)).difference(to0.tolist()).pop())
    with pytest.raises(ValueError):
        mgl.local_source_indices(to0, np.array([missing]), n0)


# ---------------------------------------------------------------------------
#  Quick validation + IO
# ---------------------------------------------------------------------------

def test_quick_validate_record_passes_on_metric(hierarchy):
    loc, src0 = mgl.select_sources(hierarchy, 6, seed=1)
    V0 = hierarchy[0]["V"]
    D0 = _mock_D0(V0, src0)
    records = mgl.build_level_geodesic(hierarchy, D0, src0, V0[src0])
    # use the coarsest level (small enough for the Euclidean lower-bound check)
    lv = hierarchy[-1]
    rec = records[-1]
    vr = mgl.quick_validate_record(rec, lv["V"])
    assert vr["ok"]
    assert vr["self_zero_ok"] and vr["nonneg_ok"]
    assert vr["euclid_lb_ok"]  # geodesic(=euclid here) >= euclid


def test_save_geodesic_roundtrip(hierarchy, tmp_path):
    loc, src0 = mgl.select_sources(hierarchy, 5, seed=2)
    V0 = hierarchy[0]["V"]
    D0 = _mock_D0(V0, src0)
    rec = mgl.build_level_geodesic(hierarchy, D0, src0, V0[src0])[1]
    out = mgl.save_geodesic(tmp_path, rec)
    z = np.load(out)
    assert z["dvert"].shape == (5, len(hierarchy[1]["V"]))
    assert z["source_vertex_indices"].shape == (5,)
    assert z["source_positions"].shape == (5, 3)
    assert np.array_equal(z["source_level0_indices"], src0)


# ---------------------------------------------------------------------------
#  Incremental sources (num_sources / current_sources) + resume + merge
# ---------------------------------------------------------------------------

def test_fps_seeded_is_deterministic_and_valid():
    pts = np.random.RandomState(0).randn(200, 3)
    init = pts[:5]
    a = mgl.farthest_point_sample(pts, 10, seed=0, init_points=init)
    b = mgl.farthest_point_sample(pts, 10, seed=0, init_points=init)
    assert np.array_equal(a, b) and len(a) == 10
    assert a.min() >= 0 and a.max() < len(pts)


def _save_tiny_shape(tmp_path, shape="shapeY", num_sources=8):
    """Build + save a tiny shape in the SUBSET-QEM model that ``compute_and_save``
    consumes: each level's vertices are an exact subset of L0 (``to_level0``),
    sources are locked exact, and the shape dir has ``sources.npz``."""
    import json
    out = tmp_path / shape
    m = trimesh.creation.icosphere(subdivisions=3)
    V0 = np.asarray(m.vertices, np.float64)
    F0 = np.asarray(m.faces, np.int64)
    # FPS source pool on L0, LOCKED exact in every subset level.
    src_l0 = mgl.farthest_point_sample(V0, num_sources, seed=0)
    src_pos = V0[src_l0]
    levels = mll.build_subset_levels(V0, F0, targets=(300, 150),
                                     source_l0_indices=src_l0,
                                     n_components=1, edge_flip=True, verbose=False)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "sources.npz", source_positions=src_pos,
                        source_l0_indices=np.asarray(src_l0, np.int64))
    recs = []
    for lv in levels:
        n = mll.cotangent_vertex_normals(lv["V"], lv["F"])
        ld = mll.save_level(out, lv["level"], lv["V"], lv["F"], n,
                            lv["source_local"], to_level0=lv["to_level0"])
        recs.append({"level": lv["level"], "dir": ld.name,
                     "n_verts": int(len(lv["V"])), "n_faces": int(len(lv["F"]))})
    (out / "manifest.json").write_text(json.dumps({"shape": shape, "levels": recs}))
    return out, recs, src_pos


def test_compute_and_save_batched_resume_merge(tmp_path, monkeypatch):
    out, recs, src_pos = _save_tiny_shape(tmp_path)

    def fake_geo(V0, F0, src0, method="vtp", verbose=True):  # Euclidean stand-in for VTP
        src0 = np.asarray(src0)
        return np.linalg.norm(V0[None, :, :] - V0[src0][:, None, :], axis=2)
    monkeypatch.setattr(mgl, "compute_geodesic", fake_geo)

    finest = out / recs[-1]["dir"]
    # Batch 1: 4 of 8
    s1 = mgl.compute_and_save(out, num_sources=8, current_sources=4, seed=0,
                              validate=True, verbose=False)
    assert s1["computed_now"] == 4 and s1["computed_total"] == 4
    z1 = np.load(finest / "gt_geodesic.npz")
    assert z1["dvert"].shape[0] == 4
    assert z1["all_source_level0_indices"].shape[0] == 8
    # level 0 geodesic NOT persisted by default
    assert not (out / recs[0]["dir"] / "gt_geodesic.npz").exists()

    # EXACT subset transfer: a level's distances equal D0 restricted by to_level0.
    finest_lv0 = next(lv for lv in mll_load(out) if lv["level"] == recs[-1]["level"])
    to0 = np.asarray(finest_lv0["to_level0"], np.int64)
    V0 = next(lv for lv in mll_load(out) if lv["level"] == 0)["V"]
    src0 = z1["source_level0_indices"].astype(np.int64)
    D0 = np.linalg.norm(V0[None] - V0[src0][:, None], axis=2)   # Euclidean stand-in
    assert np.allclose(z1["dvert"], D0[:, to0].astype(np.float32), atol=1e-4)

    # Batch 2 (resume): computes the remaining 4 and merges -> 8 unique sources
    s2 = mgl.compute_and_save(out, num_sources=8, current_sources=4, seed=0,
                              validate=True, verbose=False)
    assert s2["computed_now"] == 4 and s2["computed_total"] == 8
    z2 = np.load(finest / "gt_geodesic.npz")
    assert z2["dvert"].shape[0] == 8
    assert len(np.unique(z2["source_level0_indices"])) == 8     # no duplicates across batches

    # Pinned-source geodesic is EXACT (override): the per-source self distance is
    # exactly 0 at its pinned local vertex in every level.
    finest_lv = next(lv for lv in mll_load(out) if lv["level"] == recs[-1]["level"])
    svi = z2["source_vertex_indices"]
    self_d = z2["dvert"][np.arange(len(svi)), svi]
    assert np.allclose(self_d, 0.0, atol=1e-5)

    # Batch 3: nothing left to do
    s3 = mgl.compute_and_save(out, num_sources=8, current_sources=4, seed=0, verbose=False)
    assert s3["computed_total"] == 8


def mll_load(shape_dir):
    from GenerateData.tosca_mesh.mesh_validation import load_saved_levels
    return load_saved_levels(shape_dir)


def test_barycentric_transfer_partition_of_unity():
    """Barycentric transfer with partition-of-unity weights on the SAME mesh
    (each vertex maps to a face containing it with a one-hot weight) reproduces
    the source distances exactly."""
    D0 = np.array([[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]], np.float64)  # (2 src, 4 v)
    # vertex k maps to a degenerate "face" (k,k,k) with weight 1 -> identity
    fv = np.repeat(np.arange(4)[:, None], 3, axis=1)
    bw = np.tile([1 / 3, 1 / 3, 1 / 3], (4, 1))
    out = mgl.barycentric_transfer(D0, fv, bw)
    assert np.allclose(out, D0)
    # convex weights -> result is within the per-triangle min/max (no extrapolation)
    fv2 = np.array([[0, 1, 2], [1, 2, 3]], np.int64)
    bw2 = np.array([[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]], np.float64)
    out2 = mgl.barycentric_transfer(D0, fv2, bw2)
    lo = np.minimum.reduce([D0[:, fv2[:, i]] for i in range(3)])
    hi = np.maximum.reduce([D0[:, fv2[:, i]] for i in range(3)])
    assert np.all(out2 >= lo - 1e-9) and np.all(out2 <= hi + 1e-9)


# ---------------------------------------------------------------------------
#  Real VTP smoke (opt-in only)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(os.environ.get("RUN_VTP_SMOKE") != "1",
                    reason="set RUN_VTP_SMOKE=1 to run the real VTP backend")
def test_vtp_smoke(hierarchy):
    loc, src0 = mgl.select_sources(hierarchy, 2, seed=0)
    V0, F0 = hierarchy[0]["V"], hierarchy[0]["F"]
    D0 = mgl.compute_geodesic(V0, F0, src0, method="vtp", verbose=False)
    assert D0.shape == (2, len(V0))
    # source self-distance zero, all non-negative, geodesic >= euclidean
    assert np.allclose(D0[np.arange(2), src0], 0.0, atol=1e-6)
    assert np.all(D0 >= -1e-9)
    eucl = np.linalg.norm(V0[None] - V0[src0][:, None], axis=2)
    assert np.all(D0 >= eucl - 1e-6)
