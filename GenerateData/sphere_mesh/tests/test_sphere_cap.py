"""Spherical-cap meshes (create_sphere_cap.py; plan_experiment_run_E1_E3_2026-12-17, E1-2):
on-sphere exactness, disk topology, quality gates, analytic distances, bit-identical cut,
and the read-out guarantee (every vertex inside r_read is >= 5 rings from the border)."""
import json
from collections import deque

import numpy as np
import pytest

from GenerateData.sphere_mesh import create_sphere_cap as C
from GenerateData.sphere_mesh import sphere_mesh_lib as sml

N_GEN = 1500
ITERS = 80
FRACTION = 1 / 16


@pytest.fixture(scope="module")
def gen_cap():
    return C.build_gen(3, FRACTION, 0, ITERS, n_points=N_GEN)


@pytest.fixture(scope="module")
def full_sphere():
    return sml.build_iso_base(6000, sml._rng(5, 1, 0), "iso_force_rand", n_iters=60)


def _bfs_rings(n, F):
    """Independent (pure-python) hop distance from the border."""
    nbrs = [set() for _ in range(n)]
    cnt = {}
    for a, b, c in F.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            nbrs[u].add(v)
            nbrs[v].add(u)
            k = (min(u, v), max(u, v))
            cnt[k] = cnt.get(k, 0) + 1
    ring = [-1] * n
    q = deque()
    for (u, v), k in cnt.items():
        if k == 1:
            for w in (u, v):
                if ring[w] < 0:
                    ring[w] = 0
                    q.append(w)
    while q:
        u = q.popleft()
        for v in nbrs[u]:
            if ring[v] < 0:
                ring[v] = ring[u] + 1
                q.append(v)
    return np.asarray(ring)


def test_cap_radius():
    assert C.cap_radius(1 / 16) == pytest.approx(np.arccos(7 / 8))
    assert C.cap_radius(1 / 64) == pytest.approx(np.arccos(31 / 32))
    assert C.cap_radius(1.0) == pytest.approx(np.pi)


def test_clamp_puts_points_on_the_border_circle():
    c = np.array([0.0, 0.0, 1.0])
    R = 0.3
    V = sml._project_unit(np.array([[0.0, 0.1, 1.0], [1.0, 0.0, 0.2], [0.0, -1.0, -0.5]]))
    W, moved = C.clamp_to_cap(V, c, R)
    assert moved.tolist() == [False, True, True]
    assert np.array_equal(W[0], V[0])
    assert np.allclose(W[1:] @ c, np.cos(R), atol=1e-15)
    assert np.abs(np.linalg.norm(W, axis=1) - 1.0).max() < sml.UNIT_NORM_TOL


def test_gen_exact_count_on_sphere_inside_cap(gen_cap):
    V, F, src, info = gen_cap
    assert len(V) == N_GEN == info["n_vertices"]
    assert np.abs(np.linalg.norm(V, axis=1) - 1.0).max() < sml.UNIT_NORM_TOL
    d = C.great_circle(np.asarray(info["centre"]), V)
    assert d.max() <= info["R"] + 1e-12


def test_gen_is_a_disk_and_passes_the_gates(gen_cap):
    V, F, src, info = gen_cap
    assert info["euler"] == 1 and info["n_components"] == 1
    assert info["n_nonmanifold_edges"] == 0 and info["n_border_vertices_not_on_one_loop"] == 0
    assert info["winding_outward"] and info["n_degenerate_faces"] == 0
    assert info["interior"]["edge_cv"] < C.EDGE_CV_MAX
    assert info["interior"]["min_angle_deg"] >= C.MIN_ANGLE_DEG
    assert info["pass"], info["gates"]


def test_gen_source_is_the_vertex_nearest_to_the_centre(gen_cap):
    V, F, src, info = gen_cap
    assert src == int(np.argmax(V @ np.asarray(info["centre"])))
    assert info["source_offset_from_centre"] < info["h_mean"]


def test_gen_is_reproducible():
    a = C.build_gen(11, FRACTION, 0, 20, n_points=400)
    b = C.build_gen(11, FRACTION, 0, 20, n_points=400)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]
    c = C.build_gen(12, FRACTION, 0, 20, n_points=400)
    assert not np.array_equal(a[0], c[0])


def test_read_radius_keeps_five_rings_from_the_border(gen_cap):
    V, F, src, info = gen_cap
    ring = _bfs_rings(len(V), F)
    assert np.array_equal(ring, C.rings_from_border(len(V), F))
    d = C.great_circle(V[src], V)
    d[src] = 0.0
    inside = d <= info["r_read"]
    assert inside.sum() == info["n_read_vertices"] > 0
    assert ring[inside].min() == info["min_rings_inside_r_read"] >= C.READ_MIN_RINGS
    # the argument behind r_read = R - 6 h_mean: k rings reach at most k * h_max
    assert info["four_hmax_lt_six_hmean"] == (4 * info["h_max"] < 6 * info["h_mean"])
    assert info["r_read"] == pytest.approx(
        info["R"] - 6 * info["h_mean"] - info["source_offset_from_centre"])
    # ring_radius[k]: every vertex closer to the source than this is >= k + 1 rings away
    for k, r in info["ring_radius"].items():
        assert ring[d < r].min() >= int(k) + 1


def test_saved_level_has_the_evaluation_schema(gen_cap, tmp_path):
    V, F, src, info = gen_cap
    level = tmp_path / "sphere3" / f"level_1_v{len(V)}"
    C.save_cap_level(level, V, F, src, info)
    for f in ("mesh.ply", "gt_geodesic.npz", "normals.npz", "source_map.npz",
              "avg_edge_length.txt", "cap_info.json"):
        assert (level / f).exists(), f
    V2, F2 = C.load_ply(level / "mesh.ply")
    assert np.array_equal(V2, V) and np.array_equal(F2, F)   # float64 round trip
    g = np.load(level / "gt_geodesic.npz")
    assert g["dvert"].dtype == np.float64 and g["dvert"].shape == (1, len(V))
    assert g["source_vertex_indices"].tolist() == [src]
    assert np.array_equal(g["source_positions"][0], V[src])
    ref = np.arccos(np.clip(V @ V[src], -1.0, 1.0))
    ref[src] = 0.0
    assert np.array_equal(g["dvert"][0], ref)                # analytic, exact zero at the source
    assert float((level / "avg_edge_length.txt").read_text().split()[1]) == info["h_mean"]
    assert json.loads((level / "cap_info.json").read_text())["r_read"] == info["r_read"]
    assert C.find_level_dir(level.parent) == level
    rep = C.validate_level(level)
    assert rep["pass"], rep


def test_cut_is_bit_identical_and_a_submesh(full_sphere):
    Vf, Ff = full_sphere
    centre = 123
    R = C.cap_radius(1 / 8)
    V, F, c2f, cut_info = C.cut_cap(Vf, Ff, centre, R)
    assert np.array_equal(V, Vf[c2f])                        # coordinates copied, not recomputed
    assert len(np.unique(c2f)) == len(c2f) and centre in c2f
    d = C.great_circle(Vf[centre], Vf[c2f])
    d[c2f == centre] = 0.0
    assert d.max() <= R
    full = {tuple(sorted(t)) for t in Ff.tolist()}
    assert all(tuple(sorted(t)) in full for t in c2f[F].tolist())
    # every sphere face with three kept vertices is in the cap (no interior face lost)
    kept = np.zeros(len(Vf), bool)
    kept[c2f] = True
    assert len(F) == int(kept[Ff].all(axis=1).sum()) - cut_info["n_faces_dropped_side_components"]
    src = int(np.flatnonzero(c2f == centre)[0])
    rep = C.cap_report(V, F, src, V[src], R)
    assert rep["gates"]["disk_topology"] and rep["gates"]["on_sphere"]
    assert rep["source_offset_from_centre"] == 0.0


def test_cut_vertices_inside_keep_their_whole_neighbourhood(full_sphere):
    """A vertex that is k rings from the border has the same k-ring as on the sphere."""
    Vf, Ff = full_sphere
    V, F, c2f, _ = C.cut_cap(Vf, Ff, 123, C.cap_radius(1 / 8))
    ring = C.rings_from_border(len(V), F)

    def one_ring(n, faces):
        nb = [set() for _ in range(n)]
        for a, b, c in faces.tolist():
            nb[a] |= {b, c}
            nb[b] |= {a, c}
            nb[c] |= {a, b}
        return nb
    nb_cap, nb_full = one_ring(len(V), F), one_ring(len(Vf), Ff)
    for v in np.flatnonzero(ring >= 1):
        assert {int(c2f[w]) for w in nb_cap[v]} == nb_full[int(c2f[v])]
    for v in np.flatnonzero(ring == 0)[:20]:
        assert len(nb_cap[v]) < len(nb_full[int(c2f[v])])


def test_eval_source_reproduces_the_seed_42_draw(tmp_path):
    level = tmp_path / "sphere0" / "level_1_v10"
    level.mkdir(parents=True)
    idx = np.arange(100, 228)
    np.savez(level / "gt_geodesic.npz", source_vertex_indices=idx)
    np.random.seed(42)
    want = int(idx[np.random.choice(128, 1, replace=False)[0]])
    np.random.seed(7)
    before = np.random.get_state()[1].copy()
    got, how = C.eval_source_vertex(level, None, 10)
    assert got == want and "seed-42" in how
    assert np.array_equal(np.random.get_state()[1], before)  # global RNG state untouched


def test_snap_puts_a_stranded_point_on_the_border(gen_cap):
    """A point left just inside the circle between two border points makes a flat
    triangle; the finishing step moves it onto the circle and keeps the count."""
    V, F, src, info = gen_cap
    c, R = np.asarray(info["centre"]), info["R"]
    e, cnt = C.edges_with_counts(F)
    border = C.border_vertex_mask(len(V), F)
    a, b = e[cnt == 1][0]
    face = F[((F == a) | (F == b)).sum(axis=1) == 2][0]
    cv = int([v for v in face if v not in (a, b)][0])
    assert not border[cv]
    W = V.copy()
    mid = sml._project_unit(((V[a] + V[b]) / 2)[None])[0]
    W[cv] = sml._project_unit((mid + 0.03 * info["h_mean"] * (c - mid))[None])[0]
    F_bad = C.cap_hull_faces(W, c)
    assert sml.face_min_angles_deg(W, F_bad).min() < 10.0            # the flat triangle exists
    W2, F2 = C.snap_flat_border_vertices(W, c, R)
    assert len(W2) == len(V)
    assert abs(float(W2[cv] @ c) - np.cos(R)) < 1e-14                # on the border circle
    assert C.border_vertex_mask(len(W2), F2)[cv]
    moved = np.flatnonzero((W2 != W).any(axis=1))
    assert cv in moved and len(moved) <= 3
    flat = (sml.face_min_angles_deg(W2, F2) < 10.0) & (C.border_vertex_mask(len(W2), F2)[F2].sum(axis=1) == 2)
    assert not flat.any()
    rep = C.cap_report(W2, F2, src, c, R)
    assert rep["gates"]["disk_topology"] and rep["gates"]["on_sphere"]


def test_gen_border_has_no_thin_triangles(gen_cap):
    V, F, src, info = gen_cap
    assert info["border_zone"]["min_angle_deg"] >= C.MIN_ANGLE_DEG
    assert info["gates"]["border_min_angle"]


def test_build_cut_keeps_the_stored_reference_of_the_sphere(tmp_path, monkeypatch):
    """A cut cap stores the sphere's own distance row (same reference as the full-sphere
    evaluation, bit for bit) and takes the source that the evaluation draws (seed 42)."""
    root = tmp_path / "mesh_root"
    sml.build_shape(4, root, targets=(3000,), num_sources=16, verbose=False,
                    base_mode="iso_force_rand", iso_iters=60, dvert_dtype="float64")
    monkeypatch.setattr(C, "ROOT", tmp_path)
    V, F, src, info, c2f, dv = C.build_cut(4, 1 / 8, root, 1, None)
    level = next((root / "sphere4").glob("level_1_v*"))
    g = np.load(level / "gt_geodesic.npz")
    np.random.seed(42)
    row = int(np.random.choice(16, 1, replace=False)[0])
    assert info["source_vertex_full_sphere"] == int(g["source_vertex_indices"][row]) == int(c2f[src])
    assert dv is not None and np.array_equal(dv, g["dvert"][row][c2f])
    assert dv[src] == 0.0 and info["source_offset_from_centre"] == 0.0
    out = tmp_path / "caps" / "sphere4" / f"level_1_v{len(V)}"
    C.save_cap_level(out, V, F, src, info, int(c2f[src]), c2f, dv)
    rep = C.validate_level(out)
    assert rep["pass"], rep
    assert rep["cut_dvert_equals_sphere_dvert"] and rep["cut_coords_bit_identical"]
    assert rep["dvert_max_abs_dev_from_analytic"] <= C.DVERT_TOL
