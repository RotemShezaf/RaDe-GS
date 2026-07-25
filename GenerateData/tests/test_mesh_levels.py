"""Tests for the multi-level mesh hierarchy (GenerateData/tosca_mesh).

Fast + self-contained: all geometry is a synthetic icosphere, no disk deps.
The one CGAL-dependent test is skipped automatically if CGAL is unavailable.
"""

import numpy as np
import pytest
import trimesh

from GenerateData.tosca_mesh import mesh_levels_lib as mll
from GenerateData.tosca_mesh import mesh_validation as mv


@pytest.fixture(scope="module")
def sphere():
    m = trimesh.creation.icosphere(subdivisions=4, radius=1.0)  # ~2562 v, 5120 f
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


# ---------------------------------------------------------------------------
#  Subset decimation
# ---------------------------------------------------------------------------

def test_decimate_subset_is_exact_subset(sphere):
    V, F = sphere
    Vs, Fs, parent = mll.decimate_subset(V, F, 1000, tol=0.05, verbose=False)
    # indices valid and unique -> strict subset
    assert parent.min() >= 0 and parent.max() < len(V)
    assert len(np.unique(parent)) == len(parent)
    # positions byte-exact with parent vertices
    assert np.array_equal(Vs, V[parent])
    # faces reference local vertices only
    assert Fs.min() >= 0 and Fs.max() < len(Vs)
    # within a reasonable tolerance of the requested count
    assert abs(len(Vs) - 1000) / 1000 < 0.15


def test_decimate_subset_noop_when_target_ge_input(sphere):
    V, F = sphere
    Vs, Fs, parent = mll.decimate_subset(V, F, len(V) + 100, verbose=False)
    assert len(Vs) == len(V)
    assert np.array_equal(parent, np.arange(len(V)))


# ---------------------------------------------------------------------------
#  Nesting hierarchy
# ---------------------------------------------------------------------------

def test_build_hierarchy_nesting(sphere):
    V, F = sphere
    levels = mll.build_level_hierarchy(V, F, targets=(1200, 600, 300), tol=0.05,
                                       verbose=False)
    assert len(levels) == 4  # level 0 + 3 targets
    rep = mv.check_nesting(levels)
    assert rep["ok"], rep
    # every level's positions equal level-0 positions at its index map
    V0 = levels[0]["V"]
    for lv in levels:
        assert np.array_equal(lv["V"], V0[lv["to_level0"]])
    # strict subset chain (sizes strictly decreasing here)
    sizes = [len(lv["V"]) for lv in levels]
    assert sizes[0] > sizes[1] > sizes[2] > sizes[3]
    # set containment Lk ⊆ Lk-1
    for k in range(1, len(levels)):
        cur = set(levels[k]["to_level0"].tolist())
        prev = set(levels[k - 1]["to_level0"].tolist())
        assert cur.issubset(prev)


def test_hierarchy_copies_when_target_exceeds_parent(sphere):
    V, F = sphere
    levels = mll.build_level_hierarchy(V, F, targets=(len(V) + 50,), verbose=False)
    assert len(levels[1]["V"]) == len(V)
    assert np.array_equal(levels[1]["to_level0"], np.arange(len(V)))


# ---------------------------------------------------------------------------
#  Cotangent normals
# ---------------------------------------------------------------------------

def test_cotangent_normals_radial_on_sphere(sphere):
    V, F = sphere
    N = mll.cotangent_vertex_normals(V, F)
    assert N.shape == V.shape
    # unit length
    norms = np.linalg.norm(N, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)
    # radial: on a unit sphere centered at origin the normal ≈ position dir
    radial = V / np.linalg.norm(V, axis=1, keepdims=True)
    dots = np.einsum("ij,ij->i", N, radial)
    assert dots.mean() > 0.9  # outward-aligned and curvature-radial
    assert (dots > 0).mean() > 0.98


# ---------------------------------------------------------------------------
#  Sanitize
# ---------------------------------------------------------------------------

def test_sanitize_drops_degenerate_and_merges_duplicates():
    # two coincident vertices (0 and 4) + a degenerate face (a,a,b)
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], float)
    F = np.array([[0, 1, 2], [1, 2, 3], [0, 0, 1], [4, 1, 2]], np.int64)
    Vn, Fn = mll.sanitize_mesh(V, F)
    # vertex 4 merged into vertex 0 -> 4 unique vertices
    assert len(Vn) == 4
    # degenerate face dropped; face [4,1,2] becomes [0,1,2] duplicate of face0
    assert Fn.shape[1] == 3
    assert not ((Fn[:, 0] == Fn[:, 1]) | (Fn[:, 1] == Fn[:, 2]) | (Fn[:, 0] == Fn[:, 2])).any()


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def test_target_edge_scales_inversely_with_count(sphere):
    V, F = sphere
    e_big = mll.target_edge_for_vertex_count(V, F, 500)
    e_small = mll.target_edge_for_vertex_count(V, F, 50_000)
    assert e_big > e_small > 0


def test_plan_subdivision_picks_closest_under_cap():
    # low-res-only-like case: ~3.4k start, target 2M, cap 3.3M
    sch, steps, pv = mll._plan_subdivision(3400, 2_000_000, 3_300_000, "auto")
    assert pv <= 3_300_000
    assert steps >= 1
    # butterfly forced should quadruple per step and stay <= cap
    sch_b, steps_b, pv_b = mll._plan_subdivision(3400, 2_000_000, 3_300_000, "butterfly")
    assert sch_b == "butterfly"
    assert pv_b <= 3_300_000


def test_triangle_angle_stats(sphere):
    V, F = sphere
    st = mv.triangle_angle_stats(V, F)
    assert st["n_faces"] == len(F)
    assert 0 < st["min_angle"] <= 60.0  # equilateral-ish icosphere
    assert st["frac_below_1deg"] == 0.0


def test_boundary_holes_preserved_through_levels():
    # open mesh: icosphere with a cap removed -> one boundary loop (a "hole")
    m = trimesh.creation.icosphere(subdivisions=4)
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces, np.int64)
    fc = V[F].mean(axis=1)
    F = F[fc[:, 2] < 0.7]
    used = np.unique(F)
    new = -np.ones(len(V), np.int64)
    new[used] = np.arange(len(used))
    V, F = V[used], new[F]
    assert len(mv.boundary_vertices(F)) > 0                # the hole exists
    levels = mll.build_level_hierarchy(V, F, targets=(800, 400), tol=0.08, verbose=False)
    rep = mv.check_boundary_preserved(levels)
    assert rep["ok"], rep                                  # same hole at every level
    # boundary vertex count identical across levels
    counts = {lv["n_boundary_verts"] for lv in rep["levels"]}
    assert len(counts) == 1


# ---------------------------------------------------------------------------
#  CGAL remesh smoke (skipped if CGAL missing)
# ---------------------------------------------------------------------------

def test_cgal_remesh_smoke(sphere):
    pytest.importorskip("CGAL")
    V, F = sphere
    te = mll.target_edge_for_vertex_count(V, F, 2000)
    V0, F0 = mll.cgal_isotropic_remesh(V, F, te, iters=2, verbose=False)
    assert len(V0) > 100 and len(F0) > 100
    # remeshed vertices stay near the unit sphere (CGAL projects to input surf)
    r = np.linalg.norm(V0, axis=1)
    assert np.abs(r - 1.0).max() < 0.1


# ---------------------------------------------------------------------------
#  keep-largest-component cleanup (removes decimation island debris)
# ---------------------------------------------------------------------------

def test_keep_largest_component_removes_island(sphere):
    V, F = sphere
    # append a detached triangle (3 extra verts) — a decimation "island"
    isl = np.array([[10, 10, 10], [10, 10, 11], [10, 11, 10]], float)
    Vi = np.vstack([V, isl])
    Fi = np.vstack([F, [[len(V), len(V) + 1, len(V) + 2]]])
    Vk, Fk, kept = mll.keep_largest_component(Vi, Fi)
    assert len(Vk) == len(V)                        # island dropped
    assert np.array_equal(kept, np.arange(len(V)))   # kept the original sphere verts
    assert Fk.max() < len(Vk)                        # faces remapped, in range


def test_keep_largest_noop_single_component(sphere):
    V, F = sphere
    Vk, Fk, kept = mll.keep_largest_component(V, F)
    assert len(Vk) == len(V)
    assert np.array_equal(kept, np.arange(len(V)))


def test_keep_largest_drops_vertex_shared_flap(sphere):
    # The real cat0 case: a face-isolated triangle that SHARES a vertex with the
    # main mesh (so a vertex-graph would NOT detect it). Must still be dropped.
    V, F = sphere
    a = int(F[0, 0])
    Vi = np.vstack([V, V[a] + [0, 0, 5.0], V[a] + [0, 0.1, 5.0]])
    Fi = np.vstack([F, [[a, len(V), len(V) + 1]]])  # shares vertex a, no shared edge
    Vk, Fk, kept = mll.keep_largest_component(Vi, Fi)
    assert len(Vk) == len(V)                         # the 2 flap-only verts dropped
    assert np.array_equal(kept, np.arange(len(V)))    # shared vertex a retained
    # result is a single face-adjacency component
    m = trimesh.Trimesh(Vk, Fk, process=False)
    assert len(m.split(only_watertight=False)) == 1


def test_hierarchy_keep_largest_preserves_nesting(sphere):
    # nesting must remain exact with component cleanup enabled (default n_components=1)
    V, F = sphere
    levels = mll.build_level_hierarchy(V, F, targets=(1200, 600, 300), tol=0.05,
                                       n_components=1, verbose=False)
    rep = mv.check_nesting(levels)
    assert rep["ok"], rep
    V0 = levels[0]["V"]
    for lv in levels:
        assert np.array_equal(lv["V"], V0[lv["to_level0"]])


def _three_spheres():
    """A 3-component mesh: three disjoint icospheres at different locations."""
    parts = []
    for i, off in enumerate([[0, 0, 0], [5, 0, 0], [0, 5, 0]]):
        m = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        V = np.asarray(m.vertices, np.float64) + off
        parts.append((V, np.asarray(m.faces, np.int64)))
    Vs, Fs, off = [], [], 0
    for V, F in parts:
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
    return np.vstack(Vs), np.vstack(Fs)


def test_count_and_keep_top_k_components():
    V, F = _three_spheres()
    assert mll.count_face_components(V, F) == 3
    # add a stray flap triangle sharing a vertex (face-isolated) -> 4 components
    Vi = np.vstack([V, V[0] + [0, 0, 9], V[0] + [0, 0.1, 9]])
    Fi = np.vstack([F, [[0, len(V), len(V) + 1]]])
    assert mll.count_face_components(Vi, Fi) == 4
    # keep top-3 drops the flap, preserves all 3 real spheres
    Vk, Fk, kept = mll.keep_top_k_components(Vi, Fi, 3)
    assert mll.count_face_components(Vk, Fk) == 3
    assert len(Vk) == len(V)
    # keep top-1 would (wrongly, for this case) drop two real spheres
    V1, F1, _ = mll.keep_top_k_components(Vi, Fi, 1)
    assert mll.count_face_components(V1, F1) == 1


def test_hierarchy_preserves_component_count():
    V, F = _three_spheres()  # 3 components, ~480 verts each
    levels = mll.build_level_hierarchy(V, F, targets=(600, 300), tol=0.1,
                                       n_components=3, verbose=False)
    for lv in levels:
        assert mll.count_face_components(lv["V"], lv["F"]) == 3   # all 3 kept at every level
    assert mv.check_nesting(levels)["ok"]


# ---------------------------------------------------------------------------
#  Quadric decimation + pinned sources (the ACTIVE model)
# ---------------------------------------------------------------------------

def test_decimate_quadric_reduces_and_keeps_quality(sphere):
    V, F = sphere
    Vq, Fq = mll.decimate_quadric(V, F, 800, verbose=False)
    assert abs(len(Vq) - 800) / 800 < 0.1          # near the requested count
    assert len(Vq) < len(V)
    # quadric decimation must NOT shatter the surface or spawn slivers
    assert mll.count_face_components(Vq, Fq) == 1
    ang = np.degrees(trimesh.Trimesh(Vq, Fq, process=False).face_angles).min(axis=1)
    assert (ang < 1.0).mean() < 0.01               # <1% near-degenerate triangles


def test_decimate_quadric_noop_when_target_ge_input(sphere):
    V, F = sphere
    Vq, Fq = mll.decimate_quadric(V, F, len(V) + 100, verbose=False)
    assert np.array_equal(Vq, V) and np.array_equal(Fq, F)


def test_pin_sources_exact_and_unique(sphere):
    V, F = sphere
    rng = np.random.RandomState(0)
    # pick 16 existing vertices, perturb slightly -> off-mesh source positions
    pick = rng.choice(len(V), 16, replace=False)
    S = V[pick] + rng.randn(16, 3) * 1e-3
    Vp, Fp, sl = mll.pin_sources(V, F, S, verbose=False)
    assert len(sl) == 16
    assert len(np.unique(sl)) == 16                # each source -> a distinct vertex
    # every source position is now an EXACT vertex of the mesh
    assert np.allclose(Vp[sl], S, atol=1e-12)
    assert len(Fp) == len(F)                       # topology untouched


def test_build_quadric_levels_sources_exact_everywhere(sphere):
    V0, F0 = sphere
    from GenerateData.tosca_mesh.mesh_geodesic_lib import farthest_point_sample
    src_l0 = farthest_point_sample(V0, 12, seed=0)
    src_pos = V0[src_l0]
    levels = mll.build_quadric_levels(V0, F0, targets=(1000, 500),
                                      source_positions=src_pos,
                                      source_l0_indices=src_l0,
                                      n_components=1, verbose=False)
    assert [lv["level"] for lv in levels] == [0, 1, 2]
    # L0 keeps the original vertices; its source_local indexes them directly
    assert np.array_equal(levels[0]["V"], V0)
    assert np.array_equal(levels[0]["source_local"], src_l0)
    for lv in levels:
        sl = np.asarray(lv["source_local"], np.int64)
        assert len(sl) == 12 and len(np.unique(sl)) == 12
        # the 12 sources are EXACT vertices at every level (the core invariant)
        assert np.allclose(lv["V"][sl], src_pos, atol=1e-6)
        assert mll.count_face_components(lv["V"], lv["F"]) == 1
    # coarser levels are genuinely smaller (not subsets, but decimated)
    assert len(levels[1]["V"]) < len(levels[0]["V"])
    assert len(levels[2]["V"]) < len(levels[1]["V"])


# ---------------------------------------------------------------------------
#  Subset-QEM decimation + Delaunay edge-flip (the ACTIVE model)
# ---------------------------------------------------------------------------

def test_delaunay_edge_flip_fixes_bad_diagonal():
    # thin quad sharing the LONG diagonal 0-1 -> flip to 2-3 raises the min angle
    V = np.array([[0, 0, 0], [4, 0, 0], [2, 0.3, 0], [2, -0.3, 0]], float)
    F = np.array([[0, 1, 2], [1, 0, 3]], np.int64)
    before = np.degrees(trimesh.Trimesh(V, F, process=False).face_angles).min()
    Ff = mll.delaunay_edge_flip(V, F, passes=4)
    after = np.degrees(trimesh.Trimesh(V, Ff, process=False).face_angles).min()
    assert after > before                         # min angle improved
    # the new diagonal 2-3 now exists; vertices are untouched
    edges = set(map(tuple, np.sort(np.concatenate(
        [Ff[:, [0, 1]], Ff[:, [1, 2]], Ff[:, [2, 0]]]), axis=1).tolist()))
    assert (2, 3) in edges


def test_delaunay_edge_flip_preserves_manifold(sphere):
    V, F = sphere
    Ff = mll.delaunay_edge_flip(V, F, passes=8)
    # same vertex count/faces count, still one closed manifold component
    assert len(Ff) == len(F)
    tm = trimesh.Trimesh(V, Ff, process=False)
    e = np.sort(np.concatenate([Ff[:, [0, 1]], Ff[:, [1, 2]], Ff[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    assert (cnt > 2).sum() == 0                   # no non-manifold edges
    assert len(tm.split(only_watertight=False)) == 1


def test_decimate_subset_qem_is_exact_subset_with_locked(sphere):
    V, F = sphere
    from GenerateData.tosca_mesh.mesh_geodesic_lib import farthest_point_sample
    prot = farthest_point_sample(V, 10, seed=0)
    Vo, Fo, to0 = mll.decimate_subset_qem(V, F, 800, prot, edge_flip=True, verbose=False)
    assert abs(len(Vo) - 800) / 800 < 0.05
    # survivors are EXACT original vertices (subset of L0)
    assert np.allclose(Vo, V[to0], atol=1e-9)
    # all locked vertices survived
    assert set(prot.tolist()).issubset(set(to0.tolist()))
    assert mll.count_face_components(Vo, Fo) == 1


def test_build_subset_levels_subset_and_sources_exact(sphere):
    V0, F0 = sphere
    from GenerateData.tosca_mesh.mesh_geodesic_lib import farthest_point_sample
    src_l0 = farthest_point_sample(V0, 12, seed=0)
    levels = mll.build_subset_levels(V0, F0, targets=(1000, 500),
                                     source_l0_indices=src_l0, edge_flip=True,
                                     verbose=False)
    assert [lv["level"] for lv in levels] == [0, 1, 2]
    assert np.array_equal(levels[0]["to_level0"], np.arange(len(V0)))
    for lv in levels:
        to0 = np.asarray(lv["to_level0"], np.int64)
        # every level vertex is an exact L0 vertex (geodesic transfer is exact)
        assert np.allclose(lv["V"], V0[to0], atol=1e-9)
        sl = np.asarray(lv["source_local"], np.int64)
        assert len(sl) == 12 and len(np.unique(sl)) == 12
        assert np.allclose(lv["V"][sl], V0[src_l0], atol=1e-9)   # sources exact
        assert mll.count_face_components(lv["V"], lv["F"]) == 1
    assert len(levels[1]["V"]) < len(levels[0]["V"])
    assert len(levels[2]["V"]) < len(levels[1]["V"])


# ---------------------------------------------------------------------------
#  Protected remesh model: source embedding into L0
# ---------------------------------------------------------------------------

def test_embed_points_in_mesh_inserts_exact_vertices(sphere):
    V, F = sphere
    rng = np.random.RandomState(0)
    # points ON the surface (face centroids -> guaranteed inside a face)
    pick = rng.choice(len(F), 8, replace=False)
    pts = V[F[pick]].mean(axis=1)
    Ve, Fe, idx = mll.embed_points_in_mesh(V, F, pts, verbose=False)
    assert len(Ve) == len(V) + 8
    assert np.array_equal(idx, np.arange(len(V), len(V) + 8))
    assert np.allclose(Ve[idx], pts, atol=1e-9)      # embedded points are exact vertices
    assert len(Fe) == len(F) + 2 * 8                 # 1 face -> 3 per split
    assert mll.count_face_components(Ve, Fe) == 1     # manifoldness preserved
    assert int(np.max(Fe)) == len(Ve) - 1
