"""sphere_iso track tests (Q46a): iso base construction, hard gates,
unit-norm exactness, reproducibility, 12-level ladder, CLI opt-in."""
import numpy as np
import pytest

from GenerateData.sphere_mesh import sphere_mesh_lib as sml

TARGET = 400
ITERS = 60  # passes the CV gate in the Phase-1 benchmark; keeps tests fast


@pytest.fixture(scope="module")
def iso_rand_mesh():
    rng = sml._rng(0, 1, 0)
    return sml.build_iso_base(TARGET, rng, "iso_force_rand", n_iters=ITERS)


def test_exact_vertex_count(iso_rand_mesh):
    V, F = iso_rand_mesh
    assert len(V) == TARGET  # hull keeps every spherical point
    assert len(F) == 2 * TARGET - 4  # Euler: closed genus-0 triangulation


def test_unit_norm_exact(iso_rand_mesh):
    V, _ = iso_rand_mesh
    assert np.abs(np.linalg.norm(V, axis=1) - 1.0).max() < sml.UNIT_NORM_TOL


def test_iso_gate_passes(iso_rand_mesh):
    V, F = iso_rand_mesh
    rep = sml.check_level_quality_iso(V, F, TARGET)
    assert rep["pass"]
    assert rep["edge_cv"] <= sml.ISO_EDGE_CV_MAX
    assert rep["min_angle_deg"] >= sml.ISO_MIN_ANGLE_DEG
    # all three Q3 metrics reported
    for k in ("edge_cv", "edge_max_dev", "edge_max_min_ratio"):
        assert k in rep


def test_iso_gate_rejects_anisotropic():
    # a coarse UV sphere is strongly anisotropic (pole clustering)
    import pyvista as pv
    s = pv.Sphere(radius=1.0, theta_resolution=30, phi_resolution=10)
    s = s.triangulate()
    V = sml._project_unit(np.asarray(s.points, np.float64))
    F = s.faces.reshape(-1, 4)[:, 1:].astype(np.int64)
    rep = sml.check_level_quality_iso(V, F, len(V), count_tol=1.0)
    assert rep["edge_cv"] > sml.ISO_EDGE_CV_MAX
    assert not rep["pass"]


def test_reproducible_same_seed(iso_rand_mesh):
    V1, F1 = iso_rand_mesh
    V2, F2 = sml.build_iso_base(TARGET, sml._rng(0, 1, 0),
                                "iso_force_rand", n_iters=ITERS)
    assert np.array_equal(V1, V2) and np.array_equal(F1, F2)


def test_distinct_topology_across_seeds(iso_rand_mesh):
    V1, F1 = iso_rand_mesh
    V2, F2 = sml.build_iso_base(TARGET, sml._rng(1, 1, 0),
                                "iso_force_rand", n_iters=ITERS)
    overlap = sml.edge_overlap_fraction(V1, F1, V2, F2)
    assert overlap < 0.95  # genuinely different connectivity (Q7)


def test_fib_mode_builds_and_passes():
    V, F = sml.build_iso_base(TARGET, sml._rng(0, 1, 0),
                              "iso_force_fib", n_iters=ITERS)
    rep = sml.check_level_quality_iso(V, F, TARGET)
    assert rep["pass"]


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        sml.build_iso_base(TARGET, sml._rng(0, 1, 0), "iso_bogus")


def test_iso_targets_ladder():
    assert len(sml.ISO_TARGETS) == 12
    assert sml.ISO_TARGETS[:10] == sml.DEFAULT_TARGETS
    assert sml.ISO_TARGETS[10:] == (425, 212)


def test_build_level_iso_report():
    V, F, rep = sml.build_level_iso(0, 1, TARGET, "iso_force_rand",
                                    n_iters=ITERS)
    assert rep["pass"] and rep["attempt"] == 0
    assert rep["n_vertices"] == TARGET
    assert "valence_hist" in rep


def test_cli_uv_defaults_unchanged():
    from GenerateData.sphere_mesh.create_sphere_levels import build_argparser
    args = build_argparser().parse_args(["--shape", "sphere0", "--dry_run"])
    assert args.base_mode == "uv"
    assert args.out_root is None and args.targets is None  # resolved in main
