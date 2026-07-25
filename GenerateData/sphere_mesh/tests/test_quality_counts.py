"""Mesh quality gate + ladder counts + analytic geodesic correctness."""
import numpy as np
import trimesh

from .conftest import TINY_TARGETS


def test_counts_within_tolerance_and_dirname(tiny_level_dirs):
    for shape, levels in tiny_level_dirs.items():
        assert len(levels) == len(TINY_TARGETS)
        for ld, target in zip(levels, sorted(TINY_TARGETS, reverse=True)):
            m = trimesh.load(str(ld / "mesh.ply"), process=False)
            V = len(m.vertices)
            assert abs(V - target) / target <= 0.02, f"{ld}: count off"
            assert ld.name.endswith(f"_v{V}"), f"{ld}: dirname != actual count"


def test_mesh_topology_quality(tiny_level_dirs):
    for shape, levels in tiny_level_dirs.items():
        for ld in levels:
            tm = trimesh.load(str(ld / "mesh.ply"), process=False)
            V, F = len(tm.vertices), len(tm.faces)
            E = len(tm.edges_unique)
            assert V - E + F == 2, f"{ld}: Euler {V - E + F} != 2"
            assert tm.is_watertight, f"{ld}: not watertight"
            assert tm.is_winding_consistent, f"{ld}: winding inconsistent"
            assert tm.body_count == 1, f"{ld}: {tm.body_count} components"
            assert (tm.area_faces > 0).all(), f"{ld}: degenerate faces"


def test_outward_orientation(tiny_level_dirs):
    for shape, levels in tiny_level_dirs.items():
        for ld in levels:
            tm = trimesh.load(str(ld / "mesh.ply"), process=False)
            Vv = np.asarray(tm.vertices)
            Ff = np.asarray(tm.faces)
            n = np.cross(Vv[Ff[:, 1]] - Vv[Ff[:, 0]], Vv[Ff[:, 2]] - Vv[Ff[:, 0]])
            c = Vv[Ff].mean(axis=1)
            assert (np.einsum("ij,ij->i", n, c) > 0).all(), f"{ld}: inward faces"


def test_dvert_is_analytic_greatcircle(tiny_level_dirs):
    for shape, levels in tiny_level_dirs.items():
        for ld in levels:
            m = trimesh.load(str(ld / "mesh.ply"), process=False)
            V = np.asarray(m.vertices, np.float64)
            gz = np.load(ld / "gt_geodesic.npz")
            src = gz["source_vertex_indices"]
            expect = np.arccos(np.clip(V[src] @ V.T, -1.0, 1.0))
            err = np.abs(gz["dvert"].astype(np.float64) - expect).max()
            assert err < 1.2e-6, f"{ld}: dvert deviates from analytic ({err})"
            assert gz["dvert"].max() <= np.pi + 1e-6
            S = len(src)
            assert np.abs(gz["dvert"][np.arange(S), src]).max() == 0.0
