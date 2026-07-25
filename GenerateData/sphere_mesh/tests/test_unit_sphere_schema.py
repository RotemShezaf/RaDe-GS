"""Unit-sphere invariant + on-disk schema (npz keys/dtypes, PLY round-trip)."""
import json

import numpy as np
import trimesh

from .conftest import TINY_SOURCES, TINY_TARGETS


def test_all_vertices_on_unit_sphere_after_reload(tiny_level_dirs):
    for shape, levels in tiny_level_dirs.items():
        for ld in levels:
            m = trimesh.load(str(ld / "mesh.ply"), process=False)
            V = np.asarray(m.vertices)
            assert V.dtype == np.float64, f"{ld}: PLY must store double"
            dev = np.abs(np.linalg.norm(V, axis=1) - 1.0).max()
            assert dev < 1e-12, f"{ld}: max unit-norm dev {dev}"


def test_gt_geodesic_schema(tiny_level_dirs):
    keys = {"dvert", "source_vertex_indices", "source_positions",
            "source_level0_indices", "all_source_level0_indices"}
    for shape, levels in tiny_level_dirs.items():
        for ld in levels:
            gz = np.load(ld / "gt_geodesic.npz")
            assert keys <= set(gz.files), f"{ld}: missing {keys - set(gz.files)}"
            V = int(ld.name.split("_v")[1])
            assert gz["dvert"].shape == (TINY_SOURCES, V)
            assert gz["dvert"].dtype == np.float32
            assert gz["source_vertex_indices"].dtype == np.int64
            assert gz["source_positions"].dtype == np.float64
            assert gz["source_positions"].shape == (TINY_SOURCES, 3)
            assert gz["source_level0_indices"].shape == (TINY_SOURCES,)


def test_side_files_and_consistency(tiny_level_dirs):
    for shape, levels in tiny_level_dirs.items():
        finest = trimesh.load(str(levels[0] / "mesh.ply"), process=False)
        finest_V = np.asarray(finest.vertices)
        for ld in levels:
            m = trimesh.load(str(ld / "mesh.ply"), process=False)
            V = np.asarray(m.vertices)
            gz = np.load(ld / "gt_geodesic.npz")
            src = gz["source_vertex_indices"]
            # source positions are EXACT vertex positions
            assert (gz["source_positions"] == V[src]).all()
            # source_map matches
            sm = np.load(ld / "source_map.npz")["source_local"]
            assert (sm == src).all()
            # normals == positions on the unit sphere
            nz = np.load(ld / "normals.npz")["normals"]
            assert nz.dtype == np.float32
            assert np.abs(nz - V.astype(np.float32)).max() < 1e-6
            # no bary_map on this track (no L0 transfer exists)
            assert not (ld / "bary_map.npz").exists()
            # level0 bookkeeping points at a real finest vertex nearby
            l0 = gz["source_level0_indices"]
            d = np.linalg.norm(finest_V[l0] - V[src], axis=1)
            assert d.max() < 0.2, "level0 bookkeeping vertex unreasonably far"


def test_manifest(tiny_root):
    for sd in tiny_root.glob("sphere*"):
        man = json.loads((sd / "manifest_sphere.json").read_text())
        assert man["ok"] is True
        assert man["targets"] == sorted(TINY_TARGETS, reverse=True)
        assert man["num_sources"] == TINY_SOURCES
        assert man["nested_levels"] is False
        assert len(man["levels"]) == len(TINY_TARGETS)
        assert 0.1 <= man["sigma_rel"] <= 0.5
