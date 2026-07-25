"""Tests for mesh-topology ring neighborhoods (dedicated KNN for input_type=mesh)."""

import sys
from pathlib import Path

# Ensure the repo root (not DataSets/) is first on sys.path so top-level
# ``utils`` resolves to the repo-root package, not DataSets/utils.
_ROOT = Path(__file__).resolve().parents[2]
_DS = Path(__file__).resolve().parents[1]
if str(_DS) in sys.path:
    sys.path.remove(str(_DS))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import trimesh

from GenerateData.utils.data_generation_utils import (
    mesh_topology_ring1,
    get_all_points_nbrs_single_ring_mesh,
    mean_edge_length_per_vertex,
)


def test_ring1_matches_trimesh_adjacency_and_symmetric():
    m = trimesh.creation.icosphere(subdivisions=1)  # 42 verts
    V = np.asarray(m.vertices)
    F = np.asarray(m.faces, np.int64)
    r1 = mesh_topology_ring1(F, len(V))
    assert set(r1.keys()) == set(range(len(V)))
    adj = m.vertex_neighbors
    for a in range(len(V)):
        # exact match with trimesh's 1-ring adjacency
        assert set(r1[a].tolist()) == set(adj[a])
        assert a not in r1[a].tolist()             # no self-loops
        for b in r1[a]:
            assert a in r1[int(b)].tolist()        # symmetric


def test_isolated_vertex_gets_empty_ring1():
    # one triangle + one isolated vertex (index 3)
    F = np.array([[0, 1, 2]], np.int64)
    r1 = mesh_topology_ring1(F, 4)
    assert r1[3].size == 0
    assert set(r1[0].tolist()) == {1, 2}


def test_single_ring_mesh_is_bfs_superset():
    m = trimesh.creation.icosphere(subdivisions=2)
    V = np.asarray(m.vertices)
    F = np.asarray(m.faces, np.int64)
    r1, r3 = get_all_points_nbrs_single_ring_mesh(F, len(V), 3)
    for a in (0, 7, 50, len(V) - 1):
        s1, s3 = set(r1[a].tolist()), set(r3[a].tolist())
        assert s1.issubset(s3)
        assert a not in s3                          # self excluded
        assert len(s3) > len(s1)                     # ring-3 strictly larger


def test_mean_edge_length_uniform_on_sphere():
    m = trimesh.creation.icosphere(subdivisions=2, radius=2.0)
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces, np.int64)
    d = mean_edge_length_per_vertex(V, F)
    assert d.shape == (len(V),)
    assert np.all(d > 0)
    assert d.std() / d.mean() < 0.2                  # roughly uniform tessellation
