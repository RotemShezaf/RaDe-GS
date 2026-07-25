"""Tests for GaussianInputBuilder mesh path (input_type='mesh').

Verifies that ring neighborhoods come from MESH TOPOLOGY (not KNN) and that
build_input runs end-to-end on a synthetic mesh. No model checkpoint required.
"""

import numpy as np
import pytest
import trimesh

from geodesic_propagation.input_builder import GaussianInputBuilder


def _mesh_cfg():
    return {
        "output_dir": "/tmp/_mesh_builder_none",
        "attributes": ["xyz"],
        "input_type": "mesh",
        "use_mahalanobis": False,
        "use_r1_min_val": False,
        "mask_constant": -10.0,
        "nn_mean": 1,
        "ring_size_mapping": {"euclidean": {2: 64, 3: 256}},
    }


@pytest.fixture(scope="module")
def mesh():
    m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), m


def test_builder_uses_mesh_topology_rings(mesh):
    V, F, m = mesh
    b = GaussianInputBuilder(positions=V, dataset_config=_mesh_cfg(), ring=2,
                             faces=F, device="cpu")
    assert b.input_type == "mesh"
    assert b.ring1_neighbors is not None and b.ring_neighbors is not None
    adj = m.vertex_neighbors
    for a in (0, 50, len(V) - 1):
        assert set(b.ring1_neighbors[a].tolist()) == set(adj[a])     # 1-ring = mesh edges
        assert a not in b.ring_neighbors[a].tolist()
        assert set(b.ring1_neighbors[a].tolist()).issubset(set(b.ring_neighbors[a].tolist()))
    assert b.normalization_factor > 0
    assert b.per_point_nn_distances.shape == (len(V),)


def test_builder_mesh_requires_faces():
    with pytest.raises(ValueError):
        GaussianInputBuilder(positions=np.random.RandomState(0).randn(30, 3),
                             dataset_config=_mesh_cfg(), ring=2, device="cpu")


def test_builder_input_type_from_config(mesh):
    V, F, _ = mesh
    # input_type read from config (not passed explicitly)
    b = GaussianInputBuilder(positions=V, dataset_config=_mesh_cfg(), ring=2,
                             faces=F, device="cpu", input_type=None)
    assert b.input_type == "mesh"


def test_build_input_runs_on_mesh(mesh):
    V, F, _ = mesh
    b = GaussianInputBuilder(positions=V, dataset_config=_mesh_cfg(), ring=2,
                             faces=F, device="cpu")
    src = 0
    pt = 10
    # global current-distance array: Euclidean-from-source as a geodesic stand-in
    dist = np.linalg.norm(V - V[src], axis=1).astype(np.float64)
    visited = np.ones(len(V), dtype=bool)
    visited[pt] = False                       # the point being predicted is unvisited
    res = b.build_input(
        point_idx=pt,
        all_neighbor_indices=b.ring_neighbors[pt],
        neighbor_distances=dist,
        ring1_neighbor_indices=b.ring1_neighbors[pt],
        visited_mask=visited,
    )
    assert res is not None
    neighborhood, point_features, valid_mask, info = res
    assert neighborhood.shape[0] == b.max_neighbors
    assert bool(valid_mask.any())
