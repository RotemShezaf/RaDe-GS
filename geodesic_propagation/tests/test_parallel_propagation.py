"""
Tests for the lockstep mini-propagation engine (parallel_propagation.py) —
the "boost" stage of run_eval_propagation.py.

Covers:
- LocalWavefront mirrors WavefrontPriorityQueue semantics op-for-op
- Lockstep chunking is EXACTLY equivalent to sequential (chunk_size=1)
- Boost table completeness + inf-marking of unpredictable targets
- resort_neighbors_by_geo ordering, extras alignment, stable ties
- bfs_ring_depths on a known graph
- run_eval_propagation.py default flags keep the non-boost path unchanged
- (slow, opt-in) CLI smoke of --boost on the coarsest sphere_iso level
"""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from geodesic_propagation.priority_queue import WavefrontPriorityQueue
from geodesic_propagation.parallel_propagation import (
    LocalWavefront,
    LockstepMiniPropagator,
    resort_neighbors_by_geo,
    bfs_ring_depths,
)


# ---------------------------------------------------------------------------
# Tiny synthetic mesh: a 6x6 planar grid triangulated, plus helpers
# ---------------------------------------------------------------------------

def make_grid_mesh(n=6, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(n, dtype=np.float64),
                         np.arange(n, dtype=np.float64))
    pts = np.stack([xs.ravel(), ys.ravel(), np.zeros(n * n)], axis=1)
    if jitter:
        pts[:, :2] += rng.uniform(-jitter, jitter, size=(n * n, 2))
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            faces.append([a, a + 1, a + n])
            faces.append([a + 1, a + n + 1, a + n])
    return pts, np.array(faces, dtype=np.int64)


def ring1_from_faces(faces, num_points):
    nbrs = {i: set() for i in range(num_points)}
    for f in faces:
        for a in range(3):
            for b in range(3):
                if a != b:
                    nbrs[int(f[a])].add(int(f[b]))
    return {i: np.array(sorted(s), dtype=np.int64) for i, s in nbrs.items()}


def ring_k_from_ring1(ring1, num_points, ring):
    out = {}
    for c in range(num_points):
        depths = bfs_ring_depths(c, ring1, ring)
        out[c] = np.array(sorted(depths.keys()), dtype=np.int64)
    return out


class FakeInputBuilder:
    """Duck-typed stand-in for GaussianInputBuilder: `build_input` encodes a
    deterministic Dijkstra-style relaxation value in build_info, which the
    fake `denormalize_result` returns verbatim (the model output is ignored).
    This exercises the full lockstep machinery (heaps, rounds, batching,
    floors) with predictable propagation values."""

    def __init__(self, positions, ring_neighbors, unbuildable=()):
        self.positions = positions
        self.num_points = len(positions)
        self._ring_neighbors = ring_neighbors
        self._unbuildable = set(unbuildable)

    def build_input(self, point_idx, all_neighbor_indices, neighbor_distances,
                    ring1_neighbor_indices=None, visited_mask=None,
                    visited_set=None, estimated_distance=None):
        if point_idx in self._unbuildable:
            return None
        vis = [int(n) for n in all_neighbor_indices if int(n) in visited_set]
        if not vis:
            return None
        vals = [
            neighbor_distances[n]
            + np.linalg.norm(self.positions[n] - self.positions[point_idx])
            for n in vis
        ]
        info = {"val": float(min(vals))}
        z = torch.zeros(1)
        return z, z, torch.ones(1, dtype=torch.bool), info

    def denormalize_result(self, raw_pred, build_info):
        return build_info["val"]


class FakeModelHandler:
    def __init__(self):
        self.calls = []

    def predict(self, neighborhoods, point_features, valid_masks):
        self.calls.append(int(neighborhoods.shape[0]))
        return torch.zeros(neighborhoods.shape[0], 1)


def build_engine(unbuildable=(), n=6, ring=3, jitter=0.15, verbose=False):
    pts, faces = make_grid_mesh(n=n, jitter=jitter)
    ring1 = ring1_from_faces(faces, len(pts))
    ring_k = ring_k_from_ring1(ring1, len(pts), ring)
    ib = FakeInputBuilder(pts, ring_k, unbuildable=unbuildable)
    mh = FakeModelHandler()
    return LockstepMiniPropagator(
        model_handler=mh, input_builder=ib,
        ring1_neighbors=ring1, ring_neighbors=ring_k, verbose=verbose,
    ), ring_k


# ---------------------------------------------------------------------------
# LocalWavefront vs WavefrontPriorityQueue (semantic mirror)
# ---------------------------------------------------------------------------

class TestLocalWavefront:
    def test_mirrors_reference_queue_random_ops(self):
        rng = np.random.default_rng(7)
        n = 40
        ref = WavefrontPriorityQueue(n)
        loc = LocalWavefront()
        for _ in range(600):
            op = rng.integers(0, 4)
            idx = int(rng.integers(0, n))
            if op == 0:
                d = float(np.round(rng.uniform(0, 10), 3))
                allow = bool(rng.integers(0, 2))
                assert ref.add_or_update(idx, d, allow_increase=allow) == \
                    loc.add_or_update(idx, d, allow_increase=allow)
            elif op == 1:
                assert ref.pop_min() == loc.pop_min()
            elif op == 2:
                assert ref.pop_all_min() == loc.pop_all_min()
            else:
                assert ref.get_state(idx) == loc.get_state(idx)
                rd, ld = ref.get_distance(idx), loc.get_distance(idx)
                assert (np.isinf(rd) and np.isinf(ld)) or rd == ld
        # Drain both completely.
        while True:
            a, b = ref.pop_min(), loc.pop_min()
            assert a == b
            if a is None:
                break

    def test_set_visited_blocks_updates(self):
        loc = LocalWavefront()
        loc.set_visited(3, 1.5)
        assert not loc.add_or_update(3, 0.5)
        assert loc.get_distance(3) == 1.5

    def test_allow_increase(self):
        loc = LocalWavefront()
        loc.add_or_update(1, 5.0)
        assert not loc.add_or_update(1, 6.0)               # increase rejected
        assert loc.add_or_update(1, 6.0, allow_increase=True)
        assert loc.get_distance(1) == 6.0
        assert loc.pop_all_min() == [(1, 6.0)]


# ---------------------------------------------------------------------------
# Lockstep equivalence + table properties
# ---------------------------------------------------------------------------

class TestBoostGeoCenter:
    def test_lockstep_equals_sequential(self):
        eng_a, _ = build_engine()
        boosted_a, stats_a = eng_a.boost_geo_center(batch_size=7, chunk_size=1)
        eng_b, _ = build_engine()
        boosted_b, stats_b = eng_b.boost_geo_center(batch_size=1000,
                                                    chunk_size=10_000)
        assert boosted_a.keys() == boosted_b.keys()
        for c in boosted_a:
            np.testing.assert_array_equal(boosted_a[c], boosted_b[c])
        assert stats_a["fallback_targets"] == stats_b["fallback_targets"]

    def test_table_complete_and_finite(self):
        eng, ring_k = build_engine()
        boosted, stats = eng.boost_geo_center(batch_size=64, chunk_size=8)
        assert set(boosted.keys()) == set(range(eng.num_points))
        for c, nbrs in ring_k.items():
            assert len(boosted[c]) == len(nbrs)
            # Connected grid + Dijkstra-style fake => all targets reached.
            assert np.isfinite(boosted[c]).all()
        assert stats["fallback_targets"] == 0
        assert stats["cap_hit_centers"] == 0

    def test_values_are_sane_dijkstra_bounds(self):
        # Fake predictor accumulates Euclidean hops => every value must be
        # >= straight-line distance and > 0.
        eng, ring_k = build_engine()
        boosted, _ = eng.boost_geo_center(batch_size=64, chunk_size=64)
        pos = eng.input_builder.positions
        for c in range(eng.num_points):
            for j, nbr in enumerate(ring_k[c]):
                straight = np.linalg.norm(pos[int(nbr)] - pos[c])
                assert boosted[c][j] >= straight - 1e-9
                assert boosted[c][j] > 0

    def test_unbuildable_vertex_marked_inf_for_fallback(self):
        bad = 14  # interior vertex of the 6x6 grid
        eng, ring_k = build_engine(unbuildable=(bad,))
        boosted, stats = eng.boost_geo_center(batch_size=64, chunk_size=16)
        n_expected = 0
        for c, nbrs in ring_k.items():
            for j, nbr in enumerate(nbrs):
                if int(nbr) == bad:
                    assert np.isinf(boosted[c][j])
                    n_expected += 1
                else:
                    assert np.isfinite(boosted[c][j])
        assert n_expected > 0
        assert stats["fallback_targets"] == n_expected

    def test_batches_are_aggregated_across_centers(self):
        # With all centers in one chunk, per-forward batch sizes must exceed
        # any single mini-prop's pending count (lockstep aggregation works).
        eng, _ = build_engine()
        eng.boost_geo_center(batch_size=100_000, chunk_size=10_000)
        assert max(eng.model_handler.calls) > 8


# ---------------------------------------------------------------------------
# resort + bfs helpers
# ---------------------------------------------------------------------------

class TestHelpers:
    def test_resort_orders_and_aligns_extras(self):
        rn = {0: np.array([10, 11, 12, 13])}
        gc = {0: np.array([3.0, 1.0, 2.0, 1.0])}
        extra = {0: np.array(["a", "b", "c", "d"])}
        new_rn, new_gc, (new_extra,) = resort_neighbors_by_geo(rn, gc, [extra])
        np.testing.assert_array_equal(new_gc[0], [1.0, 1.0, 2.0, 3.0])
        # stable: the two 1.0 ties keep input order (11 before 13)
        np.testing.assert_array_equal(new_rn[0], [11, 13, 12, 10])
        np.testing.assert_array_equal(new_extra[0], ["b", "d", "c", "a"])

    def test_bfs_ring_depths_grid(self):
        pts, faces = make_grid_mesh(n=4, jitter=0.0)
        ring1 = ring1_from_faces(faces, len(pts))
        depths = bfs_ring_depths(5, ring1, 2)  # interior vertex
        assert depths[6] == 1 and depths[1] == 1
        assert 5 not in depths
        assert all(d in (1, 2) for d in depths.values())
        ring1_set = {int(v) for v in ring1[5]}
        assert {v for v, d in depths.items() if d == 1} == ring1_set


# ---------------------------------------------------------------------------
# No-regression: default CLI flags leave the non-boost path unchanged
# ---------------------------------------------------------------------------

class TestCliDefaults:
    def test_boost_flags_default_off(self, monkeypatch):
        from geodesic_propagation import run_eval_propagation as rep
        monkeypatch.setattr(sys, "argv", ["run_eval_propagation.py"])
        args = rep.parse_args()
        assert args.boost is False
        assert args.boost_batch_size == 1024
        assert args.boost_chunk == 8192
        assert args.geo_threads == -1

    def test_input_builder_geo_threads_default(self):
        import inspect
        from geodesic_propagation.input_builder import GaussianInputBuilder
        sig = inspect.signature(GaussianInputBuilder.__init__)
        assert sig.parameters["geo_threads"].default == -1


# ---------------------------------------------------------------------------
# Slow CLI smoke (needs sphere_iso data + trained model + GPU); skipped
# automatically when the data is absent.
# ---------------------------------------------------------------------------

SPHERE_LEVEL = project_root / "TrainData/Sphere/mesh_multilevel_iso/sphere16/level_15_v27"
SPHERE_CONFIG = project_root / "models/configs/sphere/mesh_multilevel_iso/combined_sphere_iso_mm_80_geo_ring4.yaml"


@pytest.mark.slow
@pytest.mark.skipif(
    not (SPHERE_LEVEL.exists() and SPHERE_CONFIG.exists()),
    reason="sphere_iso_mm_80 data/model not available",
)
def test_cli_smoke_boost(tmp_path):
    cmd = [
        sys.executable, "geodesic_propagation/run_eval_propagation.py",
        "--train_config", str(SPHERE_CONFIG),
        "--gaussian_dir", str(SPHERE_LEVEL),
        "--input_type", "mesh",
        "--ring", "4",
        "--num_sources", "2",
        "--boost",
        "--boost_batch_size", "256",
        "--output_dir", str(tmp_path),
    ]
    res = subprocess.run(cmd, cwd=str(project_root), capture_output=True,
                         text=True, timeout=1800)
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-4000:]
    out_npzs = list(tmp_path.rglob("propagation_debug.npz"))
    assert len(out_npzs) == 1
    assert out_npzs[0].parent.name.endswith("_boost")
    assert (out_npzs[0].parent / "boosted_geo_center.npz").exists()
