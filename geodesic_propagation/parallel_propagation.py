"""
Lockstep parallel mini-propagations for model-predicted geodesic-from-center
("boost" stage — see plans/plan_boost_geo_center_2026-08-01.md).

For every vertex ``c`` of a mesh-track scene, a *mini Fast Marching
propagation* is run with ``c`` as the sole source, using the trained model for
every distance prediction, and stopping as soon as **all of c's ring-R
neighbours** (``ring_neighbors[c]``) are visited.  The resulting per-centre
distances form a model-predicted replacement for the MMP ``geo_center`` table
(neighbour sort + cull + ``geodesic_center`` PE).

The mini-propagations are mutually independent, so they are executed in
**lockstep chunks**: every round, each active propagation pops its own
minimum, expands, and queues its (re)prediction requests; the requests of ALL
active propagations are then concatenated and sent to the model in large GPU
batches.  Lockstep therefore produces *bit-identical* results to running the
centres one at a time (asserted by tests/test_parallel_propagation.py).

Per-centre FM semantics mirror ``FastMarchingPropagator.propagate_batch``:

* ``pop_all_min`` (tied-minimum pops), ring-1 wavefront expansion, and
  re-prediction of every wavefront point whose ring-R stencil contains a
  newly visited vertex (shared reverse-neighbour map);
* prediction floor = ``max(Euclidean-to-centre, max-visited-distance)``
  (monotonic FM invariant), with model/floor win counters;
* ``estimated_distance`` = current wavefront estimate (finite) or ``None``;
* NO ring-1 Euclidean seeding — the centre (d=0) is the model's only initial
  context (decision D6 of the plan).

Unlike ``WavefrontPriorityQueue`` (which allocates N-sized arrays per
instance), the per-centre :class:`LocalWavefront` uses dicts + a lazy-deletion
heap, so thousands of propagations can be in flight at once.
"""

import heapq
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from tqdm import tqdm

from geodesic_propagation.input_builder import GaussianInputBuilder
from geodesic_propagation.utils.model_handler import ModelHandler

_UNVISITED, _WAVEFRONT, _VISITED = 0, 1, 2


class LocalWavefront:
    """Dict-based indexed min-heap mirroring ``WavefrontPriorityQueue``
    semantics (lazy deletion, ``allow_increase`` updates, tied-minimum pops)
    with O(|touched vertices|) memory instead of O(N)."""

    __slots__ = ("_heap", "_entry_finder", "_states", "_distances", "_counter")

    def __init__(self):
        self._heap: List[List] = []          # [distance, counter, idx, valid]
        self._entry_finder: Dict[int, List] = {}
        self._states: Dict[int, int] = {}
        self._distances: Dict[int, float] = {}
        self._counter = 0

    def get_state(self, idx: int) -> int:
        return self._states.get(idx, _UNVISITED)

    def get_distance(self, idx: int) -> float:
        return self._distances.get(idx, float("inf"))

    def set_visited(self, idx: int, distance: float) -> None:
        entry = self._entry_finder.pop(idx, None)
        if entry is not None:
            entry[3] = False
        self._states[idx] = _VISITED
        self._distances[idx] = distance

    def add_or_update(self, idx: int, distance: float,
                      allow_increase: bool = False) -> bool:
        state = self.get_state(idx)
        if state == _VISITED:
            return False
        if state == _WAVEFRONT:
            cur = self._distances[idx]
            if not allow_increase and distance >= cur:
                return False
            if allow_increase and distance == cur:
                return False
        old = self._entry_finder.get(idx)
        if old is not None:
            old[3] = False
        self._counter += 1
        entry = [distance, self._counter, idx, True]
        self._entry_finder[idx] = entry
        self._distances[idx] = distance
        self._states[idx] = _WAVEFRONT
        heapq.heappush(self._heap, entry)
        return True

    def pop_min(self) -> Optional[Tuple[int, float]]:
        while self._heap:
            entry = heapq.heappop(self._heap)
            if entry[3]:
                idx = entry[2]
                self._states[idx] = _VISITED
                del self._entry_finder[idx]
                return idx, entry[0]
        return None

    def peek_min(self) -> Optional[Tuple[int, float]]:
        while self._heap and not self._heap[0][3]:
            heapq.heappop(self._heap)
        if not self._heap:
            return None
        return self._heap[0][2], self._heap[0][0]

    def pop_all_min(self) -> List[Tuple[int, float]]:
        first = self.pop_min()
        if first is None:
            return []
        results = [first]
        min_dist = first[1]
        while True:
            peeked = self.peek_min()
            if peeked is None or peeked[1] != min_dist:
                break
            results.append(self.pop_min())  # type: ignore[arg-type]
        return results

    def is_empty(self) -> bool:
        return self.peek_min() is None


class _MiniProp:
    """State of one centre's mini propagation."""

    __slots__ = ("center", "stop_pending", "visited", "wavefront",
                 "max_visited_dist", "pending", "done", "pops")

    def __init__(self, center: int, stop_set: np.ndarray):
        self.center = int(center)
        self.stop_pending: Set[int] = {int(v) for v in stop_set}
        self.visited: Dict[int, float] = {self.center: 0.0}
        self.wavefront = LocalWavefront()
        self.wavefront.set_visited(self.center, 0.0)
        self.max_visited_dist = 0.0
        self.pending: List[int] = []
        self.done = False
        self.pops = 0


class LockstepMiniPropagator:
    """Run per-centre mini FM propagations in lockstep, batching all model
    forwards across the active centres (see module docstring)."""

    def __init__(
        self,
        model_handler: ModelHandler,
        input_builder: GaussianInputBuilder,
        ring1_neighbors: Dict[int, np.ndarray],
        ring_neighbors: Dict[int, np.ndarray],
        verbose: bool = True,
    ):
        self.model_handler = model_handler
        self.input_builder = input_builder
        self.ring1_neighbors = ring1_neighbors
        self.ring_neighbors = ring_neighbors
        self.num_points = input_builder.num_points
        self.verbose = verbose

        # Reverse ring-R map: for vertex v, which centres' patches contain v.
        # Membership only (order-independent), shared by all mini-props.
        self.reverse_ring_neighbors: Dict[int, List[int]] = {}
        for point_idx, nbrs in self.ring_neighbors.items():
            for nbr in nbrs:
                self.reverse_ring_neighbors.setdefault(int(nbr), []).append(int(point_idx))

        # Shared (N,) scratch for build_input's neighbor_distances argument.
        # build_input only READS entries at visited indices (resolved via
        # visited_set), so per-prop values are written before each build and
        # reverted afterwards.
        self._scratch = np.full(self.num_points, np.inf, dtype=np.float64)

        self.stats = {
            "model_wins": 0,
            "floor_wins": 0,
            "predictions": 0,
            "build_skips": 0,
            "fallback_targets": 0,
            "cap_hit_centers": 0,
            "empty_wavefront_centers": 0,
        }

    # ------------------------------------------------------------------
    def boost_geo_center(
        self,
        batch_size: int = 1024,
        chunk_size: int = 8192,
        pop_cap_factor: int = 10,
    ) -> Tuple[Dict[int, np.ndarray], Dict]:
        """Compute the model-predicted geodesic-from-centre table.

        Returns ``(boosted, stats)`` where ``boosted[c]`` is aligned to the
        CURRENT ``ring_neighbors[c]`` order.  Entries whose mini propagation
        produced no finite value carry ``np.inf`` — the caller applies the
        MMP fallback (plan D8).

        Args:
            batch_size: max patches per model forward pass.
            chunk_size: centres in flight simultaneously (lockstep chunk).
            pop_cap_factor: per-centre safety cap on pop rounds,
                ``pop_cap_factor * (len(ring_neighbors[c]) + 1) + 50``.
        """
        boosted: Dict[int, np.ndarray] = {}
        centers = list(range(self.num_points))
        pbar = tqdm(total=len(centers), desc="Boost mini-props", disable=not self.verbose)

        for chunk_start in range(0, len(centers), chunk_size):
            chunk = centers[chunk_start:chunk_start + chunk_size]
            props = []
            for c in chunk:
                stop_set = self.ring_neighbors.get(c, np.array([], dtype=np.int64))
                prop = _MiniProp(c, stop_set)
                if len(stop_set) == 0:
                    prop.done = True
                else:
                    # Initial wavefront: ring-1 of the centre at inf, then an
                    # initial prediction round (mirrors propagate_batch's
                    # pre-loop _run_batch_update, minus seeding).
                    r1 = self.ring1_neighbors.get(c, np.array([], dtype=np.int64))
                    for nbr in r1:
                        prop.wavefront.add_or_update(int(nbr), float("inf"))
                        prop.pending.append(int(nbr))
                props.append(prop)

            active = [prop for prop in props if not prop.done]
            while active:
                self._run_lockstep_round(active, batch_size)
                still_active = []
                for prop in active:
                    self._advance(prop, pop_cap_factor)
                    if not prop.done:
                        still_active.append(prop)
                active = still_active

            for prop in props:
                nbrs = self.ring_neighbors.get(prop.center, np.array([], dtype=np.int64))
                vals = np.array(
                    [prop.visited.get(int(n), np.inf) for n in nbrs],
                    dtype=np.float64,
                )
                n_missing = int(np.sum(~np.isfinite(vals)))
                self.stats["fallback_targets"] += n_missing
                boosted[prop.center] = vals
            pbar.update(len(chunk))

        pbar.close()
        return boosted, dict(self.stats)

    # ------------------------------------------------------------------
    def _advance(self, prop: _MiniProp, pop_cap_factor: int) -> None:
        """One pop round for a single mini propagation (mirrors the main loop
        body of ``propagate_batch``: pop_all_min -> visit -> expand ring-1 ->
        collect affected stencils)."""
        accepted = prop.wavefront.pop_all_min()
        if not accepted:
            prop.done = True
            self.stats["empty_wavefront_centers"] += 1
            return
        prop.pops += 1

        newly_added: List[int] = []
        points_to_update: Set[int] = set()
        for idx, dist in accepted:
            # A vertex popped at inf was never predicted (degenerate patch);
            # keep it out of the visited CONTEXT so it cannot poison later
            # builds — its table entry stays inf => MMP fallback.
            if np.isfinite(dist):
                prop.visited[idx] = dist
                if dist > prop.max_visited_dist:
                    prop.max_visited_dist = float(dist)
            prop.stop_pending.discard(idx)

        if not prop.stop_pending:
            prop.done = True
            return
        cap = pop_cap_factor * (len(self.ring_neighbors.get(prop.center, ())) + 1) + 50
        if prop.pops >= cap:
            prop.done = True
            self.stats["cap_hit_centers"] += 1
            return

        for idx, _dist in accepted:
            r1 = self.ring1_neighbors.get(idx, np.array([], dtype=np.int64))
            for nbr in r1:
                nbr = int(nbr)
                if prop.wavefront.get_state(nbr) == _UNVISITED:
                    prop.wavefront.add_or_update(nbr, float("inf"))
                    newly_added.append(nbr)
            for affected in self.reverse_ring_neighbors.get(idx, ()):
                if prop.wavefront.get_state(affected) == _WAVEFRONT:
                    points_to_update.add(affected)
        points_to_update.update(newly_added)
        prop.pending = list(points_to_update)

    # ------------------------------------------------------------------
    def _run_lockstep_round(self, active: List[_MiniProp], batch_size: int) -> None:
        """Build every active prop's pending patches and run the model over
        the concatenated requests in ``batch_size`` chunks."""
        batch_props: List[_MiniProp] = []
        batch_pids: List[int] = []
        batch_neighborhoods: List[torch.Tensor] = []
        batch_point_features: List[torch.Tensor] = []
        batch_valid_masks: List[torch.Tensor] = []
        batch_build_infos: List[Dict] = []

        for prop in active:
            if not prop.pending:
                continue
            visited_keys = list(prop.visited.keys())
            visited_vals = [prop.visited[k] for k in visited_keys]
            self._scratch[visited_keys] = visited_vals
            visited_set = set(visited_keys)
            try:
                for pid in prop.pending:
                    all_nbrs = self.ring_neighbors.get(pid, np.array([], dtype=np.int64))
                    if len(all_nbrs) == 0 or not any(
                            int(n) in visited_set for n in all_nbrs):
                        self.stats["build_skips"] += 1
                        continue
                    wf_est = prop.wavefront.get_distance(pid)
                    est_arg = wf_est if np.isfinite(wf_est) else None
                    result = self.input_builder.build_input(
                        point_idx=pid,
                        all_neighbor_indices=all_nbrs,
                        neighbor_distances=self._scratch,
                        ring1_neighbor_indices=self.ring1_neighbors.get(pid, None),
                        visited_set=visited_set,
                        estimated_distance=est_arg,
                    )
                    if result is None:
                        self.stats["build_skips"] += 1
                        continue
                    neighborhood, point_features, valid_mask, build_info = result
                    batch_props.append(prop)
                    batch_pids.append(pid)
                    batch_neighborhoods.append(neighborhood)
                    batch_point_features.append(point_features)
                    batch_valid_masks.append(valid_mask)
                    batch_build_infos.append(build_info)
            finally:
                self._scratch[visited_keys] = np.inf
            prop.pending = []

        positions = self.input_builder.positions
        for start in range(0, len(batch_pids), batch_size):
            end = start + batch_size
            predictions = self.model_handler.predict(
                torch.stack(batch_neighborhoods[start:end]),
                torch.stack(batch_point_features[start:end]),
                torch.stack(batch_valid_masks[start:end]),
            )
            for i in range(len(batch_pids[start:end])):
                prop = batch_props[start + i]
                pid = batch_pids[start + i]
                model_dist = self.input_builder.denormalize_result(
                    predictions[i, 0].item(), batch_build_infos[start + i])
                diff = positions[pid] - positions[prop.center]
                floor = float(np.sqrt((np.asarray(diff, dtype=np.float64) ** 2).sum()))
                if prop.max_visited_dist > floor:
                    floor = prop.max_visited_dist
                if model_dist < floor:
                    model_dist = floor
                    self.stats["floor_wins"] += 1
                else:
                    self.stats["model_wins"] += 1
                self.stats["predictions"] += 1
                prop.wavefront.add_or_update(pid, model_dist, allow_increase=True)


def resort_neighbors_by_geo(
    ring_neighbors: Dict[int, np.ndarray],
    geo_center: Dict[int, np.ndarray],
    extras: Optional[List[Dict[int, np.ndarray]]] = None,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], List[Dict[int, np.ndarray]]]:
    """Re-sort each centre's neighbours ascending by its geo-centre values
    (stable, mirroring ``compute_ring_geodesics(sort_by_distance=True)``).

    ``extras`` are additional per-centre arrays aligned to the SAME input
    order (e.g. the MMP values, a from-model mask); each is re-ordered with
    the same permutation.  Returns ``(ring_neighbors, geo_center, extras)``.
    """
    extras = extras or []
    new_rn: Dict[int, np.ndarray] = {}
    new_gc: Dict[int, np.ndarray] = {}
    new_extras: List[Dict[int, np.ndarray]] = [{} for _ in extras]
    for c, nbrs in ring_neighbors.items():
        vals = np.asarray(geo_center[c], dtype=np.float64)
        order = np.argsort(vals, kind="stable")
        new_rn[c] = np.asarray(nbrs)[order]
        new_gc[c] = vals[order]
        for e_in, e_out in zip(extras, new_extras):
            e_out[c] = np.asarray(e_in[c])[order]
    return new_rn, new_gc, new_extras


def bfs_ring_depths(
    center: int,
    ring1_neighbors: Dict[int, np.ndarray],
    max_ring: int,
) -> Dict[int, int]:
    """BFS ring depth (1..max_ring) of each vertex around ``center`` — used
    to split boost diagnostics by ring (matches get_neighborhood_by_ring
    membership)."""
    depths: Dict[int, int] = {}
    seen: Set[int] = {int(center)}
    frontier = [int(center)]
    for depth in range(1, max_ring + 1):
        nxt: List[int] = []
        for v in frontier:
            for n in ring1_neighbors.get(v, ()):
                n = int(n)
                if n not in seen:
                    seen.add(n)
                    depths[n] = depth
                    nxt.append(n)
        frontier = nxt
    return depths
