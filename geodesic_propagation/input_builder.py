"""
Input builder for creating model inputs from Gaussian splat data.

This module handles:
- Building neighborhood features for model input
- Creating valid masks for attention
- Normalizing features appropriately via GaussianPatchDataset
- Extracting only visited neighbors for Fast Marching

The full two-stage normalization pipeline is:

Stage 1 (offline, inside ``create_train_example``):
    Applied by :func:`DataSets.utils.training_patches_helpers.normalize_neighborhood`.
    1. Shift geodesic distances so that the minimum visited-neighbor geodesic
       becomes zero (shift = ``min_input``).
    2. Scale spatial and geodesic values by ``nn_mean / current_normalization``.

Stage 2 (online, inside ``GaussianPatchDataset.get_item_from_raw``):
    Applied by :meth:`DataSets.gaussian_dataset.GaussianPatchDataset._normalize_patches`.
    3. Attribute-specific normalization (opacity min-max, SH scaling, scale PCA).
    4. Centre xyz by the point position, then divide xyz and geodesic by
       ``max_dist`` (max Euclidean distance to any real neighbour).

Denormalization must be applied in reverse: undo stage 2 first (via
:meth:`GaussianPatchDataset._denormalize_results`), then undo stage 1
(via :func:`denormalize_neighborhood`).
"""

import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union
import sys
import time

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


class GaussianInputBuilder:
    """
    Builder for creating model inputs from Gaussian splat data.

    Converts Gaussian splat data and neighborhood information into the format
    expected by the GaussianPatchTransformer model.  The builder owns a
    :class:`DataSets.gaussian_dataset.GaussianPatchDataset` instance that is
    initialized (in ``inference_only`` mode, without loading ``.npy`` files)
    from ``dataset_config`` at construction time.  All attribute names,
    neighbor counts, and normalization parameters are read directly from the
    dataset config so callers do not need to repeat them.

    For Fast Marching propagation the builder filters neighbors to only those
    whose geodesic distance is already known (visited), while keeping all
    ring-k neighbours' spatial features visible to the model (beyond-p_u
    entries retain their xyz columns but receive ``mask_constant`` for their
    geodesic column).

    Usage::

        builder = GaussianInputBuilder(
            positions=positions,
            dataset_config="DataSets/configs/polynomial/combined_polynomial_ring2.yaml",
            ring=2,
            scales=scales,
            rotations=rotations,
            opacities=opacities,
        )

        # During Fast Marching step for point u:
        result = builder.build_input(
            point_idx=u,
            all_neighbor_indices=ring_nbrs[u],
            neighbor_distances=distances[ring_nbrs[u]],
            visited_mask=visited,
        )
        if result is not None:
            neighborhood, point_features, valid_mask, build_info = result
            raw_pred = model(neighborhood, point_features, valid_mask).item()
            dist_u = builder.denormalize_result(raw_pred, build_info)
    """

    def __init__(
        self,
        positions: np.ndarray,
        dataset_config: Union[str, Path, Dict],
        ring: int,
        normalization_factor: float = 1.0,
        scales: Optional[np.ndarray] = None,
        rotations: Optional[np.ndarray] = None,
        opacities: Optional[np.ndarray] = None,
        sh_features: Optional[np.ndarray] = None,
        normals: Optional[np.ndarray] = None,
        sdfs: Optional[np.ndarray] = None,
        per_point_nn_distances: Optional[np.ndarray] = None,
        inference_transforms=None,
        device: Optional[str] = None,
        # --- Inference transforms from config (alternative to callable) ---
        transforms_config: Optional[List] = None,
        # --- Mesh-track inputs (input_type == "mesh") ---
        faces: Optional[np.ndarray] = None,
        input_type: Optional[str] = None,
        geo_threads: int = -1,
    ):
        """
        Initialize the input builder.

        Creates an inference-only :class:`DataSets.gaussian_dataset.GaussianPatchDataset`
        from the given config.  All attribute names, ``mask_constant``,
        ``max_neighbors``, and ``nn_mean`` are read from the dataset, so they
        do not need to be passed separately.

        When the config contains ``n_neighbors``, ring-1 and ring-k neighbours
        are computed internally (with optional adaptive kNN).  The computed
        ``mean_nn_dist`` and ``per_point_nn_distances`` override the
        ``normalization_factor`` and ``per_point_nn_distances`` arguments.
        The resulting neighbourhoods are stored as :attr:`ring1_neighbors`
        and :attr:`ring_neighbors`.

        When ``transforms_config`` is provided (and ``inference_transforms``
        is ``None``), deterministic inference transforms are built
        automatically from the training transforms config list.

        Args:
            positions: Gaussian centre positions, shape ``(N, 3)``.
            dataset_config: Path to a dataset config YAML file **or** a config
                dict (same format as used by ``GaussianPatchDataset``).
            ring: Ring level (determines max neighbours).  Must match the ring
                used to train the checkpoint.
            normalization_factor: Global mean nearest-neighbour distance used
                as the per-patch normalization fallback when
                ``per_point_nn_distances`` is not provided.
            scales: Gaussian scale vectors, shape ``(N, 3)``, optional.
            rotations: Gaussian rotations as quaternions ``(w,x,y,z)``,
                shape ``(N, 4)``, optional.
            opacities: Gaussian opacities, shape ``(N,)`` or ``(N, 1)``,
                optional.
            sh_features: Spherical-harmonics feature vectors, shape
                ``(N, K)``, optional.
            normals: Surface normals, shape ``(N, 3)``, optional.
            per_point_nn_distances: Per-point nearest-neighbour distances,
                shape ``(N,)``.  When provided, per-patch normalization is
                used inside ``create_train_example``, exactly matching the
                training setting ``normalize_per_patch=True``.
            inference_transforms: Deterministic transform callable applied to
                ``(neighborhood, point_features)`` after dataset normalization
                (e.g. ``GaussianPatchCanonicalRotate``).
            device: Torch device string (e.g. ``'cuda'``, ``'cpu'``).
                Defaults to CUDA when available, otherwise CPU.
            transforms_config: Training transform config list (from YAML).
                Used to build inference transforms when ``inference_transforms``
                is ``None``.
        """
        from DataSets.gaussian_dataset import GaussianPatchDataset

        # ── Build inference transforms from config if needed ──────────
        if inference_transforms is None and transforms_config is not None:
            from models.const import build_inference_transforms
            # Load dataset config to get mask_constant / attributes for
            # build_inference_transforms — peek into the config before
            # creating the full dataset.
            if isinstance(dataset_config, dict):
                _ds_cfg = dataset_config
            else:
                import yaml
                with open(dataset_config) as _f:
                    _ds_cfg = yaml.safe_load(_f)
            _mask_constant = float(_ds_cfg.get('mask_constant', -10.0))
            _attributes = _ds_cfg.get('attributes', ['xyz'])
            inference_transforms = build_inference_transforms(
                transforms_config, _attributes, _mask_constant,
            )

        # Create dataset from config (inference_only skips .npy data loading).
        # Inference transforms are passed to the dataset so they are applied
        # once inside get_item_from_raw(), matching the __getitem__ path.
        self.dataset = GaussianPatchDataset(
            config=dataset_config,
            ring=ring,
            transform=inference_transforms,
            inference_only=True,
        )

        # Read all configuration from the dataset so callers don't duplicate it
        self.attributes: List[str] = self.dataset.attributes
        self.mask_constant: float = self.dataset.mask_constant
        self.nn_mean: float = float(self.dataset.config.get('nn_mean', 1.0))
        self.ring: int = ring
        self.max_neighbors: int = self.dataset.max_neighbors

        # Gaussian splat data
        self.num_points: int = len(positions)
        self.positions = np.asarray(positions, dtype=np.float64)
        self.scales = scales
        self.rotations = rotations
        self.opacities = (
            np.asarray(opacities).flatten() if opacities is not None else None
        )
        self.sh_features = sh_features
        self.normals = normals
        self.sdfs = sdfs
        self.normalization_factor = float(normalization_factor)
        # Stage-1 normalization scale keeps the dataset's pipeline dtype
        # (float32 default; float64 when the dataset config opts in).
        self._np_dtype = getattr(self.dataset, 'np_dtype', np.float32)
        self.per_point_nn_distances = (
            np.asarray(per_point_nn_distances, dtype=self._np_dtype)
            if per_point_nn_distances is not None else None
        )

        # ── Input domain: 'point_cloud' (KNN) or 'mesh' (topology rings) ──
        self.input_type: str = (
            input_type
            or getattr(self.dataset, 'input_type', None)
            or self.dataset.config.get('input_type', 'point_cloud'))
        self.faces = np.asarray(faces, dtype=np.int64) if faces is not None else None
        # OpenMP thread count for the C++ geodesic-from-center solver
        # (compute_mesh_geodesic_neighbors); -1 = all cores.
        self.geo_threads = int(geo_threads)

        # ── Resolve kNN / adaptive params from config ──
        _cfg = self.dataset.config
        n_neighbors = _cfg.get('n_neighbors', None)
        use_mahalanobis = _cfg.get('use_mahalanobis', False)
        adaptive_target_ring = _cfg.get('adaptive_target_ring', None)
        adaptive_target_neighbors = _cfg.get('adaptive_target_neighbors', None)
        adaptive_k_boost = _cfg.get('adaptive_k_boost', 20)
        adaptive_max_mean_cut = _cfg.get('adaptive_max_mean_cut', 2.0)
        adaptive_max_steps = _cfg.get('adaptive_max_steps', 5)
        # Recursive KNN (paper KNN_{i,k}, Eq 15) — opt-in; precedence over adaptive.
        use_recursive_knn = _cfg.get('use_recursive_knn', False)
        recursive_k = _cfg.get('recursive_k', 6)
        symmetrize_neighbors = _cfg.get('symmetrize_neighbors', False)
        candidate_factor = _cfg.get('mahalanobis_candidate_factor', 8)

        # ── Compute ring neighbours ───────────────────────────────────
        self.ring1_neighbors: Optional[Dict[int, np.ndarray]] = None
        self.ring_neighbors: Optional[Dict[int, np.ndarray]] = None
        # geodesic-from-center per-neighbor map (opt-in mesh track); None unless
        # use_geodesic_neighbors is set in the dataset config.
        self.geo_center: Optional[Dict[int, np.ndarray]] = None
        if self.input_type == 'mesh':
            if self.faces is None:
                raise ValueError(
                    "input_type='mesh' requires `faces` to build mesh-topology "
                    "rings (ring-1 = 1-ring neighbors).")
            self._compute_mesh_neighborhoods()
        elif n_neighbors is not None or use_recursive_knn:
            self._compute_neighborhoods(
                n_neighbors=n_neighbors,
                use_mahalanobis=use_mahalanobis,
                adaptive_target_ring=adaptive_target_ring,
                adaptive_target_neighbors=adaptive_target_neighbors,
                adaptive_k_boost=adaptive_k_boost,
                adaptive_max_mean_cut=adaptive_max_mean_cut,
                adaptive_max_steps=adaptive_max_steps,
                use_recursive_knn=use_recursive_knn,
                recursive_k=recursive_k,
                symmetrize=symmetrize_neighbors,
                candidate_factor=candidate_factor,
            )

        # Pre-build dataclass bundles for create_train_example calls
        from DataSets.utils.training_patches_helpers import GaussianData, PatchConfig

        # create_train_example expects opacities with shape (N, 1)
        opacities_2d = (
            self.opacities.reshape(-1, 1)
            if self.opacities is not None
            else None
        )
        self._gaussian_data = GaussianData(
            positions=self.positions,
            scales=self.scales,
            rotations=self.rotations,
            opacities=opacities_2d,
            normals=self.normals,
            sh_features=self.sh_features,
            sdfs=self.sdfs,
            per_point_nn_distances=self.per_point_nn_distances,
        )
        # eval_outlier_filtering: when True, override training's disable_outlier_filtering
        # so that outlier neighbors (high geodesic/Euclidean ratio) are masked during
        # FM propagation even if filtering was disabled at training time.
        _eval_outlier_filtering = self.dataset.config.get('eval_outlier_filtering', False)
        _disable_outlier = (
            False if _eval_outlier_filtering
            else self.dataset.config.get('disable_outlier_filtering', False)
        )

        self._patch_config = PatchConfig(
            ring=self.ring,
            normalization_factor=self.normalization_factor,
            nn_mean=self.nn_mean,
            attributes=self.attributes,
            use_mahalanobis=self.dataset.config.get('use_mahalanobis', False),
            use_r1_min_val=self.dataset.use_r1_min,
            mask_attributes=self.dataset.config.get('mask_attributes', []),
            mask_constant=self.mask_constant,
            # Task 3: build the patch at the SAVED width (patch_max_neighbors, opt-in),
            # so get_item_from_raw's reshape matches and its deterministic geo-cap then
            # reduces to the model cap — mirroring training.
            ring_size_mapping=(self.dataset.config.get('patch_max_neighbors')
                               or self.dataset.config.get('ring_size_mapping', None)),
            normalize_per_patch=self.dataset.config.get('normalize_per_patch', False),
            disable_outlier_filtering=_disable_outlier,
            add_reverse_ring1_neighbors=self.dataset.config.get('add_reverse_ring1_neighbors', False),
            use_geodesic_neighbors=self.dataset.config.get('use_geodesic_neighbors', False),
            # Propagate outlier filter parameters from dataset config so the
            # eval-time filter respects user-configured caps (esp.
            # outlier_max_removal_fraction).  Without these, defaults kick in
            # and the filter runs unbounded.
            outlier_max_removal_fraction=self.dataset.config.get('outlier_max_removal_fraction', None),
            outlier_without_pu_r1_clean_multiplier=self.dataset.config.get('outlier_without_pu_r1_clean_multiplier', 4.0),
            outlier_without_pu_r1_clean_floor=self.dataset.config.get('outlier_without_pu_r1_clean_floor', 3.0),
            outlier_without_pu_geo_euc_hard_cap=self.dataset.config.get('outlier_without_pu_geo_euc_hard_cap', 50.0),
            outlier_without_pu_grad_multiplier=self.dataset.config.get('outlier_without_pu_grad_multiplier', 5.0),
            outlier_without_pu_grad_floor=self.dataset.config.get('outlier_without_pu_grad_floor', 10.0),
            outlier_without_pu_grad_cap=self.dataset.config.get('outlier_without_pu_grad_cap', 20.0),
            outlier_without_pu_fallback_hard_cap=self.dataset.config.get('outlier_without_pu_fallback_hard_cap', 20.0),
        )

        # Inverse ring-1 map (built lazily on first use of build_input).
        # Used for training-consistent reverse-ring-1 injection at inference
        # when the dataset config sets ``add_reverse_ring1_neighbors: true``.
        self.inverse_ring1_neighbors: Optional[Dict[int, np.ndarray]] = None
        if self.ring1_neighbors is not None and self._patch_config.add_reverse_ring1_neighbors:
            from DataSets.utils.training_patches_helpers import build_inverse_ring1
            self.inverse_ring1_neighbors = build_inverse_ring1(
                self.ring1_neighbors, self.num_points
            )

        self.inference_transforms = inference_transforms
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_neighborhoods(
        self,
        n_neighbors: int,
        use_mahalanobis: Optional[bool],
        adaptive_target_ring: Optional[int],
        adaptive_target_neighbors: Optional[int],
        adaptive_k_boost: int,
        adaptive_max_mean_cut: float,
        adaptive_max_steps: int,
        use_recursive_knn: bool = False,
        recursive_k: int = 6,
        symmetrize: bool = False,
        candidate_factor: int = 8,
    ) -> None:
        """Compute ring-1 and ring-k neighbours and update internal state.

        Sets :attr:`ring1_neighbors`, :attr:`ring_neighbors`,
        :attr:`normalization_factor`, and :attr:`per_point_nn_distances`.
        """
        # Several directories on sys.path (DataSets/, geodesic_propagation/)
        # contain a ``utils/`` regular package (with __init__.py) that shadows
        # the project-root ``utils/`` namespace package (no __init__.py).
        # This breaks ``from utils.general_utils import …`` inside
        # data_generation_utils.  Temporarily remove offending paths and evict
        # any stale ``utils`` entries from the module cache.
        import sys as _sys
        import os as _os

        _project_root = _os.path.dirname(
            _os.path.dirname(_os.path.abspath(__file__))
        )
        _paths_removed = []
        for _p in list(_sys.path):
            if _os.path.normpath(_p) == _os.path.normpath(_project_root):
                continue  # keep project root
            _candidate = _os.path.join(_p, 'utils', '__init__.py')
            if _os.path.isfile(_candidate):
                _sys.path.remove(_p)
                _paths_removed.append(_p)

        # Evict any cached 'utils' that came from a non-root location.
        for _k in list(_sys.modules):
            if _k == 'utils' or _k.startswith('utils.'):
                _m = _sys.modules[_k]
                _mpath = list(getattr(_m, '__path__', []))
                _mfile = getattr(_m, '__file__', '') or ''
                _all_locs = _mpath + ([_mfile] if _mfile else [])
                if any(
                    not _os.path.normpath(loc).startswith(
                        _os.path.normpath(_project_root) + _os.sep
                    )
                    or _os.path.normpath(loc).startswith(
                        _os.path.normpath(_project_root) + _os.sep + 'DataSets'
                    )
                    or _os.path.normpath(loc).startswith(
                        _os.path.normpath(_project_root) + _os.sep + 'geodesic_propagation'
                    )
                    for loc in _all_locs
                    if loc
                ):
                    del _sys.modules[_k]
        try:
            from GenerateData.utils.data_generation_utils import (
                ring1_neighbors_gaussians,
                adaptive_ring1_neighbors,
                get_neighborhood_by_ring,
            )
        finally:
            for _p in _paths_removed:
                if _p not in _sys.path:
                    _sys.path.append(_p)

        if use_mahalanobis is None:
            use_mahalanobis = self.dataset.config.get('use_mahalanobis', False)

        # --- Ring-1 (recursive KNN, adaptive, or fixed) ---
        if use_recursive_knn:
            # Paper-exact KNN_{i,k}: ring-1 = KNN with the small fixed recursive_k
            # (Euclidean OR two-stage symmetric Mahalanobis). The ring-k expansion
            # below (get_neighborhood_by_ring with self.ring from the checkpoint
            # YAML) then yields KNN_{self.ring, recursive_k} — matching the
            # recursive-KNN patch-generation neighborhood exactly.
            ring1_nbrs, mean_nn_dist, per_point_nn_dist = ring1_neighbors_gaussians(
                vertices=self.positions,
                n_neighbors=recursive_k,
                use_mahalanobis=use_mahalanobis,
                gaussian_scales=self.scales if use_mahalanobis else None,
                gaussian_rotations=self.rotations if use_mahalanobis else None,
                symmetrize=symmetrize,
                candidate_factor=candidate_factor,
            )
        elif adaptive_target_ring is not None and adaptive_target_neighbors is not None:
            ring1_nbrs, mean_nn_dist, per_point_nn_dist = adaptive_ring1_neighbors(
                vertices=self.positions,
                target_ring=adaptive_target_ring,
                target_ring_neighbors=adaptive_target_neighbors,
                n_neighbors_base=n_neighbors,
                k_boost=adaptive_k_boost,
                adaptive_max_mean_cut=adaptive_max_mean_cut,
                adaptive_max_steps=adaptive_max_steps,
                use_mahalanobis=use_mahalanobis,
                gaussian_scales=self.scales,
                gaussian_rotations=self.rotations,
            )
        else:
            ring1_nbrs, mean_nn_dist, per_point_nn_dist = ring1_neighbors_gaussians(
                vertices=self.positions,
                n_neighbors=n_neighbors,
                use_mahalanobis=use_mahalanobis,
                gaussian_scales=self.scales if use_mahalanobis else None,
                gaussian_rotations=self.rotations if use_mahalanobis else None,
            )

        self.ring1_neighbors = ring1_nbrs
        self.normalization_factor = float(mean_nn_dist)
        self.per_point_nn_distances = np.asarray(per_point_nn_dist, dtype=self._np_dtype)

        # --- Ring-k ---
        ring_nbrs: Dict[int, np.ndarray] = {}
        for i in range(self.num_points):
            ring_nbrs[i] = get_neighborhood_by_ring(i, self.ring, ring1_nbrs)
        self.ring_neighbors = ring_nbrs

    def _compute_mesh_neighborhoods(self) -> None:
        """Build ring neighborhoods from MESH TOPOLOGY (input_type='mesh').

        ring-1 = 1-ring (edge-adjacent) vertices; ring-k = k-hop BFS. The
        Stage-1 normalization scale (``normalization_factor`` /
        ``per_point_nn_distances``) is the per-vertex mean incident-edge length,
        matching the mesh patch-generation path.
        """
        # Same utils-namespace un-shadowing guard as _compute_neighborhoods:
        # DataSets/ and geodesic_propagation/ each ship a regular ``utils``
        # package (with __init__.py) that shadows the project-root ``utils``
        # namespace package, breaking ``from utils.general_utils import …``
        # inside data_generation_utils. Temporarily remove offending paths and
        # evict any stale ``utils`` entries from the module cache.
        import sys as _sys
        import os as _os

        _project_root = _os.path.dirname(
            _os.path.dirname(_os.path.abspath(__file__))
        )
        _paths_removed = []
        for _p in list(_sys.path):
            if _os.path.normpath(_p) == _os.path.normpath(_project_root):
                continue  # keep project root
            _candidate = _os.path.join(_p, 'utils', '__init__.py')
            if _os.path.isfile(_candidate):
                _sys.path.remove(_p)
                _paths_removed.append(_p)

        for _k in list(_sys.modules):
            if _k == 'utils' or _k.startswith('utils.'):
                _m = _sys.modules[_k]
                _mpath = list(getattr(_m, '__path__', []))
                _mfile = getattr(_m, '__file__', '') or ''
                _all_locs = _mpath + ([_mfile] if _mfile else [])
                if any(
                    not _os.path.normpath(loc).startswith(
                        _os.path.normpath(_project_root) + _os.sep
                    )
                    or _os.path.normpath(loc).startswith(
                        _os.path.normpath(_project_root) + _os.sep + 'DataSets'
                    )
                    or _os.path.normpath(loc).startswith(
                        _os.path.normpath(_project_root) + _os.sep + 'geodesic_propagation'
                    )
                    for loc in _all_locs
                    if loc
                ):
                    del _sys.modules[_k]
        try:
            from GenerateData.utils.data_generation_utils import (
                mesh_topology_ring1,
                get_neighborhood_by_ring,
                mean_edge_length_per_vertex,
            )
        finally:
            for _p in _paths_removed:
                if _p not in _sys.path:
                    _sys.path.append(_p)

        ring1 = mesh_topology_ring1(self.faces, self.num_points)
        self.ring1_neighbors = ring1

        # Opt-in geodesic neighbors: ring-R membership is the SAME BFS set, but
        # each neighbor carries its geodesic-from-center distance (local_geodesic
        # FMM). This must mirror the patch-generation path for train↔inference
        # consistency (sort/cull by geodesic + geodesic_center column).
        use_geo = bool(self.dataset.config.get('use_geodesic_neighbors', False))
        if use_geo:
            from GenerateData.utils.data_generation_utils import (
                compute_mesh_geodesic_neighbors,
            )
            margin = int(self.dataset.config.get('geodesic_margin', 2))
            gmethod = str(self.dataset.config.get('geodesic_method', 'fmm'))
            _t0 = time.perf_counter()
            rn, gc = compute_mesh_geodesic_neighbors(
                self.positions, self.faces, self.num_points,
                ring=self.ring, margin=margin, n_threads=self.geo_threads,
                method=gmethod)
            self.geo_center_seconds = time.perf_counter() - _t0
            print(f"    [geo_center] {gmethod} for {self.num_points:,} centers "
                  f"(threads={self.geo_threads}) [{self.geo_center_seconds:.2f}s]",
                  flush=True)
            self.ring_neighbors = rn
            self.geo_center = gc
        else:
            self.ring_neighbors = {
                i: get_neighborhood_by_ring(i, self.ring, ring1)
                for i in range(self.num_points)
            }
        ppd = mean_edge_length_per_vertex(self.positions, self.faces)
        self.per_point_nn_distances = np.asarray(ppd, dtype=self._np_dtype)
        self.normalization_factor = float(ppd.mean())

    def set_fmm_distances(self, fmm_distances: Optional[np.ndarray]) -> None:
        """Global FMM solution (N,) from the CURRENT propagation source(s).

        Needed only when the dataset attributes contain ``fmm`` (correction
        formulation u = u_FMM + h*u_C, plan_haber_h_embedding_correction_2026-12-01).
        Must be set before the propagation starts and replaced when the source changes.
        """
        if fmm_distances is None:
            self.fmm_distances = None
            return
        arr = np.asarray(fmm_distances, dtype=np.float64)
        if arr.shape != (self.num_points,):
            raise ValueError(f"fmm_distances must have shape ({self.num_points},), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("fmm_distances contains non-finite values")
        self.fmm_distances = arr

    def set_src_euclid_distances(self, source_positions: Optional[np.ndarray]) -> None:
        """Euclidean distance |x - x0| (N,) from every point to THE propagation source.

        Needed only when the dataset attributes contain ``src_euclid`` (additive
        factorization u = |x - x0| + u1, plan_experiment_run_E1_E3_2026-12-17).
        ``source_positions`` is the (3,) or (1, 3) position of the single source;
        the factorization has one x0, so several sources are rejected. Must be set
        before the propagation starts and replaced when the source changes.
        """
        if source_positions is None:
            self.src_euclid_distances = None
            return
        x0 = np.asarray(source_positions, dtype=np.float64).reshape(-1, 3)
        if x0.shape[0] != 1:
            raise ValueError("the 'src_euclid' attribute (additive factorization) supports "
                             f"exactly one source, got {x0.shape[0]}")
        e = np.linalg.norm(np.asarray(self.positions, dtype=np.float64) - x0[0], axis=1)
        if not np.isfinite(e).all():
            raise ValueError("src_euclid_distances contains non-finite values")
        self.src_euclid_distances = e

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def build_input(
        self,
        point_idx: int,
        all_neighbor_indices: np.ndarray,
        neighbor_distances: np.ndarray,
        ring1_neighbor_indices: Optional[np.ndarray] = None,
        visited_mask: Optional[np.ndarray] = None,
        visited_set: Optional[Set[int]] = None,
        estimated_distance: Optional[float] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict]]:
        """
        Build model input for a single Fast Marching step.

        Steps:

        1. Resolve which of ``all_neighbor_indices`` are already visited
           (via ``visited_mask`` or ``visited_set``).
        2. Construct a scratch ``geodesic_distances`` array of size N where
           visited neighbours carry their real distances and all others receive
           a large sentinel (``1e12``).  ``point_idx`` itself is assigned
           ``max(visited_dists) + 1.0`` so that ``create_train_example``
           classifies visited neighbours as "valid" and unvisited ones as
           "beyond".
        3. Call :func:`DataSets.utils.training_patches_helpers.create_train_example`
           to produce a raw flat example array with stage-1 normalization
           already applied.
        4. Call :meth:`DataSets.gaussian_dataset.GaussianPatchDataset.get_item_from_raw`
           for stage-2 normalization (attribute-specific + xyz/geodesic
           max-distance scaling).
        5. Return the normalized tensors plus a ``build_info`` dict containing
           the values needed for :meth:`denormalize_result`.

        Args:
            point_idx: Index of the point whose geodesic distance is to be
                predicted.
            all_neighbor_indices: Full ring-k stencil (ALL neighbours, both
                visited and unvisited).
            neighbor_distances: Geodesic distances for entries in
                ``all_neighbor_indices``.  Entries for unvisited neighbours
                are ignored; supply zeros or any placeholder.
            ring1_neighbor_indices: Ring-1 neighbour indices used for the
                r1_min_val dropout augmentation.  Falls back to
                ``all_neighbor_indices`` when ``None``.
            visited_mask: Boolean array of shape ``(N,)`` — ``True`` for
                finalized points.
            visited_set: Set of visited point indices (alternative to
                ``visited_mask``; slower for large point clouds).
            estimated_distance: Current estimated geodesic distance for
                ``point_idx``.  When provided, used as the ``p_u``
                threshold for the valid/beyond neighbour split — only
                visited neighbours with ``distance <= estimated_distance``
                are treated as "valid", matching the training regime.
                When ``None``, falls back to ``max(visited_dists) + 1``
                (all visited neighbours are valid).

        Returns:
            ``(neighborhood, point_features, valid_mask, build_info)`` or
            ``None`` if ``create_train_example`` rejects the patch (too many
            valid neighbours for this ring).

            ``build_info`` is a :class:`dict` with keys:

            * ``'min_input'`` – minimum visited geodesic before normalization
              (the actual value used inside ``normalize_neighborhood``, which
              may differ from ``min(visited_dists)`` after downsampling)
            * ``'current_normalization'`` – per-patch normalization factor
            * ``'max_dist'`` – ``max_dist`` from ``_normalize_patches``
            * ``'neighborhood'`` – same tensor as the first return value
            * ``'point_features'`` – same tensor as the second return value
        """
        from DataSets.utils.training_patches_helpers import create_train_example

        UNVISITED_SENTINEL = 1e12

        # ------ Resolve visited neighbours --------------------------------
        if visited_mask is not None:
            vis_local = visited_mask[all_neighbor_indices]
            visited_nbr_indices = all_neighbor_indices[vis_local]
            visited_dists = neighbor_distances[visited_nbr_indices]
        elif visited_set is not None:
            vis_local = np.array(
                [idx in visited_set for idx in all_neighbor_indices], dtype=bool
            )
            visited_nbr_indices = all_neighbor_indices[vis_local]
            visited_dists = neighbor_distances[visited_nbr_indices]
        else:
            # All neighbours treated as visited
            visited_nbr_indices = all_neighbor_indices
            visited_dists = neighbor_distances[all_neighbor_indices]

        # ------ Resolve inverse-ring-1 visited (BEFORE p_u computation) ----
        # When ``add_reverse_ring1_neighbors`` is enabled, the patch will
        # include inverse-ring-1 visited neighbours in addition to ring-k.
        # These dists must be folded into p_u_threshold so the fallback
        # (max(visited)+1) reflects ALL visited neighbours, not just ring-k.
        inv_visited_dists = np.array([], dtype=np.float64)
        inv_nbrs_all: np.ndarray = np.array([], dtype=np.intp)
        if (
            self._patch_config.add_reverse_ring1_neighbors
            and self.inverse_ring1_neighbors is not None
        ):
            inv_nbrs_all = self.inverse_ring1_neighbors.get(
                int(point_idx), np.array([], dtype=np.intp)
            )
            if visited_mask is not None and len(inv_nbrs_all) > 0:
                inv_nbrs_all = inv_nbrs_all[visited_mask[inv_nbrs_all]]
            elif visited_set is not None and len(inv_nbrs_all) > 0:
                inv_nbrs_all = np.array(
                    [i for i in inv_nbrs_all if int(i) in visited_set],
                    dtype=np.intp,
                )
            if len(inv_nbrs_all) > 0:
                inv_visited_dists = neighbor_distances[inv_nbrs_all].astype(np.float64)

        # Combined visited dists for p_u computation (ring-k + inv-ring-1).
        all_visited_dists = visited_dists
        if len(inv_visited_dists) > 0:
            all_visited_dists = np.concatenate([visited_dists, inv_visited_dists])

        # ------ Compute p_u_threshold for valid/beyond split ----------------
        # During training, p_u = gt_dist[target] so only neighbors closer
        # than the target are "valid".  Replicate this at inference by using
        # the caller-supplied estimated distance when available.
        if estimated_distance is not None and np.isfinite(estimated_distance):
            p_u_threshold = float(estimated_distance)
        elif len(all_visited_dists) > 0:
            p_u_threshold = float(np.max(all_visited_dists)) + 1.0
        else:
            p_u_threshold = 1.0

        # ------ Build scratch geodesic array --------------------------------
        geo_scratch = np.full(self.num_points, UNVISITED_SENTINEL, dtype=np.float64)
        if len(visited_nbr_indices) > 0:
            geo_scratch[visited_nbr_indices] = visited_dists.astype(np.float64)
        geo_scratch[point_idx] = p_u_threshold

        # ------ Neighbour dicts for create_train_example --------------------
        ring_nbrs_dict = {point_idx: all_neighbor_indices}
        r1_nbrs = (
            ring1_neighbor_indices
            if ring1_neighbor_indices is not None
            else all_neighbor_indices
        )
        ring1_nbrs_dict = {point_idx: r1_nbrs}

        # ------ Read config options from dataset ----------------------------
        # (now stored in self._patch_config during __init__)

        # ------ Inject inv-ring-1 visited distances into geo_scratch -------
        # The resolution step happened above; here we just write the values.
        inverse_ring1_nbrs_dict: Optional[Dict[int, np.ndarray]] = None
        if (
            self._patch_config.add_reverse_ring1_neighbors
            and self.inverse_ring1_neighbors is not None
        ):
            inverse_ring1_nbrs_dict = {point_idx: inv_nbrs_all}
            if len(inv_nbrs_all) > 0:
                geo_scratch[inv_nbrs_all] = inv_visited_dists

        # ------ Geodesic-from-center map (opt-in mesh track) ----------------
        # Re-align self.geo_center[point_idx] (which matches
        # self.ring_neighbors[point_idx]) to the caller-supplied
        # all_neighbor_indices order so create_train_example sees a consistent map.
        geo_center_nbrs = None
        if self.geo_center is not None and point_idx in self.geo_center:
            gmap = {int(n): float(g) for n, g in
                    zip(self.ring_neighbors[point_idx], self.geo_center[point_idx])}
            aligned = np.array([gmap.get(int(n), np.inf) for n in all_neighbor_indices],
                               dtype=np.float64)
            geo_center_nbrs = {point_idx: aligned}

        # ------ Stage 1: create raw example with offline normalization ------
        result = create_train_example(
            point_idx=point_idx,
            geodesic_distances=geo_scratch,
            ring_nbrs=ring_nbrs_dict,
            ring1_nbrs=ring1_nbrs_dict,
            gaussian_data=self._gaussian_data,
            patch_config=self._patch_config,
            inverse_ring1_nbrs=inverse_ring1_nbrs_dict,
            return_norm_info=True,
            geo_center_nbrs=geo_center_nbrs,
            fmm_distances=getattr(self, "fmm_distances", None),
            src_euclid_distances=getattr(self, "src_euclid_distances", None),
        )

        if result is None:
            return None

        raw_example, norm_info = result
        min_input = norm_info['min_input']
        current_normalization = norm_info['current_normalization']

        # ------ Stage 2: dataset normalisation pipeline ---------------------
        neighborhood, point_features, _target, valid_mask, norm_params = \
            self.dataset.get_item_from_raw(raw_example, return_norm_params=True)

        # Move to the configured device
        neighborhood = neighborhood.to(self.device)
        point_features = point_features.to(self.device)
        valid_mask = valid_mask.to(self.device)

        # NOTE: inference transforms are applied inside
        # dataset.get_item_from_raw() — no need to apply them again here.

        build_info = {
            'min_input': min_input,
            'current_normalization': current_normalization,
            'max_dist': norm_params['max_dist'],
            'neighborhood': neighborhood,
            'point_features': point_features,
        }

        return neighborhood, point_features, valid_mask, build_info

    def denormalize_result(
        self,
        raw_pred: float,
        build_info: Dict,
        clamp_min_input: bool = True,
    ) -> float:
        """
        Convert a raw model prediction back to an absolute geodesic distance.

        Applies the inverse of the full two-stage normalization pipeline in
        reverse order:

        1. **Undo stage 2** (:meth:`GaussianPatchDataset._denormalize_results`):
           multiply target and geodesic distances by ``build_info['max_dist']``.

        2. **Undo stage 1** (:func:`denormalize_neighborhood`):
           multiply by ``current_normalization / nn_mean`` then add
           ``min_input``, giving the absolute geodesic distance.

        Args:
            raw_pred: Scalar model output.
            build_info: Dict returned as the fourth element of
                :meth:`build_input`.

            clamp_min_input: Clamp the result to ``build_info['min_input']``
                (the smallest visited-neighbour distance — under FM causality
                every visited neighbour has u <= u(p)). Default True
                (unchanged). False = raw denormalized model output, used by
                the paper-faithful ``--no_floor`` mode (2026-09-18).

        Returns:
            Predicted absolute geodesic distance.  Clamped so it is never
            smaller than ``build_info['min_input']`` unless
            ``clamp_min_input=False``.
        """
        from DataSets.utils.training_patches_helpers import denormalize_neighborhood

        neighborhood = build_info['neighborhood']
        point_features = build_info['point_features']
        min_input = build_info['min_input']
        current_normalization = build_info['current_normalization']
        max_dist = build_info['max_dist']

        nbhd_cpu = neighborhood.cpu()
        pf_cpu = point_features.cpu()
        # Denormalize at DATA precision (D7e): torch.tensor(float) would default
        # to float32 and round a float64 pipeline's prediction BEFORE the
        # max_dist multiply; anchor the dtype to the (data-dtype) neighborhood.
        target_tensor = torch.tensor(float(raw_pred), dtype=nbhd_cpu.dtype)

        # Step 1: undo _normalize_patches (undo max_dist scaling)
        nbhd_dn, pf_dn, target_dn = self.dataset._denormalize_results(
            nbhd_cpu, pf_cpu, target_tensor, {'max_dist': max_dist}
        )

        # Step 2: undo normalize_neighborhood (undo shift + per-patch scale)
        _, _, result, _ = denormalize_neighborhood(
            neighborhood=nbhd_dn.numpy(),
            point_features=pf_dn.numpy(),
            target=float(target_dn),
            r1_min_val=None,
            min_input=min_input,
            current_normalization=current_normalization,
            nn_mean=self.nn_mean,
            attributes=self.attributes,
            mask_constant=self.mask_constant,
            sh_features=self.sh_features,
        )

        if not clamp_min_input:
            return float(result)
        return max(float(result), min_input)

    def get_neighbor_feature_dim(self) -> int:
        """Return the size of a single neighbour feature vector (entry_size)."""
        return self.dataset.features_entry_size

    def get_point_feature_dim(self) -> int:
        """Return the length of the point feature vector."""
        return len(self.dataset.point_indices)
