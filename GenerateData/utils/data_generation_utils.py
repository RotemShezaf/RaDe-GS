"""
Utility functions for computing neighborhood rings on point clouds and meshes.

Supports both regular Euclidean distance and Mahalanobis distance for Gaussians.

Two-Stage Symmetric Mahalanobis
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Mahalanobis neighbor selection (:func:`_compute_knn_mahalanobis`) uses a
**two-stage** rule instead of the old O(N²) full distance matrix:

1. **Euclidean candidate selection** — a single Euclidean kNN selects a large
   candidate pool (``candidate_factor * n_neighbors`` neighbors per point).
2. **Symmetric-Mahalanobis re-ranking** — within each point's candidates the
   *symmetric* Mahalanobis distance is computed and the best ``n_neighbors``
   kept::

       d_sym(A, B) = ½ · ( d_M(μ_B | μ_A, Σ_A) + d_M(μ_A | μ_B, Σ_B) )

The Stage-1 normalization stat returned for spatial scaling is the **Euclidean**
nearest-neighbor distance (dimensionally consistent with XYZ). The
query→surface mapper :func:`map_points_to_surface` uses the same
candidate→re-rank idea, but with a single-sided (non-symmetric) Mahalanobis
distance since only one side carries a covariance.

Adaptive KNN
~~~~~~~~~~~~
The :func:`adaptive_ring1_neighbors` function performs a **per-point binary
search** over each point's ring-1 *k* value (in the range
``[n_neighbors_base, k_boost]``).  A single kNN query with ``k_boost`` is
computed once; then at each binary-search step the **true** ring-
``target_ring`` counts are computed from the actual heterogeneous per-point
*k* values via :func:`_ring_counts_from_mid` (GPU sparse matmul with
``torch.sparse`` on CUDA when available, ``scipy.sparse`` on CPU otherwise).

The search terminates when **any** of three criteria is met:

* The mean cut across all points is ≤ ``adaptive_max_mean_cut``.
* The number of binary-search steps reaches ``adaptive_max_steps``.
* The per-point *mid* values have converged (no change from previous step).

Recursive KNN (KNNᵢ,ₖ)
~~~~~~~~~~~~~~~~~~~~~~~
An opt-in neighborhood option (``use_recursive_knn=True`` on
:func:`get_all_points_nbrs_all_rings` / :func:`get_all_points_nbrs_single_ring`)
reproducing the local-support definition from Huberman, Bracha & Kimmel,
*"Deep Accurate Solver for the Geodesic Problem"* (arXiv:2602.22275v1, §5.3
Eq 15)::

    KNN_{1,k}(p)   = KNN_k(p)
    KNN_{i+1,k}(p) = KNN_{i,k}(p) ∪ ( ∪_{p_j ∈ KNN_{i,k}(p)} KNN_{1,k}(p_j) )

The idea is to use a **fixed small k** (the paper uses k=6, e.g. KNN₃,₆ for the
3-ring solver support) and grow the neighborhood by **recursion depth i**. A
small-k recursion follows the intrinsic surface ring far better than a single
large KNN₁,ₖ, which grabs Euclidean shortcuts across the surface.

Implementation is **thin reuse**: ring-1 is computed with ``recursive_k`` instead
of ``n_neighbors`` (Euclidean OR the two-stage symmetric Mahalanobis rule above),
and the *existing* :func:`get_neighborhood_by_ring` recursion produces ring-i —
which equals KNNᵢ,ₖ exactly (its accumulated union over ring-1 sets is Eq 15).
``use_recursive_knn`` takes precedence over the adaptive binary search; it is
strictly opt-in (default off ⇒ unchanged behavior).
"""

import os
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from typing import Dict, List, Optional, Tuple, Union
import torch

# Try knn_cuda first
KNN_CUDA_AVAILABLE = False
SIMPLE_KNN_AVAILABLE = False

try:
    from knn_cuda import KNN
    KNN_CUDA_AVAILABLE = True
except (ImportError, ValueError, RuntimeError, Exception) as e:
    KNN_CUDA_AVAILABLE = False
    # Try simple-knn as fallback
    try:
        from simple_knn._C import SimpleKNN
        SIMPLE_KNN_AVAILABLE = True
        print("Using simple-knn from submodules (knn_cuda not available)")
    except (ImportError, Exception) as e2:
        SIMPLE_KNN_AVAILABLE = False
        print(f"Warning: Neither knn_cuda nor simple-knn available, falling back to CPU implementation")

from utils.general_utils import  strip_symmetric, build_scaling_rotation


def _compute_knn_euclidean(
    vertices: torch.Tensor,
    n_neighbors: int,
    query_points: Optional[torch.Tensor] = None,
    exclude_self: bool = True,
    return_dict: bool = False,
    return_stats: bool = False
) -> Union[Tuple[np.ndarray, np.ndarray], 
           Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray]],
           Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray], float, np.ndarray]]:
    """
    Compute K-nearest neighbors using Euclidean distance with multiple backend support.
    
    Args:
        vertices: (N, 3) reference points tensor
        n_neighbors: Number of neighbors to find
        query_points: (M, 3) query points tensor. If None, uses vertices as query (self-query)
        exclude_self: If True and query_points is None, excludes self from neighbors
        return_dict: If True, also returns neighbor_dict
        return_stats: If True, also returns mean_nn_dist and per_point_nn_dist (implies return_dict)
    
    Returns:
        Base: (indices, distances) where indices is (M, k) and distances is (M, k)
        If return_dict: adds neighbor_dict mapping point index to neighbor indices
        If return_stats: adds mean_nn_dist (float) and per_point_nn_dist (M,) array
    """
    device = vertices.device
    is_self_query = query_points is None
    
    if is_self_query:
        query_points = vertices
        num_points = len(vertices)
        k_total = n_neighbors + 1 if exclude_self else n_neighbors
    else:
        num_points = len(query_points)
        k_total = n_neighbors
    
    # Try knn_cuda first.
    # knn_cuda allocates a ref_nb × query_nb float+int buffer on the GPU.
    # For large N (>~46K) this exceeds VRAM → cudaMalloc returns NULL →
    # kernel touches NULL → "illegal memory access".  Fix: batch over queries
    # so each call only allocates BATCH × N entries.
    # Use sentinel None; each block sets indices_np/dist_np on success.
    indices_np = None
    dist_np = None
    nn_dist_col = 0

    # --- knn_cuda (batched to avoid illegal memory access on large shapes) ---
    # Each call allocates BATCH × N × 8 bytes (float dist + int idx) on the GPU.
    # For N≈150K this needs BATCH×N×8 < free VRAM (~12GB), so BATCH≲10000.
    # Empirically, BATCH=20000 with N=148K silently corrupts the CUDA context
    # (returns garbage indices and breaks subsequent .to(cuda) calls), so we
    # cap conservatively. Override with KNN_CUDA_BATCH env var if needed.
    KNN_CUDA_BATCH = int(os.environ.get('KNN_CUDA_BATCH', '2048'))
    if KNN_CUDA_AVAILABLE and device.type == 'cuda':
        # Pre-copy to CPU/numpy before any CUDA op: if knn_cuda corrupts the
        # CUDA context, .cpu() will also throw, making recovery impossible.
        _verts_np_bak = vertices.cpu().numpy()
        _query_np_bak = query_points.cpu().numpy()
        try:
            ref = vertices.unsqueeze(0).contiguous()  # [1 x N x 3]
            knn_fn = KNN(k=k_total, transpose_mode=True)
            dist_parts, idx_parts = [], []
            for start in range(0, num_points, KNN_CUDA_BATCH):
                end = min(start + KNN_CUDA_BATCH, num_points)
                q_batch = query_points[start:end].unsqueeze(0).contiguous()
                d_b, i_b = knn_fn(ref, q_batch)
                dist_parts.append(d_b)
                idx_parts.append(i_b)
            dist = torch.cat(dist_parts, dim=1).squeeze(0)
            indices = torch.cat(idx_parts, dim=1).squeeze(0)
            if is_self_query and exclude_self:
                indices_np = indices[:, 1:].cpu().numpy()
                dist_np = dist[:, 1:].cpu().numpy()
            else:
                indices_np = indices.cpu().numpy()
                dist_np = dist.cpu().numpy()
            _verts_np_bak = None  # free on success path
            _query_np_bak = None
        except RuntimeError:
            # knn_cuda can corrupt the CUDA context; use the pre-saved numpy
            # arrays and run sklearn on CPU instead.
            indices_np = None
            vertices = torch.from_numpy(_verts_np_bak)
            query_points = torch.from_numpy(_query_np_bak)
            _verts_np_bak = None
            _query_np_bak = None
            device = torch.device('cpu')

    # --- simple-knn fallback ---
    if indices_np is None and SIMPLE_KNN_AVAILABLE and device.type == 'cuda' and is_self_query:
        try:
            knn_simple = SimpleKNN(k_total)
            knn_simple.build(vertices.contiguous())
            indices_tensor = knn_simple.query(vertices.contiguous())
            if exclude_self:
                indices_np = indices_tensor[:, 1:].cpu().numpy()
            else:
                indices_np = indices_tensor.cpu().numpy()
            dist_list = []
            for i in range(num_points):
                dists = torch.norm(vertices[i] - vertices[indices_np[i]], dim=1)
                dist_list.append(dists.cpu().numpy())
            dist_np = np.stack(dist_list)
        except Exception:
            indices_np = None  # fall through to torch.cdist

    # --- torch.cdist fallback (CUDA, no knn_cuda / simple-knn) ---
    if indices_np is None and device.type == 'cuda':
        dist_matrix = torch.cdist(query_points, vertices, p=2.0)
        dist_tensor, indices_tensor = torch.topk(dist_matrix, k=k_total, largest=False, dim=1)
        if is_self_query and exclude_self:
            indices_np = indices_tensor[:, 1:].cpu().numpy()
            dist_np = dist_tensor[:, 1:].cpu().numpy()
        else:
            indices_np = indices_tensor.cpu().numpy()
            dist_np = dist_tensor.cpu().numpy()

    # --- CPU fallback with sklearn ---
    if indices_np is None:
        vertices_np = vertices.cpu().numpy()
        query_np = query_points.cpu().numpy()
        nbrs = NearestNeighbors(n_neighbors=k_total, algorithm='ball_tree').fit(vertices_np)
        dist_np, indices_np = nbrs.kneighbors(query_np)
        if is_self_query and exclude_self:
            indices_np = indices_np[:, 1:]
            dist_np = dist_np[:, 1:]
        nn_dist_col = 0
    
    # Build optional outputs
    if not return_dict and not return_stats:
        return indices_np, dist_np
    
    neighbor_dict = {i: indices_np[i] for i in range(num_points)}
    
    if not return_stats:
        return indices_np, dist_np, neighbor_dict
    
    per_point_nn_dist = dist_np[:, nn_dist_col]
    mean_nn_dist = float(per_point_nn_dist.mean())
    
    return indices_np, dist_np, neighbor_dict, mean_nn_dist, per_point_nn_dist


def _compute_knn_mahalanobis(
    vertices: torch.Tensor,
    scales: torch.Tensor,
    rotations: torch.Tensor,
    n_neighbors: int,
    return_dict: bool = False,
    return_stats: bool = False,
    batch_size: Optional[int] = 1024,
    candidate_factor: int = 8,
) -> Union[Tuple[np.ndarray, np.ndarray],
           Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray]],
           Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray], float, np.ndarray]]:
    """
    Compute K-nearest neighbors using a **two-stage symmetric Mahalanobis** rule.

    Stage 1 — Euclidean candidate selection
        A single Euclidean kNN query selects a large candidate pool of
        ``C = candidate_factor * n_neighbors`` neighbors per point (reusing
        :func:`_compute_knn_euclidean`'s multi-backend path). This avoids the
        old O(N²) full Mahalanobis distance matrix.

    Stage 2 — Symmetric-Mahalanobis re-ranking
        Among each point's candidates only, the **symmetric** Mahalanobis
        distance between Gaussians A and B is computed and the best
        ``n_neighbors`` are kept::

            d_sym(A, B) = ½ · ( d_M(μ_B | μ_A, Σ_A) + d_M(μ_A | μ_B, Σ_B) )

        where ``d_M(μ_B | μ_A, Σ_A) = sqrt( (μ_B−μ_A)ᵀ Σ_A⁻¹ (μ_B−μ_A) )``.
        The quadratic form is invariant to the sign of the difference vector, so
        a single ``diff = μ_B − μ_A`` serves both terms.

    If covariance inversion fails (singular Σ) the function falls back to the
    Euclidean candidate ordering (Stage 1 result), matching the previous
    Euclidean-fallback behavior.

    Args:
        vertices: (N, 3) tensor of Gaussian center positions
        scales: (N, 3) tensor of Gaussian scales
        rotations: (N, 4) tensor of Gaussian rotations as quaternions
        n_neighbors: Number of neighbors to find
        return_dict: If True, also returns neighbor_dict
        return_stats: If True, also returns mean_nn_dist and per_point_nn_dist (implies return_dict)
        batch_size: If provided, process the re-rank in row batches to reduce
                   memory usage. If None, processes all at once.
        candidate_factor: Euclidean candidate-pool multiplier; the pool size is
                   ``candidate_factor * n_neighbors`` (clamped to N-1).

    Returns:
        Base: (indices, distances) where indices is (N, k) and distances is
        (N, k) of **symmetric-Mahalanobis** distances (sorted ascending).
        If return_dict: adds neighbor_dict mapping point index to neighbor indices
        If return_stats: adds mean_nn_dist (float) and per_point_nn_dist (N,)
        array. NOTE: the stat is the **Euclidean** nearest-neighbor distance
        (dimensionally correct for Stage-1 spatial normalization), not the
        Mahalanobis one.
    """
    num_points = len(vertices)
    device = vertices.device

    # ── Stage 1: Euclidean candidate selection ──────────────────────────
    n_cand = max(n_neighbors, min(candidate_factor * n_neighbors, num_points - 1))
    cand_idx_np, cand_eucl_np = _compute_knn_euclidean(
        vertices, n_neighbors=n_cand, query_points=None, exclude_self=True
    )
    cand_idx = torch.as_tensor(cand_idx_np, dtype=torch.long, device=device)  # (N, C)

    # Euclidean nearest-neighbor distance — the Stage-1 normalization scale.
    per_point_nn_dist = cand_eucl_np[:, 0].astype(np.float64)  # (N,)

    # Build covariance matrices for each Gaussian and invert.
    L = build_scaling_rotation(scales, rotations)
    actual_covariance = L @ L.transpose(1, 2)  # (N, 3, 3)
    try:
        cov_inv_batch = torch.linalg.inv(actual_covariance)  # (N, 3, 3)
        use_mahalanobis = True
    except Exception:
        use_mahalanobis = False

    if use_mahalanobis:
        # ── Stage 2: symmetric-Mahalanobis re-ranking over candidates ───
        if batch_size is None or batch_size >= num_points:
            batch_size = num_points

        d_sym_parts = []
        for start_idx in range(0, num_points, batch_size):
            end_idx = min(start_idx + batch_size, num_points)
            b_idx = cand_idx[start_idx:end_idx]                   # (B, C)
            # diff[b, c] = μ_cand − μ_self
            diff = vertices[b_idx] - vertices[start_idx:end_idx].unsqueeze(1)  # (B, C, 3)
            cov_self = cov_inv_batch[start_idx:end_idx]           # (B, 3, 3)
            cov_cand = cov_inv_batch[b_idx]                       # (B, C, 3, 3)

            # q_self = diffᵀ Σ_self⁻¹ diff
            tmp_self = torch.einsum('bck,bkl->bcl', diff, cov_self)   # (B, C, 3)
            q_self = torch.sum(tmp_self * diff, dim=2)               # (B, C)
            # q_cand = diffᵀ Σ_cand⁻¹ diff   (sign of diff irrelevant)
            tmp_cand = torch.einsum('bck,bckl->bcl', diff, cov_cand)  # (B, C, 3)
            q_cand = torch.sum(tmp_cand * diff, dim=2)              # (B, C)

            d_sym = 0.5 * (torch.sqrt(torch.clamp(q_self, min=0)) +
                           torch.sqrt(torch.clamp(q_cand, min=0)))  # (B, C)
            d_sym_parts.append(d_sym)

        d_sym_all = torch.cat(d_sym_parts, dim=0)  # (N, C)

        k_sel = min(n_neighbors, d_sym_all.shape[1])
        top_val, top_col = torch.topk(d_sym_all, k_sel, largest=False, dim=1)  # (N, k)
        row = torch.arange(num_points, device=device).unsqueeze(1)
        sel_idx = cand_idx[row, top_col]  # (N, k) global neighbor indices

        indices_np = sel_idx.cpu().numpy()
        dist_np = top_val.cpu().numpy()
    else:
        # Euclidean fallback: candidates are already sorted by Euclidean dist.
        k_sel = min(n_neighbors, cand_idx_np.shape[1])
        indices_np = cand_idx_np[:, :k_sel]
        dist_np = cand_eucl_np[:, :k_sel]

    if not return_dict and not return_stats:
        return indices_np, dist_np

    neighbor_dict = {i: indices_np[i] for i in range(num_points)}

    if not return_stats:
        return indices_np, dist_np, neighbor_dict

    mean_nn_dist = float(per_point_nn_dist.mean())
    return indices_np, dist_np, neighbor_dict, mean_nn_dist, per_point_nn_dist


def mahalanobis_distance(points, center, cov_inv):
    """Compute Mahalanobis distance from points to a center.
    
    Args:
        points: (M, 3) array of points
        center: (3,) center point
        cov_inv: (3, 3) inverse covariance matrix
    
    Returns:
        (M,) distances
    """
    diff = points - center
    distances = np.sqrt(np.sum(diff @ cov_inv * diff, axis=1))
    return distances


def _symmetrize_ring1(ring1_nbrs: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
    """Add reverse edges so the ring-1 graph is undirected.

    For every directed edge u→v, guarantees v→u also exists.  All original
    edges are preserved and no self-loops or duplicate entries are introduced.

    Args:
        ring1_nbrs: Dict mapping each point index to its ring-1 neighbour array.

    Returns:
        New dict with the same keys; neighbor arrays may be longer where
        reverse edges were missing.
    """
    # Build per-point sets for O(1) membership tests
    nbr_sets: Dict[int, set] = {i: set(nbrs.tolist()) for i, nbrs in ring1_nbrs.items()}
    # Collect reverse edges
    for u, nbrs in ring1_nbrs.items():
        for v in nbrs.tolist():
            nbr_sets[v].discard(v)   # ensure no self-loop
            nbr_sets[v].add(u)
    # Remove self-loops introduced by the loop above (safety)
    for i in nbr_sets:
        nbr_sets[i].discard(i)
    return {i: np.array(sorted(s), dtype=np.int32) for i, s in nbr_sets.items()}


def ring1_neighbors_gaussians(
    vertices: Union[np.ndarray, torch.Tensor],
    n_neighbors: int = 16,
    use_mahalanobis: bool = True,
    gaussian_scales: Optional[Union[np.ndarray, torch.Tensor]] = None,
    gaussian_rotations: Optional[Union[np.ndarray, torch.Tensor]] = None,
    symmetrize: bool = False,
    candidate_factor: int = 8,
) -> Tuple[Dict[int, np.ndarray], float, np.ndarray]:
    """
    Find ring-1 (immediate) neighbors for each point in a point cloud.

    Args:
        vertices: (N, 3) array of vertex positions
        n_neighbors: Number of neighbors to find for each point
        use_mahalanobis: If True, use the two-stage symmetric Mahalanobis rule
            (Euclidean candidate selection + symmetric-Mahalanobis re-rank)
        gaussian_scales: (N, 3) array of Gaussian scales (required if use_mahalanobis=True)
        gaussian_rotations: (N, 4) array of Gaussian rotations as quaternions (required if use_mahalanobis=True)
        symmetrize: If True, add reverse edges so the graph is undirected: for every
            edge u→v a reverse edge v→u is guaranteed.  Stats (mean_nn_dist,
            per_point_nn_dist) are computed before symmetrization.
        candidate_factor: Euclidean candidate-pool multiplier for the Mahalanobis
            re-rank (pool size = candidate_factor * n_neighbors). Ignored when
            use_mahalanobis=False.
    
    Returns:
        Tuple of (neighbor_dict, mean_nearest_distance, per_point_nearest_distances) where:
            neighbor_dict: Dictionary mapping vertex index to array of neighbor indices (excluding self)
            mean_nearest_distance: Mean distance to nearest neighbor across all points
            per_point_nearest_distances: (N,) array of distances to nearest neighbor for each point
    """
    # Convert to torch if needed

    if isinstance(vertices, np.ndarray):
        vertices = torch.from_numpy(vertices).float()
    if gaussian_scales is not None and isinstance(gaussian_scales, np.ndarray):
        gaussian_scales = torch.from_numpy(gaussian_scales).float()
    if gaussian_rotations is not None and isinstance(gaussian_rotations, np.ndarray):
        gaussian_rotations = torch.from_numpy(gaussian_rotations).float()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vertices = vertices.to(device)
    
    num_v = vertices.shape[0]
    
    if use_mahalanobis:
        if gaussian_scales is None or gaussian_rotations is None:
            raise ValueError("gaussian_scales and gaussian_rotations must be provided when use_mahalanobis=True")
        
        # Compute Mahalanobis distance-based neighbors
        _, _, ring1_nbrs, mean_nn_dist, per_point_nn_dist = _compute_knn_mahalanobis(
            vertices, gaussian_scales.to(device), gaussian_rotations.to(device),
            n_neighbors, return_stats=True, candidate_factor=candidate_factor
        )
    else:
        # Use unified KNN function with multiple backend support
        _, _, ring1_nbrs, mean_nn_dist, per_point_nn_dist = _compute_knn_euclidean(
            vertices, n_neighbors, query_points=None, exclude_self=True, return_stats=True
        )

    if symmetrize:
        ring1_nbrs = _symmetrize_ring1(ring1_nbrs)

    return ring1_nbrs, mean_nn_dist, per_point_nn_dist


def _build_covariance_matrices(
    scales: np.ndarray,
    rotations: np.ndarray,
    scaling_modifier = 1.0,
) -> np.ndarray:
    """
    Build covariance matrices from Gaussian scales and rotations.
    
    Covariance matrix: Σ = R * S * S^T * R^T
    where R is rotation matrix from quaternion and S is diagonal scale matrix.
    
    Args:
        scales: (N, 3) array of scales
        rotations: (N, 4) array of quaternions [w, x, y, z]
        scaling_modifier: Scalar to multiply scales by
    
    Returns:
        (N, 6) array of symmetric covariance matrices in packed format
        [C00, C01, C02, C11, C12, C22] for each matrix
    """
    L = build_scaling_rotation(torch.tensor(scaling_modifier * scales), torch.tensor(rotations))
    actual_covariance = L @ L.transpose(1, 2)
    symm = strip_symmetric(actual_covariance)
    return symm.cpu().numpy()
    
    





def get_neighborhood_by_ring(
    point: int,
    ring: int,
    ring1_nbrs: Dict[int, np.ndarray]
) -> np.ndarray:
    """
    Get all neighbors within a specified ring distance from a point.
    
    Ring k neighbors are all points reachable by k or fewer edge hops.
    Supports up to ring 4.
    
    Args:
        point: Index of the center point
        ring: Ring distance (1-4)
        ring1_nbrs: Dictionary mapping each point to its ring-1 neighbors
    
    Returns:
        Array of neighbor indices within the specified ring distance
    """
    nbrs = set(ring1_nbrs[point])
    
    if ring >= 2:
        second_nbrs = set()
        for nbr in nbrs:
            second_nbrs = second_nbrs.union(set(ring1_nbrs[nbr]))
        second_nbrs.discard(point)
        nbrs = nbrs.union(second_nbrs)
    
    if ring >= 3:
        third_nbrs = set()
        for nbr in second_nbrs:
            third_nbrs = third_nbrs.union(set(ring1_nbrs[nbr]))
        third_nbrs.discard(point)
        nbrs = nbrs.union(third_nbrs)
    
    if ring == 4:
        fourth_nbrs = set()
        for nbr in third_nbrs:
            fourth_nbrs = fourth_nbrs.union(set(ring1_nbrs[nbr]))
        fourth_nbrs.discard(point)
        nbrs = nbrs.union(fourth_nbrs)

    # dtype=int64 so an EMPTY neighborhood (isolated/degree-0 vertex) stays an
    # integer index array. `np.array(list(set()))` would default to float64 and
    # break `positions[nbrs]` downstream ("arrays used as indices must be integer").
    return np.array(list(nbrs), dtype=np.int64)


def ring_counts_sparse(
    ring1_nbrs: Dict[int, np.ndarray],
    N: int,
    target_ring: int,
) -> np.ndarray:
    """Count ring-``target_ring`` neighbours for every point via sparse matrix ops.

    Builds a CSR adjacency matrix from *ring1_nbrs* and computes reachability
    via sparse matrix powers — same counts as calling
    :func:`get_neighborhood_by_ring` per point but without a Python per-point
    loop.

    Args:
        ring1_nbrs: Mapping from point index to ring-1 neighbour indices.
        N: Total number of points.
        target_ring: Ring level (e.g. 3).

    Returns:
        (N,) int32 array of ring-``target_ring`` neighbour counts.
    """
    lengths = np.array([len(ring1_nbrs[i]) for i in range(N)], dtype=np.int64)
    indptr = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(lengths, out=indptr[1:])
    indices = np.concatenate([ring1_nbrs[i] for i in range(N)]).astype(np.int32)
    A = csr_matrix(
        (np.ones(len(indices), dtype=np.float32), indices, indptr),
        shape=(N, N),
    )

    reach = A.copy()
    power = A.copy()
    for r in range(2, target_ring + 1):
        power = power @ A
        reach = reach + power
    reach.setdiag(0)
    reach.eliminate_zeros()
    return np.diff(reach.indptr).astype(np.int32)


def _ring_counts_from_mid(
    boost_array: np.ndarray,
    mid: np.ndarray,
    N: int,
    target_ring: int,
) -> np.ndarray:
    """Compute TRUE ring-``target_ring`` counts from heterogeneous per-point k.

    Builds a sparse adjacency matrix where point *i* is connected to
    ``boost_array[i, :mid[i]]`` neighbours, then computes reachability
    via sparse matrix powers.

    Uses GPU sparse matmul (``torch.sparse`` on CUDA) when available,
    falls back to ``scipy.sparse`` on CPU otherwise.

    Args:
        boost_array: ``(N, k_boost)`` int32 array of precomputed kNN indices.
        mid: ``(N,)`` int32 array of per-point ring-1 sizes.
        N: Number of points.
        target_ring: Ring level (e.g. 3).

    Returns:
        ``(N,)`` int32 array of ring-``target_ring`` neighbour counts.
    """
    max_k = int(mid.max())
    # Vectorised construction: column j valid for point i iff j < mid[i]
    col_range = np.arange(max_k, dtype=np.int32)
    mask = col_range[np.newaxis, :] < mid[:, np.newaxis]  # (N, max_k)
    rows = np.repeat(np.arange(N, dtype=np.int32), mid)
    cols = boost_array[:, :max_k][mask].astype(np.int32)

    if torch.cuda.is_available():
        device = torch.device('cuda')
        rows_t = torch.from_numpy(rows).to(device, dtype=torch.long)
        cols_t = torch.from_numpy(cols).to(device, dtype=torch.long)
        idx = torch.stack([rows_t, cols_t])
        vals = torch.ones(len(rows), device=device, dtype=torch.float32)
        A = torch.sparse_coo_tensor(idx, vals, (N, N)).coalesce()

        power = A
        acc_idx = [A.indices()]
        for r in range(2, target_ring + 1):
            power = torch.sparse.mm(power, A).coalesce()
            acc_idx.append(power.indices())

        all_idx = torch.cat(acc_idx, dim=1)
        all_val = torch.ones(all_idx.shape[1], device=device, dtype=torch.float32)
        reach = torch.sparse_coo_tensor(all_idx, all_val, (N, N)).coalesce()

        ri = reach.indices()
        diag_mask = ri[0] != ri[1]
        counts = torch.bincount(
            ri[0][diag_mask], minlength=N
        ).cpu().numpy().astype(np.int32)

        del rows_t, cols_t, idx, vals, A, power, reach
        torch.cuda.empty_cache()
        return counts
    else:
        A = csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(N, N),
        )
        reach = A.copy()
        power = A.copy()
        for r in range(2, target_ring + 1):
            power = power @ A
            reach = reach + power
        reach.setdiag(0)
        reach.eliminate_zeros()
        return np.diff(reach.indptr).astype(np.int32)


def adaptive_ring1_neighbors(
    vertices: Union[np.ndarray, torch.Tensor],
    target_ring: int,
    target_ring_neighbors: int,
    n_neighbors_base: int = 10,
    k_boost: int = 20,
    adaptive_max_mean_cut: float = 2.0,
    adaptive_max_steps: int = 5,
    use_mahalanobis: bool = False,
    gaussian_scales: Optional[Union[np.ndarray, torch.Tensor]] = None,
    gaussian_rotations: Optional[Union[np.ndarray, torch.Tensor]] = None,
    symmetrize: bool = False,
    candidate_factor: int = 8,
) -> Tuple[Dict[int, np.ndarray], float, np.ndarray]:
    """
    Build per-point adaptive ring-1 neighbors via binary search so that each
    point's ring-``target_ring`` neighbourhood size stays close to
    ``target_ring_neighbors``.

    **Algorithm — true-count binary search**

    1. Compute kNN with ``k_boost`` once → ``(N, k_boost)`` neighbour array.
    2. Binary search: each point *i* has its own ``[lo_i, hi_i]`` interval.
       At every step ``mid_i = (lo_i + hi_i) // 2`` is computed and the
       **true** ring-``target_ring`` count is computed from the actual
       heterogeneous per-point *mid* values via
       :func:`_ring_counts_from_mid` (GPU sparse matmul when CUDA is
       available, scipy sparse on CPU).
    3. If the count exceeds ``target_ring_neighbors``, ``hi_i`` is lowered;
       otherwise ``lo_i`` is raised.
    4. Stops when mean cut ≤ ``adaptive_max_mean_cut``, after
       ``adaptive_max_steps`` iterations, or when *mid* converges.

    Args:
        vertices: (N, 3) point positions.
        target_ring: Ring level to optimise (e.g. 3).
        target_ring_neighbors: Desired maximum ring-``target_ring`` cap
            (e.g. 128).
        n_neighbors_base: Lower bound of the per-point binary search.
        k_boost: Upper bound (and kNN *k* used to precompute all candidates).
        adaptive_max_mean_cut: Stop when the average cut is at most this.
        adaptive_max_steps: Maximum binary-search iterations.
        use_mahalanobis: Whether to use Mahalanobis distance for kNN.
        gaussian_scales: (N, 3) — required if ``use_mahalanobis``.
        gaussian_rotations: (N, 4) — required if ``use_mahalanobis``.
        symmetrize: If True, add reverse edges to the final ring-1 graph so
            that it is undirected.  Applied after the binary search converges.

    Returns:
        Same triple as :func:`ring1_neighbors_gaussians`:
        ``(ring1_nbrs, mean_nn_dist, per_point_nn_dist)``
    """
    if k_boost <= n_neighbors_base:
        return ring1_neighbors_gaussians(
            vertices, n_neighbors=n_neighbors_base,
            use_mahalanobis=use_mahalanobis,
            gaussian_scales=gaussian_scales,
            gaussian_rotations=gaussian_rotations,
            symmetrize=symmetrize,
            candidate_factor=candidate_factor,
        )

    N = len(vertices) if isinstance(vertices, np.ndarray) else vertices.shape[0]

    # ── Precompute full k_boost kNN once ─────────────────────────
    ring1_boost, mean_nn_dist, per_point_nn_dist = ring1_neighbors_gaussians(
        vertices, n_neighbors=k_boost,
        use_mahalanobis=use_mahalanobis,
        gaussian_scales=gaussian_scales,
        gaussian_rotations=gaussian_rotations,
        candidate_factor=candidate_factor,
    )

    # Convert dict → 2-D array for vectorised truncation
    boost_array = np.array([ring1_boost[i] for i in range(N)], dtype=np.int32)

    # ── Per-point binary search with true heterogeneous counts ───
    lo = np.full(N, n_neighbors_base, dtype=np.int32)
    hi = np.full(N, k_boost, dtype=np.int32)
    mid = np.full(N, k_boost, dtype=np.int32)

    for step in range(adaptive_max_steps):
        #prev_mid = mid.copy()
        #mid = np.clip((lo + hi) // 2, n_neighbors_base, k_boost)

        # Early exit when mid has converged
       # if np.array_equal(mid, prev_mid):
        #    break

        # TRUE ring counts from heterogeneous per-point k
        counts = _ring_counts_from_mid(boost_array, mid, N, target_ring)

        cuts = np.maximum(counts - target_ring_neighbors, 0)
        mean_cut = float(cuts.sum()) / N
        over = counts > target_ring_neighbors
        mid[over] = np.clip(mid[over] - 1, n_neighbors_base, k_boost)
        #hi[over] = hi[over] - 1
        #lo[~over] = mid[~over] + 1

        if mean_cut <= adaptive_max_mean_cut:
            break

    # Build final ring-1 dict from converged mid values
    ring1_final = {i: boost_array[i, :mid[i]] for i in range(N)}

    if symmetrize:
        ring1_final = _symmetrize_ring1(ring1_final)

    return ring1_final, mean_nn_dist, per_point_nn_dist


def get_all_points_nbrs_all_rings(
    vertices: np.ndarray,
    use_mahalanobis: bool = False,
    gaussian_scales: Optional[np.ndarray] = None,
    gaussian_rotations: Optional[np.ndarray] = None,
    n_neighbors_ring1: int = 22,
    adaptive_target_ring: Optional[int] = None,
    adaptive_target_neighbors: Optional[int] = None,
    adaptive_k_boost: int = 20,
    adaptive_max_mean_cut: float = 2.0,
    adaptive_max_steps: int = 5,
    symmetrize: bool = False,
    candidate_factor: int = 8,
    use_recursive_knn: bool = False,
    recursive_k: int = 6,
    recursive_levels: int = 3,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """
    Compute all neighborhood rings (1-4) for all points in a point cloud.

    Args:
        vertices: (N, 3) array of vertex positions
        use_mahalanobis: If True, use Mahalanobis distance for Gaussians
        gaussian_scales: (N, 3) Gaussian scales (required if use_mahalanobis=True)
        gaussian_rotations: (N, 4) Gaussian rotations as quaternions (required if use_mahalanobis=True)
        n_neighbors_ring1: Number of neighbors to use for ring-1 computation
        adaptive_target_ring: If set, use adaptive kNN to target this ring level.
        adaptive_target_neighbors: Desired ring-k count for the adaptive ring.
        adaptive_k_boost: Maximum boosted k for deficient points (adaptive mode).
        use_recursive_knn: If True, use the paper's recursive KNNᵢ,ₖ (Eq 15):
            ring-1 = KNN with the small fixed ``recursive_k`` (Euclidean OR
            two-stage symmetric Mahalanobis), higher rings via the existing
            recursive union. Takes precedence over the adaptive binary search.
        recursive_k: Fixed small ring-1 k used when ``use_recursive_knn`` (paper: 6).
        recursive_levels: Recursion-depth cap/default (paper: 3). The ring loop /
            ``ring`` argument drives the actual depth; this is informational.

    Returns:
        Tuple of (ring1_nbrs, ring2_nbrs, ring3_nbrs, ring4_nbrs, mean_dist, per_point_dist)
        where mean_dist is mean nearest neighbor distance and per_point_dist is (N,) array
    """
    num_v = vertices.shape[0]

    # Compute ring-1 neighbors (recursive KNN, adaptive, or fixed)
    if use_recursive_knn:
        # Paper-exact KNN_{i,k}: ring-1 = KNN with small fixed recursive_k; higher
        # rings come from get_neighborhood_by_ring (== Eq 15). Opt-in; takes
        # precedence over the adaptive binary search.
        ring1_nbrs, mean_dist, per_point_dist = ring1_neighbors_gaussians(
            vertices,
            n_neighbors=recursive_k,
            use_mahalanobis=use_mahalanobis,
            gaussian_scales=gaussian_scales,
            gaussian_rotations=gaussian_rotations,
            symmetrize=symmetrize,
            candidate_factor=candidate_factor,
        )
    elif adaptive_target_ring is not None and adaptive_target_neighbors is not None:
        ring1_nbrs, mean_dist, per_point_dist = adaptive_ring1_neighbors(
            vertices,
            target_ring=adaptive_target_ring,
            target_ring_neighbors=adaptive_target_neighbors,
            n_neighbors_base=n_neighbors_ring1,
            k_boost=adaptive_k_boost,
            adaptive_max_mean_cut=adaptive_max_mean_cut,
            adaptive_max_steps=adaptive_max_steps,
            use_mahalanobis=use_mahalanobis,
            gaussian_scales=gaussian_scales,
            gaussian_rotations=gaussian_rotations,
            symmetrize=symmetrize,
            candidate_factor=candidate_factor,
        )
    else:
        ring1_nbrs, mean_dist, per_point_dist = ring1_neighbors_gaussians(
            vertices,
            n_neighbors=n_neighbors_ring1,
            use_mahalanobis=use_mahalanobis,
            gaussian_scales=gaussian_scales,
            gaussian_rotations=gaussian_rotations,
            symmetrize=symmetrize,
            candidate_factor=candidate_factor,
        )

    # Build higher-order rings
    ring2_nbrs = {index: get_neighborhood_by_ring(index, 2, ring1_nbrs) for index in range(num_v)}
    ring3_nbrs = {index: get_neighborhood_by_ring(index, 3, ring1_nbrs) for index in range(num_v)}
    ring4_nbrs = {index: get_neighborhood_by_ring(index, 4, ring1_nbrs) for index in range(num_v)}
    
    return  ring1_nbrs, ring2_nbrs, ring3_nbrs, ring4_nbrs, mean_dist, per_point_dist


def get_all_points_nbrs_single_ring(
    vertices: np.ndarray,
    ring: int,
    use_mahalanobis: bool = False,
    gaussian_scales: Optional[np.ndarray] = None,
    gaussian_rotations: Optional[np.ndarray] = None,
    n_neighbors_ring1: int = 22,
    adaptive_target_ring: Optional[int] = None,
    adaptive_target_neighbors: Optional[int] = None,
    adaptive_k_boost: int = 20,
    adaptive_max_mean_cut: float = 5.0,
    adaptive_max_steps: int = 5,
    symmetrize: bool = False,
    candidate_factor: int = 8,
    use_recursive_knn: bool = False,
    recursive_k: int = 6,
    recursive_levels: int = 3,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """
    Compute ring-1 and specified ring neighborhoods for all points.

    This is more efficient than get_all_points_nbrs_all_rings when you only need
    one specific ring level.

    Args:
        vertices: (N, 3) array of vertex positions
        ring: Ring distance to compute (1-4)
        use_mahalanobis: If True, use Mahalanobis distance for Gaussians
        gaussian_scales: (N, 3) Gaussian scales (required if use_mahalanobis=True)
        gaussian_rotations: (N, 4) Gaussian rotations as quaternions (required if use_mahalanobis=True)
        n_neighbors_ring1: Number of neighbors to use for ring-1 computation
        adaptive_target_ring: If set, use adaptive kNN to target this ring level.
        adaptive_target_neighbors: Desired ring-k count for the adaptive ring.
        adaptive_k_boost: Maximum boosted k for deficient points (adaptive mode).
        use_recursive_knn: If True, use the paper's recursive KNNᵢ,ₖ (Eq 15):
            ring-1 = KNN with the small fixed ``recursive_k``; ``ring`` then yields
            KNN_{ring, recursive_k} via the existing recursion. Takes precedence
            over the adaptive binary search.
        recursive_k: Fixed small ring-1 k used when ``use_recursive_knn`` (paper: 6).
        recursive_levels: Recursion-depth cap/default (paper: 3); ``ring`` drives
            the actual depth. Informational here.

    Returns:
        Tuple of (ring1_nbrs, ring_nbrs) dictionaries
    """
    num_v = vertices.shape[0]

    # Compute ring-1 neighbors (recursive KNN, adaptive, or fixed)
    if use_recursive_knn:
        # Paper-exact KNN_{i,k}: ring-1 = KNN with small fixed recursive_k; the
        # requested `ring` then yields KNN_{ring, recursive_k} via the existing
        # recursive union below. Opt-in; precedence over the adaptive search.
        ring1_nbrs, _, _ = ring1_neighbors_gaussians(
            vertices,
            n_neighbors=recursive_k,
            use_mahalanobis=use_mahalanobis,
            gaussian_scales=gaussian_scales,
            gaussian_rotations=gaussian_rotations,
            symmetrize=symmetrize,
            candidate_factor=candidate_factor,
        )
    elif adaptive_target_ring is not None and adaptive_target_neighbors is not None:
        ring1_nbrs, _, _ = adaptive_ring1_neighbors(
            vertices,
            target_ring=adaptive_target_ring,
            target_ring_neighbors=adaptive_target_neighbors,
            n_neighbors_base=n_neighbors_ring1,
            k_boost=adaptive_k_boost,
            adaptive_max_mean_cut=adaptive_max_mean_cut,
            adaptive_max_steps=adaptive_max_steps,
            use_mahalanobis=use_mahalanobis,
            gaussian_scales=gaussian_scales,
            gaussian_rotations=gaussian_rotations,
            symmetrize=symmetrize,
            candidate_factor=candidate_factor,
        )
    else:
        ring1_nbrs, _, _ = ring1_neighbors_gaussians(
            vertices,
            n_neighbors=n_neighbors_ring1,
            use_mahalanobis=use_mahalanobis,
            gaussian_scales=gaussian_scales,
            gaussian_rotations=gaussian_rotations,
            symmetrize=symmetrize,
            candidate_factor=candidate_factor,
        )

    # Build specified ring
    ring_nbrs = {index: get_neighborhood_by_ring(index, ring, ring1_nbrs) for index in range(num_v)}
    
    return ring1_nbrs, ring_nbrs


def map_points_to_surface(
    query_points: Union[np.ndarray, torch.Tensor],
    target_points: Union[np.ndarray, torch.Tensor],
    use_mahalanobis: bool = False,
    query_scales: Optional[Union[np.ndarray, torch.Tensor]] = None,
    query_rotations: Optional[Union[np.ndarray, torch.Tensor]] = None,
    target_scales: Optional[Union[np.ndarray, torch.Tensor]] = None,
    target_rotations: Optional[Union[np.ndarray, torch.Tensor]] = None,
    return_distances: bool = False,
    batch_size: Optional[int] = 1024,
    n_candidates: int = 64,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Map query points to nearest target points using Euclidean or Mahalanobis distance.

    The Mahalanobis path uses a two-stage rule: a Euclidean candidate pool
    (``n_candidates`` nearest targets per query) is selected first, then those
    candidates are re-ranked by Mahalanobis distance and the best is returned.
    Only one side carries a covariance here (query Gaussians OR target Gaussians;
    mesh-vertex targets have none), so there is **no** symmetrization — unlike
    the neighbor-selection path :func:`_compute_knn_mahalanobis`.

    Args:
        query_points: (M, 3) points/gaussians to map
        target_points: (N, 3) target surface points/gaussians
        use_mahalanobis: Whether to use Mahalanobis distance
        query_scales: (M, 3) scales for query points (used if use_mahalanobis=True)
        query_rotations: (M, 4) rotations for query points (used if use_mahalanobis=True)
        target_scales: (N, 3) scales for target points (used if use_mahalanobis=True)
        target_rotations: (N, 4) rotations for target points (used if use_mahalanobis=True)
        return_distances: Whether to also return distances
        batch_size: If provided, process in batches to reduce memory usage.
                   If None, processes all at once (faster but more memory).
        n_candidates: Euclidean candidate-pool size per query for the Mahalanobis
                   re-rank (clamped to N targets). Ignored for the Euclidean path.

    Returns:
        If return_distances=False: (M,) array of target indices
        If return_distances=True: tuple of ((M,) indices, (M,) distances)
    """
    # Convert to torch
    if isinstance(query_points, np.ndarray):
        query_points = torch.from_numpy(query_points).float()
    if isinstance(target_points, np.ndarray):
        target_points = torch.from_numpy(target_points).float()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    query_points = query_points.to(device)
    target_points = target_points.to(device)
    
    num_query = len(query_points)
    num_target = len(target_points)
    
    if not use_mahalanobis:
        # Use unified KNN function for Euclidean distance (just indices and distances)
        indices_np, dist_np = _compute_knn_euclidean(
            target_points, n_neighbors=1, query_points=query_points, exclude_self=False
        )
        # Extract single nearest neighbor
        indices = indices_np[:, 0]
        distances = dist_np[:, 0]
        
        if return_distances:
            return indices, distances
        return indices
    
    # ── Mahalanobis distance: Euclidean candidate selection + re-rank ──
    # Only ONE side carries a covariance (query Gaussians OR target Gaussians;
    # mesh-vertex targets have none), so there is NO symmetrization here.
    has_query_cov = query_scales is not None and query_rotations is not None
    has_target_cov = target_scales is not None and target_rotations is not None
    if not has_query_cov and not has_target_cov:
        raise ValueError("Either query or target scales/rotations must be provided for Mahalanobis distance")

    # Stage 1 — Euclidean candidate pool of nearest targets per query.
    n_cand = max(1, min(n_candidates, num_target))
    cand_idx_np, _ = _compute_knn_euclidean(
        target_points, n_neighbors=n_cand, query_points=query_points, exclude_self=False
    )
    cand_idx = torch.as_tensor(cand_idx_np, dtype=torch.long, device=device)  # (M, C)

    # Build the (single-sided) inverse covariance.
    if has_query_cov:
        if isinstance(query_scales, np.ndarray):
            query_scales = torch.from_numpy(query_scales).float()
        if isinstance(query_rotations, np.ndarray):
            query_rotations = torch.from_numpy(query_rotations).float()
        L = build_scaling_rotation(query_scales.to(device), query_rotations.to(device))
        cov_mode = 'query'
    else:
        if isinstance(target_scales, np.ndarray):
            target_scales = torch.from_numpy(target_scales).float()
        if isinstance(target_rotations, np.ndarray):
            target_rotations = torch.from_numpy(target_rotations).float()
        L = build_scaling_rotation(target_scales.to(device), target_rotations.to(device))
        cov_mode = 'target'
    actual_covariance = L @ L.transpose(1, 2)  # (M or N, 3, 3)
    try:
        cov_inv_batch = torch.linalg.inv(actual_covariance)
        use_maha = True
    except Exception:
        use_maha = False

    if not use_maha:
        # Euclidean fallback: nearest Euclidean candidate (already Stage-1 first).
        indices_t = cand_idx[:, 0]
        distances_t = torch.norm(target_points[indices_t] - query_points, dim=1)
        indices = indices_t.cpu().numpy()
        distances_out = distances_t.cpu().numpy()
    else:
        # Stage 2 — Mahalanobis re-rank over the candidate pool.
        if batch_size is None or batch_size >= num_query:
            batch_size = max(1, num_query)
        indices_t = torch.zeros(num_query, dtype=torch.long, device=device)
        distances_t = torch.zeros(num_query, device=device)
        for start_idx in range(0, num_query, batch_size):
            end_idx = min(start_idx + batch_size, num_query)
            b_cand = cand_idx[start_idx:end_idx]                       # (B, C)
            # diff[b, c] = target_cand − query  (sign irrelevant for the form)
            diff = target_points[b_cand] - query_points[start_idx:end_idx].unsqueeze(1)  # (B, C, 3)
            if cov_mode == 'query':
                cov = cov_inv_batch[start_idx:end_idx]                 # (B, 3, 3)
                tmp = torch.einsum('bck,bkl->bcl', diff, cov)          # (B, C, 3)
            else:
                cov = cov_inv_batch[b_cand]                            # (B, C, 3, 3)
                tmp = torch.einsum('bck,bckl->bcl', diff, cov)         # (B, C, 3)
            d = torch.sqrt(torch.clamp(torch.sum(tmp * diff, dim=2), min=0))  # (B, C)
            best_val, best_col = torch.min(d, dim=1)
            row = torch.arange(b_cand.shape[0], device=device)
            indices_t[start_idx:end_idx] = b_cand[row, best_col]
            distances_t[start_idx:end_idx] = best_val
        indices = indices_t.cpu().numpy()
        distances_out = distances_t.cpu().numpy()

    if return_distances:
        return indices, distances_out
    return indices

def build_rotation(r):
    norm = np.sqrt(r[:,0]*r[:,0] + r[:,1]*r[:,1] + r[:,2]*r[:,2] + r[:,3]*r[:,3])

    q = r / norm[:, None]

    R = np.zeros((q.shape[0], 3, 3))

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - r*z)
    R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y)
    R[:, 2, 1] = 2 * (y*z + r*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R


# ===========================================================================
# Mesh-topology neighborhoods (dedicated KNN alternative for mesh inputs)
# ---------------------------------------------------------------------------
# For ``input_type: mesh`` the neighborhood is defined by the MESH CONNECTIVITY
# rather than by Euclidean / Mahalanobis KNN: ring-1 = the 1-ring (edge-adjacent
# vertices), ring-2 = neighbors-of-neighbors, etc. (BFS over the mesh graph).
# These produce the same ``(ring1_nbrs, ring_nbrs)`` dict structure as
# :func:`get_all_points_nbrs_single_ring`, so the rest of the patch pipeline is
# unchanged. No Mahalanobis (mesh vertices carry no scale/rotation).
# ===========================================================================

def mesh_topology_ring1(faces: np.ndarray, n_vertices: int) -> Dict[int, np.ndarray]:
    """Ring-1 (edge-adjacent) neighbors per vertex from triangle ``faces``.

    Returns a dict mapping every vertex index ``0..n_vertices-1`` to a sorted
    int64 array of its 1-ring neighbors (empty array for isolated vertices).
    Mesh adjacency is inherently symmetric.
    """
    faces = np.asarray(faces, np.int64)
    ring1: Dict[int, np.ndarray] = {i: np.empty(0, dtype=np.int64)
                                    for i in range(int(n_vertices))}
    if len(faces) == 0:
        return ring1
    # directed edges both ways -> (src, dst)
    e = np.vstack([
        faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]],
        faces[:, [1, 0]], faces[:, [2, 1]], faces[:, [0, 2]],
    ])
    order = np.argsort(e[:, 0], kind="stable")
    src = e[order, 0]
    dst = e[order, 1]
    uniq, starts = np.unique(src, return_index=True)
    starts = np.append(starts, len(src))
    for k, u in enumerate(uniq):
        nb = np.unique(dst[starts[k]:starts[k + 1]])
        nb = nb[nb != u]
        ring1[int(u)] = nb.astype(np.int64)
    return ring1


def get_all_points_nbrs_single_ring_mesh(
    faces: np.ndarray, n_vertices: int, ring: int,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Mesh-topology counterpart of :func:`get_all_points_nbrs_single_ring`.

    Returns ``(ring1_nbrs, ring_nbrs)`` where ring-1 comes from the mesh's
    1-ring adjacency and ring-k is the k-hop BFS neighborhood (via
    :func:`get_neighborhood_by_ring`).
    """
    ring1_nbrs = mesh_topology_ring1(faces, n_vertices)
    ring_nbrs = {i: get_neighborhood_by_ring(i, ring, ring1_nbrs)
                 for i in range(int(n_vertices))}
    return ring1_nbrs, ring_nbrs


def mean_edge_length_per_vertex(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Mean incident-edge length per vertex — the mesh analogue of the per-point
    nearest-neighbor distance used for Stage-1 normalization.

    Returns ``(n_vertices,)`` float64; vertices with no incident edge get the
    global mean edge length (avoids divide-by-zero downstream).
    """
    vertices = np.asarray(vertices, np.float64)
    faces = np.asarray(faces, np.int64)
    n = len(vertices)
    if len(faces) == 0:
        return np.ones(n, dtype=np.float64)
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    el = np.linalg.norm(vertices[e[:, 0]] - vertices[e[:, 1]], axis=1)
    sums = np.zeros(n, dtype=np.float64)
    cnts = np.zeros(n, dtype=np.float64)
    np.add.at(sums, e[:, 0], el)
    np.add.at(cnts, e[:, 0], 1.0)
    np.add.at(sums, e[:, 1], el)
    np.add.at(cnts, e[:, 1], 1.0)
    global_mean = float(el.mean()) if len(el) else 1.0
    out = np.full(n, global_mean, dtype=np.float64)
    nz = cnts > 0
    out[nz] = sums[nz] / cnts[nz]
    return out


# ===========================================================================
# Geodesic mesh neighbors (opt-in `use_geodesic_neighbors`)
# ---------------------------------------------------------------------------
# Same ring-R BFS membership as the topology path, but each neighbor also carries
# its GEODESIC-FROM-CENTER distance (the center vertex is its own FMM source),
# computed by the C++ `local_geodesic` solver. Used to sort/cull neighbors by
# geodesic instead of Euclidean and to drive the `geodesic_center` positional
# encoding. See plans/plan_local_geodesic_neighbors_2026-06-30.md.
# ===========================================================================

_LOCAL_GEODESIC = None  # cached module handle


def _import_local_geodesic():
    """Lazy import of the compiled `local_geodesic` extension (adds its dir to
    sys.path). Raises a clear error with the build command if it is missing."""
    global _LOCAL_GEODESIC
    if _LOCAL_GEODESIC is not None:
        return _LOCAL_GEODESIC
    import os
    import sys
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    mod_dir = os.path.join(repo_root, "distance", "external", "local_geodesic")
    if mod_dir not in sys.path:
        sys.path.insert(0, mod_dir)
    try:
        import local_geodesic  # noqa: E402
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "use_geodesic_neighbors=True requires the `local_geodesic` extension. "
            f"Build it with:\n    cd {mod_dir} && bash build.sh"
        ) from exc
    _LOCAL_GEODESIC = local_geodesic
    return local_geodesic


def compute_mesh_geodesic_neighbors(
    vertices: np.ndarray,
    faces: np.ndarray,
    n_vertices: int,
    ring: int,
    margin: int = 2,
    n_threads: int = -1,
    method: str = "fmm",
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Ring-R mesh neighbors with per-neighbor geodesic-from-center distance.

    Returns ``(ring_nbrs, geo_center)`` where, for each vertex ``i``:
      * ``ring_nbrs[i]`` is its ring-R BFS neighborhood (int64), **sorted ascending
        by geodesic-from-center** (self excluded) — identical membership to
        :func:`get_neighborhood_by_ring`.
      * ``geo_center[i]`` is the aligned float64 array of geodesic-from-center
        distances (``+inf`` for any unreachable neighbor).

    The center vertex is its own single-source origin; ``margin`` extra BFS rings
    form the accuracy buffer / submesh halo (see the C++ solver).

    ``method`` selects the geodesic solver (plan_pipeline_bias_fixes_2026-07-14):
      * ``"fmm"`` — localized Fast Marching (approximate, fast; default, unchanged).
      * ``"mmp"`` — EXACT MMP on the ring-(R+margin) submesh (bias-free, complete;
        the recommended exact method — matches full-mesh gdist exactly).
      * ``"vtp"`` — EXACT VTP on the submesh. Exact where defined, but may leave a
        few boundary targets ``+inf`` on a bounded submesh (VTP reads
        ``geodesic_distance()`` with no ``best_source``); prefer ``"mmp"``.
    Absent/``"fmm"`` ⇒ byte-identical to the pre-2026-07-14 behavior.
    """
    lg = _import_local_geodesic()
    vertices = np.ascontiguousarray(vertices, dtype=np.float64)
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    out = lg.compute_ring_geodesics(
        vertices, faces, ring=int(ring), margin=int(margin),
        n_threads=int(n_threads), sort_by_distance=True, method=str(method),
    )
    ip = out["indptr"]
    ni = out["neighbor_indices"].astype(np.int64)
    ds = out["distances"].astype(np.float64)
    splits = ip[1:-1]
    ring_nbrs = dict(enumerate(np.split(ni, splits)))
    geo_center = dict(enumerate(np.split(ds, splits)))
    return ring_nbrs, geo_center
