# Plan — Two-Stage Symmetric Mahalanobis Neighbor Selection

**Date:** 2026-06-12
**Author:** Claude + rotem
**File primarily touched:** [GenerateData/utils/data_generation_utils.py](../GenerateData/utils/data_generation_utils.py)

---

## Goal

Replace the current **O(N²) asymmetric** Mahalanobis KNN with a **two-stage**
procedure:

1. **Euclidean candidate selection** — Euclidean KNN with a *large* candidate
   pool (`candidate_factor × k`).
2. **Symmetric-Mahalanobis re-ranking** — from those candidates only, compute
   the **symmetric** Mahalanobis distance and keep the best `k`:

   ```
   d_sym(A,B) = ½ · ( d_M(μ_B | μ_A, Σ_A) + d_M(μ_A | μ_B, Σ_B) )
   ```

   where `d_M(μ_B | μ_A, Σ_A) = sqrt( (μ_B−μ_A)ᵀ Σ_A⁻¹ (μ_B−μ_A) )`.

This makes neighbor selection (a) cheap (O(N·C) not O(N²)), and (b) symmetric in
the *distance* (edge selection can still be asymmetric — see §Symmetrize flag).

---

## Decisions (confirmed with user 2026-06-12)

| # | Decision | Choice |
|---|----------|--------|
| 1 | Plan first | **Yes** (this file) |
| 2 | Scope | **Both** `_compute_knn_mahalanobis` *and* `map_points_to_surface` |
| 3 | Candidate pool size | **Multiplier of k**, configurable (`candidate_factor`, default 8) |
| 4 | Graph symmetrization | **New dataset-config flag `symmetrize_neighbors`, default off** |

### Open decision (surface at plan review)
- **Normalization stat for the Mahalanobis path.** Stage-1 spatial scaling
  divides XYZ + geodesics by the per-point nearest-neighbor distance
  (`per_point_nn_dist`). The current Mahalanobis path returns the *Mahalanobis*
  nearest distance here, which is dimensionally inconsistent with XYZ scaling.
  Since stage 1 now computes Euclidean candidates anyway, we can return the
  **Euclidean** nearest-neighbor distance instead (more correct). **Proposed:
  return Euclidean NN distance.** This is a (small) behavior change for existing
  `*_mahalanobis.yaml` datasets — flagged for sign-off.

---

## Algorithm detail

### `_compute_knn_mahalanobis` (rewrite)

```
C = min(candidate_factor * n_neighbors, N - 1)
cand_idx, cand_eucl = _compute_knn_euclidean(vertices, C, exclude_self=True)   # (N, C)

# Build Σ⁻¹ for every Gaussian (existing build_scaling_rotation → L Lᵀ → inv)
cov_inv = inv(L Lᵀ)                        # (N, 3, 3); fall back to Euclidean on failure

# Batched over rows i (to bound memory):
diff      = vertices[cand_idx] - vertices[:, None, :]       # (B, C, 3)
q_self    = einsum('bck,bkl,bcl->bc', diff, cov_inv[i],        diff)   # (μ_B−μ_A)ᵀ Σ_A⁻¹ (·)
q_cand    = einsum('bck,bckl,bcl->bc', diff, cov_inv[cand_idx], diff)  # (·)ᵀ Σ_B⁻¹ (·)
d_sym     = 0.5 * (sqrt(clamp(q_self,0)) + sqrt(clamp(q_cand,0)))      # (B, C)

topv, topc = topk(d_sym, k=n_neighbors, largest=False)      # within candidates
indices = cand_idx[row, topc]            # (N, k) global indices
dist    = topv                           # (N, k) symmetric-Mahalanobis distances
per_point_nn_dist = cand_eucl[:, 0]      # Euclidean NN distance (see open decision)
```

- Sign note: the quadratic form is invariant to `diff → −diff`, so the same
  `diff` serves both `d_M(B|A)` and `d_M(A|B)`.
- Keep the **inversion-failure → Euclidean fallback** behavior.
- Keep `return_dict` / `return_stats` output contract identical.
- `batch_size` retained, now batching the (B, C, …) re-rank rather than (B, N).

### `map_points_to_surface` (Mahalanobis path rewrite)

Targets (mesh vertices) carry no covariance ⇒ **no symmetrization** (only one
side has Σ). Apply the same candidate→re-rank idea:

```
C = min(n_candidates, N_target)         # n_candidates default 64 (k=1 here, so not a ×k)
cand_idx = euclidean C-NN of each query among targets
diff     = (query or target diff)        # per existing query-cov / target-cov branch
d_M      = sqrt( diffᵀ Σ⁻¹ diff )        # Σ from query (query-cov) or target (target-cov)
best     = argmin_c d_M                   # within candidates
indices  = cand_idx[row, best]; distances = d_M[row, best]
```

- Preserves both **query-covariance** and **target-covariance** branches.
- Preserves `return_distances`, `batch_size`, and the
  "no scales/rotations → ValueError" contract.

---

## Symmetrize flag (config plumbing)

The function-level `symmetrize` param already exists on
`ring1_neighbors_gaussians` / `adaptive_ring1_neighbors`. Expose it to dataset
configs (default **off**):

1. `get_all_points_nbrs_all_rings` / `get_all_points_nbrs_single_ring`: add
   `symmetrize: bool = False`, forward to the ring-1 builders.
2. [DataSets/create_gaussian_training_patches.py](../DataSets/create_gaussian_training_patches.py):
   add `--symmetrize_neighbors` (store_true), forward to the two
   `get_all_points_nbrs_*` calls.
3. [DataSets/utils/training_patches_helpers.py](../DataSets/utils/training_patches_helpers.py)
   `merge_config_with_args`: add `symmetrize_neighbors` to `config_mapping` +
   the boolean-merge branch.
4. Mirror in `create_tosca_training_patches.py` (point-cloud track only; mesh
   track is already symmetric).
5. Document key in [DataSets/CLAUDE.md](../DataSets/CLAUDE.md).

---

## Files to change

| File | Change |
|------|--------|
| `GenerateData/utils/data_generation_utils.py` | Rewrite `_compute_knn_mahalanobis`; rewrite Mahalanobis path of `map_points_to_surface`; add `candidate_factor` param + `symmetrize` plumbing on `get_all_points_nbrs_*`; update module docstring |
| `GenerateData/tests/test_data_generation_utils.py` | New tests: symmetry property, candidate-rerank equivalence vs brute-force on small N, identity-cov ≈ Euclidean, fallback path; keep existing tests green |
| `DataSets/create_gaussian_training_patches.py` | `--symmetrize_neighbors` arg + forward |
| `DataSets/create_tosca_training_patches.py` | same (point-cloud path) |
| `DataSets/utils/training_patches_helpers.py` | `merge_config_with_args` mapping |
| `GenerateData/CLAUDE.md`, `DataSets/CLAUDE.md` | doc the new procedure + config key |

---

## Tests (run via `GenerateData/tests/run_tests.sh`, SLURM + `geo_splat`)

1. **Identity covariance** → `d_sym` equals Euclidean ranking (top-k indices
   match Euclidean top-k).
2. **Symmetry** of `d_sym`: brute-force `d_sym(i,j) == d_sym(j,i)` on small N.
3. **Re-rank correctness**: with a generous `candidate_factor`, the two-stage
   result matches a brute-force full-symmetric-Mahalanobis top-k on small N.
4. **Fallback**: singular covariance → Euclidean fallback, no crash.
5. **map_points_to_surface**: candidate re-rank matches brute-force argmin on
   small N for both query-cov and target-cov; batched == non-batched.
6. Existing tests (`TestRing1NeighborsGaussians`, `TestMapPointsToSurface`,
   `TestAdaptiveRing1Neighbors`) stay green.

---

## Risks / notes

- `candidate_factor` too small could drop true Mahalanobis neighbors that are
  Euclidean-far (very anisotropic Gaussians). Default 8 is generous; document
  the knob.
- Behavior change for existing `*_mahalanobis.yaml` datasets: (a) symmetric vs
  asymmetric distance, (b) Euclidean vs Mahalanobis normalization stat. Existing
  generated patches on disk are unaffected until regenerated.
- Per **Suspicious Data Policy**: after regeneration, eyeball ring-size stats vs
  the old Mahalanobis ring sizes (90/250) before trusting.

---

## Status

- [x] Plan approved (Euclidean norm stat, candidate_factor=8 confirmed)
- [x] `_compute_knn_mahalanobis` rewritten (two-stage symmetric)
- [x] `map_points_to_surface` rewritten (candidate→re-rank, single-sided)
- [x] `symmetrize_neighbors` + `mahalanobis_candidate_factor` config plumbing
- [x] Tests updated + green
- [x] Docs updated
- [x] Final report (below)

---

## Final Report (2026-06-12)

### What changed
- [GenerateData/utils/data_generation_utils.py](../GenerateData/utils/data_generation_utils.py):
  - `_compute_knn_mahalanobis` — replaced the O(N²) asymmetric full-matrix
    computation with **Stage 1** Euclidean candidate selection
    (`candidate_factor × n_neighbors`, default 8×) + **Stage 2** symmetric-
    Mahalanobis re-rank `d_sym = ½(d_M(B|A,Σ_A) + d_M(A|B,Σ_B))`. The single
    `diff` vector serves both terms (quadratic form is sign-invariant). Returns
    the **Euclidean** NN distance as the Stage-1 normalization stat. Singular Σ ⇒
    Euclidean fallback preserved.
  - `map_points_to_surface` — Mahalanobis path rewritten to Euclidean candidate
    pool (`n_candidates`, default 64) + single-sided Maha re-rank (no
    symmetrization; only one side has Σ). Both query-cov and target-cov branches
    preserved; `return_distances`/`batch_size`/ValueError contract intact.
  - `candidate_factor` threaded through `ring1_neighbors_gaussians`,
    `adaptive_ring1_neighbors`, `get_all_points_nbrs_all_rings`,
    `get_all_points_nbrs_single_ring`; `symmetrize` exposed on the two
    `get_all_points_nbrs_*` functions. Module + function docstrings updated.
- Config plumbing (default off / 8×):
  - [DataSets/create_gaussian_training_patches.py](../DataSets/create_gaussian_training_patches.py)
    and [DataSets/create_tosca_training_patches.py](../DataSets/create_tosca_training_patches.py):
    `--symmetrize_neighbors`, `--mahalanobis_candidate_factor` args + forwarded.
  - [DataSets/utils/training_patches_helpers.py](../DataSets/utils/training_patches_helpers.py):
    `merge_config_with_args` maps both keys.
- Tests — [GenerateData/tests/test_data_generation_utils.py](../GenerateData/tests/test_data_generation_utils.py):
  added `TestTwoStageSymmetricMahalanobis` (identity-cov == Euclidean, full-pool
  == brute-force sym-Maha, symmetry, Euclidean norm stat, singular fallback) and
  `TestMapPointsToSurfaceMahalanobisRerank` (query/target-cov full-pool ==
  brute-force, batched == non-batched).
- Docs — `GenerateData/CLAUDE.md`, `DataSets/CLAUDE.md` updated.

### Test result
`pytest GenerateData/tests/test_data_generation_utils.py` → **69 passed, 2
skipped, 3 failed**. The 3 failures are `TestBuildCovarianceMatrices` (pre-
existing, unrelated): `strip_symmetric` in `utils/general_utils.py:67` hardcodes
`device="cuda"`, so they fail on the GPU-less login node and pass under
`run_tests.sh` on a SLURM GPU node. All Mahalanobis / map / new tests pass on CPU.

### Follow-ups for the user
- Existing `*_mahalanobis.yaml` datasets: regenerating patches will now use the
  symmetric distance + Euclidean normalization stat. The tuned ring sizes
  (`ring_size_mapping.mahalanobis`: 90/250) were calibrated against the **old**
  asymmetric rule — re-check ring-size stats after regeneration (Suspicious Data
  Policy) and retune if needed.
- `candidate_factor=8` is a safety knob; raise it if very anisotropic Gaussians
  show Euclidean-far true neighbors being dropped.
