# RaDe-GS Geodesic Pipeline — Architecture Notes (for NotebookLM)

Curated reference for the 5th-version report. Combines the in-repo CLAUDE.md / README content with the May-26 audit findings.

---

## 1. End-to-end pipeline

```
1. Render COLMAP dataset (GenerateData/)
   Polynomial:  GenerateRawPolynomialMesh.py → create_synthetic_colmap_dataset_from_mesh.py
   TOSCA:       preprocess_tosca.py → high_res_subdivide_butterfly_3 → create_synthetic_colmap_dataset_from_mesh_tosca.py

2. Train Gaussian splatting (train.py + RaDe-GS submodules)
   Output: TrainData/.../output/point_cloud/iteration_45000/point_cloud.ply

2b. Per-Gaussian SDF (calculate_sdf.py / calculate_centers_sdf.py)
    Output: .../centers_sdf.ply
    Used in TOSCA SDF-variant configs.

3. GT geodesic on GT mesh (GenerateData/)
   Polynomial:  compute_gaussian_geodesic_distances.py     → gt_geodesic.npz
   TOSCA:       compute_gaussian_geodesic_distances_tosca.py + sliver collapse + MMP per source + FMM repair
                → gt_geodesic.npz (validated by step7b_validate_2026-05-22.py)

4. Generate training patches (DataSets/)
   Polynomial:  create_gaussian_training_patches.py        (new_data_1_source / new_data_4_sources_uniform)
   TOSCA:       create_tosca_training_patches.py
   Output: TrainData/datasets/gaussian_patches/.../*.npz

5. Train transformer (models/)
   python models/train_gaussian_patch_transformer.py \
       --train_config models/configs/<dataset>/combined_polynomial_ring3.yaml

6. FM inference (geodesic_propagation/)
   python -m geodesic_propagation.evaluate_geodesic ...        # raw model vs GT
   python geodesic_propagation/run_eval_propagation.py ...     # full FM propagation
```

---

## 2. Patch generation — what the transformer actually sees

For each target Gaussian center `P`:
1. **Ring-1** = KNN-K nearest Gaussian centers to `P` (K = 32 by default).
2. **Ring-2** = KNN-K nearest of each Ring-1 neighbor.
3. **Ring-3** = KNN-K of each Ring-2 neighbor.
4. Deduplicate across rings, keep at most `max_neighbors` (default 128). Each neighbor has:
   - `xyz`: 3D position
   - `geo`: geodesic distance from `P` (label at training; FM-estimated at inference)
   - `visited_mask`: bool — has this neighbor's geodesic already been finalized?
   - SDF feature (in SDF-variant configs only)
   - Gaussian attributes (rotation, scale, opacity) — currently unused; ablation showed no gain.

**KNN is asymmetric**: `B ∈ Ring1(A)` does NOT imply `A ∈ Ring1(B)`. The FM propagator therefore maintains a reverse-neighbor map so updates push correctly.

---

## 3. Two-stage normalization (training and inference identical)

### Stage 1 — at patch generation time (`create_train_example` in `training_patches_helpers.py`)

- **Geodesic shift**: subtract `min_input = min(geo over valid neighbors)`.
- **Spatial scaling**: divide xyz by `nn_mean = mean(per-point-nn-distance)` so patches have unit local scale.

### Stage 2 — at loader time (`_normalize_patches` in `gaussian_dataset.py`)

- **min-max** on geodesic (within valid set).
- **xyz centering**: subtract the centroid of valid neighbors.
- **max-dist scaling**: divide xyz by `max(xyz_dists over valid neighbors)`.
- `mask_constant = -20.0` for masked tokens.

### `normalize_all_neighbors` flag (current default = `false`)

When `true`: max_dist is computed over **all** neighbors (valid + beyond-p_u).
When `false`: max_dist is computed over **only** valid (geo-known) neighbors.

The `normalize_all_neighbors` bug (fixed 2026-05-24) was that `get_item_from_raw` was not forwarding this kwarg to `GaussianPatchCanonicalRotate`, so the rotation step used the wrong neighborhood scale.

### Audit result (2026-05-26, all 4 sessions)
Both stages identical between training and inference. Denormalization reverses both stages in correct order, clamped to `≥ min_input`.

---

## 4. Transformer architecture (`models/GaussianPatchTransformer.py` + `models/transformer.py`)

| Component | Choice | Notes |
|---|---|---|
| Positional encoding | Sorted-neighbor sinusoidal index | Beat 3D spatial encoding; ranking is the inductive bias that matters. |
| Token embedding | MLP (linear) | Beat Conv1d / residual MLP. |
| Attention mask | `geo > target` → masked | Enforces monotonicity (Fast-Marching upwind condition). |
| Pooling | Masked max + mean (concat) | |
| Loss | MSE + log-MSE | Log-MSE prevents vanishing gradients near 0; clamp prevents exploding gradients near 0. |
| Output | Single scalar (predicted geodesic from P) | Denormalized via reverse of both stages. |

### Variants implemented
- `geodesic` (production): standard attention with monotonicity mask.
- `geodesic_enc_dec`: separate encoder (raw xyz, no mask) + decoder (with mask).
- `split`: two tokens per neighbor (attribute + geodesic).
- `split_enc_dec`: split tokens with enc-dec.
- `geodesic` with Graph-based Geodesic Distance Score weights (replaces softmax attention).

### Inference-safe transforms
At inference, the following training-time transforms are EXCLUDED (via `models/const.py:INFERENCE_SAFE_TRANSFORMS`):
- `SparseContextDropout` (stochastic)
- `GeodesicNoiseAugmentation` (additive noise on neighbor geodesics)

Only `GaussianPatchCanonicalRotate` is kept at inference.

---

## 5. Fast Marching propagator (`geodesic_propagation/fast_marching.py`)

### Algorithm
1. **Initialize**: source point → distance 0, status VISITED.
2. **Ring-1 source neighbors** → seeded with **Euclidean** distance (model is unreliable with only 1 visited neighbor; near-source Euclidean ≈ geodesic).
3. **Expand wavefront**: collect all KNN neighbors of newly visited points whose status is FAR.
4. **Batch model prediction**: build a tensor of (xyz, geo, visited_mask, SDF?) patches for all WAVEFRONT points; run the transformer in one forward pass; denormalize per-patch.
5. **Update priority queue** with predicted distances; mark min as VISITED; repeat until all visited.

### Key design decisions
- **Priority queue with lazy deletion** (`set_visited` invalidates old entries).
- **`allow_increase=True` in re-evaluation** (`add_or_update`): if a point gets re-evaluated with more visited context, take the new prediction even if higher — more context is more accurate.
- **`p_u_threshold = max(visited_dists) + 1`** at inference: equivalent to "all visited = valid" because in the main FM loop, when P is popped, all visited ring-k neighbors have `FM_dist ≤ FM_dist[P]`. (Audited 2026-05-26 against training-time `p_u_threshold = gt_dist[P]`; valid/beyond split is approximately identical.)

### Dead code removed (2026-05-26)
- Floor check in main loop on `_source_ring_nbrs` — never executed (those points are already VISITED).
- Skip-guard in `_update_wavefront_for_points` — never executed (only WAVEFRONT points reach it).
- Orphaned `_normalize_xyz_geodesic` body in `gaussian_dataset.py` — unreachable after `return`.
- Unused private method `_get_current_normalization` in `input_builder.py` — defined never called.

No behavior change from any of these removals (NPZ outputs are bit-identical before/after).

---

## 6. SDF feature (TOSCA SDF-variant only)

- `calculate_sdf.py` / `calculate_centers_sdf.py` computes signed distance of each Gaussian center to the implicit surface (Marching Tetrahedra reconstruction).
- Output: `output/point_cloud/iteration_45000/centers_sdf.ply` (per-Gaussian scalar `sdf`).
- Used as **input feature** in `combined_tosca_subdivide_sdf_ring3` configs.
- **Why**: explicitly signals off-surface drift to the model (see bias root cause).
- See `sdf_analysis/` for analysis scripts and parameter sweeps.

---

## 7. TOSCA-specific repair pipeline (subdivide-butterfly-3)

The TOSCA pipeline is significantly more complex than the polynomial one because:

1. **Original meshes are too sparse** (~25k vertices) → poor rendering → poor Gaussian splat geometry.
2. **Solution**: √3 / butterfly-3 subdivision (`high_res_subdivide_butterfly_3`), producing high-resolution meshes (often 1M–3M+ vertices).
3. **NCC 3D texture** (instead of `blue_texture`) improves Gaussian-to-surface alignment under photometric loss.
4. **Embedded mesh** (`geodesic_mesh_data.npz`): Gaussians are projected onto the subdivided mesh via CGAL.
5. **Slivers** (very thin triangles after subdivision) cause MMP to hang. **Fix**: `collapse_slivers_and_remap.py` before MMP.
6. **Protected isotropic remesh** (CGAL): smoothes the mesh while preserving Gaussian-anchor vertices.
7. **MMP per source**: 32 sources × 24h SLURM jobs. Merge into `gt_geodesic.npz`.
8. **Orphan Gaussians**: those whose nearest mesh vertex moved during subdivision/remesh — repaired via FMM (`geodesic_remesh_orphan_fix.py`).
9. **Validation**: `step7b_validate_2026-05-22.py` — must show 0 sentinel rows and symmetric `gt_geodesic.npz`.

Open issues to document in 5th-version §4.2: any shape still showing sentinel rows, MMP timeouts, or orphan-Gaussian count > expected.

---

## 8. Active vs deprecated code (as of 2026-05-28)

| Item | Status |
|---|---|
| `models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml` | **Active (presentation)** |
| `models/configs/new_data_4_sources_uniform/combined_polynomial_ring3.yaml` | **Active** |
| `models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml` | **Active (TOSCA)** |
| Old `models/configs/new_dataset/...` configs | Deprecated, past attempts |
| `Gaussian_MAE/` (ShapeSplat reference) | Reference only, not integrated |
| Old TOSCA pipeline without `_subdivide_butterfly_3` | Deprecated — subdivision is required |
| `notebooklm_context_2026-05-24_TOSCA_geodesic_FMM_repair_and_pipeline_state.txt` | Stale (pre-1src, pre-bias) |
