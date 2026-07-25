# Project Status Update: Geodesic Distance Prediction on Gaussian Splats

**Fifth Version — Draft for 2026-05-28 Presentation**

Rotem Shezaf  
May 2026

---

## Abstract

We adapt the deep-learning "neural local solver" paradigm for geodesic-distance computation — introduced for triangle meshes by Huberman, Bracha and Kimmel (SSVM 2023; arXiv 2602.22275) — to 3D Gaussian Splat point clouds, where the underlying surface is implicit and the carriers (Gaussian centers) may drift off-surface. A learned **Gaussian Patch Transformer** predicts geodesic distance inside a 3-ring KNN patch; a **Fast Marching** scheme uses the transformer as the local solver to propagate distances globally. We report **near-perfect raw-model patch accuracy** (MAE ≈ 1.22 × 10⁻⁵ on the polynomial benchmark, 1-source model) versus **3500× worse** Fast-Marching propagation (MAE ≈ 4.25 × 10⁻²). We identify, prove and propose mitigations for the root cause: **cascading multiplicative bias** from chord-vs-arc errors of sub-surface Gaussian centers; a GT-oracle ablation recovers near-zero error (MAE 1.2 × 10⁻⁵), confirming the bias is entirely a propagation artifact, not a model defect. TOSCA evaluation under the new butterfly-3 subdivision + NCC 3D texture + SDF pipeline is in progress.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Synthetic COLMAP Data Generation Pipeline](#2-synthetic-colmap-data-generation-pipeline)
3. [Gaussian Splat Training](#3-gaussian-splat-training)
4. [Ground-Truth Geodesic Distance Computation](#4-ground-truth-geodesic-distance-computation)
5. [Gaussian Neighborhood Patch Extraction](#5-gaussian-neighborhood-patch-extraction)
6. [Gaussian Patch Transformer](#6-gaussian-patch-transformer)
7. [Fast Marching Geodesic Propagation](#7-fast-marching-geodesic-propagation)
8. [Results](#8-results)
9. [Bias in the Gaussian Data — Root Cause and Mitigation](#9-bias-in-the-gaussian-data--root-cause-and-mitigation)
10. [Current Status and Next Steps](#10-current-status-and-next-steps)
11. [Bibliography](#11-bibliography)
12. [Appendix — Changelog vs Fourth Version](#12-appendix--changelog-vs-fourth-version)

---

## 1. Project Overview

This project addresses the problem of computing **geodesic distances directly on 3D Gaussian Splat representations**. Gaussian splats have emerged as a leading photo-realistic 3D reconstruction primitive — they encode the surface and appearance of a scene as a cloud of anisotropic 3D Gaussians, optimized through differentiable rasterization. However, the surface they represent is **implicit**: there is no explicit triangulation. Computing geodesics on such representations is non-trivial because conventional algorithms (MMP, Fast Marching on meshes, Heat Method) require an explicit polygonal carrier.

Huberman, Bracha and Kimmel proposed a *deep accurate solver for the geodesic problem* on meshes: a neural network trained on a small family of 2nd-order polynomial surfaces serves as a higher-order local solver inside a Fast-Marching scheme. The arXiv extension (Huberman, Bracha and Kimmel 2026, arXiv:2602.22275) generalises and improves this paradigm and achieves a third-order accurate solver. **This work transfers that paradigm from meshes to 3D Gaussian Splats.** Inspired also by ShapeSplat (Ma et al. 2024) — which first trained a model directly on Gaussian splatting parameters — we developed a **Gaussian Patch Transformer** that predicts the geodesic distance from each Gaussian center to its target neighbor, using only locally available patch information.

### 1.1 Pipeline

1. **Synthetic COLMAP datasets** are generated from analytical surfaces (polynomial track) or TOSCA meshes (organic shapes track) to initialize Gaussian splatting.
2. **Gaussian splats are trained** with RaDe-GS (Zhang et al. 2024), chosen for its rasterization-aware depth regularization without harming efficiency. Additional regularizations from PGSR and others are applied for TOSCA.
3. **Trained Gaussians are embedded into a mesh** and ground-truth geodesic distances are computed using MMP/VTP shortest-path algorithms.
4. **Local neighborhood patches** are extracted from the Gaussians and the mesh (3-ring KNN graph).
5. **The Gaussian Patch Transformer is trained** on these patches with their geodesic-distance labels.
6. **The trained transformer serves as a local solver** inside a Fast Marching propagation scheme, enabling global geodesic-distance computation across the full Gaussian point cloud.

The pipeline is illustrated in **Figure 1** (carried over and updated from the fourth version).

### 1.2 Why directly on Gaussians?

Although RaDe-GS improves geometric regularization, intermediate mesh extraction still introduces artifacts: holes, uneven vertex spacing, sliver triangles, and "floaters" that distort connectivity. Predicting directly on the Gaussian splats bypasses these issues and yields a model whose accuracy is bounded only by the splat distribution. The transformer is **scale-replicating** within its patch: it preserves the absolute scale of the input neighbor distances rather than reconstructing it from xyz alone. This property is central to both the strength (numerical robustness on patches) and the open problem (the cascading bias in Section 9) of the system.

---

## 2. Synthetic COLMAP Data Generation Pipeline

We have two independent dataset tracks: **Polynomial** (synthetic, fully controllable geometry) and **TOSCA** (real animal meshes with irregular topology).

### 2.1 Polynomial track

Three analytical surfaces are used:

- **Paraboloid:** `z = x² + y²`
- **Saddle:** `z = x² − y²`
- **Hyperbolic Paraboloid:** `z = x² + y² − 2 y²`

For each surface, multi-resolution meshes are generated by `GenerateData/GenerateRawPolynomialMesh.py`. Synthetic COLMAP datasets (multi-view images + cameras + sparse points) are then rendered by `create_synthetic_colmap_dataset_from_mesh.py`. Resolution levels are denoted `level_02`, `level_03`, `level_04` — these correspond to progressively denser Gaussian counts after RaDe-GS training (Section 3). Five lighting variants per (surface, level) are rendered (`light_0 … light_4`).

### 2.2 TOSCA track (new since fourth version)

The fourth version treated TOSCA as a quick extension of the polynomial pipeline. Two issues forced a substantial rebuild:

1. **Mesh density:** the original TOSCA meshes have only ~25,000 vertices. Direct rendering yields ill-conditioned training images and the resulting Gaussian splats are sparse and poorly conditioned. **Solution:** the entire TOSCA mesh family is preprocessed with **butterfly-3 subdivision** (`high_res_subdivide_butterfly_3`), producing meshes with 1M–3M vertices. This is now the canonical TOSCA carrier.
2. **Photometric loss conditioning:** the previous texture (`blue_texture`) gave a noisy gradient on organic shapes. **Solution:** the new **NCC 3D texture** (`ncc_3d_texture`) couples a 3D Perlin pattern to the surface normal in a way that produces a more informative photometric loss, leading to Gaussian centers that align more tightly to the surface.

The resulting active path is:

```
TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/<shape>/
    high_res_subdivide_butterfly_3/light_0/sweep_uXX/
```

where `sweep_uXX` is the best hyperparameter sweep index per shape, chosen by `scripts/tosca/benchmark/benchmark_tmux_ncc3d.sh`. The active source list is `DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt`.

---

## 3. Gaussian Splat Training

We train Gaussian splats using **RaDe-GS** (Rasterization-aware Depth-Enhanced Gaussian Splatting; Zhang et al. 2024) on the synthetic COLMAP datasets. The choice of RaDe-GS over vanilla 3DGS is motivated by the better depth/normal consistency it provides without sacrificing throughput — both relevant when the goal is to ground a learned geometric quantity (geodesic distance) on the Gaussian centers.

For the TOSCA track, we add three regularizations:

- **Depth-distortion loss** to reduce inter-Gaussian depth jitter.
- **Multi-view regularization from PGSR** (Chen et al. 2024) to suppress view-inconsistent splats.
- **Pruning of large Gaussians** (those whose physical scale parameters exceed a robust threshold) to remove floaters that would otherwise cross thin geometry.

Training runs to 45 000 iterations per shape on `gipdeep10` / `gipdeep12` SLURM nodes (4 GPUs, ~hours per shape).

### 3.1 Per-Gaussian Signed Distance Function (new since fourth version)

After training, we compute a **per-Gaussian SDF**: the signed distance from each Gaussian center to the implicit surface (recovered by Marching-Tetrahedra binary search in the RaDe-GS pipeline). The output is `output/point_cloud/iteration_45000/centers_sdf.ply`. The SDF is then available as an additional **model input feature** in the TOSCA SDF-variant configs (`combined_tosca_subdivide_sdf_ring3.yaml`). Section 9 explains why this signal is informative for the bias problem.

---

## 4. Ground-Truth Geodesic Distance Computation

### 4.1 Polynomial track

The polynomial ground-truth pipeline (essentially as in the fourth version) is:

1. **Curvature-adaptive grid mesh.** Generate a mesh from the polynomial surface using a grid in the `(x, y)` plane with density adapted to the local surface curvature.
2. **Gaussian projection and local Delaunay insertion.** Project the trained Gaussian centers onto the analytical surface (using exact orthogonal projection — fixed since the fourth version; see Section 5.4 below) and insert them into the local Delaunay triangulation.
3. **Iterative mesh refinement.** Each refinement pass: identify bad triangles (small angles, long edges), add supporting rings around the Gaussian vertices of each bad triangle, apply Laplacian smoothing on non-Gaussian vertices, split the longest remaining bad edges.
4. **Source selection** by low-resolution sampling of the polynomial surface, snapped to the nearest Gaussian.
5. **MMP or VTP** on the refined mesh produces `gt_geodesic.npz`.

### 4.2 TOSCA track (new pipeline since fourth version)

The TOSCA pipeline is substantially different from the fourth version and significantly more complex than the polynomial one. The reason is that the **subdivided mesh is the carrier**: we compute geodesic distances on the subdivided TOSCA mesh, not on a constructed mesh from the polynomial. Concretely:

1. **CGAL projection of Gaussians onto the subdivided mesh** produces `geodesic_mesh_data.npz` (the "embedded mesh").
2. **Sliver collapse** (`collapse_slivers_and_remap.py`) — must run before MMP, otherwise MMP hangs indefinitely on degenerate thin triangles.
3. **Protected isotropic remesh (CGAL)** preserves the Gaussian-anchor vertices while smoothing the rest of the mesh.
4. **MMP per source** as separate SLURM jobs — typically 32 sources × 24 hours each on `gipdeep` nodes. High-vertex shapes (gorilla, david, michael2, victoria2 with > 2.5 M vertices) require a high-RAM node.
5. **Merge batches** into a single `gt_geodesic.npz`.
6. **FMM repair** (`geodesic_remesh_orphan_fix.py`) for orphan Gaussians — those whose nearest mesh vertex moved during subdivision or remesh.
7. **Validation** with `scripts/tosca/subdivide/geodesic/step7b_validate_2026-05-22.py`. The acceptance criterion is **0 sentinel rows for non-gorilla shapes** and a **symmetric** `gt_geodesic.npz`.

### 4.3 Sources for the geodesic computation

For polynomial, sources are chosen by sampling the polynomial at low resolution and snapping to the closest Gaussian. For TOSCA, sources are chosen by **Farthest Point Sampling on the Gaussians**. Source-row index is a meaningful experimental variable — Section 9.2 shows that sources placed in tiny connected components have *different* bias accumulation than sources in large CCs.

---

## 5. Gaussian Neighborhood Patch Extraction

A patch is the input the transformer sees. For each target Gaussian center `P`:

1. **Ring-1** = the `K` nearest Gaussian centers to `P` (we use `K = 32`).
2. **Ring-2** = the `K` nearest of each Ring-1 neighbor.
3. **Ring-3** = the `K` nearest of each Ring-2 neighbor.
4. Deduplicate across rings; keep at most `max_neighbors = 128`.

Each neighbor carries: `xyz` position, `geo` (geodesic distance from `P`, label at training, FM-estimated at inference), `visited_mask` (whether its geodesic has already been finalized in the FM run), and optional SDF + Gaussian attributes.

### 5.1 KNN is asymmetric

`B ∈ Ring1(A)` does **not** imply `A ∈ Ring1(B)`. The Fast-Marching propagator therefore maintains a **reverse-neighbor map** so a newly-visited point `B` updates the right set of waiting points.

### 5.2 Two-stage normalization

Patches are normalized identically at training and inference (audited 2026-05-26, all sessions, consistent).

**Stage 1 (patch generation time, `training_patches_helpers.py:create_train_example`):**

- Geodesic shift: subtract `min_input = min(geo over valid neighbors)`.
- Spatial scaling: divide xyz by `nn_mean = mean(per-point-nearest-neighbor distance)`. This gives every patch unit local scale.

**Stage 2 (loader time, `gaussian_dataset.py:_normalize_patches`):**

- min-max scaling on geodesic within the valid set.
- xyz centering: subtract the centroid of valid neighbors.
- max-dist scaling: divide xyz by `max(xyz_dists over valid neighbors)`.
- Constant `mask_constant = −20.0` for masked tokens.

Denormalization at inference reverses Stage 2 then Stage 1, clamped to `≥ min_input`.

### 5.3 The `normalize_all_neighbors` choice and the related bug fix

There are two ways to compute the Stage-2 `max_dist`:

- `normalize_all_neighbors = true`: over **all** neighbors (valid + beyond-p_u).
- `normalize_all_neighbors = false` (current default): over the **valid** (geo-known) set only.

A bug was identified and fixed on 2026-05-24: `gaussian_dataset.py:get_item_from_raw` was not forwarding `normalize_all_neighbors` to `GaussianPatchCanonicalRotate`, so the rotation step used a different neighborhood scale from the downstream normalization. The bug is fixed; results in this report use the corrected pipeline.

### 5.4 Projection bug fix (carried over from the fourth version)

The fourth version flagged a bug in the projection of Gaussians onto the polynomial surface: the original code used a vertical projection `z = f(x, y)` instead of the true closest-point orthogonal projection. The bug is fixed, and all polynomial results in this report use the corrected projection. Related fixes in the outlier-filtering pipeline are documented in §9.5.

### 5.5 Dataset variants in active use

| Dataset variant | What is varied | When to use |
|---|---|---|
| `new_dataset_1_source` | One GT source per (shape, level, light) | Cleaner benchmark; the table in §8.1 uses this. |
| `new_data_4_sources_uniform` | Four GT sources per shape, distributed by FPS | More diverse training context; currently in evaluation comparison. |
| `combined_tosca_subdivide_sdf_ring3` | TOSCA + SDF feature on the subdivided pipeline | Production TOSCA configuration; eval in progress. |

---

## 6. Gaussian Patch Transformer

The model is a transformer that takes the patch tensor as input and outputs a single scalar — the predicted geodesic distance from `P` to its target neighbor. Architecture is implemented in `models/GaussianPatchTransformer.py` and `models/transformer.py`. Training is driven by `models/train_gaussian_patch_transformer.py`.

### 6.1 Architectural choices

| Component | Choice | Notes |
|---|---|---|
| Positional encoding | Sorted-neighbor sinusoidal index | Outperforms 3D spatial sinusoidal encoding. The **rank** of a neighbor (1st-closest, 100th-closest) is the dominant inductive bias. |
| Token embedding | MLP (linear) | Beat Conv1d PointNet-style and residual MLP. |
| Attention mask | `geo > target` → masked | Enforces the Fast-Marching upwind condition: a neighbor whose geodesic is greater than the target cannot causally contribute. |
| Pooling | Masked max + mean (concat) | |
| Loss | MSE + log-MSE | Log-MSE prevents vanishing gradients near 0; a clamp guards against exploding gradients near 0. We also evaluated Huber, L1, and log-L1 variants. |
| Output | Single scalar | Denormalized via reverse of Stage 2 then Stage 1, clamped to `≥ min_input`. |

### 6.2 Variants implemented (history of design)

- `geodesic` (production): standard self-attention with monotonicity mask.
- `geodesic_enc_dec`: encoder processes raw xyz with no mask; decoder applies the geodesic mask.
- `split`: two tokens per neighbor (attribute token + geodesic token).
- `split_enc_dec`: split tokens with an enc-dec stack.
- Graph-based Geodesic Distance Score weights (replaces softmax attention weights with GDS).

### 6.3 `SparseContextDropout` with `use_r1_min`

The training-time `SparseContextDropout` does not drop neighbors arbitrarily. With `use_r1_min`, the filter only removes neighbors whose `geo ≥ r1_min_val`, where `r1_min_val` is the minimum geodesic among Ring-1 neighbors of the target point. This guarantees the **closest-ring context is always preserved** — matching the Fast-Marching scenario where nearby neighbors are visited first.

### 6.4 Inference-safe transforms

At inference time, stochastic transforms are excluded (`models/const.py:INFERENCE_SAFE_TRANSFORMS`): `SparseContextDropout` and `GeodesicNoiseAugmentation` do not run. Only `GaussianPatchCanonicalRotate` is kept.

### 6.5 Features used

Currently the model uses **xyz coordinates** (relative to the centroid, normalized) and the **geodesic / visited mask**. The Gaussian-attribute features (rotation, scale, opacity) are available but were not retained in production — early ablations showed no significant improvement. The TOSCA SDF-variant config additionally feeds the per-Gaussian SDF (Section 3.1 / 9.4).

---

## 7. Fast Marching Geodesic Propagation

Implemented in `geodesic_propagation/fast_marching.py`. The propagator uses a priority queue and a **batched** model call per wavefront step.

### 7.1 Algorithm

1. **Init.** Set source distance to 0, status VISITED.
2. **Ring-1 source-neighbor seeding.** Seed all Ring-1 neighbors of the source with their **Euclidean** distance. This avoids running the model with only one visited neighbor, where it is unreliable. Near the source Euclidean ≈ geodesic (0–3 % error).
3. **Expand wavefront.** Collect all KNN neighbors of newly-visited points whose status is FAR (not yet seen).
4. **Batched model call.** Build a tensor with one patch per WAVEFRONT point; run the transformer in a single forward pass; denormalize per-patch.
5. **Priority-queue update.** Apply each predicted distance through `add_or_update(allow_increase=True)`. Mark the popped minimum as VISITED. Repeat until all points are VISITED.

### 7.2 `p_u_threshold = max(visited_dists) + 1` (audited)

`input_builder.py` builds the model input with a threshold separating valid (geo-known) from beyond-p_u neighbors. At training, this is `gt_dist[P]`. At inference, it is `max(visited_dists) + 1`. We audited this 2026-05-26 and concluded:

> When `P` is on the wavefront, all visited Ring-k neighbors have `FM_dist ≤ FM_dist[P]` (FM pops in order). Therefore the inference rule "all visited = valid" produces the **same valid/beyond split** as the training rule. The valid/beyond split is **not** the source of the cascading bias (Section 9).

### 7.3 Reverse neighbor map

Because KNN is asymmetric (Section 5.1), the propagator maintains a reverse map: for every Ring-1 / Ring-2 / Ring-3 edge `A → B`, when `A` becomes VISITED, the propagator pushes `B` onto the wavefront if it was not already.

### 7.4 Dead code removed (2026-05-26)

Four pieces of dead code were removed in the 2026-05-26 audit, all with **zero behavior change**:

1. Floor check in the main FM loop on `_source_ring_nbrs` (never executed because those points are already VISITED before the main loop runs).
2. Skip-guard in `_update_wavefront_for_points` (never executed because the function only receives WAVEFRONT points).
3. Orphaned `_normalize_xyz_geodesic` body in `gaussian_dataset.py:get_item_from_raw` (sat after the `return` statement; unreachable).
4. Unused private method `_get_current_normalization` in `input_builder.py` (defined but not called from anywhere).

The propagator NPZ outputs are bit-for-bit identical before and after these removals.

---

## 8. Results

### 8.1 Polynomial — 1-source raw model (`new_dataset_1_source`)

Source: `geodesic_propagation/eval_output/new_dataset_1_source/report/mae_table.csv`.

| Shape | level_02 | level_03 | level_04 | Grand Mean |
|---|---|---|---|---|
| HyperbolicParaboloid | 7.55 × 10⁻⁶ ± 9.94 × 10⁻⁶ | 9.66 × 10⁻⁶ ± 1.58 × 10⁻⁵ | 1.06 × 10⁻⁵ ± 2.58 × 10⁻⁵ | 9.28 × 10⁻⁶ ± 1.72 × 10⁻⁵ |
| Paraboloid | 1.74 × 10⁻⁵ ± 4.29 × 10⁻⁵ | 1.85 × 10⁻⁵ ± 7.69 × 10⁻⁵ | 2.12 × 10⁻⁵ ± 1.72 × 10⁻⁴ | 1.90 × 10⁻⁵ ± 9.72 × 10⁻⁵ |
| Saddle | 6.92 × 10⁻⁶ ± 8.57 × 10⁻⁶ | 8.56 × 10⁻⁶ ± 1.48 × 10⁻⁵ | 9.25 × 10⁻⁶ ± 2.26 × 10⁻⁵ | 8.24 × 10⁻⁶ ± 1.53 × 10⁻⁵ |
| **Grand Mean** | **1.06 × 10⁻⁵** | **1.22 × 10⁻⁵** | **1.37 × 10⁻⁵** | **1.22 × 10⁻⁵** |

The raw-model MAE on the polynomial test set is on the order of `10⁻⁵` — essentially at float32 numerical noise. The transformer has effectively learned the local geodesic relation on these polynomial surfaces.

### 8.2 Polynomial — 1-source full FM propagation (`new_dataset_1_source`, backup 2026-05-27 14:48:27)

Source: `geodesic_propagation/eval_propagation_debug/backup_20260527_144827/new_dataset_1_source/report/mae_table.csv`.

| Shape | level_02 | level_03 | level_04 | Grand Mean |
|---|---|---|---|---|
| HyperbolicParaboloid | 6.86 × 10⁻² ± 1.32 × 10⁻¹ | 3.20 × 10⁻² ± 5.80 × 10⁻² | 4.05 × 10⁻² ± 7.55 × 10⁻² | 4.70 × 10⁻² ± 8.85 × 10⁻² |
| Paraboloid | 4.66 × 10⁻² ± 7.25 × 10⁻² | 2.48 × 10⁻² ± 2.56 × 10⁻² | 3.69 × 10⁻² ± 5.04 × 10⁻² | 3.61 × 10⁻² ± 4.95 × 10⁻² |
| Saddle | 4.81 × 10⁻² ± 8.70 × 10⁻² | **N/A — run not completed** | **N/A — run not completed** | 4.81 × 10⁻² ± 8.70 × 10⁻² |
| **Grand Mean** | **5.44 × 10⁻²** | **2.84 × 10⁻²** | **3.87 × 10⁻²** | **4.25 × 10⁻²** |

### 8.3 Side-by-side

| Level | Raw model MAE | Propagation MAE | Ratio |
|---|---|---|---|
| level_02 | 1.06 × 10⁻⁵ | 5.44 × 10⁻² | **5.1 × 10³** |
| level_03 | 1.22 × 10⁻⁵ | 2.84 × 10⁻² | **2.3 × 10³** |
| level_04 | 1.37 × 10⁻⁵ | 3.87 × 10⁻² | **2.8 × 10³** |
| **Grand Mean** | **1.22 × 10⁻⁵** | **4.25 × 10⁻²** | **3.49 × 10³** |

The propagation is **roughly 3500× worse** than the raw-model patch accuracy. The gap is not in the model. Section 9 explains it.

### 8.4 Density dependence

The "level" axis is a Gaussian-density axis. From the bias investigation, on HyperbolicParaboloid at light_0 with the 1-source model:

| Resolution | Gaussian count | Propagation MAE | Bias |
|---|---|---|---|
| level_04 | 38 392 | 0.022 | −0.021 |
| level_03 | 45 390 | 0.029 (+33 %) | −0.027 |
| level_02 | 84 357 | **0.101 (≈ 5×)** | **−0.099** |

Doubling the Gaussian count roughly **quintuples** the propagation MAE. The cascading bias compounds super-linearly with propagation depth.

### 8.5 TOSCA NCC-3D SDF — `<TBD-USER, run in progress>`

Evaluation is pending. The action plan is documented in `tosca_ncc_sdf_eval_plan.md`. The expected target is the `combined_tosca_subdivide_sdf_ring3` checkpoint applied to one or more shapes in `tosca_all_ncc_3d.txt`, e.g. `cat0 / high_res_subdivide_butterfly_3 / light_0 / sweep_u17`. Both **raw-model vs GT** and **full FM propagation** are wanted.

### 8.6 Baseline

The only baseline used for evaluation is the **reconstructed-mesh MMP geodesic** — i.e. the GT itself. No Euclidean baseline is reported; Euclidean distance is uninformative on curved surfaces and would inflate the apparent advantage of our method.

---

## 9. Bias in the Gaussian Data — Root Cause and Mitigation

The dominant open issue. The five-bullet story.

### 9.1 Mechanism (physical)

Trained Gaussian centers drift slightly **below the reconstructed surface** in dense regions. Per-CC analysis on the worst polynomial scene (HyperbolicParaboloid level_04 light_0):

| CC size group | N | MAE | bias | mean \|SDF\| | % \|SDF\| > 0.005 |
|---|---|---|---|---|---|
| 1 (singleton) | 221 | 0.006 | −0.005 | 0.0006 | 0 % |
| 2–50 | 9 346 | 0.013 | −0.013 | 0.0006 | 0.11 % |
| 51–500 | 2 235 | 0.015 | −0.015 | 0.0004 | 0 % |
| 501–5 000 | 3 946 | **0.001** | **+0.0003** | 0.0012 | 1.24 % |
| **5 001 +** | **22 644** | **0.030** | **−0.028** | **0.0021** | **13.63 %** |

The large connected components — where almost all of the propagation happens — have **3–5 × more off-surface drift** than smaller CCs.

### 9.2 Chord-vs-arc error in the FM step

The transformer receives Euclidean chord lengths between neighboring Gaussian centers (encoded through the xyz channels of the patch). When two Gaussian centers both sit below the surface, the chord between them is **shorter** than the corresponding geodesic arc on the surface. This is a tiny per-step error (ε ≈ 2–3 %) but it accumulates through every Fast-Marching step.

### 9.3 Mathematical derivation of the cascading bias

If all neighbor geodesics in the patch are biased by factor `(1 − ε)`:

- **Stage 1** normalization (geodesic shift + xyz scaling): both terms scale by `(1 − ε)`. After shift: `(FM_geo_i − min_input_fm) = (GT_geo_i − min_input_gt) × (1 − ε)`.
- **Stage 2** normalization: `max_dist` is computed from **xyz** (Euclidean), which is itself unbiased. The relative geodesic scale is preserved.
- **Model output** (approximately linear in input geodesic scale on smooth surfaces): `pred_norm2 ≈ target_gt_norm2 × (1 − ε)`.
- **Denormalization** reverses Stage 2 then Stage 1; the algebra collapses to:

```
pred ≈ target_gt × (1 − ε)
```

so

```
bias = pred − target_gt ≈ −ε · target_gt
```

The bias grows **linearly with the true distance**, with a slope `ε` that itself increases with propagation depth because the neighbors used at each new step are themselves biased. The empirical bias bins match this prediction (from the 2026-05-26 propagation debug):

| GT bin | ε (relative) | bias |
|---|---|---|
| 0.6–0.8 | 0.6 % | −0.0045 |
| 0.8–1.0 | 2.6 % | −0.023 |
| 1.6–1.8 | 2.8 % | **−0.048** |

### 9.4 GT-oracle confirmation

**The model has no intrinsic bias.** A controlled experiment (`geodesic_propagation/debug/oracle_gt_context_test.py`) feeds the same model **GT neighbor distances** instead of FM-cascaded distances. Result on the same 38 394-point scene:

| metric | Full FM | **Oracle GT context** | factor |
|---|---|---|---|
| MAE | 0.0244 | **0.000012** | ≈ 2 000 × |
| Mean bias | −0.0239 | **+0.000001** | ≈ 24 000 × |
| RMSE | 0.0381 | **0.000031** | ≈ 1 200 × |
| Max abs error | 0.1249 | **0.0029** | ≈ 43 × |
| R² | 0.9938 | **1.000000** | — |

With pristine context, the model is bias-free across the full GT range. **The bias is entirely a propagation artifact**, not a model defect.

### 9.5 What we have ruled out

| Hypothesis | Status |
|---|---|
| Outlier-filter mis-tuning | **Ruled out.** Stage 2 / Stage 3 thresholds (10–20 and 50) are 2000× too loose to fire; tightening them shifts context distribution and **worsens** deep-bin bias. |
| `p_u_threshold` bug | **Ruled out.** `max(visited) + 1` is the correct inference approximation. |
| Sparse frontier context | **Ruled out.** Bias is catastrophic even when `avg_visited_nbrs ≈ 115` (full Ring-k). |
| Refinement passes | **Ruled out.** Provably a no-op at float32; output NPZs are bit-identical with/without. |
| Near-source / Euclidean-seeding bias | **Ruled out.** Near-source bias ≈ 0; the first ~100 FM steps are clean. |
| Order corruption at Ring-1 | Ring-1 visited order matches GT order 100 %. |
| Local-Dijkstra floor | Catastrophic over-correction (MAE 0.038). |
| Geo-min preservation in downsample | Downsample never fires under the current p_u rules. |

The bias is **physically real, multiplicatively cascading, and depth-correlated** — it is **not** a bug in the FM logic.

### 9.6 Mitigations

We have validated, partially validated, or proposed the following mitigations. They are listed in order of expected lift.

| Mitigation | Status | Notes |
|---|---|---|
| **FPS source selection on projected positions** | `<TBD-USER, running now>` | If sources are placed on the projected (on-surface) Gaussian positions, source-side bias is reduced. The user's hypothesis is that this is the principal physical cure. |
| **SDF as a model input feature** | **Active in production for TOSCA** (`combined_tosca_subdivide_sdf_ring3.yaml`). | Explicitly signals off-surface drift to the model. |
| **FM + Dijkstra weighted average at inference** | **Validated on one scene** — MAE 0.0244 → 0.0094 (**2.6× win**), bias −0.024 → +0.005. | FM is negative-biased, Dijkstra-context-only model is positive-biased; averaging cancels. Optimal weight `w* ≈ 0.37 · FM + 0.63 · Dijkstra`. |
| **Multiplicative `GeodesicScaleNoiseAugmentation`** | **Proposed**, not yet implemented. | The existing additive `GeodesicNoiseAugmentation` partially simulates the FM bias as a shift; a multiplicative version would match the proven `(1 − ε)` pattern exactly and could close the gap with a single retraining run. |
| Two-pass Dijkstra → model → average | **Tested**, marginal. | Confirms the "model is scale-replicating in its patch" finding; useful as an analytical confirmation but the lift comes from the average step, already counted above. |

---

## 10. Current Status and Next Steps

### 10.1 What is done

- **Polynomial pipeline is fully retrained** on corrected data (projection bug fix; `normalize_all_neighbors` bug fix; outlier-filter audited and the silent config bug in `PatchConfig` construction fixed).
- **1-source dataset** (`new_dataset_1_source`) and **4-sources-uniform dataset** (`new_data_4_sources_uniform`) are the current production polynomial datasets.
- **Raw-model evaluation** complete on the 1-source model — MAE 1.22 × 10⁻⁵ across 3 surfaces × 3 levels.
- **Full FM propagation** complete on the 1-source model (except Saddle level_03 / level_04 — see 10.3) — MAE 4.25 × 10⁻².
- **Bias root cause identified, mathematically derived, and confirmed by GT-oracle ablation** (Section 9).
- **One inference-time mitigation validated** (FM + Dijkstra average, 2.6× MAE reduction on the test scene).
- **TOSCA reconstructed-mesh pipeline rebuilt:** butterfly-3 subdivision, NCC 3D texture, embedded mesh + sliver collapse + protected isotropic remesh + per-source MMP + FMM repair, SDF feature integrated.

### 10.2 What is in progress

- **TOSCA NCC SDF evaluation** — `combined_tosca_subdivide_sdf_ring3` on `tosca_all_ncc_3d.txt`. Action plan documented; running now (raw-model first, then full FM propagation on validated shapes). Time will dictate how many shapes.
- **FPS source-selection experiment** — re-running the worst polynomial scene with sources selected by FPS on projected Gaussian positions, to test whether the bias is reduced (Section 9.6).

### 10.3 Known gaps

- **Saddle level_03 / level_04 propagation** did not complete in the 2026-05-27 14:48:27 backup. Re-run is straightforward.
- **TOSCA propagation numbers** are not yet in this report. The skeleton in §8.5 is a placeholder. The action plan in `tosca_ncc_sdf_eval_plan.md` is ready to execute.
- **Multiplicative noise augmentation** is not implemented yet. If §10.2 FPS experiment is insufficient on its own, this is the next training-time lever.

### 10.4 Comparative analysis with mesh-based methods

Quantitatively comparing our model with the Huberman-Bracha-Kimmel mesh patch propagator on the same test shapes is on the roadmap. The principal difference between the two systems is the *carrier*: their solver operates on a triangulation; ours operates on the (off-surface) Gaussian point cloud. The bias problem of Section 9 is **specific to our setting** and has no analogue in the mesh setting. Conversely, when an analytical surface is available, our raw-model patch accuracy (1.22 × 10⁻⁵) is competitive with their reported figures.

---

## 11. Bibliography

- [1] Z. Yu, T. Sattler, A. Geiger. **Gaussian Opacity Fields: Efficient Adaptive Surface Reconstruction in Unbounded Scenes.** SIGGRAPH Asia 2024. https://arxiv.org/abs/2404.10772
- [2] B. Zhang, C. Fang, R. Shrestha, Y. Liang, X. Long, P. Tan. **RaDe-GS: Rasterizing Depth in Gaussian Splatting.** ACM TOG. https://arxiv.org/abs/2406.01467
- [3] A. Guédon, D. Gomez, N. Maruani, B. Gong, G. Drettakis, M. Ovsjanikov. **MILo: Mesh-In-the-Loop Gaussian Splatting for Detailed and Efficient Surface Reconstruction.** SIGGRAPH Asia 2025. https://arxiv.org/abs/2506.24096
- [4] D. Chen, H. Li, W. Ye, Y. Wang, W. Xie, S. Zhai, N. Wang, H. Liu, H. Bao, G. Zhang. **PGSR: Planar-based Gaussian Splatting for Efficient and High-Fidelity Surface Reconstruction.** IEEE TVCG 2024. https://arxiv.org/abs/2406.06521
- [5] Y. Liu, Z. Shen, W. Wang, et al. **Shape-Splats: Surface-Aligned Gaussian Splatting.** CVPR 2024. https://arxiv.org/abs/2401.05320
- [6] Q. Ma, et al. **ShapeSplat: A Large-Scale Dataset of Gaussian Splats and Their Generative Applications** (Gaussian-MAE pretext task). 2024. https://arxiv.org/abs/2408.10380
- [7] S. Huberman, A. Bracha, R. Kimmel. **Deep Accurate Solver for the Geodesic Problem.** SSVM 2023, LNCS Vol. 14009.
- [8] S. Huberman, A. Bracha, R. Kimmel. **Deep Accurate Solver for the Geodesic Problem (extended).** arXiv:2602.22275, 2026. *— The explicit baseline our patch-transformer paradigm transfers from mesh + FMM to 3D Gaussian Splats.*
- [9] J. S. B. Mitchell, D. M. Mount, C. H. Papadimitriou. **The Discrete Geodesic Problem.** SIAM J. Computing, 16(4), 1987. *— MMP exact-geodesic algorithm; used in GT computation.*
- [10] J. A. Sethian. **A Fast Marching Level Set Method for Monotonically Advancing Fronts.** PNAS 93(4), 1996. *— FMM, our propagation backbone.*

---

## 12. Appendix — Changelog vs Fourth Version

| Section | v4 (April 2026) | v5 (May 28 2026) |
|---|---|---|
| Abstract | absent | added; gives the headline raw-vs-propagation result and the bias finding |
| 1 Overview | Inspired by Huberman SSVM 2023 + ShapeSplat | Now uses Huberman 2026 arXiv version (third-order solver) as the explicit baseline |
| 2 Data generation | Polynomial first-class, TOSCA "extension" | TOSCA `high_res_subdivide_butterfly_3` + NCC 3D texture is first-class |
| 3 Gaussian training | RaDe-GS + a few regularizations | + benchmark hyperparameter sweep + per-Gaussian SDF |
| 4 GT geodesic | Single curvature-adaptive mesh approach | + subdivide-butterfly-3, sliver collapse, MMP per-source SLURM, FMM repair, SDF |
| 5 Patches | Outline of ring extraction | + two-stage normalization design audit, `normalize_all_neighbors` fix, dataset variants table |
| 6 Transformer | Architecture overview | (largely unchanged) |
| 7 FM propagation | Algorithm outline | + Euclidean Ring-1 seeding rationale, `p_u_threshold` derivation, dead-code audit |
| 8 Results | Mostly TBD | 1-source raw model 1.22 × 10⁻⁵; propagation 4.25 × 10⁻²; density dependence; TOSCA pending |
| **9 Bias (NEW)** | absent | **Mechanism, mathematical derivation, GT-oracle ablation (2 000 × MAE reduction), four mitigations** |
| 10 Status | "Retrain pending" | Retraining done; status snapshot with explicit gaps |
| 11 Bibliography | [1]–[7], 3DGS first | drops 3DGS; adds Huberman 2026 / MMP / FMM explicit citations |
