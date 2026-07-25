# Project Status Update: Geodesic Distance Prediction on Gaussian Splats — Fifth Version (DRAFT, 2026-05-28)

> **Authoring note (for NotebookLM and reader).** This is the **skeleton** that supersedes the fourth-version DOCX (April 2026). Every section is marked with one of:
>
> - **`<KEEP-AS-IS>`** — content from fourth-version is still valid (NONE in this draft per user — fourth-version is "only a base")
> - **`<REWRITE>`** — section must be rewritten using new findings (subdivide-mesh / NCC / SDF / 1-source vs 4-source-uniform / bias root cause / patch propagator paper)
> - **`<TBD-USER>`** — depends on results the user is still running (TOSCA NCC SDF eval, FPS-source bias test)
> - **`<TBD-CLAUDE>`** — Claude will fill in once the NotebookLM cited Q&A is run

Rotem Shezaf  
May 2026

---

## Table of Contents

1. Project Overview  `<REWRITE>`
2. Synthetic COLMAP Data Generation Pipeline  `<REWRITE>`
3. Gaussian Splat Training  `<REWRITE>`
4. Ground-Truth Geodesic Distance Computation  `<REWRITE>` (now: subdivide-butterfly-3, NCC 3D texture, sliver collapse, MMP + FMM repair, SDF)
5. Gaussian Neighborhood Patch Extraction  `<REWRITE>` (now: two-stage normalization, `normalize_all_neighbors` fix, `new_data_1_source` vs `new_data_4_sources_uniform`)
6. Gaussian Patch Transformer for Geodesic Distance Prediction  `<REWRITE>`
7. Fast Marching Geodesic Propagation  `<REWRITE>` (now: Euclidean ring-1 seeding, cascading-bias root cause)
8. Results  `<TBD-USER + REWRITE>`
9. Bias in the Gaussian Data — root cause and mitigation  `<REWRITE>` (new section)
10. Current Status and Next Steps  `<REWRITE>`
11. Bibliography  `<REWRITE>` (drop [1] 3DGS per user; add Huberman 2026 arXiv version; keep [2]–[7])

---

## 1. Project Overview  `<REWRITE>`

`<TBD-CLAUDE>` — One paragraph re-framing the work after Huberman et al. 2026 (Deep Accurate Solver for the Geodesic Problem, arXiv 2602.22275) became the explicit baseline / inspiration. Mention that:
- The Huberman patch propagator was developed for **meshes** with FMM and a learned local solver.
- Our contribution is **transferring** that paradigm to **3D Gaussian Splats**, where the underlying surface is implicit (no mesh during inference) and centers may drift off the true surface — a key complication.

---

## 2. Synthetic COLMAP Data Generation Pipeline  `<REWRITE>`

`<TBD-CLAUDE>` — Cover:
- Polynomial pipeline: `GenerateData/GenerateRawPolynomialMesh.py` → `create_synthetic_colmap_dataset_from_mesh.py`
- TOSCA pipeline: `preprocess_tosca.py` → **`high_res_subdivide_butterfly_3`** (the subdivision is new, not in v4) → `create_synthetic_colmap_dataset_from_mesh_tosca.py`
- **NCC 3D texture** (new): `ncc_3d_texture` directory — texture choice that improves Gaussian-to-surface alignment vs `blue_texture`

---

## 3. Gaussian Splat Training  `<REWRITE>`

`<TBD-CLAUDE>` — Cover RaDe-GS base training; PGSR multi-view regularization; depth distortion loss; pruning of large Gaussians; tuned hyperparameters via the **`benchmark_tmux_ncc3d.sh`** sweep (new since v4). `sweep_uXX` selection per shape.

---

## 4. Ground-Truth Geodesic Distance Computation  `<REWRITE>`

### 4.1 Polynomial track  `<REWRITE>`
- Curvature-adaptive mesh from analytical surface
- Gaussian projection + Delaunay insertion + refinement
- MMP/VTP on the constructed mesh

### 4.2 TOSCA track (new pipeline)  `<REWRITE>`
- **√3 / Butterfly-3 subdivision** of the TOSCA mesh (`high_res_subdivide_butterfly_3`) to overcome the ~25k-vertex TOSCA bottleneck.
- Sliver-triangle collapse (`collapse_slivers_and_remap.py`) before MMP — slivers cause MMP to hang.
- **Protected isotropic remesh** (CGAL) preserving Gaussian-anchor vertices.
- **MMP per source** as separate SLURM jobs (~32 sources × 24h each); merge → `gt_geodesic.npz`.
- **FMM repair** for any orphan Gaussians (`geodesic_remesh_orphan_fix.py`).
- **Validation**: `scripts/tosca/subdivide/geodesic/step7b_validate_2026-05-22.py` — must show 0 sentinel rows + symmetric `gt_geodesic.npz`.

### 4.3 Per-Gaussian SDF (new)  `<REWRITE>`
- `calculate_sdf.py` / `calculate_centers_sdf.py` computes the signed distance of each Gaussian center to the implicit surface.
- Used as a model input feature in the **SDF-variant** configs (`combined_tosca_subdivide_sdf_ring3`).
- Rationale: explicitly signals off-surface drift to the model (see Section 9, bias).

---

## 5. Gaussian Neighborhood Patch Extraction  `<REWRITE>`

`<TBD-CLAUDE>` — Cover:
- 3-ring KNN neighborhoods (Ring-1 = KNN, Ring-2 = neighbors of Ring-1, etc.); **asymmetric** (`KNN[A]∋B ⇏ KNN[B]∋A`).
- **Two-stage normalization** (training and inference identical, audited 2026-05-26):
  - **Stage 1** (at patch-gen time): geodesic shift by `min_input`; spatial scaling by per-point NN mean distance.
  - **Stage 2** (at loader time): min-max, xyz centering, max-dist scaling.
  - `mask_constant = -20.0`.
- **`normalize_all_neighbors` bug** (fixed 2026-05-24): `get_item_from_raw` was missing the `normalize_all_neighbors` kwarg to `GaussianPatchCanonicalRotate`. Fixed.
- **`new_data_1_source`** vs **`new_data_4_sources_uniform`** datasets: difference is how many GT sources contribute training patches per shape (1 vs 4 uniformly distributed by FPS).

---

## 6. Gaussian Patch Transformer  `<REWRITE>`

`<TBD-CLAUDE>` — Architectural overview, summarized from `models/GaussianPatchTransformer.py`, `models/transformer.py`, `models/train_gaussian_patch_transformer.py`:
- Positional encoding: sorted-neighbor sinusoidal indices (chosen) vs 3D spatial / mixed.
- Token embedding: MLP (chosen) vs Conv1d / residual MLP.
- Pooling: masked max+mean concat.
- Loss: MSE + log-MSE (chosen).
- **Attention mask**: `geo > target` → masked (monotonicity).
- **`SparseContextDropout` with `use_r1_min`**: only drops neighbors with `geo ≥ r1_min_val` so the closest-ring context is always preserved — matches the FM scenario where nearby neighbors are visited first.
- Variants implemented (geodesic, geodesic_enc_dec, split, split_enc_dec); `<TBD-USER>` which variant is the current production model for the 5th-version comparison.

---

## 7. Fast Marching Geodesic Propagation  `<REWRITE>`

`<TBD-CLAUDE>` — From `geodesic_propagation/CLAUDE.md`, `DIAGNOSIS.md`, and the new May-26 debug report:
- Priority-queue FM with **batched local-solver** (transformer) updates.
- **Ring-1 source neighbors are seeded with Euclidean distance** — model is unreliable when only 1 neighbor is visited; near-source Euclidean ≈ geodesic (0–3% error).
- **Reverse neighbor map** maintained because KNN is asymmetric.
- **`p_u_threshold = max(visited_dists) + 1`** at inference — equivalent to "all visited = valid" because for a wavefront point P, all neighbors with `FM_dist ≤ FM_dist[P]` have already been popped.
- Dead code removed (2026-05-26): floor check in main loop; skip guard in `_update_wavefront_for_points`; orphaned `_normalize_xyz_geodesic` body in `gaussian_dataset.py`; `_get_current_normalization` in `input_builder.py`. No behavior change.

---

## 8. Results  `<TBD-USER + REWRITE>`

### 8.1 Polynomial — 1-source raw model (`new_dataset_1_source`)

Reference: `geodesic_propagation/eval_output/new_dataset_1_source/report/mae_table.csv`

| Shape | level_02 | level_03 | level_04 | Grand Mean |
|---|---|---|---|---|
| HyperbolicParaboloid | 7.55e-06 ± 9.94e-06 | 9.66e-06 ± 1.58e-05 | 1.06e-05 ± 2.58e-05 | 9.28e-06 ± 1.72e-05 |
| Paraboloid | 1.74e-05 ± 4.29e-05 | 1.85e-05 ± 7.69e-05 | 2.12e-05 ± 1.72e-04 | 1.90e-05 ± 9.72e-05 |
| Saddle | 6.92e-06 ± 8.57e-06 | 8.56e-06 ± 1.48e-05 | 9.25e-06 ± 2.26e-05 | 8.24e-06 ± 1.53e-05 |
| **Grand Mean** | **1.06e-05** | **1.22e-05** | **1.37e-05** | **1.22e-05** |

Headline: **raw-model MAE ≈ 1.22e-05** across all surfaces × levels.

### 8.2 Polynomial — 1-source full FM propagation (`new_dataset_1_source`, backup 20260527_144827)

Reference: `geodesic_propagation/eval_propagation_debug/backup_20260527_144827/new_dataset_1_source/report/mae_table.csv`

| Shape | level_02 | level_03 | level_04 | Grand Mean |
|---|---|---|---|---|
| HyperbolicParaboloid | 6.86e-02 ± 1.32e-01 | 3.20e-02 ± 5.80e-02 | 4.05e-02 ± 7.55e-02 | 4.70e-02 ± 8.85e-02 |
| Paraboloid | 4.66e-02 ± 7.25e-02 | 2.48e-02 ± 2.56e-02 | 3.69e-02 ± 5.04e-02 | 3.61e-02 ± 4.95e-02 |
| Saddle | 4.81e-02 ± 8.70e-02 | **N/A (not completed)** | **N/A (not completed)** | 4.81e-02 ± 8.70e-02 |
| **Grand Mean** | **5.44e-02** | **2.84e-02** | **3.87e-02** | **4.25e-02** |

Headline: **propagation MAE ≈ 4.25e-02** — three to four orders of magnitude worse than the raw-model patch accuracy. This is the **cascading-bias problem** documented in Section 9. Saddle level_03 / level_04 are marked N/A because the run did not complete.

### 8.3 TOSCA NCC SDF — `<TBD-USER>`

Pending: user to launch evaluation on `combined_tosca_subdivide_sdf_ring3` config. See [TOSCA NCC SDF eval action plan](tosca_ncc_sdf_eval_plan.md). Aim: both raw-model-vs-GT and full FM propagation, on as many shapes from `tosca_all_ncc_3d.txt` as time allows.

### 8.4 Baseline note  `<KEEP-AS-IS-PER-USER>`
Only baseline: **reconstructed mesh MMP/VTP** (the GT geodesic itself). No Euclidean baseline.

---

## 9. Bias in the Gaussian Data — root cause and mitigation  `<REWRITE>` (NEW SECTION)

**User's framing (2026-05-27):** *The bias is expected because the reconstruction surface lies below the true surface. FPS-source sampling will be tested as a mitigation.*

### 9.1 Mechanism (physical)
Trained Gaussian centers sit slightly **below the true reconstructed surface** in dense regions (13.6% of large-CC Gaussians have `|SDF| > 0.005` vs <1.3% for small CCs). When two Gaussian centers below the surface are connected by a chord (Euclidean line in 3D), that chord **under-estimates** the geodesic arc along the curved surface. The FM local solver receives these chord-based neighbor distances as inputs, propagates them, and the under-estimation **compounds multiplicatively** through the FM step chain.

### 9.2 Mathematical model (from `report_eval_propagation_debug_2026-05-26.md` Session 4)
If all neighbor geodesics are biased by factor `(1 − ε)`:
- Stage 1 normalization scales by the same `(1 − ε)` (shift then scale).
- Stage 2 `max_dist` is **xyz-based** (unbiased), so the relative scale is preserved.
- Model output → denormalization → `pred ≈ target_gt × (1 − ε)`.
- Therefore **bias = `−ε · target_gt`**, growing linearly with distance — matching the empirical bins (ε ≈ 0.6% at GT 0.6–0.8, 2.6% at 0.8–1.0, 2.8% at 1.6–1.8).

### 9.3 GT-oracle confirmation (Session 5)
Feeding the same model **GT neighbor context** instead of FM-cascaded context drops MAE from 0.0244 to **0.000012** (≈ 2000×) — the bias is entirely from cascading neighbor errors, not from intrinsic model bias.

### 9.4 Mitigations
| Mitigation | Status | Where |
|---|---|---|
| FPS source selection (more uniform coverage → less off-surface drift in source neighborhoods) | **`<TBD-USER>` — running now** | new run |
| 4-source-uniform vs 1-source training | Not the comparison we are pushing now (user: "No 4 src uniform") | Side test only |
| SDF as model input feature | **Active for TOSCA** (`combined_tosca_subdivide_sdf_ring3`) | Production |
| `GeodesicNoiseAugmentation` (additive) | Not in current training config | Optional retrain |
| Multiplicative `GeodesicScaleNoiseAugmentation` | Not implemented | Future |
| FM + Dijkstra weighted average at inference (0.4·FM + 0.6·Dijk, MAE 0.0094 vs 0.024) | Validated single-scene, not productionized | Future |

### 9.5 What the bias is **not** (ruled out)
- Outlier filter mistuning — Stage 2/3 thresholds are 2000× too loose to ever fire; tightening them shifts context distribution and **hurts** deep bins.
- p_u_threshold mistake — `max(visited) + 1` is a correct inference approximation.
- Sparse frontier context — bias is large even when avg_visited_nbrs ≈ 115 (full ring-k).
- Refinement passes — provably a no-op at float32 (NPZ outputs are bit-identical with/without).
- Near-source error — bias ≈ 0 in the first ~100 FM steps.

---

## 10. Current Status and Next Steps  `<REWRITE>`

`<TBD-CLAUDE>` — Pull from the user's latest answers plus the eval plan:
1. Complete TOSCA NCC SDF evaluation (both raw + full FM) on `tosca_all_ncc_3d.txt` shapes. Document the issues encountered with subdivide-butterfly-3 mesh (orphan Gaussians, sliver collapse, MMP per-source SLURM jobs, FMM repair).
2. Run FPS-source sampling on polynomial 1-source to test whether better source coverage reduces the bias (user's hypothesis).
3. Optionally test: FM + Dijkstra weighted average at inference (already validated on 1 scene, MAE 2.6× win).

---

## 11. Bibliography  `<REWRITE>`

(Drop [1] Kerbl/3DGS per user instruction. Add Huberman 2026 arXiv version explicitly as the patch-propagator reference.)

- [1] Yu, Z., Sattler, T., & Geiger, A. (2024). **Gaussian Opacity Fields: Efficient Adaptive Surface Reconstruction in Unbounded Scenes.** SIGGRAPH Asia 2024. https://arxiv.org/abs/2404.10772
- [2] Zhang, B., Fang, C., Shrestha, R., Liang, Y., Long, X., & Tan, P. (2024). **RaDe-GS: Rasterizing Depth in Gaussian Splatting.** ACM TOG. https://arxiv.org/abs/2406.01467
- [3] Guédon, A., Gomez, D., Maruani, N., Gong, B., Drettakis, G., & Ovsjanikov, M. (2025). **MILo: Mesh-In-the-Loop Gaussian Splatting.** SIGGRAPH Asia 2025. https://arxiv.org/abs/2506.24096
- [4] Chen, D. et al. (2024). **PGSR: Planar-based Gaussian Splatting for Efficient and High-Fidelity Surface Reconstruction.** IEEE TVCG. https://arxiv.org/abs/2406.06521
- [5] Liu, Y., Shen, Z., Wang, W., et al. (2024). **Shape-Splats: Surface-Aligned Gaussian Splatting.** CVPR 2024. https://arxiv.org/abs/2401.05320
- [6] Ma, Q. et al. (2024). **ShapeSplat: A Large-Scale Dataset of Gaussian Splats and Their Generative Applications** (Gaussian-MAE pretext task). https://arxiv.org/abs/2408.10380
- [7] Huberman, S., Bracha, A., & Kimmel, R. (2023). **Deep Accurate Solver for the Geodesic Problem.** SSVM 2023, LNCS Vol. 14009.
- [8] Huberman, S., Bracha, A., & Kimmel, R. (2026). **Deep Accurate Solver for the Geodesic Problem (extended).** arXiv:2602.22275. — *Local PDF `geodesic_propagation/2602.22275v1.pdf`. This is the explicit baseline our patch-transformer paradigm transfers from mesh+FMM to 3D Gaussian Splats.*
- [9] Mitchell, J. S. B., Mount, D. M., & Papadimitriou, C. H. (1987). **The Discrete Geodesic Problem.** SIAM J. Computing, 16(4). — *MMP exact-geodesic algorithm used in GT computation.*
- [10] Sethian, J. A. (1996). **A Fast Marching Level Set Method for Monotonically Advancing Fronts.** PNAS 93(4). — *FMM, our propagation backbone.*

---

## Appendix: changelog vs fourth version  `<CLAUDE-AUTHORED>`

| Section | v4 (April 2026) | v5 (May 28 2026) |
|---|---|---|
| 1 Overview | Inspired by Huberman SSVM 2023 + ShapeSplat | Now uses Huberman 2026 arXiv version as explicit baseline |
| 2 Data gen | Polynomial only first-class; TOSCA as "extension" | TOSCA `high_res_subdivide_butterfly_3` + NCC 3D texture is first-class |
| 4 GT geodesic | Single curvature-adaptive mesh approach | + subdivide-butterfly-3, sliver collapse, MMP-per-source SLURM, FMM repair, **SDF** |
| 5 Patches | Outline of ring extraction | + two-stage normalization design, `normalize_all_neighbors` bug fix, dataset variants |
| 6 Transformer | Architecture overview | (no major change) |
| 7 FM propagation | Algorithm outline | + Euclidean ring-1 seeding rationale, `p_u_threshold` derivation, dead-code audit |
| 8 Results | Mostly TBD | 1-source raw model: 1.22e-05; propagation: 4.25e-02; TOSCA pending |
| **9 Bias (NEW)** | absent | **Cascading multiplicative bias from off-surface Gaussians; GT-oracle confirms; mitigations listed.** |
| 11 Bibliography | [1]–[7], 3DGS first | drops 3DGS, adds Huberman 2026 / MMP / FMM explicit citations |
