# Geodesic Distance Prediction on Gaussian Splats and Meshes

### A learned local solver for fast, accurate geodesics — on 3D Gaussian Splats and directly on mesh vertices

**Seventh Version — Project Status Report**

Rotem Shezaf
2026-07-13

---

## Abstract

We adapt the deep-learning *neural local solver* paradigm for geodesic-distance computation — introduced for triangle meshes by Huberman, Bracha and Kimmel (SSVM 2023; arXiv:2602.22275, 2026) — to two carriers: **3D Gaussian Splat point clouds**, where the underlying surface is implicit and the carriers (Gaussian centers) drift off-surface, and, new this period, **mesh vertices directly**. A learned **Patch Transformer** predicts geodesic distance inside a local multi-ring patch; a **Fast-Marching** scheme then uses the transformer as its per-step local solver to propagate distances globally.

**The mesh-vertex track is the headline of this version.** On a new multi-level TOSCA benchmark (82 shapes × 7 nested resolutions built from a smooth butterfly-subdivision limit surface [11]), the transformer — using ring-4 topological patches whose neighbourhoods are sorted by a locally-computed **geodesic-from-center** distance and encoded with a **geodesic positional encoding** — is **more accurate than both Fast Marching and the Heat Method at every resolution level**, and approaches (but does not yet reach) the exact VTP polyhedral solver: macro-mean MAE over all (shape, level) evaluations **0.232 (ours)** vs. 0.137 (VTP), 0.564 (FMM), 0.844 (Heat). The measured convergence rate of the error with mean edge length h is ≈ **O(h^1.4)** — roughly double the measured order of first-order FMM (≈ h^0.7), though still below the O(h³) target. The switch from Euclidean to geodesic neighbour ordering and positional encoding is the single change that produced this jump in accuracy (see Discussion).

On the **Gaussian-splat track**, results remain mixed. The local solver is essentially exact (raw patch-level MAE **1.22 × 10⁻⁵** on the polynomial benchmark; a GT-oracle ablation confirms the architecture), but global propagation is inflated by two coupled obstacles with a single root cause: *the Euclidean neighbour graph and Euclidean positional encoding diverge from the true geodesic structure of the surface*, producing an accumulated off-surface chord bias and wavefront "jumps" across contact regions. An opacity-field SDF feature was extracted and stabilizes the raw model on TOSCA (MAE 2.6 × 10⁻²), but propagation on self-contact poses is still dominated by jumps — the mesh-track result is direct evidence that replacing Euclidean constructs with geodesic ones is the right fix.

The immediate next steps are: (1) a **sphere benchmark** with analytic ground truth — mandatory before further model iterations; (2) cleaner meshes (obtuse-triangle control via curvature-aware decimation and isotropic remeshing — already incorporated in the new dataset); (3) **local MMP** instead of FMM inside patches; (4) **Mahalanobis + recursive KNN** neighbour selection for Gaussians; and (5) a **Laplacian-eigenvector positional encoding** per patch.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Background and Related Work](#2-background-and-related-work)
3. [Why Geodesics on Gaussian Splats Are Hard](#3-why-geodesics-on-gaussian-splats-are-hard)
4. [Method — Gaussian-Splat Track](#4-method--gaussian-splat-track)
5. [Method — Mesh-Vertex Track](#5-method--mesh-vertex-track)
6. [Results — Gaussian-Splat Track](#6-results--gaussian-splat-track)
7. [Results — Mesh-Vertex Track](#7-results--mesh-vertex-track)
8. [Discussion](#8-discussion)
9. [Next Steps](#9-next-steps)
10. [Status Summary](#10-status-summary)
11. [Bibliography](#11-bibliography)
12. [Appendix A — Changelog vs Sixth Version](#appendix-a--changelog-vs-sixth-version)
13. [Appendix B — Mesh Dataset Implementation Details](#appendix-b--mesh-dataset-implementation-details)
14. [Appendix C — Full Mesh-Track Tables and Additional Figures](#appendix-c--full-mesh-track-tables-and-additional-figures)

---

## 1. Project Overview

This project computes **geodesic distances with a learned local solver** inside a Fast-Marching propagation scheme. Huberman, Bracha and Kimmel proposed a *deep accurate solver for the geodesic problem* on meshes: a network trained on a small family of 2nd-order polynomial surfaces acts as a higher-order local solver inside Fast Marching, reaching third-order accuracy in the arXiv extension. This work extends that paradigm in two directions, which are now **two equally-weighted tracks**:

- **The Gaussian-splat track** transfers the paradigm to **3D Gaussian Splats** — a photo-realistic, mesh-free 3D primitive where the surface is implicit and the carriers (Gaussian centers) drift off-surface. The local solver is a Transformer that reads the splat neighbourhood (inspired by ShapeSplat), with no explicit mesh at inference time. Data: a synthetic **Polynomial** benchmark and a rebuilt **TOSCA** pipeline.
- **The mesh-vertex track** (new headline) runs the **same Transformer directly on mesh vertices** with xyz-only features, on a purpose-built multi-level TOSCA benchmark. Vertices lie on the surface and neighbourhoods come from mesh topology, so the two splat-specific failure modes (off-surface bias, Euclidean-KNN jumps) vanish by construction — making this the cleanest head-to-head against the classical solvers (FMM, Heat Method, exact VTP) and against Huberman et al.'s learned polyhedral update.

The empirical story of this version: **on meshes, the transformer already beats the classical fast solvers (FMM, Heat) at every resolution and closes most of the gap to exact VTP**; the decisive ingredient was replacing Euclidean neighbour ordering/encoding with **geodesic** ones. On splats the local solver remains essentially exact while propagation is still gated by the Euclidean-geometry failure modes — and the mesh-track result now tells us exactly which repair to prioritize.

---

## 2. Background and Related Work

### 2.1 Geodesics: exact vs. fast

A geodesic is the shortest path between two points *along a surface* — the curved-space analogue of Euclidean distance. Classical families on meshes:

- **MMP / VTP (exact).** The distance wavefront is propagated face-by-face; each edge carries "windows" (intervals of exact distance) pushed into neighbouring triangles. Exact on the polyhedron, but O(n² log n) worst case — heavy on large meshes.
- **Fast Marching (FMM).** Solves the Eikonal equation |∇u| = 1 with an upwind, monotone front in O(n log n), but is only first-order accurate.
- **Heat Method.** Solves two sparse linear systems (heat diffusion + Poisson); very fast after factorization, but accuracy depends on the time-step and mesh conditioning, and the factorization itself can fail on ill-conditioned Laplacians (we observe this in §7).

![](figures/sixth_version/slide02_img1.png)
*Figure 1 — Geodesic distance level-sets (wavefronts) on a surface. MMP (Mitchell, Mount & Papadimitriou 1987); Fast Marching (Sethian 1996).*

### 2.2 A deep, accurate geodesic solver

Huberman, Bracha and Kimmel replace the classical polyhedral update with a **learned local solver**: a network is the per-step solver inside Fast Marching. The method bootstraps coarse-to-fine — ground-truth distances are produced on a finely-sampled mesh with an accurate scheme, then used to train the network to a higher-order local update. Our contribution makes that solver a Transformer and moves it to splats and to general mesh vertices.

![](figures/sixth_version/slide03_img1.png)
*Figure 2 — Bootstrapping a learned solver: smooth surface → fine sampling → 2nd-order MMP mesh → learned (NN) update on geodesic level-sets (Huberman, Bracha & Kimmel, SSVM 2023; arXiv:2602.22275).*

### 2.3 3D Gaussian Splatting

3D Gaussian Splatting (Kerbl et al. 2023) represents a scene as anisotropic 3D Gaussians optimized by differentiable rasterization — a photo-realistic, **mesh-free** representation.

![](figures/sixth_version/slide04_img1.png)
*Figure 3 — 3D Gaussian Splatting volume rendering (Kerbl, Kopanas, Leimkühler & Drettakis 2023).*

### 2.4 Clean geometry from splats: RaDe-GS

Vanilla 3DGS optimizes *appearance*, not geometry. **RaDe-GS** (Zhang et al. 2024) adds rasterization-aware depth regularization; for TOSCA we additionally use a distortion loss and depth-normal consistency (PGSR-style).

![](figures/sixth_version/slide06_img1.png)
*Figure 4 — RaDe-GS depth/normal regularization for cleaner splat geometry (Zhang et al. 2024; depth/normal regularization follows PGSR, Chen et al. 2024).*

### 2.5 Surface extraction: marching tetrahedra on an opacity field

Gaussian Opacity Fields (Yu, Sattler & Geiger 2024) extract a mesh by Marching Tetrahedra on the opacity field; the same machinery is reused to compute the per-Gaussian SDF feature (§4.3).

![](figures/sixth_version/slide08_img1.png)
*Figure 5 — Marching Tetrahedra on the opacity field; binary search refines the surface crossing (Yu, Sattler & Geiger 2024).*

### 2.6 Learning from Gaussian parameters: ShapeSplat

ShapeSplat (Ma et al. 2024) trains a model directly on Gaussian-splat parameters via a Gaussian-MAE pretext task — the precedent for a network that reads splat parameters, and the inspiration for our patch-transformer design.

![](figures/sixth_version/slide09_img1.png)
*Figure 6 — ShapeSplat: learning directly on Gaussian-splat parameters (Ma et al. 2024).*

### 2.7 Butterfly subdivision with a smooth limit surface

The mesh-track benchmark requires a *continuous, smooth* high-resolution reference surface from which all coarser levels are derived. We use a **modified butterfly subdivision scheme** in the spirit of Jeong, Yang and Yoon [11], who construct a butterfly variant achieving **C² limit smoothness and fourth-order accuracy** on regular triangular meshes. Our builder runs a tension-controlled butterfly (ω = 0.4, approximating rather than interpolating) that produces a smooth ~1–3.5M-vertex limit-level mesh ("level 0") per shape; only designated source vertices are pinned exactly (§5.1, Appendix B).

### 2.8 Positional encodings beyond Euclidean coordinates

Our geodesic positional encoding (§5.3) replaces the Euclidean neighbour rank/coordinates with distances measured *on the surface*. After developing this idea we found it is closely related, in spirit, to graph-rewiring with positional encodings (Brüel-Gabrielsson, Yurochkin & Solomon, arXiv:2201.12674 [12]), where non-local structure is injected into an attention model through the encoding rather than the architecture — the idea here was **developed independently**, with the reference found afterwards.

---

## 3. Why Geodesics on Gaussian Splats Are Hard

Four properties make the splat setting fundamentally harder than the mesh case — and they foreshadow the two propagation failure modes analysed in §8:

- **No mesh.** Classical MMP/FMM have nothing to march over; the local solver must be defined on a raw point cloud.
- **Gaussians sit off the true surface.** The α-rendered surface is systematically below the real surface in most regions, so a straight chord between two below-surface centers under-estimates the true surface arc *(→ the bias problem)*.
- **Uneven sampling.** Gaussian density varies wildly; a Euclidean-KNN neighbour graph can wire together points that are physically close but geodesically far *(→ the jumping problem)*.
- **No ground-truth scale cue.** From positions alone the model cannot tell how far off-surface it is — unless handed an explicit SDF feature.

The mesh-vertex track (§5) removes the first three by construction, which is precisely what makes it the controlled experiment for the solver itself.

---

## 4. Method — Gaussian-Splat Track

*(Condensed from the sixth version; unchanged this period except where noted.)*

### 4.1 End-to-end pipeline

```
Render COLMAP dataset → train RaDe-GS splats (+ per-Gaussian SDF) →
GT geodesic on the refined mesh → extract 3-ring patches →
train Gaussian Patch Transformer →
Fast-Marching propagation with the transformer as local solver
```

![](figures/sixth_version/slide11_img1.png)
*Figure 7 — End-to-end pipeline, from synthetic COLMAP rendering to Fast-Marching propagation.*

### 4.2 Data

**Polynomial track:** three analytic surfaces (Paraboloid, Saddle, HyperbolicParaboloid) at three resolutions, five lighting variants. **TOSCA track:** butterfly-3-subdivided meshes (1M–3M vertices) rendered with an NCC-3D texture; 8 animal/human families, 11 (shape, pose) instances evaluated. Splats trained with RaDe-GS (+depth-distortion, PGSR regularization on TOSCA).

### 4.3 The two SDFs (do not conflate)

- **Polynomial "SDF bias"** — a *measurement*: signed distance of each center to the true analytic surface, used as evidence of off-surface drift (§6.3); not a model input.
- **TOSCA SDF** — a model *feature*: signed distance to the opacity-field surface α = τ probed along the Gaussian's normal axis (Mode A, α-crossing); input to the TOSCA transformer.

### 4.4 Ground-truth geodesics

**Polynomial:** exact orthogonal projection of centers onto the analytic surface, local Delaunay insertion, iterative refinement, MMP/VTP. **TOSCA:** CGAL-embed Gaussians as mesh vertices in the subdivided mesh, collapse slivers, protected isotropic remesh, MMP per source on SLURM, merge + repair, validate (symmetry, triangle inequality).

### 4.5 Patches, transformer and propagation

For each target center: Ring-1 = K nearest centers, Ring-2 = KNN of Ring-1, Ring-3 = KNN of Ring-2 (dedup, ≤128 neighbours, adaptive K). Each neighbour carries xyz, geodesic-from-source (label at training / FM estimate at inference), a visited mask, and optionally the SDF. Two-stage normalization (patch-generation-time shift+scale; load-time min-max + xyz centering + max-dist scaling) is audited identical between training and inference. The transformer (see §5.4 for the shared architecture) is wrapped in Fast Marching: Euclidean seeding of the source's ring-1, wavefront expansion, batched GPU model calls, priority-queue updates, reverse-neighbour map for KNN asymmetry.

---

## 5. Method — Mesh-Vertex Track

The mesh-vertex track predicts geodesics **directly on mesh vertices** with **xyz-only** features — no Gaussian splatting, no rendering, no embedding. It is a pure-geometry setting: the carrier is exact, so any remaining error belongs to the solver and the propagation scheme. This section describes the pipeline at a functional level; full implementation detail is in Appendix B.

### 5.1 Multi-level benchmark construction

Each TOSCA shape is turned into a **7-level resolution ladder** sharing one smooth reference surface:

1. **Smooth limit surface (level 0).** The raw TOSCA mesh is refined by a tension-controlled **butterfly subdivision** variant (ω = 0.4; cf. [11]) to a ~1–3.5M-vertex mesh. This is the *reference surface*: all coarser levels live exactly on it, and ground truth is computed once on it.
2. **Nested decimation ladder (levels 1–7).** The reference is decimated by **quadric-error-metric (QEM) half-edge collapse** restricted to *vertex subsets* — every level's vertices are an exact subset of level 0, so they lie on the reference surface by construction. Decimation proceeds **level-to-level in a gentle cascade** (each level from the previous finer one, ×2 vertex steps: 217,600 → 108,800 → … → 3,400), with per-level quality floors and a cleanup pass that removes topological shortcut edges (edges that tunnel across thin features and would corrupt geodesic supervision). This design directly addresses the **obtuse-triangle problem**: aggressive one-shot decimation produces degenerate/obtuse triangles that impair numerical schemes such as FMM, whereas the cascade + curvature-aware quality control keeps sliver fractions ≤ 0.7% (mean 0.12%).
3. **Ground truth.** 64 farthest-point-sampled source vertices are **pinned exactly at every level**. Exact **VTP** geodesics are computed once on level 0; every coarser level receives the distances by **barycentric transfer** (each vertex lies on a level-0 triangle) with exact override at the pinned sources. Sparse VTP unreachable-vertex artifacts are repaired by a localized FMM warm-start.

The final benchmark: **82 shapes, 10 animal families** (cat, centaur, david, dog, gorilla, horse, michael, victoria, wolf, shark), 7 levels each, vertex counts 217,600 down to 3,400 in exact factors of 2 — enabling clean convergence analysis of error vs. mean edge length h.

### 5.2 Topological ring patches

Neighbourhoods come from **mesh topology**, not Euclidean KNN: ring-1 = the 1-ring, ring-k = k-hop BFS. The current model uses **ring-4** patches capped at **80 neighbours**. Features are **xyz only** — no normals, no spectral features, no Gaussian attributes.

### 5.3 Geodesic neighbour ordering and geodesic positional encoding

Three distances coexist in a patch and play different roles:

| Distance | Role |
|---|---|
| Geodesic **from the source** | The prediction target (label at training, FM estimate at inference) |
| Euclidean from the patch center | Legacy neighbour ordering (superseded) |
| Geodesic **from the patch center** | **New:** neighbour *sorting*, over-cap *culling*, and *positional encoding* |

The geodesic-from-center distance of every neighbour is computed by a **localized Fast-Marching solver** (a compiled C++ module): for each vertex it marches only within ring-(R+2) of the patch, early-terminating — ~3.6 s for a 217k-vertex mesh — and matches the full-mesh FMM exactly (Spearman ≈ 0.99 vs. exact VTP within the patch radius).

With this quantity available, the patch pipeline (identically at training and inference):

- **sorts** neighbours by geodesic-from-center (nearest-on-surface first),
- **culls** over-cap neighbours by geodesic-from-center (the surface-farthest are dropped), and
- feeds the transformer a **geodesic positional encoding** (`pos_encoding_type: geodesic_center`): the PE is a function of the neighbour's on-surface distance from the center, replacing the Euclidean rank index.

Importantly, the geodesic-from-center value is used for **ordering and encoding only — it is never a learned input feature** (the column is zeroed before the token encoder), so the model cannot shortcut the prediction by reading it directly.

### 5.4 Transformer and propagation

The architecture is shared with the Gaussian track: token MLP embedding, 4 encoder layers, embed dim 128, 8 heads, monotonicity attention mask (neighbours with geodesic-from-source greater than the current estimate are masked — the FM upwind condition), masked max pooling, MSE loss. Training uses 81 shapes, with the shark family **held out entirely** (full training details in Appendix B). Inference is the same Fast-Marching propagation as the Gaussian track, seeded with **4 FPS sources**, with patch normalization from the center (`normalize_from_center`).

---

## 6. Results — Gaussian-Splat Track

*(Condensed; full detail in the sixth version. Unchanged this period.)*

### 6.1 Polynomial

- **Raw model (patch level): MAE 1.22 × 10⁻⁵** — essentially float32 noise; the transformer has learned the local geodesic relation.
- **Full propagation: 1.23 × 10⁻²** with 4 spread sources (3.5× better than 1-source 4.25 × 10⁻²) — a propagation-geometry win, not a model change. The ≈1000× raw-vs-propagation gap is the accumulated off-surface bias.
- **Density paradox:** denser Gaussians give *worse* propagation (level_02 ≈ 5× level_04) because the multiplicative chord bias compounds over more steps.
- **GT-oracle ablation:** feeding clean GT context instead of FM-cascaded distances drops MAE ≈2000× (to 1.2 × 10⁻⁵) with near-zero bias — the architecture is sound; the bias is a propagation artifact.

![](figures/sixth_version/slide20_img1.png)
*Figure 8 — 4-source polynomial heatmaps at level_04 (best vs. worst lighting), per surface: GT, predicted, and (Pred−GT) error. Residual error is the below-surface bias.*

### 6.2 TOSCA (splats)

- **Raw model (SDF-aware): MAE 2.6 × 10⁻²** across 11 organic shapes, stable thanks to the opacity-field SDF feature (best wolf0 1.67 × 10⁻², worst horse10 3.69 × 10⁻²).
- **Full propagation:** exposes the jumping problem — per-shape MAE from 0.30 (dog0) to **8.92 (michael2**, a self-contact pose); the worst shapes are exactly the self-contact poses, and the raw-model ranking does not predict the propagation ranking (a graph/geometry failure, not a model failure).

| Shape | MAE (raw) | MAE (full propagation) |
|---|---|---|
| dog0 | 2.18 × 10⁻² | **3.04 × 10⁻¹** (best) |
| victoria0 | 2.41 × 10⁻² | 3.68 × 10⁻¹ |
| cat0 | 1.73 × 10⁻² | 4.20 × 10⁻¹ |
| michael2 | 2.41 × 10⁻² | **8.92 × 10⁰** (worst — self-contact) |
| horse10 | 3.69 × 10⁻² | 3.01 × 10⁰ |
| cat2 | 2.68 × 10⁻² | 3.33 × 10⁰ |

![](figures/sixth_version/slide26_img1.png)
*Figure 9 — TOSCA worst full-propagation sweeps (michael2 8.92, cat2, horse10): concentrated bright error streaks where the wavefront jumped across contact regions.*

**Ruled out** (unchanged): outlier-filter mis-tuning, p_u_threshold, sparse frontier context, refinement passes, near-source seeding bias, ring-1 visit order, local-Dijkstra floor.

---

## 7. Results — Mesh-Vertex Track

All results below are **full Fast-Marching propagation** (4 sources) of the ring-4, geodesic-PE model on the 82-shape × 7-level benchmark, compared per level against three classical solvers run on **exactly the same meshes with the same sources**: exact **VTP**, **FMM**, and the **Heat Method** (libigl). Error is measured against the transferred level-0 VTP ground truth.

### 7.1 Headline comparison

| Method | Macro-mean MAE (all 82 shapes × 7 levels) |
|---|---|
| VTP (exact polyhedral) | 0.137 |
| **Ours (learned local solver)** | **0.232** |
| FMM | 0.564 |
| Heat Method | 0.844 |

**Ours is more accurate than FMM and the Heat Method at every one of the seven levels** — by a factor of ~6.5× over FMM at the finest level (macro-mean 0.039 vs. 0.254) and ~1.4× at the coarsest (0.731 vs. 1.009) — and sits closest to exact VTP among the non-exact methods everywhere. VTP remains more accurate at every level, but it is the *exact* solver with O(n² log n) worst-case complexity; ours competes in the O(n log n) fast-solver class (FMM, Heat), where it is the most accurate method at every level.

Per-level macro-mean MAE:

| Level (vertices) | mean edge h | **Ours** | VTP | FMM | Heat |
|---|---|---|---|---|---|
| 1 (217,600) | 0.37 | **0.039** | 0.013 | 0.254 | 0.808 |
| 2 (108,800) | 0.52 | **0.050** | 0.023 | 0.321 | 0.561 |
| 3 (54,400) | 0.74 | **0.073** | 0.041 | 0.403 | 0.558 |
| 4 (27,200) | 1.05 | **0.118** | 0.077 | 0.515 | 0.660 |
| 5 (13,600) | 1.49 | **0.213** | 0.138 | 0.638 | 0.822 |
| 6 (6,800) | 2.11 | **0.399** | 0.245 | 0.807 | 1.083 |
| 7 (3,400) | 2.99 | **0.731** | 0.422 | 1.009 | 1.416 |

### 7.2 Convergence with mesh resolution

![](figures/seventh_version/item2_all_animals_with_baselines.png)
*Figure 10 — Log-log convergence of MAE vs. mean edge length h, all 82 shapes, with baselines. Ours (blue) lies below FMM and Heat at every h and converges with slope ≈ 1.4; VTP (the exact polyhedral reference) converges with slope ≈ 1.7. FMM shows its characteristic first-order behaviour (slope ≈ 0.7) and Heat barely converges (slope ≈ 0.35).*

The fitted log-log slope of our method is ≈ **1.4** — the error decays super-linearly with edge length, roughly **double the measured order of FMM (≈ 0.7)**, but still **below the O(h³) target** of the neural-local-solver paradigm. Approaching cubic convergence remains the goal; the current gap is analysed in §8.3.

![](figures/seventh_version/item4_animals_lines_mine.png)
*Figure 11 — Per-animal convergence lines (ours only). All ten families converge with similar slopes; the vertical spread reflects shape complexity (thin features, contact regions). Per-animal graphs with baselines are in Appendix C.*

### 7.3 Qualitative results

![](figures/seventh_version/heatmaps/centaur1_L5_value.png)
*Figure 12 — centaur1, level 5 (13,600 vertices): geodesic distance fields with isolines — GT and each method (Ours, VTP, FMM, Heat) — plus a zoom row on the worst-error region. Our wavefront stays coherent across the torso-body junction — the region class that destroyed the Gaussian-track propagation.*

![](figures/seventh_version/heatmaps/centaur1_L5_signed.png)
*Figure 13 — centaur1, level 5: signed error (Pred − GT) per method (Ours, VTP, FMM, Heat). Ours stays small, smooth, and locally structured — no jump streaks; FMM shows its systematic over-estimation.*

![](figures/seventh_version/heatmaps/david10_L5_value.png)
*Figure 14 — david10, level 5: distance fields (GT and per method) with the worst-error zoom row. Limbs and torso carry a consistent front despite the articulated pose.*

![](figures/seventh_version/heatmaps/david10_L5_signed.png)
*Figure 15 — david10, level 5: signed error per method. Our residual concentrates at extremities (propagation depth), not at contact regions.*

![](figures/seventh_version/heatmaps/wolf1_L5_value.png)
*Figure 16 — wolf1, level 5: distance fields (GT and per method) with the worst-error zoom row.*

![](figures/seventh_version/heatmaps/wolf1_L5_signed.png)
*Figure 17 — wolf1, level 5: signed error per method. Ours is near-uniform, mildly under-predicted at the geodesically-farthest points.*

### 7.4 Honest caveats

- **VTP is still more accurate.** At every level the exact solver's macro error is below ours (0.137 vs. 0.232 overall macro-mean). Our advantage is complexity-class: we compete in the O(n log n) fast-solver class (FMM/Heat) while approaching exact-class accuracy.
- **The Heat Method baseline is unstable on a minority of shapes and levels** (Laplacian conditioning: it fails outright on 3 shapes and blows up numerically on some fine-level runs). These failures are annotated, not filtered; full details in Appendix C. VTP and FMM are clean and complete on the same meshes.
- **The shark family is fully held out** from training (single shape); its error (e.g. L1: 0.090 vs. all-animal 0.039) indicates a generalization gap to unseen families that the sphere benchmark and broader training sets should clarify.

Full per-animal × per-level tables (MAE ± std for all four methods, organized one sub-table per level) are in **Appendix C**.

---

## 8. Discussion

### 8.1 Why Euclidean constructs fail — and why the geodesic PE is the fix

The sixth version diagnosed two propagation failure modes on splats: accumulated **off-surface chord bias** and **wavefront jumps** across Euclidean-KNN edges that bridge geodesically-distant regions (a hand touching a leg). This period we established that the same Euclidean pathology also lives *inside the patch*: when neighbours are **sorted, culled and positionally encoded by Euclidean distance**, two neighbours at similar Euclidean radius can sit at very different distances *along the surface* — around thin features and contact regions the Euclidean ordering interleaves on-surface and across-space neighbours, and the model receives an inconsistent, "jumpy" picture of the local geometry. The observed symptom on the earlier mesh models was exactly that: error concentrated at vertices where the Euclidean and geodesic orderings disagree.

Replacing every Euclidean role inside the patch with the **geodesic-from-center** distance — sorting, over-cap culling, and the positional encoding — removes this inconsistency at its source: the token sequence the transformer reads is now monotone in *on-surface* distance, so attention patterns learned on smooth regions transfer to thin features and near-contact regions. This single change produced the drastic improvement of the mesh-track results (§7) relative to the earlier Euclidean-ordered mesh models, without touching the architecture. It is also the strongest available evidence for the Gaussian-track roadmap: the splat failure modes should be attacked the same way — by making the neighbour structure geodesic/manifold-aware (Mahalanobis + recursive KNN as the point-cloud analogue), not by changing the network.

### 8.2 The two splat problems, in the light of the mesh result

On meshes — same transformer, same FM scheme, on-surface carriers, topological neighbourhoods — propagation error is ~0.04–0.09 at fine levels with **no jump signatures** (Figures 12–17). This isolates the Gaussian-track propagation failures as *carrier and graph* problems: the off-surface bias comes from below-surface chords (no analogue on meshes), the jumps from Euclidean KNN (no analogue under topological rings). The GT-oracle ablation had already shown the network is not the bottleneck; the mesh track now shows the *entire remaining pipeline* is sound once the geometry fed to it is faithful.

### 8.3 Why is convergence below h³?

The measured slope (≈1.4) is roughly double FMM's measured order (≈0.7) but below the cubic convergence reported by Huberman et al. for their learned local update on meshes. Three candidate explanations: (i) **propagation-accumulated error** — the evaluation is full multi-step FM propagation from only 4 sources, so per-step local accuracy is compounded over hundreds of steps, whereas local-solver convergence orders are naturally measured per-step; (ii) **the positional encoding itself is FMM-based** — the geodesic-from-center distances that drive neighbour ordering and the PE are computed by a localized *first-order FMM* solver, so a first-order error term is injected into every patch the transformer reads (this is exactly what the local-MMP upgrade of §9.3 removes); and (iii) **small arc lengths were not yet tested** — the evaluated edge-length range (h ≈ 0.37–3.0) may sit outside the asymptotic regime where a cubic order would manifest; finer levels (smaller h) are needed to see the true asymptotic slope. The sphere benchmark (§9.1) is designed to isolate these factors, since its ground truth is analytic at every resolution.

### 8.4 Comparison to Huberman et al.

On meshes we now compete on their home carrier. Ours differs in the solver class (Transformer over ring-4 patches vs. fixed-stencil learned update), the supervision (VTP-exact GT on a smooth reference surface) and the evaluation (full propagation on 82 irregular organic shapes at 7 resolutions vs. controlled surfaces). Beating FMM/Heat everywhere and approaching VTP under full propagation is a strong position; matching their reported convergence *order* is the open gap (§8.3).

---

## 9. Next Steps

In priority order:

### 9.1 The sphere benchmark — mandatory gate (NOT yet run)

Convergence must be validated on a **sphere**, where geodesic distances are analytically known at every resolution — no VTP reference, no transfer error, no mesh-GT confounders. **This is the fundamental benchmark: if the model fails to converge properly on the sphere, the route must be recalculated; only success on the sphere justifies proceeding on complex models like TOSCA.** It is the first item of work for the next period, and it directly resolves the convergence-slope question of §8.3.

### 9.2 Obtuse triangles and mesh hygiene (incorporated)

Obtuse triangles — a typical by-product of edge collapse — significantly impair numerical schemes such as FMM, so cleaner meshes are a standing requirement. This is already reflected in the current dataset via **curvature-aware (QEM) cascade decimation** and, at the reference level, **isotropic remeshing**; sliver fractions in the shipped benchmark are ≤0.7% per level.

### 9.3 Local MMP instead of FMM inside patches (mesh track)

For the geodesic-from-center computation (§5.3), transition from the localized FMM to a **localized MMP** (exact within the patch). This does **not harm the asymptotic complexity** — MMP's cost is only incurred on O(patch)-size neighbourhoods — and it removes the first-order error the FMM-based encoding currently injects (§8.3).

### 9.4 Mahalanobis + recursive KNN (Gaussian track)

Neighbour selection for Gaussians moves from a Euclidean basis to **Mahalanobis distance** (covariance-aware, respecting each Gaussian's shape) combined with **recursive KNN** (ring-by-ring KNN-of-KNN, the paper's on-manifold construction). Both are already implemented behind opt-in flags; turning them on and re-measuring TOSCA propagation on the self-contact shapes is the Gaussian-track priority.

### 9.5 Laplacian-eigenvector positional encoding

Use the first non-trivial **eigenvector of the Laplacian** as an additional per-patch positional encoding — a spectral, intrinsically surface-aware coordinate that complements the geodesic PE.

### 9.6 Literature integration

- Recent work on **learning Laplacian eigenvectors without explicit eigendecomposition** (CVPR 2026) — directly relevant to scaling §9.5.
- Work on **shape comparison in the functional space** via a low-dimensional eigenvector basis (Gil, Aflalo et al.) — relevant both to the positional encoding and to evaluation methodology.

### 9.7 Learning the FMM error (future idea)

Train a network to predict the **delta between the true distance and the FMM approximation** — a residual-learning formulation of the same problem that may be easier to learn and comes with FMM's robustness as a floor.

---

## 10. Status Summary

### What is done

- **Mesh-vertex track built end-to-end and evaluated**: 82-shape × 7-level benchmark on a smooth butterfly limit surface [11]; VTP ground truth; ring-4 geodesic-PE transformer; full 4-source FM propagation; baseline comparison against VTP/FMM/Heat on identical meshes and sources.
- **Headline result:** more accurate than FMM and Heat at every level; macro-mean MAE 0.232 vs. VTP's 0.137; convergence slope ≈1.4 (≈2× FMM's, below the h³ target).
- **Geodesic neighbour machinery** (localized C++ FMM solver, geodesic sort/cull, geodesic PE) implemented symmetrically at training and inference.
- Gaussian track: polynomial raw 1.22 × 10⁻⁵ / propagation 1.23 × 10⁻² (4-source); TOSCA raw 2.6 × 10⁻² / propagation gated by jumps; both failure modes diagnosed.

### Next (in order)

1. **Sphere benchmark** (analytic GT) — the mandatory gate (§9.1).
2. **Local MMP** for geodesic-from-center (§9.3).
3. **Mahalanobis + recursive KNN** on the Gaussian track (§9.4).
4. **Laplacian-eigenvector PE** prototype (§9.5) and literature integration (§9.6).
5. Close the convergence-order gap toward O(h³) (§8.3).

**One-line takeaway:** *Making every quantity the solver consumes geodesic instead of Euclidean — neighbour order, culling, positional encoding — took the mesh track past FMM and the Heat Method at every resolution; the sphere benchmark is now the gate for claiming convergence order, and the same geodesic-first repair is the roadmap for the splat track.*

---

## 11. Bibliography

- [1] Z. Yu, T. Sattler, A. Geiger. **Gaussian Opacity Fields: Efficient Adaptive Surface Reconstruction in Unbounded Scenes.** SIGGRAPH Asia 2024. https://arxiv.org/abs/2404.10772
- [2] B. Zhang, C. Fang, R. Shrestha, Y. Liang, X. Long, P. Tan. **RaDe-GS: Rasterizing Depth in Gaussian Splatting.** ACM TOG. https://arxiv.org/abs/2406.01467
- [3] A. Guédon, D. Gomez, N. Maruani, B. Gong, G. Drettakis, M. Ovsjanikov. **MILo: Mesh-In-the-Loop Gaussian Splatting for Detailed and Efficient Surface Reconstruction.** SIGGRAPH Asia 2025. https://arxiv.org/abs/2506.24096
- [4] D. Chen, H. Li, W. Ye, Y. Wang, W. Xie, S. Zhai, N. Wang, H. Liu, H. Bao, G. Zhang. **PGSR: Planar-based Gaussian Splatting for Efficient and High-Fidelity Surface Reconstruction.** IEEE TVCG 2024. https://arxiv.org/abs/2406.06521
- [5] Y. Liu, Z. Shen, W. Wang, et al. **Shape-Splats: Surface-Aligned Gaussian Splatting.** CVPR 2024. https://arxiv.org/abs/2401.05320
- [6] Q. Ma, et al. **ShapeSplat: A Large-Scale Dataset of Gaussian Splats and Their Generative Applications** (Gaussian-MAE pretext task). 2024. https://arxiv.org/abs/2408.10380
- [7] S. Huberman, A. Bracha, R. Kimmel. **Deep Accurate Solver for the Geodesic Problem.** SSVM 2023, LNCS Vol. 14009.
- [8] S. Huberman, A. Bracha, R. Kimmel. **Deep Accurate Solver for the Geodesic Problem (extended).** arXiv:2602.22275, 2026. *— The mesh + FMM baseline our patch-transformer paradigm builds on.*
- [9] J. S. B. Mitchell, D. M. Mount, C. H. Papadimitriou. **The Discrete Geodesic Problem.** SIAM J. Computing 16(4), 1987. *— MMP exact geodesics; VTP ground truth.*
- [10] J. A. Sethian. **A Fast Marching Level Set Method for Monotonically Advancing Fronts.** PNAS 93(4), 1996. *— FMM, our propagation backbone and baseline.*
- [11] B. Jeong, H. Yang, J. Yoon. **Construction of a modified butterfly subdivision scheme with C²-smoothness and fourth-order accuracy.** Applied Mathematics Letters 154 (2024), 109087. https://www.sciencedirect.com/science/article/pii/S0893965924001071 *— The butterfly-variant subdivision used to build the smooth level-0 reference surfaces of the mesh benchmark.*
- [12] R. Brüel-Gabrielsson, M. Yurochkin, J. Solomon. **Rewiring with Positional Encodings for Graph Neural Networks.** arXiv:2201.12674, 2022. *— Related positional-encoding idea; our geodesic PE was developed independently, with this reference found afterwards.*

---

## Appendix A — Changelog vs Sixth Version

| Section | v6 (2026-06-14) | v7 (2026-07-13) |
|---|---|---|
| Framing | Gaussian-splat project with a mesh idea in the roadmap (§7.4) | **Two equally-weighted tracks**; mesh-vertex track is the headline result |
| Method | One method section (splats) | Split: §4 splats (condensed) + **§5 mesh-vertex track (new)**: butterfly-limit benchmark, topological ring-4 patches, geodesic sort/cull, **geodesic positional encoding** |
| Results | Polynomial + TOSCA splats | + **§7 mesh track**: beats FMM & Heat at all 7 levels, macro-mean 0.232 vs. VTP 0.137; convergence slope ≈1.4 (≈2× FMM, below the h³ target — stated explicitly); heat-method instability annotated |
| Discussion | Two open problems (bias, jumps) | **New §8**: the Euclidean-ordering failure inside patches and why the geodesic PE fixes it; splat problems reinterpreted; convergence-gap analysis |
| Next steps | Manifold-aware KNN, transformer-on-mesh | **§9 next steps**: sphere benchmark as the mandatory gate (first), local MMP in patches, Mahalanobis + recursive KNN, Laplacian-eigenvector PE, literature integration, learn-the-FMM-delta |
| Bibliography | 10 entries | **12** — + butterfly scheme (Jeong, Yang & Yoon 2024) and PE rewiring (arXiv:2201.12674, independent-development note) |

---

## Appendix B — Mesh Dataset Implementation Details

*(Functional description in §5.1; this appendix records the implementation decisions.)*

**Level-0 construction.** Raw TOSCA meshes (high-res .off where available, 65/90 shapes) are butterfly-subdivided with tension ω = 0.4. At ω > 0 butterfly is approximating (it moves every vertex), so nesting cannot be preserved globally; instead **only the 64 source vertices are pinned byte-exact** through every subdivision step. ω = 0.4 was validated as geodesic-neutral (transfer error and roughness inflation negligible) and chosen for the smoother limit surface. Low-resolution-only shapes get a separate low-family build with higher tension (ω ≈ 0.6).

**On-surface levels.** All non-L0 levels are guaranteed to lie **on the L0 surface**: each level's vertices are projected per-level onto L0 (closest-surface point, original connectivity kept, sources pinned), followed by a fold-repair pass (normal-consistent sheet-aware re-projection, BFS-relocation of fold-causers, and a Laplacian smooth-revert that keeps vertices on L0). Result: 99.997% of all 46.5M vertices lie exactly on the L0 surface (residual off-L0 median 0.033% of the bounding-box diagonal, at thin features only).

**Decimation ladder (cascade-ladder-rf).** Levels 1–7 (217,600 → 3,400, ×2) are built by **QEM half-edge collapse restricted to L0-vertex subsets** (openmesh ModQuadric + anti-fold gating, sources locked): a collapse can only remove edges, never synthesize a shortcut, and subset vertices are trivially on-surface. Decimation cascades level-to-level with up to two **in-memory ladder** intermediates between L0 and level 1 (gentle ~×2.5 steps instead of one ×8–15 jump). A cleanup pass detects **shortcut edges** (edge-length/geodesic-ratio outliers against a per-level ratio floor) and degenerate/non-manifold vertices, deletes them, and refills holes with a shortcut-guard — an open neck is preferred over a phantom geodesic bridge; up to 4% new boundary per level is accepted. Final quality: 0 shortcut bridges, 0 non-manifold edges, slivers ≤0.71% (mean 0.12%), Hausdorff-to-L0 ≤1.13%.

**Shape roster.** 86 built; **82 shipped** — david3 and horse9/12/13/16 dropped (3.5M-vertex sliver-heavy L0 meshes tear >4% boundary at coarse levels; hole-filling variants all made things worse and were rejected).

**Ground truth.** 64 FPS sources on L0, pinned at every level. Exact VTP per source on L0 (SLURM-parallel); coarse levels receive distances by CGAL barycentric transfer (each vertex sits on a known L0 face) with exact override at sources. VTP leaves a handful of unreachable-vertex Infs on 16/87 shapes (degenerate spots the window propagation cannot enter); these are repaired by a **localized FMM warm-start** on a 3-hop BFS patch seeded with the finite VTP boundary — 16/16 repaired, 0 residual, triangle inequality and source-symmetry validated.

**Geodesic-from-center solver.** A standalone pybind11 C++ module implementing localized Fast Marching (identical update rule to the repo's FMM): per patch center it marches within ring-(R+2) and early-terminates. Exact match to the full-mesh FMM; Spearman ≈0.99 vs. exact VTP within patch radii; ~3.6 s for all 217k vertices of a level-1 mesh. Patch generation and FM inference both call it, so training and inference see identical neighbour structure.

**Patch datasets.** Rings [2, 3, 4] with caps {22, 60, 80}; ~5.67M patches per ring across 81 shapes (shark held out); `normalize_from_center: true`; geodesic_center column present in every patch but **zeroed before the encoder** (PE/sort-only invariant, unit-tested).

**Training configuration (the reported model).** Ring-4 patches, cap 80; encoder depth 4, embed dim 128, 8 heads, MLP ratio 4; geodesic positional encoding (`pos_encoding_type: geodesic_center`), neighbours sorted by geodesic-from-center; MSE loss; batch size 512; learning rate 2 × 10⁻⁴ with 10 warm-up epochs and cosine decay to 10⁻⁶; weight decay 5 × 10⁻⁵; gradient clipping 1.0; early stopping with patience 20; 80/20 train/validation split; augmentation: canonical patch rotation + sparse-context dropout.

---

## Appendix C — Full Mesh-Track Tables and Additional Figures

### C.1 MAE by animal and level (mean ± std over shapes)

Methods: **Ours** (ring-4 geodesic-PE transformer, full 4-source FM propagation), VTP (exact), FMM, Heat (libigl).

**Heat Method failure details (referenced from §7.4).** libigl's `heat_geodesics_precompute` **fails outright on 3 shapes** — centaur0, horse0 and michael0 — where the Cholesky factorization of the cotangent Laplacian fails at every level (21 (shape, level) combinations absent). In addition, **45 of the 553 computed (shape, level) combinations are numerically unstable at the finest levels** (217k/109k vertices; e.g. centaur2 level 1 reaches L∞ ≈ 85). These failures are annotated, not filtered: the heat means below include the blow-ups and exclude only the 3 shapes it cannot run on. VTP and FMM are clean and complete on the same meshes, so the instability is a conditioning property of the method, not a data defect.

#### Level 1 — 217,600 vertices (mean edge length h ≈ 0.37)

| Animal | **Ours** MAE | VTP (exact) MAE | FMM MAE | Heat MAE | shapes |
|---|---|---|---|---|---|
| cat | **0.027 ± 0.009** | 0.010 ± 0.008 | 0.202 ± 0.020 | 0.500 ± 0.246 | 10 |
| centaur | **0.046 ± 0.025** | 0.024 ± 0.018 | 0.326 ± 0.043 | 1.263 ± 0.789 | 6 |
| david | **0.034 ± 0.012** | 0.009 ± 0.004 | 0.206 ± 0.015 | 0.470 ± 0.133 | 7 |
| dog | **0.038 ± 0.021** | 0.012 ± 0.005 | 0.241 ± 0.029 | 0.566 ± 0.181 | 9 |
| gorilla | **0.043 ± 0.013** | 0.016 ± 0.004 | 0.265 ± 0.023 | 0.500 ± 0.082 | 4 |
| horse | **0.047 ± 0.009** | 0.013 ± 0.002 | 0.409 ± 0.034 | 2.559 ± 4.011 | 9 |
| michael | **0.042 ± 0.025** | 0.012 ± 0.006 | 0.238 ± 0.029 | 0.484 ± 0.092 | 20 |
| shark | **0.090 ± 0.000** | 0.030 ± 0.000 | 0.439 ± 0.000 | 2.602 ± 0.000 | 1 |
| victoria | **0.032 ± 0.010** | 0.010 ± 0.006 | 0.203 ± 0.009 | 0.569 ± 0.385 | 13 |
| wolf | **0.040 ± 0.007** | 0.004 ± 0.000 | 0.213 ± 0.011 | 0.826 ± 0.223 | 3 |
| **All animals** | **0.039 ± 0.019** | 0.013 ± 0.009 | 0.254 ± 0.072 | 0.808 ± 1.464 | 82 |

#### Level 2 — 108,800 vertices (mean edge length h ≈ 0.52)

| Animal | **Ours** MAE | VTP (exact) MAE | FMM MAE | Heat MAE | shapes |
|---|---|---|---|---|---|
| cat | **0.033 ± 0.012** | 0.016 ± 0.010 | 0.259 ± 0.028 | 0.480 ± 0.163 | 10 |
| centaur | **0.063 ± 0.040** | 0.039 ± 0.024 | 0.403 ± 0.023 | 0.953 ± 0.551 | 6 |
| david | **0.038 ± 0.013** | 0.017 ± 0.008 | 0.259 ± 0.022 | 0.412 ± 0.109 | 7 |
| dog | **0.057 ± 0.041** | 0.021 ± 0.009 | 0.303 ± 0.040 | 0.538 ± 0.130 | 9 |
| gorilla | **0.066 ± 0.028** | 0.030 ± 0.006 | 0.327 ± 0.020 | 0.492 ± 0.069 | 4 |
| horse | **0.062 ± 0.027** | 0.030 ± 0.012 | 0.509 ± 0.052 | 0.928 ± 0.203 | 9 |
| michael | **0.057 ± 0.026** | 0.026 ± 0.012 | 0.296 ± 0.029 | 0.403 ± 0.066 | 20 |
| shark | **0.105 ± 0.000** | 0.045 ± 0.000 | 0.582 ± 0.000 | 2.600 ± 0.000 | 1 |
| victoria | **0.035 ± 0.011** | 0.017 ± 0.009 | 0.262 ± 0.016 | 0.425 ± 0.091 | 13 |
| wolf | **0.038 ± 0.009** | 0.010 ± 0.001 | 0.313 ± 0.022 | 0.618 ± 0.193 | 3 |
| **All animals** | **0.050 ± 0.029** | 0.023 ± 0.014 | 0.320 ± 0.088 | 0.561 ± 0.349 | 82 |

#### Level 3 — 54,400 vertices (mean edge length h ≈ 0.74)

| Animal | **Ours** MAE | VTP (exact) MAE | FMM MAE | Heat MAE | shapes |
|---|---|---|---|---|---|
| cat | **0.045 ± 0.018** | 0.029 ± 0.018 | 0.326 ± 0.025 | 0.471 ± 0.103 | 10 |
| centaur | **0.081 ± 0.067** | 0.058 ± 0.033 | 0.513 ± 0.055 | 0.782 ± 0.270 | 6 |
| david | **0.057 ± 0.029** | 0.031 ± 0.014 | 0.327 ± 0.025 | 0.420 ± 0.080 | 7 |
| dog | **0.072 ± 0.041** | 0.041 ± 0.022 | 0.370 ± 0.038 | 0.576 ± 0.084 | 9 |
| gorilla | **0.083 ± 0.043** | 0.047 ± 0.010 | 0.403 ± 0.022 | 0.568 ± 0.050 | 4 |
| horse | **0.069 ± 0.026** | 0.046 ± 0.012 | 0.643 ± 0.057 | 1.013 ± 0.167 | 9 |
| michael | **0.090 ± 0.066** | 0.046 ± 0.023 | 0.373 ± 0.035 | 0.426 ± 0.079 | 20 |
| shark | **0.124 ± 0.000** | 0.070 ± 0.000 | 0.766 ± 0.000 | 1.846 ± 0.000 | 1 |
| victoria | **0.074 ± 0.050** | 0.037 ± 0.020 | 0.326 ± 0.020 | 0.421 ± 0.068 | 13 |
| wolf | **0.037 ± 0.006** | 0.019 ± 0.002 | 0.421 ± 0.039 | 0.514 ± 0.102 | 3 |
| **All animals** | **0.072 ± 0.050** | 0.041 ± 0.022 | 0.403 ± 0.112 | 0.558 ± 0.261 | 82 |

#### Level 4 — 27,200 vertices (mean edge length h ≈ 1.05)

| Animal | **Ours** MAE | VTP (exact) MAE | FMM MAE | Heat MAE | shapes |
|---|---|---|---|---|---|
| cat | **0.094 ± 0.078** | 0.058 ± 0.034 | 0.422 ± 0.031 | 0.552 ± 0.102 | 10 |
| centaur | **0.164 ± 0.202** | 0.140 ± 0.085 | 0.657 ± 0.082 | 0.909 ± 0.160 | 6 |
| david | **0.109 ± 0.085** | 0.057 ± 0.020 | 0.416 ± 0.041 | 0.509 ± 0.099 | 7 |
| dog | **0.132 ± 0.064** | 0.074 ± 0.032 | 0.479 ± 0.075 | 0.687 ± 0.121 | 9 |
| gorilla | **0.139 ± 0.098** | 0.092 ± 0.055 | 0.477 ± 0.068 | 0.660 ± 0.050 | 4 |
| horse | **0.113 ± 0.047** | 0.083 ± 0.016 | 0.855 ± 0.108 | 1.188 ± 0.148 | 9 |
| michael | **0.121 ± 0.079** | 0.084 ± 0.045 | 0.459 ± 0.062 | 0.531 ± 0.111 | 20 |
| shark | **0.182 ± 0.000** | 0.130 ± 0.000 | 0.995 ± 0.000 | 1.628 ± 0.000 | 1 |
| victoria | **0.115 ± 0.081** | 0.064 ± 0.031 | 0.413 ± 0.036 | 0.506 ± 0.074 | 13 |
| wolf | **0.038 ± 0.005** | 0.032 ± 0.001 | 0.577 ± 0.079 | 0.620 ± 0.054 | 3 |
| **All animals** | **0.118 ± 0.093** | 0.077 ± 0.047 | 0.515 ± 0.161 | 0.659 ± 0.260 | 82 |

#### Level 5 — 13,600 vertices (mean edge length h ≈ 1.48)

| Animal | **Ours** MAE | VTP (exact) MAE | FMM MAE | Heat MAE | shapes |
|---|---|---|---|---|---|
| cat | **0.124 ± 0.084** | 0.098 ± 0.060 | 0.488 ± 0.037 | 0.660 ± 0.102 | 10 |
| centaur | **0.341 ± 0.263** | 0.271 ± 0.132 | 0.806 ± 0.096 | 1.101 ± 0.161 | 6 |
| david | **0.160 ± 0.108** | 0.105 ± 0.054 | 0.543 ± 0.054 | 0.644 ± 0.134 | 7 |
| dog | **0.262 ± 0.133** | 0.143 ± 0.069 | 0.573 ± 0.052 | 0.839 ± 0.184 | 9 |
| gorilla | **0.265 ± 0.126** | 0.168 ± 0.027 | 0.647 ± 0.129 | 0.840 ± 0.086 | 4 |
| horse | **0.228 ± 0.180** | 0.149 ± 0.039 | 1.036 ± 0.136 | 1.400 ± 0.177 | 9 |
| michael | **0.234 ± 0.158** | 0.135 ± 0.061 | 0.579 ± 0.091 | 0.705 ± 0.160 | 20 |
| shark | **0.254 ± 0.000** | 0.202 ± 0.000 | 1.294 ± 0.000 | 1.651 ± 0.000 | 1 |
| victoria | **0.191 ± 0.122** | 0.120 ± 0.052 | 0.512 ± 0.065 | 0.655 ± 0.112 | 13 |
| wolf | **0.055 ± 0.013** | 0.064 ± 0.005 | 0.747 ± 0.077 | 0.874 ± 0.095 | 3 |
| **All animals** | **0.213 ± 0.160** | 0.138 ± 0.077 | 0.638 ± 0.199 | 0.822 ± 0.287 | 82 |

#### Level 6 — 6,800 vertices (mean edge length h ≈ 2.10)

| Animal | **Ours** MAE | VTP (exact) MAE | FMM MAE | Heat MAE | shapes |
|---|---|---|---|---|---|
| cat | **0.211 ± 0.119** | 0.164 ± 0.094 | 0.641 ± 0.062 | 0.834 ± 0.148 | 10 |
| centaur | **0.503 ± 0.415** | 0.355 ± 0.107 | 1.019 ± 0.077 | 1.464 ± 0.199 | 6 |
| david | **0.235 ± 0.184** | 0.170 ± 0.066 | 0.687 ± 0.104 | 0.852 ± 0.154 | 7 |
| dog | **0.524 ± 0.456** | 0.289 ± 0.198 | 0.678 ± 0.109 | 1.020 ± 0.202 | 9 |
| gorilla | **0.427 ± 0.244** | 0.267 ± 0.033 | 0.795 ± 0.106 | 1.064 ± 0.147 | 4 |
| horse | **0.528 ± 0.294** | 0.344 ± 0.065 | 1.337 ± 0.139 | 1.780 ± 0.179 | 9 |
| michael | **0.486 ± 0.272** | 0.251 ± 0.131 | 0.729 ± 0.116 | 0.982 ± 0.255 | 20 |
| shark | **0.377 ± 0.000** | 0.328 ± 0.000 | 1.635 ± 0.000 | 1.899 ± 0.000 | 1 |
| victoria | **0.337 ± 0.236** | 0.207 ± 0.084 | 0.651 ± 0.090 | 0.922 ± 0.163 | 13 |
| wolf | **0.086 ± 0.029** | 0.116 ± 0.009 | 0.945 ± 0.136 | 1.241 ± 0.206 | 3 |
| **All animals** | **0.399 ± 0.310** | 0.245 ± 0.130 | 0.807 ± 0.257 | 1.083 ± 0.354 | 82 |

#### Level 7 — 3,400 vertices (mean edge length h ≈ 2.98)

| Animal | **Ours** MAE | VTP (exact) MAE | FMM MAE | Heat MAE | shapes |
|---|---|---|---|---|---|
| cat | **0.461 ± 0.302** | 0.296 ± 0.136 | 0.768 ± 0.072 | 1.022 ± 0.194 | 10 |
| centaur | **0.834 ± 0.534** | 0.597 ± 0.191 | 1.286 ± 0.109 | 1.930 ± 0.218 | 6 |
| david | **0.347 ± 0.247** | 0.252 ± 0.067 | 0.900 ± 0.165 | 1.154 ± 0.207 | 7 |
| dog | **1.093 ± 0.960** | 0.467 ± 0.306 | 0.888 ± 0.100 | 1.282 ± 0.231 | 9 |
| gorilla | **0.780 ± 0.432** | 0.471 ± 0.133 | 0.874 ± 0.145 | 1.361 ± 0.207 | 4 |
| horse | **0.742 ± 0.356** | 0.560 ± 0.092 | 1.691 ± 0.312 | 2.232 ± 0.137 | 9 |
| michael | **0.928 ± 0.689** | 0.456 ± 0.215 | 0.902 ± 0.133 | 1.296 ± 0.316 | 20 |
| shark | **0.410 ± 0.000** | 0.494 ± 0.000 | 1.699 ± 0.000 | 2.046 ± 0.000 | 1 |
| victoria | **0.671 ± 0.315** | 0.379 ± 0.104 | 0.849 ± 0.142 | 1.294 ± 0.160 | 13 |
| wolf | **0.178 ± 0.078** | 0.219 ± 0.014 | 1.173 ± 0.165 | 1.868 ± 0.368 | 3 |
| **All animals** | **0.730 ± 0.593** | 0.422 ± 0.204 | 1.008 ± 0.326 | 1.416 ± 0.431 | 82 |

### C.2 Method comparison grids (level 3)

![](figures/seventh_version/grid_value_level3.png)
*Figure C1 — Predicted-distance comparison grid at level 3: five representative shapes (rows) × methods (columns), per-column colour scales.*

![](figures/seventh_version/grid_signed_level3.png)
*Figure C2 — Signed-error comparison grid at level 3. FMM's systematic over-estimation and Heat's smearing are visible; ours stays near-neutral.*

### C.3 Convergence — ours only (all animals)

![](figures/seventh_version/item2_all_animals_mine.png)
*Figure C3 — Log-log MAE vs. mean edge length, ours only, all 82 shapes (companion to Figure 10).*

### C.4 Per-animal convergence with baselines

![](figures/seventh_version/per_animal/item3_cat_with_baselines.png)
*Figure C4 — cat.*

![](figures/seventh_version/per_animal/item3_centaur_with_baselines.png)
*Figure C5 — centaur.*

![](figures/seventh_version/per_animal/item3_david_with_baselines.png)
*Figure C6 — david.*

![](figures/seventh_version/per_animal/item3_dog_with_baselines.png)
*Figure C7 — dog.*

![](figures/seventh_version/per_animal/item3_gorilla_with_baselines.png)
*Figure C8 — gorilla.*

![](figures/seventh_version/per_animal/item3_horse_with_baselines.png)
*Figure C9 — horse.*

![](figures/seventh_version/per_animal/item3_michael_with_baselines.png)
*Figure C10 — michael.*

![](figures/seventh_version/per_animal/item3_shark_with_baselines.png)
*Figure C11 — shark (held out from training entirely).*

![](figures/seventh_version/per_animal/item3_victoria_with_baselines.png)
*Figure C12 — victoria.*

![](figures/seventh_version/per_animal/item3_wolf_with_baselines.png)
*Figure C13 — wolf.*
