# Geodesic Distance Prediction on Gaussian Splats

### A learned local solver for fast, accurate geodesics on 3D Gaussian Splats

**Sixth Version — Project Status Report**

Rotem Shezaf
2026-06-14

---

## Abstract

We adapt the deep-learning *neural local solver* paradigm for geodesic-distance computation — introduced for triangle meshes by Huberman, Bracha and Kimmel (SSVM 2023; arXiv:2602.22275, 2026) — to **3D Gaussian Splat point clouds**, where the underlying surface is implicit and the carriers (Gaussian centers) drift off-surface. A learned **Gaussian Patch Transformer** predicts geodesic distance inside a 3-ring KNN patch; a **Fast-Marching** scheme then uses the transformer as its per-step local solver to propagate distances globally.

The local solver is essentially exact: raw patch-level MAE is **1.22 × 10⁻⁵** on the polynomial benchmark, and a GT-oracle ablation (feeding the model clean ground-truth context) drives MAE to **1.2 × 10⁻⁵** with near-zero bias — proving the architecture is sound. The open problem is **global propagation**, where two coupled obstacles inflate the error, both stemming from a single cause: *the Euclidean neighbour graph and chords used by the solver diverge from the true geodesic structure of the surface.*

1. **Off-surface bias.** Trained Gaussian centers sit below the reconstructed surface (74–81 % below on Saddle/HyperbolicParaboloid). Chords between sub-surface centers under-estimate surface arcs by ε ≈ 2–3 %, and Fast Marching accumulates this multiplicatively with distance.
2. **Wavefront jumps.** Because the neighbour graph is built by Euclidean KNN on the centers, regions that are physically close but geodesically far (a hand touching a leg) are wired together; the wavefront leaks across these spurious edges and short-circuits the true path.

This period we (a) cut polynomial propagation error **3.5×** by spreading four sources across the surface (1-source 4.25 × 10⁻² → 4-source 1.23 × 10⁻²), shortening propagation paths so the wavefront crosses fewer off-surface vertices; (b) completed the rebuilt **TOSCA** pipeline (butterfly-3 subdivision, NCC-3D texture, opacity-field SDF feature) and report **raw-model MAE 2.6 × 10⁻²** across 11 organic shapes, stable thanks to the SDF feature; and (c) ran **TOSCA full propagation** on those 11 shapes, exposing the jump problem quantitatively (per-shape propagation MAE from 0.30 for `dog0` to **8.92 for `michael2`**, a self-contact pose). The path forward is to feed the solver faithful neighbour geometry — manifold-aware (Mahalanobis + recursive on-manifold) KNN, and ultimately running the same transformer **directly on meshes**, which sidesteps the off-surface bias entirely and could surpass the mesh baseline of Huberman et al.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Background and Related Work](#2-background-and-related-work)
3. [Why Geodesics on Gaussian Splats Are Hard](#3-why-geodesics-on-gaussian-splats-are-hard)
4. [Method](#4-method)
5. [Results](#5-results)
6. [The Two Open Problems](#6-the-two-open-problems)
7. [Path Forward](#7-path-forward)
8. [Comparison to Mesh-Based Methods and Roadmap](#8-comparison-to-mesh-based-methods-and-roadmap)
9. [Status and Next Steps](#9-status-and-next-steps)
10. [Bibliography](#10-bibliography)
11. [Appendix — Changelog vs Fifth Version](#11-appendix--changelog-vs-fifth-version)

---

## 1. Project Overview

This project computes **geodesic distances directly on 3D Gaussian Splat representations**. Gaussian splats are a leading photo-realistic 3D primitive — a scene is encoded as a cloud of anisotropic 3D Gaussians, optimized by differentiable rasterization — but the surface they represent is **implicit**: there is no explicit triangulation. Classical geodesic algorithms (MMP/VTP, the Heat Method, Fast Marching on meshes) all require an explicit polygonal carrier, so none of them applies out of the box.

Huberman, Bracha and Kimmel proposed a *deep accurate solver for the geodesic problem* on meshes: a neural network trained on a small family of 2nd-order polynomial surfaces acts as a higher-order local solver inside a Fast-Marching scheme, reaching third-order accuracy in the arXiv extension. **This work transfers that paradigm from meshes to 3D Gaussian Splats.** Two innovations distinguish it from the mesh baseline:

- **The local solver is a Transformer** that reads the splat neighbourhood (inspired by ShapeSplat, which first trained a network directly on Gaussian-splat parameters), rather than a fixed polyhedral update.
- **It operates on raw Gaussian Splats** with no explicit mesh at inference time.

The system has two independent data tracks: a **Polynomial** track (synthetic analytic surfaces, clean and fully controllable) and a **TOSCA** track (real animal/human meshes, irregular topology and self-contact). Both feed the same model and propagator.

The headline empirical story has not changed since the fifth version but is now far better characterized: **the local solver is essentially exact; the open problem is global propagation.** What is new this period is (i) a concrete 3.5× propagation win from multi-source seeding, (ii) the first full TOSCA propagation numbers, and (iii) the identification and quantification of a *second* propagation failure mode — wavefront jumps — alongside the off-surface bias.

---

## 2. Background and Related Work

### 2.1 Geodesics: exact vs. fast

A geodesic is the shortest path between two points *along a surface* — the curved-space analogue of Euclidean distance. Two classical families compute it on meshes:

- **MMP / VTP (exact).** The distance wavefront is propagated face-by-face; each edge carries "windows" (intervals of exact distance) pushed into neighbouring triangles. Exact on the polyhedron, but O(n² log n) in the worst case — heavy on large meshes.
- **Fast Marching (FMM).** Solves the Eikonal equation |∇u| = 1 with an upwind, monotone front in O(n log n), but is only first-order accurate.

Both are **mesh-only** — they need a clean triangle mesh to march over.

![](figures/sixth_version/slide02_img1.png)
*Figure 1 — Geodesic distance level-sets (wavefronts) on a surface. MMP (Mitchell, Mount & Papadimitriou 1987); Fast Marching (Sethian 1996).*

### 2.2 A deep, accurate geodesic solver

Huberman, Bracha and Kimmel replace the classical polyhedral update with a **learned local solver**: a network is the per-step solver inside Fast Marching. The method bootstraps coarse-to-fine — ground-truth distances are produced on a finely-sampled mesh with an accurate (2nd-order MMP) scheme, then used to train the network to a third-order local update. Our contribution makes that solver a Transformer and moves it from meshes to splats.

![](figures/sixth_version/slide03_img1.png)
*Figure 2 — Bootstrapping a learned solver: smooth surface → fine sampling → 2nd-order MMP mesh → learned (NN) update on geodesic level-sets (Huberman, Bracha & Kimmel, SSVM 2023; arXiv:2602.22275).*

### 2.3 3D Gaussian Splatting

3D Gaussian Splatting (Kerbl et al. 2023) represents a scene as anisotropic 3D Gaussians optimized by differentiable rasterization — a photo-realistic, **mesh-free** representation.

![](figures/sixth_version/slide04_img1.png)
*Figure 3 — 3D Gaussian Splatting volume rendering (Kerbl, Kopanas, Leimkühler & Drettakis 2023).*

![](figures/sixth_version/slide05_img1.png)
*Figure 4 — A scene reconstructed as a cloud of anisotropic 3D Gaussians.*

### 2.4 Clean geometry from splats: RaDe-GS

Vanilla 3DGS optimizes *appearance*, not geometry — it uses only a photometric loss. Several works modify the pipeline to extract geometry; **RaDe-GS** (Zhang et al. 2024) is the one we build on, adding rasterization-aware depth regularization. Some methods (including the PGSR-style regularization we add for TOSCA) incorporate a distortion loss and a depth-normal consistency loss.

![](figures/sixth_version/slide06_img1.png)
*Figure 5 — RaDe-GS depth/normal regularization for cleaner splat geometry (Zhang et al. 2024; depth/normal regularization follows PGSR, Chen et al. 2024).*

### 2.5 Surface extraction: marching tetrahedra on an opacity field

Gaussian Opacity Fields (Yu, Sattler & Geiger 2024) extract a mesh by **Marching Tetrahedra** on the opacity field: space is tessellated into tetrahedra, the mesh is defined by which tetra vertices lie inside vs. outside the surface, the implicit SDF is read from the opacity field, the tetra points come from the Gaussian scales, and a binary search refines the crossing points. The same opacity-field machinery is what we reuse to compute the per-Gaussian SDF feature (§4.3).

![](figures/sixth_version/slide07_img1.png)
*Figure 6 — Tetrahedral tessellation for surface extraction (Yu, Sattler & Geiger 2024).*

![](figures/sixth_version/slide07_img2.png)
*Figure 6 (continued) — The mesh is defined by which tetra vertices fall inside vs. outside the surface.*

![](figures/sixth_version/slide08_img1.png)
*Figure 7 — Marching Tetrahedra on the opacity field; binary search refines the surface crossing.*

### 2.6 Learning from Gaussian parameters: ShapeSplat

ShapeSplat (Ma et al. 2024) trains a model directly on Gaussian-splat parameters via a Gaussian-MAE pretext task — a point-cloud transformer MAE on the splat parameters themselves. It is the precedent for a network that reads splat parameters and the inspiration for our design: a local transformer over splat-neighbour features and geodesic distances that predicts the splat's geodesic distance, improving and adapting the Huberman et al. method to Gaussian splats.

![](figures/sixth_version/slide09_img1.png)
*Figure 8 — ShapeSplat: learning directly on Gaussian-splat parameters (Ma et al. 2024).*

---

## 3. Why Geodesics on Gaussian Splats Are Hard

Four properties make this setting fundamentally harder than the mesh case — and they foreshadow the two propagation failure modes in §6:

- **No mesh.** Classical MMP/FMM have nothing to march over. The local solver must be defined on the raw point cloud.
- **Gaussians sit off the true surface.** The α-rendered surface is systematically *below* the real surface in most regions, so a straight chord between two below-surface centers under-estimates the true surface arc. *(This becomes the bias problem.)*
- **Uneven sampling.** Gaussian density varies wildly across the surface; neighbourhoods are not uniform. A neighbour graph built by Euclidean KNN can wire together points that are physically close but geodesically far. *(This becomes the jumping problem.)*
- **No ground-truth scale cue.** From positions and features alone the model cannot tell how far off-surface it is — unless we hand it an explicit SDF feature.

---

## 4. Method

### 4.1 End-to-end pipeline

```
Render COLMAP dataset → train RaDe-GS splats (+ per-Gaussian SDF) →
GT geodesic on the refined mesh → extract 3-ring patches →
train Gaussian Patch Transformer →
Fast-Marching propagation with the transformer as local solver
```

![](figures/sixth_version/slide11_img1.png)
*Figure 9 — End-to-end pipeline, from synthetic COLMAP rendering to Fast-Marching propagation.*

### 4.2 Synthetic COLMAP data generation

**Polynomial track.** Three analytic surfaces — Paraboloid (`z = x² + y²`), Saddle (`z = x² − y²`), and Hyperbolic Paraboloid — are meshed at multiple resolutions (`level_02`, `level_03`, `level_04`, in order of *increasing* Gaussian density) and rendered to synthetic COLMAP datasets with five lighting variants (`light_0 … light_4`).

**TOSCA track.** Two problems forced a rebuild relative to the original TOSCA meshes (~25 k vertices, which render poorly and yield sparse, ill-conditioned splats):

1. **Mesh density.** The whole TOSCA family is preprocessed with **butterfly-3 subdivision** (`high_res_subdivide_butterfly_3`), producing 1 M–3 M-vertex meshes — now the canonical carrier.
2. **Photometric conditioning.** The previous `blue_texture` gave noisy gradients on organic shapes; the new **NCC 3D texture** couples a 3D Perlin pattern to the surface normal, producing a more informative photometric loss and centers that align more tightly to the surface.

The active dataset spans **8 animal/human families** (cat, centaur, david, dog, horse, michael, victoria, wolf; **gorilla excluded** — no valid geodesic data) and 11 specific (shape, pose) instances for evaluation.

### 4.3 Gaussian splat training and the two SDFs

Splats are trained with **RaDe-GS** for its depth/normal consistency. For TOSCA we add a depth-distortion loss, PGSR multi-view regularization, and pruning of oversized "floater" Gaussians. Polynomial models are trained to **iteration 30 000**; TOSCA models to **iteration 45 000**.

**Two distinct signed-distance quantities appear in this project and must not be conflated:**

| | **Polynomial "SDF bias" (a *measurement*)** | **TOSCA SDF (a model *feature*)** |
|---|---|---|
| Definition | Signed distance of each Gaussian center to the **true analytic surface**, by ground-truth orthogonal projection | Signed distance to the **opacity-field surface** α = τ, probed along the Gaussian's min-scale (normal) axis |
| Source | Known closed-form surface | `centers_sdf_mode_a_k2_rec.ply` — **Mode A** (α-crossing, recursive), per `calculate_sdf.py` |
| Purpose | *Evidence* that centers drift off-surface (§5.4); **not** a model input on the polynomial track | **Input feature** to the transformer on TOSCA (`combined_tosca_subdivide_sdf_ring3`) |
| Why not used as a feature on polynomial | The polynomial opacity field is blurred *and* centers are off-surface, so an opacity-SDF would be unreliable | — |

Sign convention: `sdf < 0` means the center is inside the surface; failed/floater estimates are set to `inf` and masked. Among three opacity-probe modes (A: α-crossing; B: derivative peak; C: Laplacian inflection), **Mode A is used for TOSCA** — empirically most robust on irregular splats.

### 4.4 Ground-truth geodesic computation

**Polynomial.** Build a curvature-adaptive grid mesh from the analytic surface; project trained centers onto the surface by exact orthogonal projection (a vertical-projection bug was fixed in an earlier version); insert into a local Delaunay triangulation; iteratively refine (remove bad triangles, add support rings, Laplacian-smooth non-Gaussian vertices); select sources; run **MMP/VTP** → `gt_geodesic.npz`.

**TOSCA.** Substantially more involved because the *subdivided mesh is the carrier*: CGAL-project Gaussians onto the subdivided mesh (the "embedded mesh"); **collapse slivers** (otherwise MMP hangs on degenerate thin triangles); **protected isotropic remesh** that preserves Gaussian-anchor vertices; **MMP per source** as separate SLURM jobs (≈32 sources × 24 h; high-vertex shapes need a high-RAM node); merge; **FMM-repair** orphan Gaussians; validate (0 sentinel rows for non-gorilla shapes, symmetric matrix).

### 4.5 Patch extraction — what the Transformer sees

For each target center `P`: **Ring-1** = K nearest centers; **Ring-2** = KNN of Ring-1; **Ring-3** = KNN of Ring-2; deduplicated and capped at ≤ 128 neighbours. An **adaptive KNN** binary-searches K so the patch reaches a target neighbour count (≈128) at the target ring. Each neighbour carries `xyz`, `geo` (geodesic from `P`; label at training, FM-estimate at inference), a `visited_mask`, and the optional SDF feature.

Two non-obvious facts about the graph:

- **KNN is asymmetric.** `B ∈ Ring1(A)` does *not* imply `A ∈ Ring1(B)`; the propagator keeps a reverse-neighbour map.
- **The neighbour graph is Euclidean.** This is convenient but is the root cause of the jumping problem (§6.2): on the polynomial track it pulls in below-surface chords, and on TOSCA it bridges self-contact regions.

**Two-stage normalization (identical at train and inference).** *Stage 1* (patch generation): geodesic shift by `min_input`, then spatial scaling by mean nearest-neighbour distance → unit local scale. *Stage 2* (loader): geodesic min-max, xyz centering, and **division by the patch's max distance** — the key step that makes the model **local-scale invariant**. Denormalization reverses Stage 2 then Stage 1, clamped to ≥ `min_input`. Both stages were audited and confirmed consistent between training and inference.

### 4.6 The Gaussian Patch Transformer

A transformer over patch tokens that outputs a single scalar — the predicted geodesic from `P` to the target.

| Component | Choice | Notes |
|---|---|---|
| Positional encoding | Sorted-neighbour sinusoidal **rank** index | Beat 3D spatial encoding — the neighbour's *rank* (1st-closest, 100th-closest) is the dominant inductive bias |
| Token embedding | MLP (Linear + LayerNorm + GELU) | Beat Conv1d/PointNet-style and residual MLP |
| Attention mask | `geo > target` → masked | Enforces the FM upwind condition — a neighbour farther than the target cannot causally contribute |
| Pooling | Masked max + mean (concat) | |
| Loss (4-source / regular) | **Blended MSE** (λ = 0.95 linear-MSE + 0.05 log-MSE) | Log-MSE term prevents vanishing gradients near 0 |
| Loss (1-source variant) | **Huber** (δ = 0.2) | |
| Features | xyz (+ SDF on TOSCA) | Gaussian attributes (rot/scale/opacity) available but ablated out — no gain |

Training-time augmentation includes a canonical patch rotation and `SparseContextDropout` with `use_r1_min` (drops only neighbours with geodesic ≥ the minimum ring-1 geodesic, so the closest context is always kept — matching the FM scenario). Stochastic transforms are excluded at inference.

**The architecture is sound — the GT-oracle check.** Feeding the model clean GT context instead of FM-cascaded distances yields a **≈2000× lower MAE** (§6.1). The bias is therefore a *data/propagation* problem, not a network defect.

![](figures/sixth_version/slide14_img2.png)
*Figure 10 — Gaussian Patch Transformer: tokens over the 3-ring patch, monotonicity attention mask, masked max+mean pooling.*

![](figures/sixth_version/slide14_img1.png)
*Figure 11 — Monotonicity mask: neighbours with geodesic greater than the target are masked out of attention.*

### 4.7 Fast-Marching propagation (the propagator)

Propagation mirrors classical Fast Marching, but the per-step local solver is the Transformer rather than the Eikonal update. A monotone wavefront expands outward from the source; each popped point is solved from its already-visited neighbours, with batched GPU updates over the wavefront.

1. **Init.** Source → distance 0, VISITED.
2. **Euclidean Ring-1 seeding.** Ring-1 neighbours of the source are seeded with their Euclidean distance — near the source Euclidean ≈ geodesic (0–3 % error), and the model is unreliable with only one visited neighbour.
3. **Expand** the wavefront over ring-1 of newly-visited points (ring-1, not ring-k, so each new point has a nearby visited neighbour).
4. **Batched model call** over all wavefront points; denormalize per patch.
5. **Priority-queue update**; pop the minimum as VISITED; repeat. A reverse-neighbour map handles KNN asymmetry; `p_u_threshold = max(visited)+1` reproduces the training-time valid/beyond split (audited).

**The catch:** because the α-rendered surface is genuinely below the true surface, neighbour chords under-estimate arcs and Fast Marching accumulates that error with every step taken through below-surface points — the bias problem, made worse the deeper the propagation.

---

## 5. Results

### 5.1 Polynomial — raw model (patch-level accuracy)

| Shape | level_02 | level_03 | level_04 | Grand Mean |
|---|---|---|---|---|
| HyperbolicParaboloid | 7.55 × 10⁻⁶ | 9.66 × 10⁻⁶ | 1.06 × 10⁻⁵ | 9.28 × 10⁻⁶ |
| Paraboloid | 1.74 × 10⁻⁵ | 1.85 × 10⁻⁵ | 2.12 × 10⁻⁵ | 1.90 × 10⁻⁵ |
| Saddle | 6.92 × 10⁻⁶ | 8.56 × 10⁻⁶ | 9.25 × 10⁻⁶ | 8.24 × 10⁻⁶ |
| **Grand Mean** | **1.06 × 10⁻⁵** | **1.22 × 10⁻⁵** | **1.37 × 10⁻⁵** | **1.22 × 10⁻⁵** |

Raw patch-level MAE is on the order of **10⁻⁵** — essentially float32 numerical noise. The transformer has effectively learned the local geodesic relation on these surfaces.

![](figures/sixth_version/slide17_img1.png)
*Figure 12 — HyperbolicParaboloid level_02, raw model: GT vs. predicted geodesic at the patch level — visually identical.*

![](figures/sixth_version/slide17_img2.png)
*Figure 12 (continued) — Same scene under full propagation: GT vs. predicted; the far field drifts low under accumulated bias.*

The patch-level error grows with local point spacing (sparser neighbourhoods are harder), but stays minuscule in absolute terms; full propagation, by contrast, is dominated by accumulated bias.

![](figures/sixth_version/slide16_img1.png)
*Figure 13 — Polynomial raw-model log-error vs. mean ring-1 distance (errors down to 10⁻¹²).*

![](figures/sixth_version/slide16_img2.png)
*Figure 14 — Polynomial full-propagation log-error vs. mean ring-1 distance (errors ~10⁻²) — the accumulated below-surface bias.*

![](figures/sixth_version/slide18_img1.png)
*Figure 15 — Polynomial level_04, raw model: GT vs. predicted geodesic across the three surfaces.*

### 5.2 Polynomial propagation — the 4-source improvement

Full Fast-Marching propagation is far worse than the patch model, but **spreading the sources cuts the error 3.5×**:

| | 1-source | **4-source** | Improvement |
|---|---|---|---|
| level_02 | 5.44 × 10⁻² | **1.23 × 10⁻²** | 4.4× |
| level_03 | 2.84 × 10⁻² | **1.06 × 10⁻²** | 2.7× |
| level_04 | 3.87 × 10⁻² | **1.41 × 10⁻²** | 2.7× |
| **Grand Mean** | **4.25 × 10⁻²** | **1.23 × 10⁻²** | **3.5×** |
| Gap to raw model | ≈ 3500× | **≈ 1000×** | |

Per-surface 4-source propagation MAE: HyperbolicParaboloid 1.02 × 10⁻², Paraboloid 1.20 × 10⁻², Saddle 1.48 × 10⁻².

**Why four sources help.** The four sources are spread across the surface (FPS/uniform), so the wavefront never has to travel from one corner to the opposite one. Each front therefore covers a **shorter distance**, passing through **fewer off-surface vertices** before it meets a neighbouring front — which reduces *both* the accumulated below-surface bias *and* the opportunity for wavefront jumps. It is a propagation-geometry fix, not a model change.

![](figures/sixth_version/foursrc_error_graph.png)
*Figure 16 — 4-source propagation error vs. local point density across the three surfaces; error still rises with ring-1 spacing (fit slope 1.28) but the overall level is far below the 1-source run.*

![](figures/sixth_version/slide20_img1.png)
*Figure 17 — 4-source polynomial heatmaps at level_04 (best vs. worst lighting), per surface: GT, predicted, and (Pred−GT) error. Residual error is the below-surface bias, strongest under the worst lighting.*

![](figures/sixth_version/slide19_img1.png)
*Figure 18 — Polynomial level_04, full propagation: GT vs. predicted geodesic — the far field drifts low (accumulated bias) compared with the raw model in Figure 15.*

### 5.3 Density dependence

Counter-intuitively, *denser* Gaussians give *worse* propagation, because the multiplicative bias compounds over more steps. On the worst polynomial scene (HyperbolicParaboloid, light_0, 1-source):

| Resolution | Gaussian count | Propagation MAE | Bias |
|---|---|---|---|
| level_04 | 38 392 | 0.022 | −0.021 |
| level_03 | 45 390 | 0.029 (+33 %) | −0.027 |
| level_02 | 84 357 | **0.101 (≈ 5×)** | **−0.099** |

Doubling the Gaussian count roughly **quintuples** the MAE — the bias compounds super-linearly with propagation depth.

### 5.4 SDF evidence — Gaussians are off-surface (polynomial)

Computing the signed distance of every center to the *true analytic surface* (the polynomial "SDF bias" measurement, not a model feature) confirms the mechanism:

![](figures/sixth_version/slide22_img1.png)
*Figure 19 — GT signed distance of Gaussian centers to the true polynomial surface (level_02). HyperbolicParaboloid: **74 % below** (mean −0.0035). Saddle: **81 % below** (mean −0.0043). Paraboloid: only **6 % below** / 94 % above (mean +0.0154).*

Saddle and HyperbolicParaboloid have most centers below the surface → negative chord bias. Paraboloid is the exception (mostly above). Because the polynomial models have **no SDF input**, they cannot correct for this — which is exactly why their propagation drifts low. TOSCA models *do* receive the (opacity-field) SDF feature.

### 5.5 TOSCA — raw model (SDF-aware)

On the rebuilt TOSCA pipeline (`combined_tosca_subdivide_sdf_ring3`, butterfly-3, NCC-3D texture, SDF feature, best sweep per shape), the raw-model MAE is **≈ 2.6 × 10⁻²** across 11 organic shapes — the same order as the *polynomial propagation* error, and the SDF feature keeps it stable across very different shapes. (Earlier TOSCA models without a usable SDF feature were markedly worse.)

- **Best:** `wolf0` 1.67 × 10⁻², `cat0` 1.73 × 10⁻².
- **Worst:** `horse10` 3.69 × 10⁻², `horse0` 3.53 × 10⁻².

![](figures/sixth_version/slide23_img2.png)
*Figure 20 — TOSCA prediction error vs. local point density, raw model (per shape category).*

![](figures/sixth_version/slide25_img2.png)
*Figure 21 — TOSCA best raw-model sweeps: GT geodesic, predicted, and (Pred−GT) error — clean, near-uniform error fields.*

### 5.6 TOSCA — full propagation

Full Fast-Marching propagation was run on the 11 shapes. It exposes the **jumping problem** in the starkest possible way: propagation MAE explodes on self-contact poses while staying moderate elsewhere.

| Shape | MAE (raw) | MAE (full propagation) |
|---|---|---|
| wolf0 | 1.67 × 10⁻² | 6.94 × 10⁻¹ |
| cat0 | 1.73 × 10⁻² | 4.20 × 10⁻¹ |
| dog0 | 2.18 × 10⁻² | **3.04 × 10⁻¹** (best) |
| david0 | 2.25 × 10⁻² | 4.37 × 10⁻¹ |
| michael2 | 2.41 × 10⁻² | **8.92 × 10⁰** (worst) |
| victoria0 | 2.41 × 10⁻² | 3.68 × 10⁻¹ |
| cat2 | 2.68 × 10⁻² | 3.33 × 10⁰ |
| centaur0 | 2.90 × 10⁻² | 8.69 × 10⁻¹ |
| centaur5 | 3.42 × 10⁻² | 2.20 × 10⁰ |
| horse0 | 3.53 × 10⁻² | 1.32 × 10⁰ |
| horse10 | 3.69 × 10⁻² | 3.01 × 10⁰ |
| **GRAND MEAN** | **2.60 × 10⁻²** | **4.71 × 10⁰** (as reported) |

*Note on the grand mean: the arithmetic mean of the eleven per-shape propagation values is ≈ 2.0; the deck's grand-mean cell reads 4.71, i.e. a heavier weighting toward the high-error shapes. Either way the figure is dominated by the `michael2` self-contact failure.*

The pattern is unambiguous: the **worst shapes are the self-contact poses** — `michael2` (a kneeling human whose hand/arm is near the leg), `centaur5`, `horse10`, `cat2` — while clean, well-separated poses (`dog0`, `victoria0`, `cat0`) stay around 0.3–0.4. The raw-model ranking does **not** predict the propagation ranking, confirming that the propagation failure is a *graph/geometry* problem, not a model-accuracy problem.

![](figures/sixth_version/slide23_img1.png)
*Figure 22 — TOSCA prediction error vs. local point density under full propagation — the error level and spread rise relative to the raw model (Figure 20).*

![](figures/sixth_version/slide25_img1.png)
*Figure 23 — TOSCA best full-propagation sweeps (dog0 0.30, victoria0 0.37, cat0 0.42): GT, predicted, error. Error fields stay light and diffuse.*

![](figures/sixth_version/slide26_img1.png)
*Figure 24 — TOSCA worst full-propagation sweeps (michael2 8.92, cat2, horse10): the error heatmaps show concentrated bright streaks where the wavefront jumped across contact regions.*

![](figures/sixth_version/slide26_img2.png)
*Figure 25 — Additional worst-case TOSCA sweeps (centaur/horse), showing the same contact-region error concentration.*

---

## 6. The Two Open Problems

Both problems have the **same root cause**: the Euclidean neighbour graph and chords the solver uses diverge from the true geodesic structure of the surface. They manifest differently per track.

### 6.1 Off-surface bias (dominant on polynomial)

**Mechanism.** Trained centers drift below the reconstructed surface in dense regions. A per-connected-component analysis on the worst polynomial scene shows the large components — where almost all propagation happens — have 3–5× more off-surface drift than small ones. When two centers both sit below the surface, the chord between them is shorter than the surface arc — a tiny per-step error (ε ≈ 2–3 %) that Fast Marching accumulates.

**Why it cascades (derivation).** If all neighbour geodesics in a patch are biased by a factor (1 − ε): Stage-1 normalization scales both the shift and the xyz by (1 − ε); Stage-2 `max_dist` is computed from (unbiased) xyz, so the relative geodesic scale is preserved; the model is approximately linear in the input geodesic scale, so `pred ≈ target_gt × (1 − ε)`, giving

```
bias = pred − target_gt ≈ −ε · target_gt
```

The bias grows **linearly with the true distance**, with a slope ε that *itself* grows with depth because each new step uses already-biased neighbours. Empirical bins match: ε ≈ 0.6 % at GT 0.6–0.8 (bias −0.0045) rising to ε ≈ 2.8 % at GT 1.6–1.8 (bias −0.048).

**GT-oracle confirmation (the key ablation).** Feeding the model **GT** neighbour distances instead of FM-cascaded ones, on the same 38 394-point scene:

| metric | Full FM | **Oracle GT context** | factor |
|---|---|---|---|
| MAE | 0.0244 | **0.000012** | ≈ 2000× |
| Mean bias | −0.0239 | **+0.000001** | ≈ 24000× |
| RMSE | 0.0381 | **0.000031** | ≈ 1200× |
| Max abs error | 0.1249 | **0.0029** | ≈ 43× |
| R² | 0.9938 | **1.000000** | — |

With pristine context the model is bias-free across the full range. **The bias is entirely a propagation artifact, not a model defect.**

### 6.2 The jumping problem (dominant on TOSCA)

The neighbour graph is built by **Euclidean KNN on the centers**. Where two surface regions are physically close but geodesically far — a hand touching a leg, two limbs in contact — KNN creates spurious edges, and the monotone Fast-Marching wavefront **jumps across them**, short-circuiting the true geodesic and assigning a far-too-small distance to everything downstream.

**The detector.** A jumped point inherits an abnormally large number of "valid" (visited) neighbours, because the Euclidean stencil over-collects across the contact bridge. Mean absolute error is ~0.05 for points with up to ~80 valid neighbours, then **jumps to ~0.75 at 80–160 and ~4.3 above 160** (median valid-neighbour count is 33). High valid-neighbour count is thus a clean signature of a jump.

![](figures/sixth_version/slide27_img1.png)
*Figure 26 — The jump signature. Left: absolute error vs. number of valid neighbours (median 33). Right: mean absolute error by valid-neighbour bin — flat until ~80, then exploding (≈0.75 at 80–160, ≈4.3 above 160). Abnormally many valid neighbours = the Euclidean stencil bridged a contact region.*

**Where it bites.** Concentrated at body-part contacts on the worst shapes (`michael2`, `centaur5`, `horse10`, `cat2`) — exactly the shapes with catastrophic propagation MAE in §5.6.

**Both tracks, different triggers.** The jump phenomenon is not TOSCA-only. On the **polynomial** track the same divergence appears through **below-surface Gaussians** (chords cut beneath/through the sheet); on **TOSCA** it appears through Euclidean edges bridging **touching parts**. In both cases the Euclidean graph fails to respect the manifold.

### 6.3 What we have ruled out

The propagation error is physically real, multiplicatively cascading, and depth-correlated — it is **not** a bug in the FM logic. We have eliminated:

| Hypothesis | Status |
|---|---|
| Outlier-filter mis-tuning | **Ruled out** — thresholds are ~2000× too loose to fire; tightening them *worsens* deep-bin bias |
| `p_u_threshold` bug | **Ruled out** — `max(visited)+1` reproduces the training valid/beyond split |
| Sparse frontier context | **Ruled out** — bias is catastrophic even with ~115 visited neighbours |
| Refinement passes | **Ruled out** — provably a no-op at float32; output NPZs are bit-identical |
| Near-source / Euclidean-seeding bias | **Ruled out** — near-source bias ≈ 0; first ~100 steps are clean |
| Ring-1 visit order | Matches GT order 100 % |
| Local-Dijkstra floor | Catastrophic over-correction |

---

## 7. Path Forward

The diagnosis points to a single prescription: **feed the solver faithful neighbour geometry.** Four levers, in order of demonstrated impact:

### 7.1 Spread the sources (done — 3.5×)

Multi-source FPS/uniform seeding shortens propagation paths so the wavefront crosses fewer off-surface vertices and has fewer chances to jump. Already validated on polynomial (§5.2): 4.25 × 10⁻² → 1.23 × 10⁻².

### 7.2 SDF feature (TOSCA only — active)

The opacity-field SDF (Mode A) gives the model an explicit off-surface cue and keeps raw TOSCA MAE stable across shapes (§5.5). It is **not** applicable to the polynomial track, where the opacity field is blurred and the SDF estimate would be unreliable.

### 7.3 Manifold-aware neighbours: Mahalanobis + recursive on-manifold KNN

Replace the isotropic Euclidean KNN that causes jumps with a graph that respects the surface:

- **Mahalanobis KNN** — re-rank neighbours by a covariance-aware (Gaussian-shape) distance instead of isotropic Euclidean. Infrastructure exists (`use_mahalanobis`, two-stage: an 8× Euclidean candidate pool re-ranked by the symmetric Mahalanobis distance); currently off in production.
- **Recursive on-manifold KNN** (from Huberman et al.) — build neighbourhoods by recursive ring-by-ring (KNN-of-KNN) expansion, gated so edges stay on the manifold, so the stencil follows the surface rather than crossing contact bridges.

Together these directly attack the jump mechanism in §6.2 by preventing the spurious cross-contact edges from ever entering the graph.

### 7.4 Run the Transformer directly on meshes

A distinct and ambitious direction: apply the **same** Transformer local solver to **mesh vertices** instead of splat centers. The infrastructure already exists (`input_type: mesh`): neighbourhoods come from **mesh topology** (ring-1 = the 1-ring, ring-k = k-hop BFS), with the Stage-1 scale set to the per-vertex mean incident-edge length. This:

- **Eliminates the off-surface bias entirely** — vertices lie *on* the surface, so chords no longer cut beneath it.
- **Eliminates jumps** — topological 1-rings cannot bridge geodesically-distant contact regions the way Euclidean KNN does.
- **Could surpass the Huberman et al. mesh solver** — our Transformer is a more expressive local solver than their fixed polyhedral update, so on the *same* mesh carrier it may achieve higher accuracy.

A multi-level mesh dataset (butterfly level-0 down to nested-decimated levels) with exact-VTP ground truth is already part of the pipeline, making this a near-term experiment rather than a from-scratch build.

---

## 8. Comparison to Mesh-Based Methods and Roadmap

The principal difference between this system and the Huberman–Bracha–Kimmel mesh solver is the **carrier**: their solver operates on a clean triangulation; ours operates on an off-surface Gaussian point cloud. The two propagation problems of §6 are **specific to the splat setting** and have no analogue on a mesh — on a mesh, vertices lie on the surface (no bias) and topology defines the neighbourhood (no Euclidean jumps).

This has two consequences for the roadmap:

1. **On splats**, our raw-model patch accuracy (1.22 × 10⁻⁵) is competitive with the mesh baseline; the remaining gap is entirely in propagation and is addressed by §7.1–7.3.
2. **On meshes** (§7.4), running our Transformer on the same carrier as Huberman et al. is the cleanest head-to-head: it removes the splat-specific confounders and tests whether a learned *Transformer* local solver beats their learned polyhedral update. A quantitative comparison on shared test shapes is the natural next milestone.

---

## 9. Status and Next Steps

### What is done

- **Polynomial pipeline retrained** on corrected data; raw-model MAE **1.22 × 10⁻⁵**.
- **4-source propagation win** validated: **4.25 × 10⁻² → 1.23 × 10⁻²** (3.5×).
- **TOSCA pipeline rebuilt** (butterfly-3, NCC-3D texture, opacity-field SDF Mode A) and evaluated: raw-model MAE **2.6 × 10⁻²** across 11 shapes; **full propagation** run on all 11.
- **Both propagation failure modes diagnosed**: off-surface bias (math derivation + GT-oracle ablation) and Euclidean-KNN jumps (valid-neighbour detector).

### In progress / next

- **Manifold-aware neighbours** — turn on Mahalanobis + recursive on-manifold KNN and re-measure TOSCA propagation, especially on self-contact shapes.
- **Transformer-on-mesh** — train and evaluate the solver on the multi-level mesh track; target a head-to-head against Huberman et al.
- **Broaden TOSCA propagation** beyond the current 11 shapes once the jump fix lands.

### Known gaps

- TOSCA propagation is currently dominated by jumps on self-contact poses (`michael2` 8.92); the jump fix (§7.3) is the gating item before TOSCA propagation numbers are meaningful.
- The deck's TOSCA propagation grand-mean cell (4.71) does not equal the arithmetic per-shape mean (≈2.0); worth reconciling the aggregation when the table is regenerated.

**One-line takeaway:** *The Transformer solves local geodesics accurately; closing the propagation gap is about feeding it faithful neighbour geometry — spread sources, add SDF, and replace Euclidean KNN with manifold-aware neighbours or move to the mesh — not changing the network.*

---

## 10. Bibliography

- [1] Z. Yu, T. Sattler, A. Geiger. **Gaussian Opacity Fields: Efficient Adaptive Surface Reconstruction in Unbounded Scenes.** SIGGRAPH Asia 2024. https://arxiv.org/abs/2404.10772
- [2] B. Zhang, C. Fang, R. Shrestha, Y. Liang, X. Long, P. Tan. **RaDe-GS: Rasterizing Depth in Gaussian Splatting.** ACM TOG. https://arxiv.org/abs/2406.01467
- [3] A. Guédon, D. Gomez, N. Maruani, B. Gong, G. Drettakis, M. Ovsjanikov. **MILo: Mesh-In-the-Loop Gaussian Splatting for Detailed and Efficient Surface Reconstruction.** SIGGRAPH Asia 2025. https://arxiv.org/abs/2506.24096
- [4] D. Chen, H. Li, W. Ye, Y. Wang, W. Xie, S. Zhai, N. Wang, H. Liu, H. Bao, G. Zhang. **PGSR: Planar-based Gaussian Splatting for Efficient and High-Fidelity Surface Reconstruction.** IEEE TVCG 2024. https://arxiv.org/abs/2406.06521
- [5] Y. Liu, Z. Shen, W. Wang, et al. **Shape-Splats: Surface-Aligned Gaussian Splatting.** CVPR 2024. https://arxiv.org/abs/2401.05320
- [6] Q. Ma, et al. **ShapeSplat: A Large-Scale Dataset of Gaussian Splats and Their Generative Applications** (Gaussian-MAE pretext task). 2024. https://arxiv.org/abs/2408.10380
- [7] S. Huberman, A. Bracha, R. Kimmel. **Deep Accurate Solver for the Geodesic Problem.** SSVM 2023, LNCS Vol. 14009.
- [8] S. Huberman, A. Bracha, R. Kimmel. **Deep Accurate Solver for the Geodesic Problem (extended).** arXiv:2602.22275, 2026. *— The mesh + FMM baseline our patch-transformer paradigm transfers to 3D Gaussian Splats.*
- [9] J. S. B. Mitchell, D. M. Mount, C. H. Papadimitriou. **The Discrete Geodesic Problem.** SIAM J. Computing 16(4), 1987. *— MMP exact geodesics; used for ground truth.*
- [10] J. A. Sethian. **A Fast Marching Level Set Method for Monotonically Advancing Fronts.** PNAS 93(4), 1996. *— FMM, our propagation backbone.*

---

## 11. Appendix — Changelog vs Fifth Version

| Section | v5 (2026-05-28) | v6 (2026-06-14) |
|---|---|---|
| Abstract | Raw-vs-propagation + bias finding | + TOSCA propagation, the **jump problem**, the **4-source win**; framed as two coupled obstacles |
| Open problems | One (bias) | **Two** — bias *and* Euclidean-KNN jumps, with a common root and a shared detector |
| Polynomial propagation | 1-source 4.25 × 10⁻² (≈3500×) | + **4-source 1.23 × 10⁻²** (≈1000×, 3.5× win) and *why* spreading sources helps |
| SDF | Conflated; "polynomial has no SDF" | **Two distinct SDFs** clarified — polynomial GT-projection *measurement* vs. TOSCA opacity-field *feature* (Mode A); SDF is a TOSCA-only lever |
| TOSCA results | Pending placeholder | **Raw-model 2.6 × 10⁻²** across 11 shapes **and full propagation** (per-shape table, best/worst heatmaps) |
| Jumping | Absent | New §6.2 with the valid-neighbour detector and the self-contact analysis |
| Mitigations | FM+Dijkstra average; multiplicative noise aug | Replaced by **manifold-aware KNN** (Mahalanobis + recursive on-manifold) and **transformer-on-mesh**; FM+Dijkstra and multiplicative-noise dropped |
| Roadmap | Comparison "on the roadmap" | **Transformer-on-mesh** as a concrete head-to-head to potentially surpass Huberman et al. |
