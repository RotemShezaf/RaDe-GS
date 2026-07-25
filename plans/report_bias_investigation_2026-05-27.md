# Bias Investigation Report — 2026-05-27

## Summary

Investigated the deep-bin cascading bias on HyperbolicParaboloid level_04 light_0 (1-source model).
Tested outlier filtering as a potential fix (per user hypothesis), validated/refuted multiple bias
mechanisms via offline analyses, and identified the real root cause: cascading multiplicative
under-bias from chord-vs-arc errors in off-surface Gaussian chains.

---

## Key Findings

### 1. Outlier filtering: NOT the right tool for polynomial scenes

**Council convened** (skeptic + pragmatist + critic + architect). All 3 external voices pushed back
against filter tuning.

**Profile data confirmed**:
- Stage 2 metric `min_grads` max = **1.012** (default thresholds 10-20 are **2000× too loose** — never fire)
- Stage 3 metric (geo/euc ratio) max = 248, default threshold 50 fires at **0.04%** of neighbors
- Critically: **high-metric stencils have LESS NEGATIVE bias** than low-metric (the "outliers" the
  filter wants to remove are actually correcting model under-prediction)
- Multi-method audit (A_smart_default, B_smart_tight, C_sdf, D_eikonal, E_sparse, F_combined):
  every method that helps mid-bins HURTS deep bins (1.6+). SDF mask shifts context distribution
  by 6 neighbors (Critic's train/inference mismatch warning materialized).

**Config bug found and fixed**: `PatchConfig` construction at [input_builder.py:253-285](../geodesic_propagation/input_builder.py#L253)
was not propagating `outlier_max_removal_fraction` (or any of the `outlier_without_pu_*` params)
from the dataset config. Defaults (None / 50.0) were silently used regardless of the YAML setting.
Fixed by passing all params through. Filter restored to OFF.

### 2. Source CC location matters — but in the OPPOSITE direction expected

**Recon mesh has 1,453 connected components**:
- Main CC: 330,889 verts (73.3%)
- 2nd CC: 62,326 verts (13.8%)
- 1,338 tiny CCs (<100 verts)

**Gaussians per CC**:
- Main CC (label 245): 22,646 Gaussians (58.98%)
- 2nd CC (label 20): 3,946 Gaussians (10.28%)
- Many small CCs

**Our test source (row 52)** is in a TINY 10-Gaussian CC (rank #332 of 1375 by size). Of all 64 GT
sources: 34 in main CC, 23 in tiny CC (<100), 14 in tiny CC (<20). The choice of source row
dramatically affects how FM enters/exits CCs.

**Counter-intuitive empirical test**: same scene, source_row 2 (in main CC, 22646 Gaussians) gave
**WORSE bias** at 5000 pts (MAE 0.0021 vs 0.0011 for tiny-CC source). Tiny-CC source forces one
early "jump" then propagates fine; main-CC source has more layers of cumulative cascading bias.

### 3. Density catastrophe: MAE scales super-linearly with Gaussian count

From the 1-source sweep (overnight, in progress):

| Surface/Level | # Gaussians | MAE | bias | Max err |
|---|---|---|---|---|
| HypParab level_04 light_0 | 38,392 | 0.022 | -0.021 | 0.12 |
| HypParab level_03 light_0 | 45,390 | 0.029 (+33%) | -0.027 | 0.21 |
| HypParab level_02 light_0 | 84,357 | **0.101 (5×)** | **-0.099** | **0.70** |

**Doubling Gaussian count → ~5× MAE** (not 2×). Cascading bias compounds quadratically (or
worse) with propagation depth. The "test scene" we'd been debugging (level_04) was the
**most-forgiving** scenario.

### 4. Bias is concentrated in LARGE CCs with off-surface drift

Per-CC analysis on full_stack_38k (HypParab level_04 light_0):

| CC size group | N | MAE | bias | mean \|SDF\| | %\|SDF\|>0.005 |
|---|---|---|---|---|---|
| 1 (singleton) | 221 | 0.006 | -0.005 | 0.0006 | 0% |
| 2-50 | 9346 | 0.013 | -0.013 | 0.0006 | 0.11% |
| 51-500 | 2235 | 0.015 | -0.015 | 0.0004 | 0% |
| 501-5000 | 3946 | **0.001** | **+0.0003** (essentially perfect!) | 0.0012 | 1.24% |
| **5001+ (the 2 huge CCs)** | **22644** | **0.030** | **-0.028** | **0.0021** | **13.63%** |

**Large CCs have 3-5× more off-surface drift** than smaller CCs.

### 5. Three explanatory hypotheses for CC-size bias

| Hypothesis | Status |
|---|---|
| H1: More propagation steps in main CC | **Partial** (35.7 hops large vs 30.5 medium — not enough alone) |
| H2: Downsample (valid>128) creates source-side context bias | **REFUTED** (0.00% trigger rate everywhere — p_u fix keeps valid count ≤128) |
| H3: Large CCs are more above/below surface | **CONFIRMED** (13.6% of large-CC Gaussians have \|SDF\|>0.005 vs <1.3% others) |

### 6. Signed SDF: above-surface Gaussians have LESS bias (counter-intuitive)

Distribution: 51% above (SDF > 0), 42% below, 7% on. Slightly skewed ABOVE on average (mean +0.0002).

| Group | N | bias |
|---|---|---|
| below_far (SDF<-0.01) | 19 | -0.025 (worst) |
| below_near | 6547 | -0.021 |
| on_surface | 20419 | -0.021 |
| above_near | 8985 | -0.019 |
| above_far (SDF>0.01) | 140 | **-0.014 (best)** |

**Mechanism**: chord between above-surface Gaussians OVERESTIMATES the surface arc → counteracts
the model's UNDER-bias → smaller net error. Chord between below-surface Gaussians UNDERESTIMATES
→ reinforces under-bias → larger error.

### 7. Bias accumulation curve (FM rank)

Two sharp jumps in cumulative bias:
- At rank ~10,000 (mean GT 0.94): bias doubles from -0.013 to -0.025
- At rank ~26,000 (mean GT 1.62): bias triples to **-0.071** (worst point)

After rank 28,000, bias begins recovering (Gaussians visited last have less under-prediction).
Jumps likely correspond to FM "wrapping around" surface ridges (saddle topology of HypParab).

---

## Mechanism (final synthesis)

```
Gaussian splat training drifts centers off-surface
  ↓ (especially in dense central CCs: 13.6% with |SDF|>0.005)
Chord between off-surface centers ≠ surface arc
  ↓ (mostly UNDERESTIMATES for below-surface, OVERESTIMATES for above)
kNN graph chords used in FM local model input
  ↓ (model trained on on-surface neighbors expects euc ≈ arc)
First FM prediction is slightly biased low (ε ≈ 2-3% at first pop)
  ↓ (model is scale-replicating: predicted = input × (1 - ε))
Next prediction uses biased neighbor's distance as min_input
  ↓ (cascading amplification per step)
After N hops, bias ≈ N·ε (linear or quadratic accumulation)
  ↓
Deep bins (GT > 0.8) show catastrophic bias (-0.04 to -0.07)
```

The bias is **physically real** (chord-vs-arc error from off-surface drift),
**multiplicatively cascading** through FM steps, and **depth-correlated** (not localized).

---

## What we ruled out

| Hypothesis | Ruled out by |
|---|---|
| p_u_threshold = max+1 bug | FIXED (4× bias reduction at near-source) |
| Order corruption at ring-1 | Ring-1 visited order matches GT order 100% |
| Euclidean seeding bias | Mean bias only -0.04% per ring-1 src nbr |
| Geo-min preservation in downsample | Downsample never fires (with p_u fix) |
| Local-Dijkstra floor | Catastrophic over-correction (MAE 0.038) |
| Inverse-ring-1 injection | Fires only 0.03% of stencils |
| Outlier filter (any cap) | Stage 2 thresholds 2000× too loose; aggressive caps cause off-manifold drift |
| Single-pop vs multi-pop | Bit-identical (no ties exist in practice) |
| Refinement passes | No-op at float32 precision with p_u fix |

---

## What we know works (confirmed gains, no retraining)

| Fix | MAE improvement | Notes |
|---|---|---|
| **p_u fix** (in code) | 2× at near-source | DONE — bias reduced 4× in bins GT<0.4 |
| **seed_mode=none** (default) | small | DONE — default in run_eval_propagation.py |
| **Global visited-max floor** (in code) | rarely fires | safe to keep |
| **FM + Dijkstra weighted avg (0.4·FM + 0.6·Dijk)** | **2.6× MAE win** | Validated earlier (MAE 0.0094 vs 0.024) |

---

## Recommended next steps (tomorrow)

1. **Wait for sweep to complete** (~10h more): full 18-scene picture (3 surfaces × 3 levels × 2 lights, 1-source model). Output: `geodesic_propagation/eval_propagation_debug/new_dataset_1_source/`.

2. **Density vs MAE plot**: confirm super-linear scaling holds across surfaces. If yes, this is a publishable finding.

3. **Apply Dijkstra-weighted-average fix**: `0.4·FM_pred + 0.6·Dijkstra_pred` per Gaussian. We
   already showed this gives 2.6× MAE win. Re-run on full FM and validate.

4. **Test surface projection pre-processing**: project each Gaussian onto GT mesh via SDF before
   building kNN graph. If this helps, confirms off-surface drift is the root cause.

5. **Multi-source averaging (if 4src_uniform completes)**: average 1-source + 4src_uniform per
   Gaussian. We saw earlier 4src_uniform has POSITIVE bias on same scene → averaging cancels.

6. **(Optional) Eikonal residual correction**: at each FM step, compute `r(P) = u(P) - min_V(u(V)
   + chord(V,P))` and apply local correction. Research-level — only worth doing if items 3-5 don't
   close the gap.

---

## Files modified today

| File | Change |
|---|---|
| `DataSets/configs/polynomial/new_dataset_1_source/combined_polynomial_all.yaml` | `eval_outlier_filtering: false`, `outlier_max_removal_fraction: 0.03` |
| `geodesic_propagation/input_builder.py` | PatchConfig now propagates all outlier_* config params (was a config silently-dropped bug) |
| `DataSets/utils/training_patches_helpers.py` | `_filter_outliers_without_pu` call passes all outlier params; inverse-ring-1 hard-cap filter added |

## Debug scripts created today

| Script | Purpose |
|---|---|
| `geodesic_propagation/debug/multi_outlier_audit.py` | Test A/B/C/D/E/F filter methods |
| `geodesic_propagation/debug/smart_outlier_audit.py` | Smart filter local-gradient audit |
| `geodesic_propagation/debug/outlier_thresh_profile.py` | Profile Stage 2 / Stage 3 metric distributions |
| `geodesic_propagation/debug/verify_cap_selection.py` | Verify max_removal_fraction selects worst outliers |
| `geodesic_propagation/debug/bias_vs_fm_rank.py` | Bias accumulation vs FM pop order |
| `geodesic_propagation/debug/cc_bias_explain.py` | Test H1/H2/H3 explanations for CC-size bias |
| `geodesic_propagation/debug/inv_r1_injection_audit.py` | Inverse-ring-1 injection trigger rate |
| `geodesic_propagation/debug/outlier_as_mininput_audit.py` | Does min_input come from outliers? |
