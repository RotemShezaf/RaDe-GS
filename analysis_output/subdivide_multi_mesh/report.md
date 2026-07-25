# All-TOSCA √3 vs MBASS butterfly analysis

Subdivision schemes:
- **√3** (Kobbelt 2000) — face count ×3 per step, smooths originals.
- **butterfly / MBASS** (Jeong, Kim, Yoon 2024) — face count ×4 per step, ω is the tension parameter. Paper proves **C² for ω ∈ [0.4, 2.5]** (Sec. 4); ω = 0 is the classical interpolatory butterfly (only C¹).

ω grid evaluated: [0.0, 0.4, 1.0].
Targets: mid≈400,000 verts, high≈2,000,000 verts.

## Tier `mid`  (target ≈ 400,000 verts)

| scheme | ω | n | H95/diag % | edge CV | Q avg | 1-Q max | ‖∇n‖₂  (C¹ proxy, ↓) | dihedral σ° | ‖∇H‖₂  (C² proxy, ↓) | |Δarea|% | max ΔP₀ | watertight | t̄ [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sqrt3 | — | 17 | 0.2221 | 0.848 | 0.734 | 0.9836 | 6.801e-02 | 3.584 | 1.290e+01 | 1.2846 | 1.73 | 35% | 11.37 |
| butterfly | 0.00 | 17 | 0.2230 | 0.883 | 0.6738 | 0.9931 | 9.557e-02 | 5.479 | 2.321e+01 | 0.3819 | 0 | 35% | 19.34 |
| butterfly | 0.40 | 17 | 0.2216 | 0.869 | 0.7058 | 0.9871 | 6.911e-02 | 3.812 | 2.271e+01 | 0.4041 | 0.792 | 35% | 19.13 |
| butterfly | 1.00 | 17 | 0.2224 | 0.859 | 0.7372 | 0.9804 | 5.461e-02 | 2.909 | 1.667e+01 | 1.3011 | 1.76 | 35% | 19.31 |

### `mid`-tier per-metric tally

| metric | √3 | butterfly ω=0.00 | butterfly ω=0.40 | butterfly ω=1.00 |
|---|---|---|---|---|
| Surface fidelity (H95/diag) | 0.2221 | 0.223 | 0.2216 ✓ | 0.2224 |
| Edge regularity (CV) | 0.8476 | 0.883 | 0.8694 | 0.8587 |
| Triangle quality Q avg | 0.734 | 0.6738 | 0.7058 | 0.7372 ✓ |
| Worst-triangle distortion | 0.9836 | 0.9931 | 0.9871 | 0.9804 ✓ |
| Normal-field smoothness (C¹ proxy) | 0.06801 | 0.09557 | 0.06911 | 0.05461 ✓ |
| Dihedral angle spread | 3.584 | 5.479 | 3.812 | 2.909 ✓ |
| Curvature-field smoothness (C² proxy) | 12.9 | 23.21 | 22.71 | 16.67 |
| Absolute area loss | 1.285 | 0.3819 ✓ | 0.4041 ✓ | 1.301 |
| Original-vertex preservation | 1.734 | 0 ✓ | 0.7916 ✓ | 1.756 |
| Watertight rate (higher better) | 0.3529 | 0.3529 | 0.3529 | 0.3529 |

(✓ = beats √3 on this metric.)

## Tier `high`  (target ≈ 2,000,000 verts)

| scheme | ω | n | H95/diag % | edge CV | Q avg | 1-Q max | ‖∇n‖₂  (C¹ proxy, ↓) | dihedral σ° | ‖∇H‖₂  (C² proxy, ↓) | |Δarea|% | max ΔP₀ | watertight | t̄ [s] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sqrt3 | — | 5 | 0.2212 | 0.808 | 0.7361 | 0.9713 | 2.542e-02 | 1.394 | 2.989e+01 | 1.3027 | 1.5 | 40% | 71.63 |
| butterfly | 0.00 | 5 | 0.2216 | 0.836 | 0.676 | 0.9934 | 4.821e-02 | 2.857 | 3.821e+01 | 0.3870 | 0 | 40% | 111.64 |
| butterfly | 0.40 | 5 | 0.2201 | 0.824 | 0.7067 | 0.9749 | 3.185e-02 | 1.846 | 3.593e+01 | 0.3962 | 0.675 | 40% | 113.24 |
| butterfly | 1.00 | 5 | 0.2211 | 0.813 | 0.7373 | 0.955 | 2.439e-02 | 1.358 | 2.941e+01 | 1.3014 | 1.5 | 40% | 110.94 |

### `high`-tier per-metric tally

| metric | √3 | butterfly ω=0.00 | butterfly ω=0.40 | butterfly ω=1.00 |
|---|---|---|---|---|
| Surface fidelity (H95/diag) | 0.2212 | 0.2216 | 0.2201 ✓ | 0.2211 ✓ |
| Edge regularity (CV) | 0.8082 | 0.8364 | 0.824 | 0.8134 |
| Triangle quality Q avg | 0.7361 | 0.676 | 0.7067 | 0.7373 ✓ |
| Worst-triangle distortion | 0.9713 | 0.9934 | 0.9749 | 0.955 ✓ |
| Normal-field smoothness (C¹ proxy) | 0.02542 | 0.04821 | 0.03185 | 0.02439 ✓ |
| Dihedral angle spread | 1.394 | 2.857 | 1.846 | 1.358 ✓ |
| Curvature-field smoothness (C² proxy) | 29.89 | 38.21 | 35.93 | 29.41 ✓ |
| Absolute area loss | 1.303 | 0.387 ✓ | 0.3962 ✓ | 1.301 ✓ |
| Original-vertex preservation | 1.496 | 0 ✓ | 0.6754 ✓ | 1.495 ✓ |
| Watertight rate (higher better) | 0.4 | 0.4 | 0.4 | 0.4 |

(✓ = beats √3 on this metric.)

## Recommendation

The paper proves the MBASS limit surface is **C² for ω ∈ [0.4, 2.5]**. At ω = 0 the scheme reduces to the classical interpolatory butterfly (only C¹). Of the C² values tested, ω = 0.4 is closest to interpolatory (smallest perturbation of original vertices) while still producing C² limit surfaces.

The numbers above let you verify whether C² butterfly (ω ≥ 0.4) is competitive with √3 across all TOSCA shapes on surface fidelity, triangle quality and watertightness.
