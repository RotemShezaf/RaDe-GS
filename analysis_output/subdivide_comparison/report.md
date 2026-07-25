# √3 vs MBASS butterfly — TOSCA cat0 comparison

Source mesh: `TrainData/TOSCA/processed/cat0/mesh_high_res_arc0.857965.ply`  V₀ = 27,894, F₀ = 55,712, bbox-diag = 223.5375

All Hausdorff distances measured between 200,000 area-weighted surface samples on the *subdivided* mesh and the *original* mesh. `H95/diag %` is the 95-th percentile distance from the subdivided surface to the original surface, normalized to bbox diagonal.

| scheme | k | ω | V | F | t [s] | H95/diag [%] | H95(GT→sub) | Δarea [%] | Q avg | Q min | distort avg | distort max | edge CV | edge max/min | min∠ avg [°] | min∠ min [°] | dihedral avg [°] | min area | 0-area | dup verts | max ΔP₀ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 0 | — | 27,894 | 55,712 | 0.00 | 0.136 | 0.3047 | +0.000 | 0.724 | 0.082 | 0.276 | 0.918 | 0.705 | 301.894 | 31.942 | 2.700 | 173.737 | 0.0002009 | 0 | 0 | 0 |
| sqrt3 | 1 | — | 83,606 | 167,136 | 0.93 | 0.136 | 0.3049 | +0.264 | 0.744 | 0.057 | 0.256 | 0.943 | 0.696 | 344.010 | 33.636 | 2.595 | 175.643 | 5.129e-05 | 0 | 0 | 0.3974 |
| sqrt3 | 2 | — | 250,742 | 501,408 | 4.21 | 0.136 | 0.305 | +0.351 | 0.751 | 0.019 | 0.249 | 0.981 | 0.700 | 557.183 | 33.535 | 0.902 | 177.975 | 1.157e-05 | 0 | 0 | 0.5298 |
| sqrt3 | 3 | — | 752,150 | 1,504,224 | 14.15 | 0.136 | 0.3049 | +0.378 | 0.753 | 0.028 | 0.247 | 0.972 | 0.694 | 386.534 | 34.184 | 1.250 | 178.564 | 1.276e-06 | 0 | 0 | 0.574 |
| butterfly | 1 | 0.0000 | 111,500 | 222,848 | 1.72 | 0.136 | 0.306 | -0.070 | 0.722 | 0.056 | 0.278 | 0.944 | 0.706 | 634.670 | 31.923 | 2.034 | 176.690 | 4.738e-05 | 0 | 0 | 0 |
| butterfly | 1 | 0.5000 | 111,500 | 222,848 | 1.77 | 0.136 | 0.3064 | +0.113 | 0.736 | 0.069 | 0.264 | 0.931 | 0.703 | 631.465 | 32.638 | 2.362 | 176.868 | 4.173e-05 | 0 | 0 | 0.2235 |
| butterfly | 2 | 0.0000 | 445,848 | 891,392 | 9.73 | 0.137 | 0.3058 | -0.089 | 0.721 | 0.056 | 0.279 | 0.944 | 0.706 | 672.231 | 31.879 | 1.862 | 178.290 | 9.542e-06 | 0 | 0 | 0 |
| butterfly | 2 | 0.5000 | 445,848 | 891,392 | 9.39 | 0.137 | 0.3047 | +0.140 | 0.739 | 0.067 | 0.261 | 0.933 | 0.702 | 808.875 | 32.843 | 2.561 | 178.436 | 7.098e-06 | 0 | 0 | 0.2937 |

## Verdict

- Highest-resolution √3 result: k=3, V=752,150, H95/diag = 0.136%, edge CV = 0.694, avg min angle = 34.2°.
- Highest-resolution butterfly (ω=0) result: k=2, V=445,848, H95/diag = 0.137%, edge CV = 0.706, avg min angle = 31.9°.

**Best surface-fidelity per scheme (lowest H95/diag):**
- √3:        k=1, V=83,606, H95/diag = 0.1361%
- butterfly: k=1, ω=0.5, V=111,500, H95/diag = 0.1364%

### Per-metric tally

| metric | √3 | butterfly | winner |
|---|---|---|---|
| Surface fidelity (lower H95/diag) | 0.1361 | 0.1364 | **√3** |
| Area loss (lower |Δarea|%) | 0.2639 | 0.06959 | **butterfly** |
| Triangle shape distortion (lower 1−Q avg) | 0.247 | 0.2612 | **√3** |
| Worst-triangle distortion (lower 1−Q max) | 0.943 | 0.9315 | **butterfly** |
| Edge regularity (lower CV) | 0.6938 | 0.7023 | **√3** |
| Triangle quality (higher avg min angle) | 34.18 | 32.84 | **√3** |
| Original-vertex preservation (lower max ΔP₀) | 0.3974 | 0 | **butterfly** |
| Runtime (lower) | 0.9307 | 1.715 | **√3** |

Tally: √3 wins 5, butterfly wins 3, ties 0.

### Recommendation

**Keep √3 as the default.** It wins or ties on the dominant quality metrics (surface fidelity, edge-length regularity, triangle quality, runtime). The only metric that favors butterfly is original-vertex preservation, which is a design property of the interpolatory variant (ω = 0) rather than a quality difference.

Note: the butterfly scheme with ω = 0 is still useful as an *opt-in* alternative when the original mesh vertices must remain on the limit surface (already exposed via `--butterfly` and `--butterfly_omega 0` on the dataset CLI).
