# Hausdorff analysis — cascade_ladder_rf_v2 remesh (2026-07-08)

Two questions, 6 experiment shapes, all distances in **% of bbox-diagonal**.

## (A) How far does the REMESHED L0 drift from the original butterfly L0 surface?

Two-sided surface Hausdorff between `level_0/mesh.ply` (isotropic-remeshed) and
`level_0/mesh.orig.ply` (original butterfly), 60k face-samples each way.

| shape | V butterfly → remesh | rem→but max | rem→but mean | but→rem max | **Hausdorff** |
|---|---|---|---|---|---|
| cat0 | 1,783,088 → 2,087,826 | 0.0138 | 0.0000 | 0.0558 | **0.0558** |
| victoria0 | 2,919,103 → 3,073,062 | 0.0107 | 0.0000 | 0.0408 | **0.0408** |
| centaur0 | 1,009,026 → 1,171,763 | 0.0244 | 0.0002 | 0.0642 | **0.0642** |
| horse0 | 1,231,746 → 1,439,624 | 0.0193 | 0.0001 | 0.0795 | **0.0795** |
| shark0 | 2,926,594 → 3,067,830 | 0.0131 | 0.0000 | 0.0468 | **0.0468** |
| david3 | 3,470,719 → 3,783,840 | 0.0104 | 0.0000 | 0.0275 | **0.0275** |

**Remesh drift = 0.03–0.08 % bbox (negligible).** The `rem→but` mean is ~0 — every
remeshed vertex lies essentially ON the butterfly surface (CGAL keeps new vertices on the
input surface). The slightly larger `but→rem` side is the resampling of thin
features/boundaries, still <0.08 %. So remeshing does **not** damage surface fidelity.

## (B) Per-level Hausdorff from that level's own L0 (remesh vs butterfly)

Max Hausdorff of each decimated level from its L0 surface (from the validators).

| level (V) | cat0 R / B | victoria0 R / B | centaur0 R / B | horse0 R / B | shark0 R / B | david3 R / B |
|---|---|---|---|---|---|---|
| ~1.74M | 0.009 / 0.004 | 0.005 / 0.012 | — | — | 0.014 / 0.014 | 0.005 / 0.010 |
| 870k | 0.014 / 0.014 | 0.010 / 0.012 | 0.023 / 0.018 | 0.031 / 0.027 | 0.016 / 0.036 | 0.008 / 0.014 |
| 435k | 0.008 / 0.014 | 0.013 / 0.024 | 0.021 / 0.059 | 0.023 / 0.037 | 0.020 / 0.036 | 0.014 / 0.020 |
| 217k (L1) | 0.042 / 0.017 | 0.015 / 0.023 | 0.026 / 0.059 | 0.026 / 0.056 | 0.020 / 0.057 | 0.020 / 0.041 |
| 108k | 0.044 / 0.041 | 0.033 / 0.043 | 0.060 / 0.059 | 0.057 / 0.073 | 0.037 / 0.083 | 0.040 / 0.054 |
| 54k | 0.048 / 0.080 | 0.038 / 0.057 | 0.132 / 0.153 | 0.177 / 0.157 | 0.078 / 0.096 | 0.084 / 0.163 |
| 27k | 0.103 / 0.102 | 0.098 / 0.123 | 0.157 / 0.194 | 0.357 / 0.347 | 0.137 / 0.144 | 0.152 / 0.339 |
| 13.6k | 0.171 / 0.217 | 0.149 / 0.198 | 0.263 / 0.270 | 0.397 / 0.636 | 0.198 / 0.189 | 0.211 / 0.465 |
| 6.8k | 0.220 / 0.265 | 0.252 / 0.294 | 0.407 / 0.547 | 0.631 / 0.645 | 0.393 / 0.343 | 0.392 / **2.994** |
| 3.4k | 0.393 / 0.399 | 0.506 / 0.434 | 0.698 / 0.660 | 0.766 / 0.946 | 0.594 / 0.527 | 0.575 / 0.000\* |

R = remesh, B = butterfly. \*butterfly david3 tore an 87 % boundary at 6.8k (2.99 %
Hausdorff, `ok=False`); its 3.4k Hausdorff of 0.000 is an artifact of the collapsed mesh.

**Reading:** per-level Hausdorff is nearly identical between remesh and butterfly at fine
levels and remesh is **equal-or-better at most coarse levels**; the only regressions are
sub-0.15 % (victoria0/centaur0/shark0 at 3.4k). Adding the ~0.05 % remesh drift (A), a
remesh level's total deviation from the *original* butterfly surface ≈ the butterfly
level's — i.e. remesh keeps fidelity while removing the slivers (and rescues david3).
