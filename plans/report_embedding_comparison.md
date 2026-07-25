# Phase-3 — Butterfly vs Isotropic embedding comparison
_generated: 2026-06-25 15:23:35_  
_smoothness = mean ‖uniform-Laplacian‖ / mean-edge (lower=smoother); haus_rel = Hausdorff/diag vs input surface; pin_err must be ~0 (gate)._

| shape/sweep | method | V | rough↓ | <5°↓ | min∠↑ | haus_rel↓ | pin_err | holes | winner |
|---|---|---|---|---|---|---|---|---|---|
| cat0/sweep_u17 | — | MISSING (bf) |
| cat0/sweep_u16 | butterfly | 2,185,982 | 0.1098 | 2.16 | 0.000 | 1.9e-05 | 0.0e+00 | 1 | **isotropic** |
|  | isotropic | 1,974,138 | 0.0801 | 0.04 | 0.006 | 1.8e-16 | 0.0e+00 | - | lower Hausdorff (1.8e-16<1.9e-05) |
| cat2/sweep_u20 | butterfly | 2,393,775 | 0.1496 | 3.48 | 0.000 | 6.3e-04 | 0.0e+00 | 1 | **isotropic** |
|  | isotropic | 2,066,219 | 0.1128 | 0.13 | 0.002 | 2.7e-16 | 0.0e+00 | - | lower Hausdorff (2.7e-16<6.3e-04) |
| centaur0/sweep_u8 | butterfly | 1,642,264 | 0.2047 | 7.64 | 0.000 | 1.2e-04 | 0.0e+00 | 0 | **isotropic** |
|  | isotropic | 1,298,510 | 0.1664 | 0.36 | 0.000 | 6.7e-16 | 0.0e+00 | - | lower Hausdorff (6.7e-16<1.2e-04) |
| centaur0/sweep_u17 | butterfly | 1,351,978 | 0.1527 | 4.75 | 0.000 | 8.7e-05 | 0.0e+00 | 0 | **isotropic** |
|  | isotropic | 1,145,508 | 0.1178 | 0.10 | 0.003 | 2.6e-16 | 0.0e+00 | - | lower Hausdorff (2.6e-16<8.7e-05) |
| centaur5/sweep_u19 | butterfly | 1,298,127 | 0.1435 | 4.42 | 0.000 | 1.9e-04 | 0.0e+00 | 0 | **isotropic** |
|  | isotropic | 1,120,448 | 0.1080 | 0.09 | 0.003 | 8.1e-16 | 0.0e+00 | - | lower Hausdorff (8.1e-16<1.9e-04) |
| centaur5/sweep_u14 | butterfly | 1,805,824 | 0.2312 | 9.56 | 0.000 | 2.8e-04 | 0.0e+00 | 0 | **isotropic** |
|  | isotropic | 1,383,529 | 0.1903 | 0.77 | 0.000 | 9.3e-15 | 0.0e+00 | - | lower Hausdorff (9.3e-15<2.8e-04) |
| david0/sweep_u17 | butterfly | 1,463,666 | 0.2562 | 7.93 | 0.000 | 1.2e-04 | 0.0e+00 | 3 | **isotropic** |
|  | isotropic | 2,681,419 | 0.0996 | 0.07 | 0.009 | 2.7e-16 | 0.0e+00 | - | lower Hausdorff (2.7e-16<1.2e-04) |
| dog0/sweep_u15 | butterfly | 1,962,863 | 0.1012 | 2.23 | 0.000 | 3.1e-05 | 0.0e+00 | 1 | **isotropic** |
|  | isotropic | 2,189,010 | 0.0772 | 0.12 | 0.004 | 5.2e-14 | 0.0e+00 | - | lower Hausdorff (5.2e-14<3.1e-05) |
| dog0/sweep_u17 | butterfly | 2,157,634 | 0.1297 | 3.41 | 0.000 | 5.4e-05 | 0.0e+00 | 1 | **isotropic** |
|  | isotropic | 1,907,205 | 0.1057 | 0.08 | 0.003 | 2.3e-16 | 0.0e+00 | - | lower Hausdorff (2.3e-16<5.4e-05) |
| horse0/sweep_u8 | butterfly | 1,958,069 | 0.1829 | 6.26 | 0.000 | 1.2e-04 | 0.0e+00 | 0 | **isotropic** |
|  | isotropic | 1,614,191 | 0.1538 | 0.24 | 0.000 | 3.2e-16 | 0.0e+00 | - | lower Hausdorff (3.2e-16<1.2e-04) |
| horse10/sweep_u14 | butterfly | 2,127,137 | 0.2031 | 7.70 | 0.000 | 1.0e-04 | 0.0e+00 | 0 | **isotropic** |
|  | isotropic | 1,719,720 | 0.1695 | 0.41 | 0.001 | 3.7e-16 | 0.0e+00 | - | lower Hausdorff (3.7e-16<1.0e-04) |
| michael2/sweep_u14 | butterfly | 1,559,700 | 0.2723 | 9.28 | 0.000 | 4.4e-04 | 0.0e+00 | 3 | **isotropic** |
|  | isotropic | 2,682,420 | 0.1081 | 0.12 | 0.001 | 6.9e-16 | 0.0e+00 | - | lower Hausdorff (6.9e-16<4.4e-04) |
| michael2/sweep_u17 | butterfly | 1,247,570 | 0.2303 | 5.91 | 0.000 | 3.0e-04 | 0.0e+00 | 3 | **isotropic** |
|  | isotropic | 3,276,171 | 0.0716 | 0.10 | 0.000 | 2.6e-08 | 0.0e+00 | - | lower Hausdorff (2.6e-08<3.0e-04) |
| victoria0/sweep_u15 | butterfly | 1,138,332 | 0.1967 | 5.57 | 0.000 | 1.4e-04 | 0.0e+00 | 2 | **isotropic** |
|  | isotropic | 2,673,226 | 0.0745 | 0.02 | 0.003 | 2.7e-16 | 0.0e+00 | - | lower Hausdorff (2.7e-16<1.4e-04) |
| wolf0/sweep_u8 | butterfly | 1,805,416 | 0.1799 | 5.90 | 0.000 | 5.4e-05 | 0.0e+00 | 0 | **isotropic** |
|  | isotropic | 1,476,050 | 0.1511 | 0.25 | 0.001 | 2.2e-16 | 0.0e+00 | - | lower Hausdorff (2.2e-16<5.4e-05) |

## Summary
- Overall winners: **isotropic** 15

### Per-criterion win counts (butterfly / isotropic)
- Smoothness (L2-Lap): butterfly 0 / isotropic 15
- Sliver <5°: butterfly 0 / isotropic 15
- Hausdorff: butterfly 0 / isotropic 15
- Min angle: butterfly 0 / isotropic 15

## VERDICT: **ISOTROPIC** (butterfly 0 · isotropic 15 · tie 0)
_Decision rule: Hausdorff primary, smoothness tiebreak; pin-integrity is a hard gate._
