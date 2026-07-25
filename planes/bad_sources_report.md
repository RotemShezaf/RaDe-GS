# Bad Sources Report — TOSCA Geodesic Repair (2026-05-25)

## Summary

Threshold for 'bad source': >50 inf Gaussians in source row.


| Shape | Sweep | Sources | Total inf | inf% | Clean | Minor | Bad |
|-------|-------|---------|-----------|------|-------|-------|-----|
| cat0 | sweep_u16 | 33 | 0 | 0.0000% | 33 | 0 | 0 |
| cat0 | sweep_u17 | 32 | 321 | 0.0067% | 31 | 0 | 1 ⚠ |
| cat2 | sweep_u20 | 33 | 21 | 0.0004% | 16 | 17 | 0 △ |
| centaur0 | sweep_u8 | 33 | 9737 | 0.1864% | 2 | 18 | 13 ⚠ |
| centaur0 | sweep_u17 | 33 | 35 | 0.0012% | 12 | 21 | 0 △ |
| centaur5 | sweep_u14 | 33 | 9061 | 0.1378% | 0 | 25 | 8 ⚠ |
| centaur5 | sweep_u19 | 33 | 36 | 0.0015% | 5 | 28 | 0 △ |
| david0 | sweep_u17 | 33 | 4 | 0.0001% | 29 | 4 | 0 |
| dog0 | sweep_u15 | 31 | 290 | 0.0108% | 17 | 13 | 1 ⚠ |
| dog0 | sweep_u17 | 33 | 558 | 0.0125% | 14 | 18 | 1 ⚠ |
| horse0 | sweep_u8 | 33 | 1634 | 0.0273% | 4 | 27 | 2 ⚠ |
| horse10 | sweep_u14 | 33 | 3920 | 0.0531% | 0 | 30 | 3 ⚠ |
| michael2 | sweep_u14 | 33 | 21 | 0.0004% | 19 | 14 | 0 △ |
| michael2 | sweep_u17 | 32 | 6 | 0.0002% | 27 | 5 | 0 |
| victoria0 | sweep_u15 | 31 | 2 | 0.0001% | 29 | 2 | 0 |
| wolf0 | sweep_u8 | 33 | 4923 | 0.0860% | 10 | 19 | 4 ⚠ |

## Bad Sources Detail

### cat0/sweep_u17

- Row 9 (Gaussian source 59989): **321 inf Gaussians** (0.22% of shape)

**Action**: Remove 1 source row(s) → 31 remain.

### centaur0/sweep_u8

- Row 0 (Gaussian source 4415): **777 inf Gaussians** (0.49% of shape)
- Row 4 (Gaussian source 24396): **767 inf Gaussians** (0.48% of shape)
- Row 7 (Gaussian source 60727): **765 inf Gaussians** (0.48% of shape)
- Row 8 (Gaussian source 62352): **768 inf Gaussians** (0.49% of shape)
- Row 9 (Gaussian source 68055): **722 inf Gaussians** (0.46% of shape)
- Row 14 (Gaussian source 87125): **707 inf Gaussians** (0.45% of shape)
- Row 16 (Gaussian source 89523): **711 inf Gaussians** (0.45% of shape)
- Row 18 (Gaussian source 94477): **759 inf Gaussians** (0.48% of shape)
- Row 22 (Gaussian source 104908): **760 inf Gaussians** (0.48% of shape)
- Row 25 (Gaussian source 1710): **754 inf Gaussians** (0.48% of shape)
- Row 26 (Gaussian source 22513): **714 inf Gaussians** (0.45% of shape)
- Row 30 (Gaussian source 87253): **784 inf Gaussians** (0.50% of shape)
- Row 32 (Gaussian source 149607): **697 inf Gaussians** (0.44% of shape)

**Action**: Remove 13 source row(s) → 20 remain.

### centaur5/sweep_u14

- Row 0 (Gaussian source 1994): **1066 inf Gaussians** (0.54% of shape)
- Row 4 (Gaussian source 27755): **1110 inf Gaussians** (0.56% of shape)
- Row 6 (Gaussian source 41335): **1145 inf Gaussians** (0.57% of shape)
- Row 10 (Gaussian source 56999): **1090 inf Gaussians** (0.55% of shape)
- Row 11 (Gaussian source 60534): **1127 inf Gaussians** (0.57% of shape)
- Row 13 (Gaussian source 88482): **1098 inf Gaussians** (0.55% of shape)
- Row 27 (Gaussian source 13169): **1105 inf Gaussians** (0.55% of shape)
- Row 30 (Gaussian source 43089): **1130 inf Gaussians** (0.57% of shape)

**Action**: Remove 8 source row(s) → 25 remain.

### dog0/sweep_u15

- Row 21 (Gaussian source 64393): **274 inf Gaussians** (0.32% of shape)

**Action**: Remove 1 source row(s) → 30 remain.

### dog0/sweep_u17

- Row 9 (Gaussian source 65236): **535 inf Gaussians** (0.40% of shape)

**Action**: Remove 1 source row(s) → 32 remain.

### horse0/sweep_u8

- Row 7 (Gaussian source 20505): **709 inf Gaussians** (0.39% of shape)
- Row 27 (Gaussian source 38811): **855 inf Gaussians** (0.47% of shape)

**Action**: Remove 2 source row(s) → 31 remain.

### horse10/sweep_u14

- Row 9 (Gaussian source 71272): **1155 inf Gaussians** (0.52% of shape)
- Row 16 (Gaussian source 110309): **1318 inf Gaussians** (0.59% of shape)
- Row 27 (Gaussian source 14897): **1325 inf Gaussians** (0.59% of shape)

**Action**: Remove 3 source row(s) → 30 remain.

### wolf0/sweep_u8

- Row 3 (Gaussian source 97269): **1151 inf Gaussians** (0.66% of shape)
- Row 14 (Gaussian source 19335): **1305 inf Gaussians** (0.75% of shape)
- Row 30 (Gaussian source 145126): **1184 inf Gaussians** (0.68% of shape)
- Row 32 (Gaussian source 164407): **1249 inf Gaussians** (0.72% of shape)

**Action**: Remove 4 source row(s) → 29 remain.


## Minor Residuals (1–50 inf, kept for training)

These are isolated sliver vertices FMM couldn't reach in 2 hops. Negligible for training.


- **cat2/sweep_u20**: 17 sources with minor residuals (inf per source: [1, 2, 1, 1, 1]...)

- **centaur0/sweep_u8**: 18 sources with minor residuals (inf per source: [1, 3, 5, 1, 3]...)

- **centaur0/sweep_u17**: 21 sources with minor residuals (inf per source: [1, 3, 1, 3, 1]...)

- **centaur5/sweep_u14**: 25 sources with minor residuals (inf per source: [9, 9, 8, 9, 8]...)

- **centaur5/sweep_u19**: 28 sources with minor residuals (inf per source: [2, 1, 1, 1, 1]...)

- **david0/sweep_u17**: 4 sources with minor residuals (inf per source: [1, 1, 1, 1])

- **dog0/sweep_u15**: 13 sources with minor residuals (inf per source: [1, 1, 1, 1, 1]...)

- **dog0/sweep_u17**: 18 sources with minor residuals (inf per source: [1, 1, 1, 1, 1]...)

- **horse0/sweep_u8**: 27 sources with minor residuals (inf per source: [4, 4, 1, 2, 2]...)

- **horse10/sweep_u14**: 30 sources with minor residuals (inf per source: [7, 3, 3, 2, 5]...)

- **michael2/sweep_u14**: 14 sources with minor residuals (inf per source: [1, 1, 3, 2, 1]...)

- **michael2/sweep_u17**: 5 sources with minor residuals (inf per source: [1, 1, 1, 1, 2])

- **victoria0/sweep_u15**: 2 sources with minor residuals (inf per source: [1, 1])

- **wolf0/sweep_u8**: 19 sources with minor residuals (inf per source: [2, 2, 2, 3, 2]...)


## Filter Recommendations

Two filtered files are written per shape:


1. **`gt_geodesic_filtered.npz`** — removes bad sources (>50 inf). Use this for training.

2. **`gt_geodesic_val_clean.npz`** — removes ALL sources with any inf. Use this for validation only.


### Why FMM timed out on bad sources

The sliver triangles in the pre-collapse mesh cause the C FMM library to enter an infinite loop (Split() in globals.hpp:257). With buffer_hops=2 and a 60s timeout, sources whose inf clusters have slivers in their 2-hop neighborhood time out. The unified patch for these sources is typically 20k–50k vertices — not too large, but FMM hangs due to slivers.


### Recommendation for further repair

For the bad sources, options are:

1. **Increase buffer_hops to 0** (no BFS expansion): just the inf vertex + immediate finite neighbors, then interpolate. Guaranteed to succeed without FMM.

2. **Graph Dijkstra interpolation** (as originally proposed): compute graph-shortest-path from finite mesh neighbors to each inf Gaussian vertex. Fast and correct for isolated singletons.

3. **Accept and filter**: Remove bad source rows from training data. For most shapes this removes ≤2 sources (3–6% of source coverage).


## Per-Shape Filtered Source Counts

| Shape | Sweep | Orig | → Filtered | Strict-clean (val) |
|-------|-------|------|-----------|-------------------|
| cat0 | sweep_u16 | 33 | 33 | 33 |
| cat0 | sweep_u17 | 32 | 31 | 31 |
| cat2 | sweep_u20 | 33 | 33 | 16 |
| centaur0 | sweep_u8 | 33 | 20 | 2 |
| centaur0 | sweep_u17 | 33 | 33 | 12 |
| centaur5 | sweep_u14 | 33 | 25 | 0 |
| centaur5 | sweep_u19 | 33 | 33 | 5 |
| david0 | sweep_u17 | 33 | 33 | 29 |
| dog0 | sweep_u15 | 31 | 30 | 17 |
| dog0 | sweep_u17 | 33 | 32 | 14 |
| horse0 | sweep_u8 | 33 | 31 | 4 |
| horse10 | sweep_u14 | 33 | 30 | 0 |
| michael2 | sweep_u14 | 33 | 33 | 19 |
| michael2 | sweep_u17 | 32 | 32 | 27 |
| victoria0 | sweep_u15 | 31 | 31 | 29 |
| wolf0 | sweep_u8 | 33 | 29 | 10 |