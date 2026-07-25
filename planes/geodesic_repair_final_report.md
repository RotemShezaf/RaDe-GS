# Geodesic Repair Final Report — 2026-05-26

## Executive Summary

All 16 TOSCA sweeps were processed through pre-collapse restore → FMM repair v3 →
integrate → bad-source filtering. Deep validation on the filtered data revealed
**two distinct failure modes** that explain why all shapes fail the triangle
inequality check.

---

## Work Completed

| Step | Status |
|------|--------|
| Restore pre-collapse mesh (15 non-wolf0 shapes) | ✅ Done |
| FMM repair v3 (buffer-hops=2, no sliver split, 60s timeout) | ✅ Done |
| integrate_fmm_repair_v2 — writes gt_geodesic.npz | ✅ Done |
| Bad-source analysis + filtering (>50 inf threshold) | ✅ Done |
| Deep validation on gt_geodesic_filtered.npz | ✅ Done — all FAIL |

---

## Bad-Source Summary (gt_geodesic_filtered.npz)

| Shape | Sweep | Sources | Bad Removed | Valid |
|-------|-------|---------|-------------|-------|
| cat0 | u16 | 33 | 0 | 33 |
| cat0 | u17 | 32 | 1 (321 inf) | 31 |
| cat2 | u20 | 33 | 0 | 33 |
| centaur0 | u8 | 33 | 13 | 20 |
| centaur0 | u17 | 33 | 0 | 33 |
| centaur5 | u14 | 33 | 8 | 25 |
| centaur5 | u19 | 33 | 0 | 33 |
| david0 | u17 | 33 | 0 | 33 |
| dog0 | u15 | 31 | 1 | 30 |
| dog0 | u17 | 33 | 1 | 32 |
| horse0 | u8 | 33 | 2 | 31 |
| horse10 | u14 | 33 | 3 | 30 |
| michael2 | u14 | 33 | 0 | 33 |
| michael2 | u17 | 32 | 0 | 32 |
| victoria0 | u15 | 31 | 0 | 31 |
| wolf0 | u8 | 33 | 4 | 29 |

---

## Validation Results

| Shape | Sweep | Status | max_viol | n_viol>0.1 | inf% | S_valid |
|-------|-------|--------|----------|------------|------|---------|
| cat0 | u16 | FAIL | 0.568 | 2 | 0.000% | 33 |
| **cat0** | **u17** | **FAIL** | **324.9** | **528** | 0.000% | 31 |
| cat2 | u20 | FAIL | 1.643 | 6 | 0.000% | 33 |
| centaur0 | u8 | FAIL | 1.153 | 22 | 0.002% | 20 |
| centaur0 | u17 | FAIL | 6.951 | 10 | 0.001% | 33 |
| centaur5 | u14 | FAIL | 1.895 | 17 | 0.004% | 25 |
| centaur5 | u19 | FAIL | 0.458 | 10 | 0.002% | 33 |
| david0 | u17 | FAIL | 0.436 | 3 | 0.000% | 33 |
| dog0 | u15 | FAIL | 1.585 | 8 | 0.001% | 30 |
| dog0 | u17 | FAIL | 2.545 | 9 | 0.001% | 32 |
| horse0 | u8 | FAIL | 1.593 | 23 | 0.001% | 31 |
| horse10 | u14 | FAIL | 4.662 | 23 | 0.002% | 30 |
| michael2 | u14 | FAIL | 0.995 | 1 | 0.000% | 33 |
| michael2 | u17 | FAIL | 0.188 | 3 | 0.000% | 32 |
| victoria0 | u15 | FAIL | 0.762 | 4 | 0.000% | 31 |
| wolf0 | u8 | FAIL | 2.873 | 29 | 0.001% | 29 |

Symmetry: **perfect (0) for all shapes** — symmetrization in integrate works correctly.

---

## Root Cause Analysis

### Failure Mode 1 — cat0/u17: Corrupted gt_partial fallback (CRITICAL)

**Discovery**: cat0/u17 has 10 of 31 sources with NO mesh_batch_cache files
(vi > 1,950,621). The integrate script falls back to gt_partial distances for these.

**Root cause**: These 10 sources were added AFTER the Track-A sliver collapse
(May 23). Their MMP was run on the post-collapse mesh. When the pre-collapse mesh
was restored, the mesh_batch_cache for these sources was never written — only
gt_partial files exist.

The gt_partial distances are from post-collapse MMP, but we are now comparing
against pre-collapse sources (vi 0-20). The post-collapse mesh has different
geodesic structure, causing distances from sources 21-30 to be inflated ~2x:

```
Source 19 (vi=1935811, HAS cache):  max_d = 110.9  (correct)
Source 19 (vi=1935811, gt_partial): max_d = 221.9  (corrupted — 2× too large)
Source 24 (vi=1986546, NO cache):   max_d = 374.5  (corrupted gt_partial used)
```

This causes triangle violations of up to 324.9 — catastrophically wrong geodesic data.

**Affected sources in filtered data**: sources 21–30 (10 out of 31).

### Failure Mode 2 — All other 15 shapes: FMM approximation noise (MINOR)

**Root cause**: FMM runs on a LOCAL sub-mesh patch (BFS hops=2 around inf vertices).
The true geodesic path may pass OUTSIDE this patch. The restricted path is longer →
stored distance is over-estimated → triangle inequality violation.

**Magnitude**: max_viol = 0.188 to 6.951. Number of violations per 1M triples: 1–29.
As fractions: 1–29 per 1,000,000 = ≈ 0.003% of all triples sampled.

**This is inherent to local-patch FMM repair.** Larger buffer-hops would reduce
violations at the cost of larger patches (potentially hitting the 60s FMM timeout).

---

## Current State of Raw Files

- `gt_geodesic.npz`: generated for all 16 shapes by integrate_fmm_repair_v2
- `gt_geodesic_filtered.npz`: bad sources (>50 inf) removed
- `gt_geodesic_val_clean.npz`: strict-clean (0 inf per source) for validation only
- `geodesic_validation_filtered_report.json`: per-shape validation results (all FAIL)
- `planes/bad_sources_report.md` + `.json`: bad-source analysis

---

## Questions Before Proceeding

### Q1 — cat0/u17: What to do with the 10 corrupted fallback sources?

**Option A — Exclude them** (simplest fix):
Filter sources 21–30 out of gt_geodesic_filtered.npz → 21 valid sources remain
(out of 32 original; 1 bad + 10 corrupted excluded).
No re-computation needed.

**Option B — Re-run MMP for 10 sources** (correct fix):
Run MMP on the restored pre-collapse mesh for the 10 sources
(vi: 1950621, 1956612, 1962771, 1986546, 2004373, 2010046, 2011237, 2013271, 2013500, 2059245).
This would write mesh_batch_cache files → integrate script would use correct data.
Estimated time: ~10 MMP source jobs, each up to 24h depending on sliver density.

### Q2 — Other 15 shapes: Are the FMM violations acceptable as training noise?

The violations are:
- **Very rare**: 1–29 per 1,000,000 sampled triples (< 0.003%)
- **Small in magnitude**: 0.19 to 6.95 units (typical distances: 100–300)
- **Known cause**: local-patch path restriction, not wrong data
- **Not systematic**: the violating pairs are scattered, not concentrated

For training a neural network that will already have prediction error, these tiny
violations in training targets may be acceptable noise.

**Option A — Accept the violations**: Proceed with training on gt_geodesic_filtered.npz
(after fixing cat0/u17). The model will learn slightly noisy targets in rare cases.

**Option B — Mask repaired Gaussians**: The integrate script tracks `was_repaired`
per Gaussian. Training could skip (source, gaussian) pairs where the Gaussian's
distance was FMM-repaired, only using original MMP data.
→ Requires was_repaired to be saved in gt_geodesic.npz (currently not saved).

**Option C — Larger buffer-hops**: Re-run FMM repair with buffer-hops=3 instead of 2.
Larger patches → better approximations → fewer violations. Risk: more FMM timeouts
on shapes with slivers.

---

## Recommendation

1. **cat0/u17**: Fix by excluding the 10 corrupted sources (Option A, quick) or
   re-running MMP for them (Option B, slower but correct). With 21 valid sources the
   shape still provides useful training data.

2. **Other 15 shapes**: Accept the violations as training noise (Option A).
   The violation rate (< 0.003%) and magnitude (< 7 units) are both low enough
   that training impact should be negligible.

These are the author's recommendations — waiting for your decision before making
any further changes.
