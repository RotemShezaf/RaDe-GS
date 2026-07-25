# Plan: Mode A Floater Recovery + 16-Shape SDF Run
**Date**: 2026-05-25  
**Status**: In progress

---

## Background

Mode A SDF (K=2) on TOSCA cat0 leaves 2.1% floaters — Gaussians where the bracket
`[center - 2r·n, center + 2r·n]` has no alpha=tau zero-crossing. Analysis shows
84% of these floaters have GT SDF < 0 (they are on or inside the surface), meaning
the algorithm fails them despite valid geometry.

**Best results so far (cat0/sweep_u17, butterfly GT SDF):**
| Config | float% | RMSE | MAE | pearson |
|--------|--------|------|-----|---------|
| K=2 single | 2.1% | 0.0842 | 0.0538 | 0.9569 |
| K=4 single | 4.3% | 0.1626 | 0.0593 | 0.8330 |
| K=8 single | 9.6% | 0.4377 | 0.0930 | 0.4228 |

---

## Goal

1. Recover floaters by trying shifted and midpoint brackets before giving up.
2. Validate the improvement on cat0, then run all 16 valid TOSCA shapes.
3. Update config to mark invalid shapes as commented-out.

---

## Algorithm: Floater Recovery (Mode A)

For each floater (where `floater_A = (esdf_left > 0) | (esdf_right < 0)` with K=2):

Let `r = k_orient × max_scale` (per-Gaussian scalar, currently k=2).

**Step 1 — Up bracket** (preferred; most floaters have surface above):
```
p_up_l = center + r·n    (= p_right, reuse esdf_right)
p_up_r = center + 2r·n
valid if esdf_up_l < 0 AND esdf_up_r > 0
```

**Step 2 — Down bracket** (if up invalid; print WARNING):
```
p_dn_l = center - 2r·n
p_dn_r = center - r·n    (= p_left, reuse esdf_left)
valid if esdf_dn_l < 0 AND esdf_dn_r > 0
```

**Step 3 — Mid bracket** (half-width around center):
```
p_mid_l = center - 0.5r·n
p_mid_r = center + 0.5r·n
valid if esdf_mid_l < 0 AND esdf_mid_r > 0
```

**Step 4 — Still floater**: if none of the above are valid, stays inf.

Recovered floaters get their `bs_l`/`bs_r`/`esdf_bl`/`esdf_br` updated and
participate in the **existing main binary search loop** (n_binary_steps steps, same
as regular Gaussians). No separate loop needed.

**Efficiency**: reuse cached `esdf_right` as `esdf_up_l` and `esdf_left` as `esdf_dn_r`
to save 2 alpha evaluations per floater.

---

## Valid Shapes for 16-Shape Run

Criterion: `geodesic_distance_mmp_debug/repair_partial` exists AND `point_cloud/iteration_45000/point_cloud.ply` exists.

| # | Shape | Sweep |
|---|-------|-------|
| 1 | cat0 | sweep_u16 |
| 2 | cat0 | sweep_u17 |
| 3 | cat2 | sweep_u20 |
| 4 | centaur0 | sweep_u17 |
| 5 | centaur0 | sweep_u8 |
| 6 | centaur5 | sweep_u14 |
| 7 | centaur5 | sweep_u19 |
| 8 | david0 | sweep_u17 |
| 9 | dog0 | sweep_u15 |
| 10 | dog0 | sweep_u17 |
| 11 | horse0 | sweep_u8 |
| 12 | horse10 | sweep_u14 |
| 13 | michael2 | sweep_u14 |
| 14 | michael2 | sweep_u17 |
| 15 | victoria0 | sweep_u15 |
| 16 | wolf0 | sweep_u8 (butterfly_4) |

GT SDF source: raw `.off` files at `TrainData/TOSCA/matlab/high_res_off_files/<shape>.off`

**Invalid shapes** (comment out in tosca_all_ncc_3d.txt):
- centaur1/u14 — no repair_partial
- david0/u16 — no repair_partial for u16
- gorilla5/u14, gorilla5/u8 — no repair_partial
- gorilla8/u27 — no repair_partial
- horse10/u15 — no repair_partial
- michael0/u15, michael0/u17 — no repair_partial
- michael16/u16, michael16/u17 — no repair_partial
- victoria2/u17, victoria2/u15_okd — no repair_partial

---

## SLURM Job Layout (4 nodes × 4 shapes)

| Job | Node | Shapes |
|-----|------|--------|
| 1 | gipdeep? | cat0/u16, cat0/u17, cat2/u20, centaur0/u17 |
| 2 | gipdeep? | centaur0/u8, centaur5/u14, centaur5/u19, david0/u17 |
| 3 | gipdeep? | dog0/u15, dog0/u17, horse0/u8, horse10/u14 |
| 4 | gipdeep? | michael2/u14, michael2/u17, victoria0/u15, wolf0/u8 |

Each job: `RADEGS_K_RADIUS_BRACKET=2`, suffix `mode_a_k2_rec`, output PLY at
`<sweep>/point_cloud/iteration_45000/centers_sdf_mode_a_k2_rec.ply`

---

## Evaluation

Per shape: floater%, RMSE, MAE, pearson vs `.off` GT SDF.
Gate: RMSE on cat0 must not regress vs K=2 baseline (RMSE=0.0842).
Ask user before launching 16-shape jobs.

---

## Files Modified

- `calculate_centers_sdf.py` — floater recovery block inserted after `bs_l`/`bs_r` init
- `DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt` — invalid shapes commented out
- `scripts/tosca/sdf/run_sdf_16shapes_2026-05-25.sh` — 4-job SLURM runner (created)
- `sdf_analysis/eval_sdf_16shapes_2026-05-25.py` — evaluation script (created)

---

## Status

- [x] Plan created
- [ ] Floater recovery implemented in calculate_centers_sdf.py
- [ ] tosca_all_ncc_3d.txt updated
- [ ] cat0 test submitted and evaluated
- [ ] User approval for 16-shape run
- [ ] 16-shape SLURM jobs submitted
- [ ] 16-shape evaluation and report
