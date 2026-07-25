# Report — clrf-81 geodesic-neighbor datasets + 4 GPU trainings

**Date:** 2026-06-30/07-01
**Plan:** [plan_clrf81_geodesic_pe_2026-06-30.md](plan_clrf81_geodesic_pe_2026-06-30.md)
**Branch:** feat/geodesic-neighbors
**Status:** DONE — all 4 trainings launched and running.

## What was delivered
1. **Code** (`models/GaussianPatchTransformer.py`): the `geodesic_center` column is
   now **zeroed before the neighbor encoder whenever present** (was gated on
   `pos_encoding_type == geodesic_center`). Upholds "geodesic_center is PE/sort-only,
   never a learned feature" for the **none**-PE ablation too. New test
   `test_none_pe_zeroes_geodesic_center_column` (output invariant to the column);
   fixed 2 stale `test_mesh_patches` unpacks (mesh path returns 17 incl. geo_center).
   **12 tests pass.**
2. **Deleted** the interrupted `tosca_mm_clrf_82_tight` (index-PE, ring-priority) +
   its stale `_82_tight` configs/model-configs (non-tight `tosca_mm_clrf_82` kept).
3. **Datasets** (regenerated, CPU, `use_geodesic_neighbors`):
   - `tosca_mm_clrf_81_tight` — 9 animals (**shark dropped**), **no weights**
     (proportional), rings [2,3,4] caps {22,60,80}, `normalize_from_center: true`,
     `attributes: [xyz, geodesic_center]`. **35 GB**, ring2/3/4 ≈ **5,669,9xx** each.
   - `tosca_mm_clrf_81_tight_r3q` — ring [3] cap 46 (for the 2-layer). **10 GB**.
   - Geodesic-from-center via the C++ `local_geodesic` FMM solver; the
     `geodesic_center` column drives **sort + cull** at gen and **sort + PE** at model.
4. **4 model configs** (`models/configs/subdivide_mesh/combined_tosca_mm_clrf_81_tight_*`):
   `geo_ring3` (d4 cap60), `geo_ring4` (d4 cap80), `geo_ring3_2layer` (d2 cap46),
   `none_ring4` (d4 cap80, no PE). All INDEX→**geodesic_center** PE except none.
   **Scheduler (log-analysis)**: warmup 3→**10**, lr 3e-4→**2e-4**, patience 16→**20**
   (ring3 had early-stopped at a high-LR plateau).
5. **Scripts** (`scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/`): geo
   `generate_patches_parallel.sh` (+`--exclude`), 4 GPU train wrappers + tmux.

## Validation (all green)
- Smoke cat10: geodesic_center **finite, ≥0, ascending among valid** (sorted), widths
  115/305/405, NaN/Inf 0; all 4 models build+forward; **none_ring4 output invariant
  to the geodesic_center column** (zeroing confirmed).
- Full dataset: MAIN ring2/3/4 = 5,669,878 / 5,669,954 / 5,669,959 (caps 22/60/80,
  widths 115/305/405), R3Q ring3 = 5,669,954 (cap46 w235). **NaN=0, Inf=0**,
  geodesic_center_min >0. Shortfalls ~0.001% (isolated-vertex skips).
- Loader (gorilla): (60,5)/(80,5)/(46,5) neighborhoods, finite, `normalize_from_center` on.

## Trainings (running)
| config | node | ring/depth/PE | checkpoint |
|--------|------|---------------|-----------|
| geo_ring3 | gipdeep11 | 3 / 4 / geodesic_center | tosca_mm_clrf_81_tight_geo_ring3 |
| geo_ring4 | gipdeep9 | 4 / 4 / geodesic_center | tosca_mm_clrf_81_tight_geo_ring4 |
| geo_ring3_2layer | gipdeep6 | 3 / 2 / geodesic_center | ..._geo_ring3_2layer |
| none_ring4 | gipdeep6 | 4 / 4 / none | ..._none_ring4 |
wandb: `tosca-mm-clrf-81-tight-{geo-ring3,geo-ring4,geo-ring3-2L,none-ring4}`.
(4th slot freed by cancelling an abandoned 20 h interactive GPU job per user OK.)

## Notes / non-obvious
- Generation hit repeated **transient SLURM resource** failures (contention) —
  resolved by `--skip_existing` reruns; **0 solver/code errors**. gipdeep13 excluded
  (it went **down** mid-run in the prior task and hung jobs pinned to it).
- `normalize_from_center` is **load-time (Stage-2)**; set in the combined configs
  (train↔FM consistent), default was already True.
- With `use_geodesic_neighbors`, over-cap culling is by **geodesic-from-center**, so
  the earlier `truncate_ring_priority` is not used by this dataset.
