# Plan: Cascade-Ladder + Per-Level Ratio-Floor rebuild of the TOSCA mesh-vertex levels (2026-06-27)

---

## Metadata

| field | value |
|-------|-------|
| author | Claude (agent session) |
| created | 2026-06-27 |
| status | DONE 2026-06-27 — 82-shape dataset built+validated; configs updated; horse9/12/13/16 dropped (fill dead-end). See `report_cascade_ladder_rf_compare_2026-06-27.md` |
| workspace | `/home/rotem.shezaf/RaDe-GS` |
| runtime env | conda `geo_splat` |
| compute | srun CPU, nodes `gipdeep6 gipdeep9 gipdeep13`, max_parallel 12, resumable |
| out dir | `TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf/` |
| baseline | `TrainData/TOSCA/mesh_multilevel_subset_cascade/` (86, floor=5) |
| supersedes | the pending §6 rebuild of `HANDOFF_mesh_topology_fix_2026-06-26.md` |
| related | [HANDOFF_mesh_topology_fix_2026-06-26.md](HANDOFF_mesh_topology_fix_2026-06-26.md), [plan_mesh_topology_fix_2026-06-25.md](plan_mesh_topology_fix_2026-06-25.md) |

---

## TL;DR

Rebuild every non-L0 mesh level of all 86 TOSCA mesh-vertex shapes (david3 stays dropped)
with the proven **subset-QEM cascade** builder, plus three requested refinements:

1. **New level ladder (7 used levels).** Coarsest = **3400**, ×2 up:
   `{3400, 6800, 13600, 27200, 54400, 108800, 217600}`. `level_1` (finest) = 217600 …
   `level_7` (coarsest) = 3400. (Was 6 levels `{92k…3k}`.)
2. **Per-shape in-memory "ladder" cascade parents** between L0 and `level_1`=217600 so the
   cascade steps are gentle (≈ geometric ×2.5 instead of one ×8–15 jump). Count from
   `k = log2(|L0|/217600)`: `k≤2 → 0`, `k≤3.5 → 1`, else `2`. Geometric spacing. These are
   **NOT written to disk** (cascade-only intermediates) → dataset still sees exactly the 7
   used levels.
3. **Per-(shape, level) `ratio_floor` / `ratio_mult` / `guard_ratio`** for the shortcut/fold
   cleanup, replacing the single global `20`. Calibrated from the **fold-free butterfly
   reference**: for each used target, take the `mesh.orig.ply` level of nearest vertex count
   (fall back to the fold-free `mesh.ply` v5 if that orig level has folds), compute
   `max |Δgeo|/chord` over its edges (nearest-L0-vertex, same metric as the validator), and
   set `floor = clip(max, 8, 20)`, `mult = clip(max/median, 4, 12)`, `guard = floor`.
   Net effect: **tighter detection at fine levels** (floor down to 8) to catch moderate
   folds the global 20 misses, **conservative 20 at coarse levels** to avoid over-deleting
   genuine long edges.
4. **4 % new-boundary budget.** Maximize fold/shortcut removal even if the guarded fill must
   leave small necks OPEN — accept up to **4 % new boundary vertices per level** (vs the old
   `new_holes == 0`). Flag any level exceeding 4 % (suspicious-data policy).

Then: launch 86 parallel jobs → validate (`validate_decimate_l0`) → aggregate → compare to
the `subset_cascade` baseline → document. **Patch-regen + retrain are a separate follow-up**
(out of scope here), but note the dataset is now 7 levels (configs need a level_7 update then).

---

## Why each change (and prior evidence)

- **Lowest=3400 ×2 / 7 levels** — user-requested finer top (217600) than the cascade's 92k.
  More levels → denser multi-scale coverage for the index-PE mesh model.
- **Ladder** — the handoff §3 "extra L0→L1 sub-steps" experiment *halved* fine-level
  distortion (michael0 L1 sliver 0.99→0.16 %) but was deemed "not worth it" because it did
  not fix the **coarsest** thin-feature distortion and was ~5.5× slower. The user accepts the
  cost for the fine-level gain; ladder is **capped at 2** and **in-memory** to bound it.
- **Per-level floor** — global `floor=5` over-deletes (holes, 60/86 pass), global `20` is
  "optimal" but blunt. The fold-free butterfly reference shows genuine `max |Δgeo|/chord`
  varies a lot by level (cat0: L2≈1.5 vs L1≈23.5; centaur0: 4.4–31; clamp pins to [8,20]).
  Calibrating per (shape,level) tightens fine levels safely while keeping coarse conservative.
- **4 % boundary** — an open neck beats a phantom geodesic shortcut; the user prioritizes
  fold removal over watertightness, bounded to 4 %.

---

## Per-shape parameters (computed at build time)

`k = log2(|L0| / 217600)`; examples (verified on disk 2026-06-27):

| shape | |L0| | k | ladder | example floors (217600→3400) |
|---|---|---|---|---|
| wolf0 | 277,890 | 0.35 | 0 | 12.3,8,8,8,8,8,8 |
| centaur0 | 1,009,026 | 2.21 | 1 | 20,20,10.3,20,8,8,8 |
| cat0 | 1,783,088 | 4.03* | 2 | 20,8,13.5,8,8,8,8 |
| michael0 | 3,361,318 | 3.95 | 2 | 20,20,16.5,20,8,8,8 |

\*cat0 k uses the 217600 anchor → 3.03; tabulated value is illustrative. Floors derive from the
nearest-count fold-free reference; orig levels with folds (michael, wolf fine levels) fall
back to the v5 `mesh.ply`.

---

## Implementation (all additive / opt-in; default paths unchanged)

### `GenerateData/tosca_mesh/decimate_l0_lib.py`
- `DEFAULT_DECL0_TARGETS_V2 = (217600,108800,54400,27200,13600,6800,3400)`.
- `compute_ladder_targets(L0n, l1=217600)` → in-memory ladder counts (geometric, capped 2).
- `compute_perlevel_ratio_params(shape_root, V0, D0, l0_vtree, used_targets, …)` →
  list of `{floor, mult, guard}` per used level (nearest-count fold-free `mesh.orig.ply`,
  v5 fallback; `floor=clip(max,8,20)`, `mult=clip(max/med,4,12)`, `guard=floor`).
- `build_level_from_L0(...)` — thread `guard_ratio` into the cleanup's
  `delete_and_fill_with_L0` (was hardcoded 20); add `new_boundary_frac` to stats.
- `rebuild_shape(...)` — new kwargs `ladder` (bool), `perlevel_ratio` (bool),
  `max_boundary_frac=0.04`. Cascade now runs `ladder_targets + used_targets`; ladder levels
  use global floor and are **NOT saved** (skip the write block, don't increment `level` idx,
  but pass `cas_*` forward). Per-level params apply to saved levels only. Manifest `ok`
  additionally requires every saved level `new_boundary_frac ≤ max_boundary_frac`.

### `scripts/tosca/subdivide_mesh/rebuild_levels_decimate_l0.py`
- `--ladder`, `--perlevel_ratio`, `--max_boundary_frac 0.04`, and default `--targets` →
  V2 when `--ladder` or a new `--scheme cascade_ladder_rf` is passed (keep old default for
  back-compat; old POC dirs unaffected).

### `scripts/tosca/subdivide_mesh/validate_decimate_l0.py`
- Add `new_boundary_frac` (new boundary verts / V); relax the `ok` criterion from
  `new_holes == 0` to `new_boundary_frac ≤ 0.04` (keep `sc>20 == 0`, folds, on-L0, src,
  geodesic invariants hard).

---

## Build / launch

```bash
conda activate geo_splat; cd /home/rotem.shezaf/RaDe-GS
# dry-run first
bash scripts/tosca/subdivide_mesh/rebuild_levels_decimate_l0_tmux.sh \
  --in_root  TrainData/TOSCA/mesh_multilevel \
  --out_root TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf \
  --nodes "gipdeep6 gipdeep9 gipdeep13" --max_parallel 12 --session cascade_ladder_rf \
  --extra "--method subset --cascade --ladder --perlevel_ratio --max_boundary_frac 0.04" \
  --dry_run
# then for real (drops --dry_run). david3 is NOT in mesh_multilevel-eligible? it is — exclude it.
```
- **david3 excluded** (stays in handling): pre-create its out manifest as skipped, or filter
  it from the shape list (launcher globs `mesh_multilevel/*/`). Add a `--exclude david3` path
  or a `cascade_ladder_rf/david3` skip marker.
- 86 jobs, resumable (`--skip_existing` on manifest `ok`). ~2 h wall (ladder adds time on
  big shapes).

## Validate + compare
```bash
bash scripts/tosca/subdivide_mesh/validate_decl0_tmux.sh \
  --root  TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf \
  --l0_root TrainData/TOSCA/mesh_multilevel \
  --nodes "gipdeep6 gipdeep9 gipdeep13" --max_parallel 12 --session validate_ladder_rf
python scripts/tosca/subdivide_mesh/aggregate_decl0_report.py \
  --root TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf > plans/report_cascade_ladder_rf_2026-06-27.md
# side-by-side vs subset_cascade baseline (slivers / Hausdorff / holes / shortcuts / folds / on-L0)
```

## Acceptance (per level)
`onL0≈0`, `sc>20=0`, `src_exact<1e-6`, `folds=0`, `nonmanifold=0`, geodesic
`self0/Inf/symm/tri/baryE` pass, **`new_boundary_frac ≤ 0.04`**. Residual known-OK: inherited
L0 VTP source-asymmetry (centaur0/horse0/horse7).

## Out of scope (follow-up)
Patch regen on the new dir + retrain the index-PE mesh model + re-eval (the dataset is now
**7 levels**; `DataSets/configs/tosca/subdivide_mesh/*` + `gaussian_sources/*.txt` need
`level_7` + `mesh_root` update before that).

## Open risks
- Ladder ×2.5 steps on michael/david/victoria are still aggressive at the coarsest end
  (intrinsic thin-feature loss) — ladder fixes fine, not coarsest.
- `max`-based floor can sit high if the reference has a genuine near-contact edge → a real
  shortcut in [floor,20) could be missed; the per-level `mult` term + 4 % budget mitigate.
- Some shapes may need >4 % boundary to be fold-free → will be flagged, not forced.
</content>
</invoke>
