# Plan: `cascade_ladder_rf_v2` — full mesh-vertex dataset rebuild (2026-07-08)

Isotropic-remesh L0 + no-lock decimation + FPS-on-coarsest sources + full halving
ladder + low-res augmentation + fresh 64-source VTP.

---

## Metadata

| field | value |
|-------|-------|
| author | Claude (agent session) |
| created | 2026-07-08 |
| status | **PHASE 5 LAUNCHED 2026-07-08** — Phases 0-4 done; gate PASSED. Full 87-shape rebuild running (tmux `v2build`). Gate decisions: **remesh ALL L0s** (isotropic; slivers→~0 everywhere, drift 0.03-0.08% bbox, rescues david3), **index-subset transfer** (exact+fast), **re-include the 5 dropped shapes** (drop-fallback), **augmentation DROPPED** (low-res self-intersects/fragmented — not viable). VTP 64 staged 16→48. Phase 6 (validate + MMP-first corrupt repair) + Phase 7 (docs) follow build completion. |
| workspace | `/home/rotem.shezaf/RaDe-GS` |
| runtime env | conda `geo_splat` |
| compute | **ALL stages via `srun`** (incl. the light audit): 1 srun/shape, round-robin over `snode`-discovered free `gipdeep` nodes (7/1 NOT mounted), **~12 concurrent**, `--cpus-per-task=8 --time=12:00:00`, inside a **detached tmux** session, resumable (`--skip_existing`) |
| out dir | `TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2/` (NEW; originals kept) |
| baseline | `TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf/` (82 shapes, 7 levels) |
| L0 source | `TrainData/TOSCA/mesh_multilevel/<shape>/level_0_*` (butterfly) + `matlab/low_res/` |
| scheme flag | `--scheme cascade_ladder_rf_v2` |
| source brief | `plans/report_cascade_ladder_rf_compare_2026-06-27.md` (the report to recreate from) |
| related | [plan_cascade_ladder_rf_2026-06-27.md](plan_cascade_ladder_rf_2026-06-27.md), [report_cascade_ladder_rf_compare_2026-06-27.md](report_cascade_ladder_rf_compare_2026-06-27.md) |
| OUT OF SCOPE | dataset-config/`gaussian_sources` creation, patch regen, model retraining |

---

## TL;DR

Rebuild the TOSCA **mesh-vertex** dataset from scratch into a new dir, applying five
coupled pipeline changes, gated on an up-front comparison experiment:

1. **Isotropic-remesh L0 after butterfly** (currently L0 is raw butterfly ω=0.4, NOT
   remeshed — audited). Removes L0 slivers before decimation. **No source pinning**;
   boundaries constrained (open holes preserved). Densify budget: **L0 ≤ 2M → +15–20 %
   verts; L0 > 2M → +5–7 %**. Pre-remesh L0 saved as `mesh.orig.ply`.
2. **New source selection** — because each decimated level is an exact subset of the
   finer one, **drop source-locking during decimation** and instead **FPS the 64
   sources on the COARSEST saved level**; those vertices are then automatically present
   in every finer level and in L0. Cleaner decimation (no forced-kept sliver vertices).
3. **Full halving ladder** — each level ≈ **½** the previous, saved from L0 down to
   3400. The **7 core USED levels** stay `{217600,108800,54400,27200,13600,6800,3400}`
   (= `level_1..7`); the extra finer levels between 217600 and L0 are **saved but
   excluded from the training selectors** (config creation is a follow-up).
4. **Low-res augmentation** — top up under-represented existing animals with their
   unused **good** low-res poses toward **~13 per animal**; build their L0 by
   butterfly-subdividing the low-res up to **~2M** (1.5–3.5M, closest to 2M) then
   remesh. **No new animals** (no lioness/seahorse). Skip fragmented poses (no
   alpha-wrap).
5. **Fresh 64-source VTP** on every (remeshed) L0 — staged **16 then 48**
   (`save_level0=True`), transfer to all levels.

Full rebuild = **all** shapes. Everything gated: run a comparison + rescue experiment
first, write a report, **wait for user go-ahead** before the mass launch.

---

## Decisions locked (from the 50-question Q&A)

| # | Decision |
|---|----------|
| Scope | **Full rebuild**, all shapes, new `_v2` dir. Originals untouched. |
| Downstream | Patch regen + retrain + **config/selector creation OUT OF SCOPE**. |
| Remesh audit | Current L0 = butterfly (`"builder":"butterfly"`), **not** isotropically remeshed. Confirmed. |
| Remesh scope | **Every** shape's L0 (full rebuild). |
| Remesh impl | CGAL isotropic remesh, **no source pin**, **boundary-constrained**; densify ≤2M +15–20 %, >2M +5–7 %; cutoff **2M**. |
| Sources | **FPS 64 on the coarsest level** (subset ⇒ in all levels + L0). No decim locking. |
| VTP | Staged **current_sources 16 → 48** (FPS from remaining pool), `method=vtp`, `save_level0=True`. |
| Ladder | **Each level ½** verts; full ladder L0→3400 **saved**; extras between 217600 and L0 saved-but-unused (omitted from txt). Core = 7 levels. |
| Transfer | **Index-subset (exact) as opt-in**; **barycentric stays default**. |
| Nesting check | Add "each level ⊂ finer ⊂ L0" to `validate_decimate_l0.py` **and** the validate-mesh skill (mesh-dataset mode). |
| Boundary budget | **Keep 4 %**, but **report** per-shape fractions. |
| Corrupt geo | Report tri-ineq counts at **1e-2/1e-3/1e-4** + symmetry. On residual corruption: **try MMP (gdist) FIRST (timeout-bounded), then fall back to FMM warm-start**; + symmetrize, ALERT, re-check triangle inequality, keep if it then passes. (Prior note: MMP/gdist was slow — ≈1 hr/source, michael0 timed out — hence the timeout + FMM fallback.) |
| Rescue | low_only (david3, horse8/9/12/13/16, shark0, victoria19): try butterfly **ω 0.5 and 0.6** + remesh; re-include if they pass (keep drop-fallback). |
| Augmentation | Top up existing animals toward **~13**; good = largest comp **≥97 % + manifold + no CGAL self-intersection**; **skip fragmented** (no alpha-wrap). |
| Aug/low_only L0 | Butterfly-up to **~2M** then remesh. |
| High-res L0 | **Keep size**, remesh + densify only. |
| Var levels | Per-shape variable level count is fine. |
| Acceptance | Soft: **0 shortcuts / 0 non-manifold / geodesic-valid required**; Hausdorff + slivers **reported vs baseline** (expect equal-or-better). |
| Geo validation | **validate-geodesic deep** on all rebuilt shapes with a successful transfer. |
| Gate | **Comparison + rescue experiment report → wait for approval** before full launch. |
| Compute | Auto-pick free gipdeep nodes; **fully resumable**. |
| Backups | New dir; keep `mesh_multilevel` + `cascade_ladder_rf`; save `mesh.orig.ply` per remeshed L0. |
| Docs | GenerateData/CLAUDE.md, DataSets/CLAUDE.md, scripts/CLAUDE.md, root CLAUDE.md, plan + report, **new memory entry**. |

---

## Phased execution

### Phase 0 — Geodesic integrity audit (Step 3) [CPU, light]
- New `GenerateData/tosca_mesh/_audit_triangle_ineq.py` (thin driver over the existing
  `_diag_triangle_ineq.py` + validate-geodesic sampling): for every current
  `cascade_ladder_rf` shape, report triangle-inequality violation **counts at 1e-2 /
  1e-3 / 1e-4** and max source-symmetry.
- Output `plans/report_geo_integrity_audit_2026-07-08.md`.
- Expected offenders (from the prior report): centaur0/4/5, dog7, horse0/7, michael0.
- **Deliverable, no gate** (informs which shapes need the FMM/symmetrize repair after VTP).

### Phase 1 — Builder implementation (code, additive/opt-in)
All changes default-off ⇒ existing schemes reproduce byte-identically.

**`GenerateData/tosca_mesh/mesh_levels_lib.py`**
- `remesh_l0_isotropic(V, F, *, densify_frac, iters=3, preserve_boundary=True)` — wrapper
  over `cgal_isotropic_remesh` computing `target_edge` from the current mean edge scaled
  by `densify_frac` (per the ≤2M/>2M budget), constraining boundary edges, no vertex pin,
  keeps verts on surface. Returns `(V', F')` + a stats dict (Δverts, Hausdorff vs input,
  slivers before/after).
- `butterfly_to_target(low_V, low_F, target=2_000_000, omega)` — choose the butterfly step
  count that lands the finest level closest to 2M within [1.5M, 3.5M]; used for low_only +
  augmentation L0 build (tries ω 0.5/0.6).

**`GenerateData/tosca_mesh/decimate_l0_lib.py`**
- `compute_ladder_targets`: **uncap** — full geometric ½-halving ladder from |L0| down to
  the coarsest, spanning both the saved extras (>217600) and the 7 core levels. Keep the
  old capped behavior behind the v1 scheme.
- `build_level_from_L0` / `rebuild_shape`: add `lock_sources=False` path (no `locked` set
  in `decimate_subset_qem`); add `fps_sources_on_coarsest` (post-decimation FPS of the
  64-pool on the coarsest saved level, mapped to L0 indices) replacing pre-selected
  `pool_l0`; add `save_ladder=True` (persist the extra finer levels as non-core dirs);
  add `transfer=index|bary` (default `bary`).
- `--scheme cascade_ladder_rf_v2` bundle: implies remesh-L0 + no-lock + FPS-coarsest +
  full-ladder + save-ladder + perlevel_ratio + 4 % boundary + V2 core targets.
- Level naming: core = `level_1..7` (217600..3400, unchanged); extra finer saved levels =
  a distinct scheme (e.g. `level_f<idx>_v<count>`), tagged `used:false` in the manifest and
  omitted from any selector.

**`GenerateData/tosca_mesh/mesh_geodesic_lib.py`**
- Ensure `compute_and_save` (VTP + transfer, staged 16→48, `save_level0`) works when
  sources are FPS'd on the coarsest level and D0 is computed **after** decimation (new
  order); add an `index-subset` transfer branch used when `transfer=index`.

**Good-low-res gate** — `is_good_lowres(V, F)`: largest comp ≥97 %, manifold, **CGAL
self-intersection = 0**. Used by the augmentation selector; fragmented ⇒ skip.

### Phase 2 — Validation upgrades (Step 4C code)
- `scripts/tosca/subdivide_mesh/validate_decimate_l0.py`: add a **nesting check** — every
  saved level's vertex set ⊆ the next finer level ⊆ L0 (exact index membership); add it to
  the printed row + JSON + the `ok` gate. Add per-shape new-boundary-fraction **reporting**.
- **validate-mesh skill**: add a mesh-dataset mode (decimated-from-L0 shapes) that surfaces
  the nesting + shortcut + slivers + Hausdorff report (currently Gaussian-track only).

### Phase 3 — GATED experiment (Step 2 quick tests + rescue) ⛔ STOP for approval
- Rebuild a representative set into a throwaway POC dir: **clean** (cat0, victoria0,
  wolf0), **corrupt-geo** (centaur0, michael0, dog7), **slivery low_only** (shark0,
  horse9, david3), **per animal** one sample.
- For each: build **both** decimation variants — remeshed-L0 vs butterfly-L0 — and compare
  **per level / per animal** on: `<10°` slivers, Hausdorff, shortcuts (`sc>20`), folds,
  non-manifold, **geodesic triangle-inequality** counts (1e-2/1e-3/1e-4).
- Rescue trials on low_only: butterfly **ω 0.5 & 0.6** + remesh, pick fewest-slivers-that-
  passes.
- Write `plans/report_remesh_vs_butterfly_v2_2026-07-08.md`.
- **HARD GATE:** present the comparison; **wait for the user's go-ahead** (and their choice
  on whether remeshing helps enough) before Phase 4.

### Phase 4 — Augmentation selection (Step 1)
- Scan `matlab/low_res/` per animal, exclude poses already covered by an existing dataset
  shape, run `is_good_lowres`, rank best-first, select up to `~13 − current_count` per
  animal (balance as possible; skip fragmented).
- Output `plans/report_augmentation_selection_2026-07-08.md` (the accepted/rejected list).

### Phase 5 — Full rebuild launch (Steps 4A/4B) [CPU, heavy, resumable]
Per shape, in the new `_v2` dir:
1. Build/remesh L0 (high-res: reuse+remesh; low_only/aug: butterfly-to-2M ω-picked +
   remesh). Save `mesh.orig.ply`.
2. Subset-QEM decimate → full ½-ladder (no lock), save all levels (core + extras).
3. FPS 64 on coarsest → L0 indices.
4. VTP on L0 (`current_sources=16`), then resume (`48`), `save_level0=True`.
5. Transfer D0 → levels (bary default).
- Launcher: extend `rebuild_levels_decimate_l0_tmux.sh` / `launch_mesh_geodesic.sh`,
  auto-pick free nodes, `--skip_existing`, `--exclude` for any drop-fallbacks.

### Phase 6 — Validation + compare (Steps 4C/4D) [CPU]
- `validate_decimate_l0.py` (+ nesting) on all shapes → `aggregate_decl0_report.py`.
- **validate-geodesic deep** on all shapes with a successful transfer.
- Corrupt residuals → **MMP (gdist) repair FIRST (timeout-bounded)**, FMM warm-start
  fallback → symmetrize (ALERT) → re-check triangle inequality.
- Side-by-side vs `cascade_ladder_rf` baseline. Drop-fallback any low_only that still fails.

### Phase 7 — Documentation (Step 5)
- Update GenerateData/CLAUDE.md, DataSets/CLAUDE.md, scripts/CLAUDE.md, root CLAUDE.md.
- Write `plans/report_cascade_ladder_rf_v2_2026-07-08.md`.
- New memory entry (supersedes `project_cascade_ladder_rf_dataset`), link related.

---

## Progress + findings (2026-07-08, live)

- **Phase 0 DONE** (`report_geo_integrity_audit_2026-07-08.md`): 87 shapes audited via srun.
  L0 source geodesics now largely clean (repaired since the old build). **6 FAIL** the
  1e-3 gate: centaur0/4/5, horse0/7, gorilla14 (inherited VTP source-asymmetry). Fresh VTP
  + MMP-first repair in Phase 6.
- **Phase 1 DONE + VALIDATED** on wolf0: remesh 0.97%→0.00% slivers; halving cascade;
  **nesting EXACT (0 escapees), sources ⊆ every level** (the FPS-on-coarsest insight holds
  with NO locking); onL0=0. Design choices: **cleanup default-OFF** (clean remeshed L0 +
  gentle cascade ⇒ 0 shortcuts; validator verifies), **densify correction loop** (CGAL
  overshoots — wolf +37%→corrected), **index-transfer opt-in / bary default**.
- **Phase 2 DONE**: `validate_l0_v2.py` (nesting + source-membership + full metrics);
  validate-mesh skill gained a mesh-vertex-dataset section. wolf0 ALL PASS.
- **Phase 3 RUNNING**: 6 shapes × {remesh, no-remesh} building; `compare_v2_remesh.py`
  ready. **← HARD GATE.**
- **Phase 4 augmentation scan DONE** (`report_augmentation_selection_2026-07-08.md`):
  **strict gate ⇒ 0 shapes.** cat/centaur/shark/wolf have NO spare poses. gorilla(17)/
  lioness(15)/seahorse(6) genuinely fragmented (0.78–0.95 largest comp, 15–68 pieces) →
  skip. **BUT david(7)+dog(2) are 0.999-largest-comp** — fail ONLY on a few non-manifold
  edges + debris specks that the repo's `keep_top_k_components` convention already drops.
  **RESOLVED (user, 2026-07-08): DROP augmentation (Step 1).** Even the debris-drop
  relaxation rescues 0 usable shapes — after keep-top-component + non-manifold-face
  removal, david/dog/seahorse low-res meshes **SELF-INTERSECT** (`does_self_intersect=True`,
  reports `report_augmentation_selection{,_relaxed}_2026-07-08.md`), which would inject the
  very geodesic shortcuts the pipeline avoids; gorilla/lioness are fragmented (15–68 pieces);
  cat/centaur/shark/wolf have no spare poses. Step 1 is not viable with the available
  low-res data. The dataset stays the 87 existing shapes (rebuilt).

**Phase 3 GATE RESULT (2026-07-08):** remesh wins on slivers on all 6 experiment shapes
(L0 <10° → ~0 %; decimated-level mean slivers halved/collapsed), **rescues david3**
(butterfly ok=False 87 % tear / 51 % slivers → remesh ok=True 0.13 % slivers), negligible
Hausdorff cost (<0.15 % bbox), perfect topology/geodesic both variants. See
`report_remesh_vs_butterfly_v2_2026-07-08.md`. **Recommendation: remesh ALL L0s.**

## Acceptance (per shape / dataset)
`onL0≈0`, **`sc>20=0`**, **nonmanifold=0**, **folds=0**, **nesting exact** (level ⊂ finer ⊂
L0), geodesic self0/Inf/symm/tri pass, `new_boundary_frac ≤ 0.04` (reported), Hausdorff +
slivers **reported vs baseline** (target: equal-or-better). Residual known-OK: inherited
L0-VTP source-asymmetry if it survives repair (alerted, not silently kept).

## Open risks
- **VTP cost**: fresh 64-source VTP on ~90+ shapes incl. ~3.4M-vert low_only L0s is multi-
  day even staged; mitigated by 16-first + resumable + auto-node.
- **FPS-on-coarsest coverage**: 64 sources drawn from a 3400-vertex level — verify spatial
  coverage is as good as the old L0-FPS (check in Phase 3).
- **Remesh may not rescue** the min-angle-0.06° david3/horse family; ω 0.5/0.6 is the extra
  lever, but drop-fallback remains.
- **Level renumbering**: adding saved finer levels must not shift the core `level_1..7`
  identity the selectors rely on — enforced by the distinct extra-level naming.
