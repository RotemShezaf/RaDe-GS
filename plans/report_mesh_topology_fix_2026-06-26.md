# Report: Mesh-Track Topology Fix (shortcut edges) — subset-QEM, with Fix1/Fix2 evaluation

**Date:** 2026-06-26 · **Plan:** [plan_mesh_topology_fix_2026-06-25.md](plan_mesh_topology_fix_2026-06-25.md)
**Comparison:** [report_decl0_compare_cat7.md](report_decl0_compare_cat7.md)

---

## TL;DR

The TOSCA mesh-vertex error tail was caused by **level-decimation SHORTCUT edges** (the
butterfly low-family welded thin features). **Fix = rebuild every non-L0 level by
decimating the clean L0 with subset-QEM** (openmesh half-edge collapse, locked sources) →
exact L0 vertex subset (on-L0=0, geodesic exact via reused L0 D0, no VTP, sources pinned).

- **Topology fix is a complete success: 0 shortcut edges on all shapes/levels** (was 33,
  max-ratio 165 on the old butterfly meshes), `onL0=0`, `folds=0`, sources byte-exact,
  `Inf=0`. Output: `TrainData/TOSCA/mesh_multilevel_subset/` (live `mesh_multilevel/`
  untouched, L0 symlinked, barycentric `bary_map.npz` regenerated per level).
- **subset beats `quadric_proj`** decisively (quadric_proj welds + folds + goes off-L0;
  no Hausdorff gain). **subset is the method.**
- **Two requested improvement tracks both fail to beat subset** (below). **Recommendation:
  ship the subset dataset; david3 dropped.**

---

## 1. subset dataset — final state (86 shapes; david3 dropped)

| invariant | result |
|---|---|
| shortcut edges (ratio>20) | **0** on all 86 × 6 levels |
| all vertices on L0 | **exact (0)** — half-edge collapse never moves a vertex |
| folds (miswound) / non-manifold / degenerate | **0** |
| sources pinned | **byte-exact** (locked) |
| geodesic | barycentric transfer of reused L0 D0 + exact source override; **no VTP**; Inf=0 |
| levels | ~{92k, 48k, 24k, 12k, 6k, 3k} per shape |

**Strict-validator residuals (NOT topology-fix defects):**
1. **Inherited L0 VTP source-asymmetry** (centaur0 0.07, horse0 0.09, horse7 0.12) — present
   in the existing L0 `gt_geodesic.npz`; reproduced faithfully (exact source override). Only
   fixable by recomputing the L0 geodesic (excluded by constraint).
2. **Small new holes at thin features** (horse legs etc.) — QEM pinches thin tubes into a
   couple of small boundary loops/level. Decimation-inherent (NOT edge_flip, NOT cleanup).
3. **Coarse-level slivers on high-L0 shapes** — intrinsic to extreme decimation (see §3).
4. **david3 DROPPED** — its L0 is 3.47M (low-only, oversized); 3.47M→3k gives 60% slivers.
   Moved to `mesh_multilevel_subset/_dropped/david3`.

None affect geodesic GT correctness (geodesic comes from L0; vertices are exact L0 points).

## 2. Fix 1 — clean the original butterfly meshes (delete-bad + fill + midpoint fallback)

**Verdict: decisively dominated by subset.** Implemented `clean_butterfly_shape` (delete
shortcut/degenerate/non-manifold verts → fill with interior-L0 verts, else GUARDED fan to
the L0-projected hole centroid → regenerate bary_map + geodesic). cat7 result vs subset:

| metric | subset (cat7) | clean_butterfly (cat7) |
|---|---|---|
| shortcuts (independent validator) | **0** | **1165 / 197 / 33 …** |
| shortcuts (build self-metric) | 0 | 0 *(disagrees with validator!)* |
| Hausdorff max | **0.08–1.26%** | 0.15–0.86% *(worse at L1: 0.48 vs 0.08)* |
| on-L0 | **0 (exact)** | 0.2% (off) |
| folds | **0** | 12 + 8 |
| new holes | **0** | 109 + 46 + … |

**Root reason:** butterfly vertices are **not exact L0 vertices**, so mapping each to its
"L0 index" for shortcut detection is **ambiguous** — build (bary-dominant) and validator
(nearest-vertex) disagree, and near a thin feature they pick different SHEETS. So cleaning
an off-L0 mesh **cannot reliably detect/remove shortcuts**, and the off-L0 verts even give
WORSE Hausdorff than the exact subset. This is the same property that makes subset correct:
only an exact-L0-vertex mesh has an unambiguous identity. The midpoint-project fallback
works but never fired on cat7 (butterfly is dense → no empty holes).

## 3. Fix 2 — curvature-aware + anti-sliver subset decimation

**Verdict: negative at the requested 3k coarsest target.** openmesh exposes **no per-vertex
quadric weight** (`ModQuadric` already IS the Garland-Heckbert curvature-error priority).
The only sliver lever is `ModRoundness`/`ModAspectRatio`. Empirically (david3 3.47M→3k and
horse12 3.48M→3k):

| setting | V reached | <10° slivers | note |
|---|---|---|---|
| baseline (no guard) | 3000 | **7.4%** (horse12) / 60% (david3) | current subset |
| ModRoundness ρ=0.05 (binary OR "soft") | **11166 (STALL)** | 42% | guard stalls; binary=False ≡ binary |
| ModRoundness ρ=0.02 + relaxation | 3000 | **11.6%** (worse!) | trades extreme slivers for more moderate ones |

- The guard **stalls** aggressive decimation (added a **relaxation loop** to
  `decimate_subset_qem` so it still reaches the target — but then it re-introduces the
  slivers). `binary=False` is treated identically to `binary` → openmesh will **not** make
  roundness a weighted soft-priority term.
- **The coarse-level slivers are intrinsic** to representing a 3.5M-vertex surface with 3000
  vertices. No decimation-module tuning reduces the <10° fraction.
- **Only effective lever:** a **per-shape coarsest target** (don't push a 3.5M-vertex L0
  below ~6–10k). This genuinely reduces slivers + thin-feature holes, at the cost of
  non-uniform level counts. (Offered; not applied — david3 dropped, the rest are mild 7–12%.)

## 4. Deliverables (all additive / flagged; default subset path unchanged)

- `GenerateData/tosca_mesh/decimate_l0_lib.py`: `subset` / `quadric_proj` / clean-butterfly
  (`clean_butterfly_shape`), iterative guarded delete+fill, **midpoint-project fallback**
  (`fill_fallback=`, `projector=`), curvature/anti-sliver hooks (`min_roundness=`,
  `protect_l0=`, `high_curvature_l0`), geodesic transfer + bary_map (no VTP).
- `GenerateData/tosca_mesh/mesh_levels_lib.py`: `decimate_subset_qem(min_roundness=,
  aspect_ratio=)` + **relaxation loop**.
- `scripts/tosca/subdivide_mesh/`: `rebuild_levels_decimate_l0.py` (`--method
  subset|quadric_proj|clean_butterfly`, `--curvature --min_roundness --protect_curv_n`),
  `validate_decimate_l0.py`, `compare_decl0_report.py`, `aggregate_decl0_report.py`,
  tmux launchers, POC/experiment scripts.
- Data: `mesh_multilevel_subset/` (86, SHIP), `_quadproj_poc/`, `_butterfly_cleaned/`,
  `_subset_curv/` (experiments, kept for the record).

## 5. Recommendation

1. **Ship `mesh_multilevel_subset/` (86 shapes, david3 dropped)** as the topology-fixed
   dataset. The error-tail root cause (shortcut edges) is eliminated.
2. **Drop david3** from the training shape list (done in data; do in configs at patch-gen).
3. **Both Fix1 and Fix2 do not beat subset** — keep the code (flagged) for the record.
4. Optional future lever for the mild high-L0 slivers: **per-shape coarsest target**.
5. **Next phase (separate):** regenerate training patches on the subset levels + retrain the
   index-PE model + re-eval (the level scheme changed: counts + david3 dropped).
