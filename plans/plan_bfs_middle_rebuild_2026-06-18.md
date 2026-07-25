# Plan — BFS-middle relocation for ON-L0 rebuild (user algo, 2026-06-18)

Improvement to `plan_rebuild_onL0_bottomup_2026-06-18.md`. Goal: replace many of the
~236,697 vertices that currently REVERT off-L0 (the ω=0-interpolated fallback) with
placements on an actual L0 VERTEX, by relocating each problem vertex to the L0 vertex
that is the BFS "middle" of its mesh 1-ring neighbors' L0 counterparts.

## Motivation
`_fold_fix` phase 1 snaps a fold-causing vertex to its CLOSEST L0 vertex. The closest
vertex is often a poor choice (wrong-side fold, or two verts collapse onto the same L0
vertex → collision), so phase 3 reverts it off-L0. A neighborhood-aware placement keeps
the vertex topologically consistent with where its neighbors landed → fewer folds, fewer
reverts, more verts EXACTLY on L0.

## Algorithm (new phase 2, inserted between phase 1 snap and the existing collision/revert)
For each PROBLEM vertex (non-source): a vertex in a folded/degenerate face, OR the
Euclidean-**farther** of ≥2 verts mapped onto the same L0 vertex (collision-loser; the
nearest keeps the L0 vertex).
1. Seeds = for each mesh **1-ring** neighbor, its **closest L0 vertex** (`kdt_v.query`).
2. **Synchronized multi-source BFS** (hop count) on the L0 1-ring graph from the seeds;
   the first L0 vertex reached by **every** seed = the **minimax** middle (minimizes the
   max hop-distance to any seed). Tie-break: **lowest L0 vertex degree**, then index.
3. **Bound**: hop `cap` (+ `max_visited`); if the fronts don't all meet → give up (revert).
4. **Accept** the middle ONLY if (a) it introduces no folded/degenerate incident face AND
   (b) that L0 vertex is currently **unused** (no other mesh vertex sits on it). Else leave
   the vertex for the existing 1-ring collision resolution, then phase-3 revert.

Sources: pinned byte-exact, NEVER relocated, but a source neighbor DOES contribute its
nearest L0 vertex as a seed.

## Decisions (20 Qs, 2026-06-18)
- Trigger = fold-causers + collision-losers. Middle = minimax (BFS meeting point).
- Insert as a NEW phase; keep the existing collision resolution + phase-3 revert as the
  final guarantee → is_clean gate (0 folds / nm / degen, sources byte-exact) stays a HARD
  invariant; 87/87 all_clean must hold.
- Seeds = mesh 1-ring neighbors' L0 counterparts (closest L0 vertex of each).
- "Farther" = Euclidean distance to the shared L0 vertex (measured at v_revert).
- BFS = hop count, unweighted. Tie-break = lowest L0 degree then index.
- Bound = hop cap, revert if no middle within cap.
- Acceptance = no new fold AND L0 vertex unused.
- Wiring = default-on, `--no_bfs_middle` escape hatch.
- Run from `mesh.orig.ply` (idempotent; orig backups not re-clobbered), overwrite mesh.ply.
- Geodesic re-transfer = OUT OF SCOPE (vertices stay on L0 → barycentric exact).
- Run = straight to all 87, one srun/shape across available CPUs.
- v1 baseline preserved: snapshot each `rebuild_onL0.json` → `rebuild_onL0.v1.json`.
- Validation = clean gate + slivers/smoothness (`_validate_rebuild.py`) + on-L0 fraction,
  vs the v1 baseline.

## Impl
`GenerateData/tosca_mesh/_rebuild_onL0.py`:
- `_bfs_minimax_middle(seeds, l0_indptr, l0_indices, l0_deg, masks, cap, max_visited)` —
  synchronized multi-source BFS, returns the minimax-middle L0 vertex (or -1).
- `_bfs_middle_phase(...)` — builds mesh 1-ring + incident-face CSR + L0 degree, recomputes
  a full `l0map` (verts exactly on an L0 vertex via `kdt_v.query <= EPS`), assembles the
  problem set, relocates each onto its accepted middle, updates `l0map`/`used`.
- `_fold_fix(..., use_bfs_middle=True, bfs_cap=6, bfs_max_visited=4000)` — calls the new
  phase between phase 1 and the existing collision/revert. `iter_rebuilt` + `main` thread the
  flag (`--no_bfs_middle`).

## Status
- [x] implement `_bfs_minimax_middle` + `_bfs_middle_phase` + wire into `_fold_fix`
- [x] smoke-test (wolf0): all_clean, 27s, reverts 1246→1132
- [x] regression: `--no_bfs_middle` reproduces v1 exactly (1246) — existing path untouched
- [x] snapshot v1 `rebuild_onL0.json` → `.v1.json` on all 87 (+ baseline CSV)
- [x] run all 87 in parallel (one srun/shape, tmux `bfsm`)
- [x] RESULT: **87/87 all_clean=True**, sources byte-exact, no shape regressed.
      reverted off-L0 **236,697 → 214,609 (−22,088, −9.3%)**. Biggest gains: shark0
      −1,821, horse8/9/16/12/13 ~−550–800 (large high-family levels).
- [x] validate slivers/smoothness (test-10) vs v1 baseline: v2 min-angle & roughness
      IDENTICAL to v1 (BFS-middle doesn't worsen slivers); off-L0% dropped everywhere.
      ω0-rebuild-vs-original tradeoff unchanged (same as v1, already accepted).
- [x] docs updated: GenerateData/CLAUDE.md (on-L0 rebuild subsection), memory
      project_snap_levels_onto_L0.md + MEMORY.md, cross-link in v1 plan. Code left
      uncommitted (user choice).

## v3 — normal-consistent SURFACE re-projection (2026-06-18, the real lever)
INVESTIGATION (user asked why v2/BFS-middle gain was minor): placement diagnostic
(`_diag_onL0_placement.py`) showed the BULK of verts (95–98%) are projected to the L0
SURFACE (closest-point), already exact-on-L0; only the coarsest level + fold-fixers go to
L0 VERTICES. BFS-middle (vertex-only) thus touched only the small fold/collision subset,
and the shark0 BFS accept/reject breakdown showed it failing on rej_nomid (coarse: fronts
too far for cap), rej_used + rej_fold (fine: vertex scarce / still folds). ROOT CAUSE: a
revert is a midpoint whose plain closest-surface projection jumped to the WRONG SHEET of a
thin feature; the right fix is a normal-consistent SURFACE point (correct sheet), not a
discrete vertex.
FIX: `_surface_reproject_phase` (phase 0 in `_fold_fix`, default-on, `--no_surf_reproj`):
for each folded non-source vert, re-project onto the nearest of K=48 L0 faces whose normal
agrees with the local target normal; accept if it lowers that vert's incident fold count.
Ported from `_snap_levels_to_L0.snap_surface_normal_consistent`, targeted at folded verts.
A/B (no save): reverts wolf0 1246→1132(v2)→**587(v3, −53% vs v1)**, shark0
47,868→46,047(v2)→**34,585(v3, −28% vs v1)**, all_clean, sources byte-exact, fast (27s/181s).
- [x] rolled out v3 to all 87 (--save): **87/87 all_clean**, sources byte-exact, off-L0
      reverts **236,697 (v1) → 214,609 (v2) → 143,558 (v3, −39.3% vs v1, −33% vs v2)**,
      NO shape regressed. Biggest: shark0 −13.3k, horse8/9/12/13/16 ~−3–3.7k each.
- [x] slivers caveat checked (test-10, v3 vs v2): roughness IDENTICAL, sub-1°/sub-10°
      fractions flat (worst +0.21pp shark0), worst-case min-angle a hair lower at a few
      thin features (shark0 0.002→0.001°, victoria0 0.045→0.015°) — all still clean.
      off-L0% down everywhere. **No meaningful sliver cost.** Baselines: `.v1.json`,
      `.v2.json`, `validate_rebuild.v2.json`, `rebuild_onL0_v1_baseline_2026-06-18.csv`.
- [x] docs updated for v3 (GenerateData/CLAUDE.md, memory, this plan). Code uncommitted.

## v4 — PER-LEVEL surface projection (2026-06-18, CURRENT CANONICAL, the winner)
After testing two rejected ideas, the user landed on the best method:
- REJECTED `--vsnap_all` (snap every level's verts to closest L0 VERTEX, surf-reproj off):
  **9× WORSE** — off-L0 236,697→1,300,570, finest-level roughness 2–4× higher (vertex
  snapping distorts the smooth mesh onto discrete points). Confirms "vertex-snap ~30× worse".
  Option REMOVED from the code.
- WINNER `--per_level` (`iter_perlevel_surfproj`): project EACH level's ORIGINAL mesh
  (`mesh.orig.ply`) onto the L0 SURFACE INDEPENDENTLY (no ω=0 subdivision, no cascading) —
  every vertex → closest L0 surface point, original connectivity kept, sources pinned, then
  `_fold_fix` (normal-consistent surface re-projection → revert remaining to the original
  smooth mesh). Keeps the original ω=0.4 smoothness while landing on L0; the bottom-up ω=0
  rebuild was generating its own rougher geometry that folded at thin features.
RESULT (all 87, --save, override): **87/87 all_clean**, sources byte-exact, off-L0 reverts
**236,697 (v1) → 143,558 (v3) → 2,905 (v4, −98% vs v3, −98.8% vs v1)**. Slivers + roughness
ALSO better than v3 (e.g. shark0 <10°slivers 18.3→12.0%, roughness 0.030→0.019; horse8
9.1→3.9%, 0.035→0.022). v4 is now the canonical on-disk mesh.ply.
BACKUPS: mesh.orig.ply (original), mesh.v3.ply (v3, 12.76GB), rebuild_onL0.v{1,2,3}.json,
validate_rebuild.v{1,2,3}.json. Sliver compare: `_diag_sliver_compare.py` (cur vs backup).
NOTE: `--per_level` is a FLAG (default still = bottom-up v3); the canonical meshes were
produced with it. `_validate_rebuild.py` recomputes the bottom-up path → stale for v4; use
`_diag_sliver_compare.py` / `_diag_onL0_placement.py` on the SAVED meshes for v4.
- [x] per-level is now the DEFAULT (`_rebuild_onL0.py` + `_validate_rebuild.py`);
      `--bottom_up` selects the old ω=0 rebuild. Code uncommitted.
- [x] REVERT-DISTANCE report (`_diag_revert_distance.py`, all 87 →
      `plans/revert_distance_perlevel_2026-06-18.txt`): **2,118 / 46,495,340 verts off-L0
      (0.0046%) ⇒ 99.9954% EXACTLY on the L0 surface.** Off-surface tail is close to L0:
      median 0.036% bbox, p95 0.108%, p99 0.170%, max 0.387% (horse8); abs max 1.38.
      93% within 0.10% bbox, none beyond 0.5%. These are thin-feature verts (horse legs,
      shark fins) kept at the original smooth position to avoid a fold; geodesic-negligible.

## v5 — SMOOTH-revert (2026-06-18, CURRENT CANONICAL)
User idea: when a vertex would be reverted off-L0, instead set it to the **L0-projection of
its mesh 1-ring neighbor mean** (a Laplacian smooth onto the surface) so it stays ON L0;
keep the original off-L0 revert only as the absolute 0-fold backstop. Added as `_fold_fix`
phase 4 (`use_smooth_revert`, default-on, `--no_smooth_revert`); `n_reverted` now counts
ONLY the off-L0 phase-5 backstop. All 87 (--save, override): **87/87 all_clean**, sources
byte-exact, off-L0 **2,118 (v4) → 1,364 (v5, −35.6%)** ⇒ **99.99707% of 46.5M verts EXACTLY
on L0**; worst off-L0 dist 0.387%→**0.273% bbox**. No sliver/roughness regression vs v4
(v5≈v4≫v3). Report: `plans/revert_distance_perlevel_v5_smoothrevert_2026-06-18.txt`.
Baselines: rebuild_onL0.v{1,2,3,4}.json; v4 meshes reproducible via `--no_smooth_revert`;
mesh.v3.ply (12.76GB) + mesh.orig.ply on disk. DONE.
