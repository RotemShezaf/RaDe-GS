# Plan: Fix the Mesh-Track Topology Problem (level shortcut edges) by Subset-QEM Levels from L0

---

## Metadata

| field | value |
|-------|-------|
| author | Claude (agent session) |
| created | 2026-06-25 |
| status | DRAFT — diagnose + propose only (apply nothing this round); 30-question Q&A complete |
| workspace | `/home/rotem.shezaf/RaDe-GS` |
| runtime env | conda `geo_splat` |
| compute | srun CPU nodes, parallel, resumable (cat* first → all 87) |
| triggers | `report_mesh_outlier_analysis_2026-06-25.md` §5.1 + memory `project_mesh_outlier_root_cause` |
| related | [report_mesh_outlier_analysis_2026-06-25.md](report_mesh_outlier_analysis_2026-06-25.md), [plan_mesh_outlier_analysis_2026-06-25.md](plan_mesh_outlier_analysis_2026-06-25.md), [plan_rebuild_onL0_bottomup_2026-06-18.md](plan_rebuild_onL0_bottomup_2026-06-18.md), [plan_bfs_middle_rebuild_2026-06-18.md](plan_bfs_middle_rebuild_2026-06-18.md) |

---

## TL;DR

The TOSCA **mesh-vertex track** error tail (RMSE ≫ MAE, e.g. cat7/L3 0.197→0.013 after
removing 8 points) is caused by **level-mesh SHORTCUT edges**: an edge `(v,w)` whose
chord is tiny but whose endpoints are **geodesically far on the true L0 surface** (the
coarse triangulation welded two sides of a thin feature — ear/leg/tail). The model's
mesh 1-ring then includes a geodesically-distant neighbor → it over-predicts. GT,
transfer, and slivers were all ruled out (report §5.1). The smoking gun is
[`_make_low_base`](../GenerateData/tosca_mesh/mesh_levels_lib.py#L1078): the active
**butterfly** builder constructs the coarse "low family" by **quadric-decimating the
high mesh to ~3.4k** ([`decimate_quadric`](../GenerateData/tosca_mesh/mesh_levels_lib.py#L516),
vtkQuadricDecimation, volume-preserving, **moves vertices**), which bridges thin necks;
butterfly then carries those welds up into all coarse levels.

**Fix (decided):** stop subdividing a welded low base. Instead **build every non-L0
level by decimating the clean L0 directly** with curvature-aware, normal-consistent QEM
half-edge collapse + locked sources, then (residual cleanup) **delete the few remaining
"bad" vertices and fill the holes with L0 vertices**. L0 is never recreated; geodesic GT
is reused (no VTP).

**Key discovery:** the repo **already has** this builder —
[`build_subset_levels`](../GenerateData/tosca_mesh/mesh_levels_lib.py#L798) /
[`decimate_subset_qem`](../GenerateData/tosca_mesh/mesh_levels_lib.py#L756) — using
openmesh `TriMeshModQuadricHandle` (curvature/quadric metric) + `TriMeshModNormalFlippingHandle`
(normal consistency, anti-fold) + locked sources, producing **exact L0 vertex-subsets**
(half-edge collapse never moves a vertex). This *over-satisfies* the constraints:
- every non-L0 vertex **is** an L0 vertex ⇒ trivially **on L0**, no projection needed;
- geodesic transfer is **exact index subset** `D_level = D0[:, to_level0]` ⇒ no
  barycentric error, no VTP;
- sources are **locked** ⇒ pinned byte-exact.

So Idea A is mostly "wire the existing subset-QEM builder in as a new mode + pick targets";
Idea B is a new **flagged residual-cleanup pass** (delete bad verts + fill with L0).

**This round = diagnose + propose + write this plan. Apply nothing.** Mesh rebuild,
patch regen, and retrain are later phases.

---

## Root cause (established) — where the shortcut edges come from

```
ACTIVE builder (butterfly, build_butterfly_levels):
  HIGH family: high base --butterfly(ω0.4)--> fine levels; finest = L0 (VTP ref)   [CLEAN]
  LOW  family: _make_low_base = decimate_quadric(HIGH -> ~3.4k)  <-- WELDS thin necks
               --butterfly(ω0.5)--> coarse levels (L3..L6)        [INHERITS WELDS]
  then _rebuild_onL0 projects every coarse vertex onto L0 surface.
  => a coarse edge that bridged a thin neck becomes, after projection, an edge between
     two on-L0 points that are Euclidean-close but geodesically far  = SHORTCUT.
```

- `decimate_quadric` uses `volume_preservation=True` ⇒ it **moves** the collapsed vertex
  to a QEM-optimal point, which near a thin feature is pulled across the gap; at 3.4k
  (from ~1.78M L0) necks become ~1-vertex thin and weld.
- The model neighborhood is the **mesh 1-ring** ([`mesh_topology_ring1`](../GenerateData/utils/data_generation_utils.py#L1134)),
  built identically at patch-gen and at FM inference from `faces`. So a welded face poisons
  **both** training and inference — fixing the mesh fixes both at once.
- The Gaussian-track geo/euclidean outlier filter ([`_filter_outliers_without_pu`](../DataSets/utils/training_patches_helpers.py#L646))
  is **disabled** for mesh (`disable_outlier_filtering: true`,
  [combined_tosca_mesh_multilevel.yaml:75](../DataSets/configs/tosca/subdivide_mesh/mesh_multilevel/combined_tosca_mesh_multilevel.yaml#L75))
  under the now-disproven "meshes can't have shortcuts" assumption. We fix the mesh rather
  than re-enable a runtime filter (cleaner, GT-baked, deterministic).

---

## The decided design

### Stage 1 — primary build: subset-QEM levels from L0 (Idea A)

- **New flagged builder mode** `--builder decimate_l0` in
  [`create_mesh_levels.py`](../GenerateData/tosca_mesh/create_mesh_levels.py) (keep
  `butterfly`/`remesh` modes intact), calling the existing
  [`build_subset_levels`](../GenerateData/tosca_mesh/mesh_levels_lib.py#L798).
- **Targets (approx, doubling):** `{92_000, 48_000, 24_000, 12_000, 6_000, 3_000}`
  (6 levels below L0; "not exact" — pass as `targets=`). Replaces `DEFAULT_TARGETS`
  `(160k,80k,40k,20k,10k,5k)`.
- **Decimation = curvature-aware + normal-consistent + edge-collapse, locked sources** —
  already what `decimate_subset_qem` does (`ModQuadric` priority + `ModNormalFlipping`
  binary guard + `set_locked` sources + half-edge collapse). **Q28 answer "if it already
  such qem, then one" ⇒ reuse as-is**; only add a feature/curvature knob if a level fails
  to reach target or still welds.
- **On-L0 + geodesic:** survivors are exact L0 vertices ⇒ on-L0 by construction; geodesic
  is exact `D0[:, to_level0]`. (The "project to L0" step the user described becomes a
  **guarded no-op safety check** for this subset path; the real
  [`project_levels_onto_L0`](../GenerateData/tosca_mesh/project_levels_onto_L0.py) path is
  retained behind a flag in case a future *non-subset* decimation is used.)
- **Edge-flip:** keep `decimate_subset_qem`'s Delaunay `edge_flip` as a **flagged**
  post-step (default per existing pipeline; `--no_edge_flip` to disable) — flips don't move
  vertices, so geodesic stays exact.

### Stage 2 — residual cleanup: delete bad verts + fill with L0 (Idea B, flagged)

A new pass, **behind a flag** (old snap/BFS/revert route kept as the alternate flag value,
matching the pipeline's `--no_*` style):

1. **Detect "bad" vertices** = union of
   - **fold / non-manifold / degenerate** incident faces (the `_fold_fix` `_bad` notion:
     `face_normal·desired < 0`, degenerate area, non-manifold edge), AND
   - **shortcut-edge endpoints**: edges with `|Δgeo|/chord` in the per-shape tail
     (the `ring1_anomaly` metric, `> max(mult×median, floor)`), computed with the
     **existing GT** `dvert` (offline ⇒ GT is available; no GT-free detector needed).
     Reuse the logic in
     [`_investigate_high_gradient.py`](../scripts/tosca/subdivide_mesh/_investigate_high_gradient.py).
2. **Delete** the bad vertices (no snap, no edge-flip-snap).
3. **Fill** each resulting hole with the **L0 vertices that lie inside the hole region**
   (dense, on-surface) + retriangulate following L0 ⇒ the patch follows real geometry and
   does **not** re-bridge the neck. Inserted vertices are L0 vertices ⇒ exact geodesic.
4. **Flag** `--repair_route {delete_fill, snap_revert}` (default `delete_fill`); the old
   `_fold_fix` snap/BFS-middle/revert stays available.

### Geodesic / bookkeeping

- **No VTP, L0 untouched.** Geodesic for survivors = exact `D0[:, to_level0]`. For
  fill-in vertices (which are L0 vertices) = **uniform barycentric** transfer (≈0 error
  since on-L0; Q18) — keeps one code path. Exact override at pinned/locked sources.
- **`bary_map.npz`: delete + regenerate per level** after any vertex change (it is
  vertex→L0; stale otherwise). Q19.
- **Level vertex counts** change ⇒ dataset config (`ring_size_mapping`, levels list) and
  the trained index-PE model change ⇒ **patch regen + retrain required to benefit** (later
  phase, Q24).

### Success criteria (geometric only — Q21/Q23)

No model eval needed for success. The rebuilt meshes must satisfy:
1. **No shortcut edges** remain — no edge with `|Δgeo|/chord` above the per-shape
   plausible bound (the primary geometric test).
2. **All vertices on L0** (exact for subset survivors; fill verts are L0 verts).
3. **Sources pinned exact** (locked sources survive byte-exact).
4. **validate-mesh + validate-geodesic** pass: no new slivers/holes/non-manifold/off-L0;
   geodesic symmetric + triangle-inequality + 0 Inf.

(No MAE gate; "good meshes" is the bar.)

### Packaging / backups / compute

- **Packaging (Q25):** new flagged build mode in `create_mesh_levels.py` (single entry
  point for build of future shapes); a thin **rebuild driver** under
  `scripts/tosca/subdivide_mesh/` calls the same core for the existing 87.
- **Backups (Q26):** one-time backup before overwrite, following the `_rebuild_onL0`
  convention (`mesh.prebuild.ply` / `normals.prebuild.npz` / `gt_geodesic.prebuild.npz`,
  written once = the TRUE current state). Resumable, reversible.
- **Compute (Q27):** detached tmux, round-robin CPU `srun` per shape, **cat\* first then
  all 87**, resumable, key skip on the result artifact, per-shape repair report.

### Docs / memory / report (Q29/Q30)

- Update `GenerateData/CLAUDE.md` (tosca_mesh builder), `scripts/CLAUDE.md` (rebuild
  driver), `DataSets/CLAUDE.md` (new level scheme), memory `project_mesh_outlier_root_cause`
  (add the fix), and an `analyze-outliers` note.
- New plan = this file; **final report** `plans/report_mesh_topology_fix_*.md` at
  execution; cross-link the outlier report/plan + root-cause memory.

---

## Decisions (30-question Q&A, 2026-06-25)

| # | question | decision |
|---|---|---|
| 1 | Plan policy | **Full plan + final report** |
| 2 | Primary goal | **Root-cause mesh-build fix**, but **do NOT recreate L0 / no geodesic recompute** |
| 3 | Apply vs propose | **Diagnose + propose, apply nothing this round** |
| 4 | Scope | **Worst cat levels first, then all 87** |
| 5 | Mechanism | **Feature-preserving/curvature-aware decimation, then project to L0** (decimation keeps verts on surface) |
| 6 | Strategy change | Also change pipeline: **delete bad vertices (no edge-flip-snap), fill holes with L0 vertices inside the hole** |
| 7 | Vertex moves | **Allow moves + barycentric re-transfer (no VTP)** (subset path actually moves nothing ⇒ even better) |
| 8 | Levels targeted | **All non-L0 levels uniformly** |
| 9 | Decimation algo | **openmesh QEM**, pin sources (= `decimate_subset_qem`, already curvature+normal-aware) |
| 10 | Apply scope | **Whole low+high family build** (unify into one decimation ladder from L0); project to L0 after |
| 11 | L0 landing | **Reuse per-level L0 projection + source pinning** (no-op for the subset path; kept as safety/flag) |
| 12 | Curvature density | Prioritize **normal consistency + topology preservation**; curvature bias OK |
| 13 | "Bad vertex" def | **Both fold/non-manifold AND shortcut endpoints** |
| 14 | Fold-fix swap | **Add a flag** for old route; new route = after deleting verts, **fill with L0 verts inside the hole** |
| 15 | Hole fill | **Insert L0 vertices in the hole + retriangulate on L0** |
| 16 | Edge-flip | **Keep edge-flip as a flagged backup**, like the rest of the pipeline |
| 17 | Geodesic | **Barycentric transfer from existing L0 D0 + exact at sources** (subset ⇒ exact index also available) |
| 18 | Fill-vertex geodesic | **Barycentric like every other vertex** (uniform path; ≈0 error on L0) |
| 19 | bary_map | **Delete + regenerate per level** |
| 20 | Level counts | **~{3k, 6k, 12k, 24k, 48k, 92k}** (not exact) |
| 21 | Success metric | **Geometric only — no shortcut edges remain** |
| 22 | Validators | **validate-mesh + validate-geodesic** after rebuild |
| 23 | Collateral | **Don't check MAE**; gate on good meshes — **sources pinned + all vertices on L0** |
| 24 | Retrain | **Later phase, not this round** |
| 25 | Packaging | **New flagged build mode in create_mesh_levels.py** |
| 26 | Backups | **One-time backup, _rebuild_onL0 convention** |
| 27 | Compute | **srun CPU parallel, cat\* first then all 87, resumable** |
| 28 | Reuse | **Reuse the openmesh QEM (curvature/feature + edge-collapse); it already is — use it** |
| 29 | Docs/memory | **GenerateData + scripts + DataSets CLAUDE.md + memory + skill** |
| 30 | Artifacts | **New plan now + final report at execution, cross-linked** |

---

## Implementation steps (for the execution phase — NOT this round)

### A. Builder core (library)
- A1. Add `--builder decimate_l0` to `create_mesh_levels.py` → call `build_subset_levels`
  with `targets={92k,48k,24k,12k,6k,3k}`, `source_l0_indices=`, `edge_flip` flagged.
- A2. Confirm `decimate_subset_qem` reaches each target with the normal-flip guard on
  (if it stalls before target on a hard shape, add a relaxation/fallback — note in report).
- A3. Verify survivors are exact L0 subsets (the existing `maxd > 1e-6` raise) and sources
  all survive (the existing locked-source assertion).

### B. Residual cleanup pass (new, flagged)
- B1. `detect_bad_vertices(V, F, gt_dvert, source_pos)` = fold/non-manifold/degenerate
  ∪ shortcut endpoints (`|Δgeo|/chord` per-shape tail). Reuse `_investigate_high_gradient`
  + `_fold_fix._bad`.
- B2. `delete_and_fill_with_L0(V, F, bad, V0, F0, D0)`: delete bad verts → for each hole,
  gather L0 vertices inside the hole region → retriangulate on L0 → assign exact/bary
  geodesic; pin sources. Flag `--repair_route {delete_fill, snap_revert}`.
- B3. Recompute normals (faces changed); **delete + regenerate `bary_map.npz`**; write
  `gt_geodesic.npz` (exact subset + bary fill + exact sources).

### C. Orchestration + validation
- C1. Rebuild driver (`scripts/tosca/subdivide_mesh/`): one-time backup → build → cleanup
  → validate-mesh + validate-geodesic; srun CPU, cat\* first, resumable, per-shape report.
- C2. Geometric success check: scan every rebuilt level for residual shortcut edges
  (`|Δgeo|/chord` bound) + on-L0 + source-pin; assert 0.
- C3. Stop-and-report on anomalies (Suspicious-Data Policy): unexpected vertex counts,
  surviving shortcuts, failed validators, off-L0 fill verts.

### D. Later phases (out of this round)
- D1. Regenerate training patches on the new levels.
- D2. Retrain the index-PE model; re-eval; compare RMSE.
- D3. Docs/memory/report updates.

---

## Open items / risks

1. **Coarsest level (3k) may still weld** a 1-vertex-thin neck even under subset-QEM +
   normal-flip. Idea-B cleanup is the safety net; if it can't fill a hole cleanly,
   `snap_revert` flag is the backstop. Validate per shape.
2. **Subset levels are NESTED** (each ⊂ above) — the current dataset is non-nested
   (butterfly). Nested is fine/nicer, but it **is** a data change ⇒ retrain.
3. **Hole "inside" test on a curved surface** — needs a robust point-in-hole-region test
   (geodesic ball / projected polygon), not a planar one. Spec in B2.
4. **Normal-flip guard stalling decimation** before reaching target on hard shapes
   (gorilla/lioness) — may need a per-shape relaxation; report what was dropped (no silent
   caps).
5. **`project_levels_onto_L0` is a no-op for subset** — keep it guarded so it isn't
   silently relied on; only meaningful for a future non-subset decimation variant.
6. Level-count change invalidates the current eval tree
   (`tosca_mesh_multilevel_87_index_ring3`) — it must be re-run after retrain.

---

## Status log
- 2026-06-25: Plan drafted from 30-question Q&A. Root cause confirmed = `_make_low_base`
  quadric weld carried up by butterfly. Discovered `build_subset_levels`/`decimate_subset_qem`
  already implement the curvature+normal-aware subset-QEM-from-L0 builder (exact on-L0,
  exact geodesic, locked sources). Design = new `--builder decimate_l0` mode + flagged
  delete-bad+fill-with-L0 cleanup. Diagnose+propose only; apply nothing pending go-ahead.
- 2026-06-25/26 (IMPLEMENTED + RUN): user approved building. Delivered:
  - `GenerateData/tosca_mesh/decimate_l0_lib.py` — both methods (`subset` exact-L0-vertex,
    `quadric_proj` off-vertex+project), Idea-B cleanup (detect shortcut/degenerate/non-manifold
    bad verts → delete → guarded fill-with-L0 + iterate + winding repair), geodesic transfer
    (reuse stored L0 D0, NO VTP) + bary_map. `L0Projector.project_bary` (CGAL tree once/shape).
  - `scripts/tosca/subdivide_mesh/`: `rebuild_levels_decimate_l0.py` (per-shape driver),
    `rebuild_levels_decimate_l0_tmux.sh` (parallel srun launcher), `validate_decimate_l0.py`
    (independent comprehensive validator), `validate_decl0_tmux.sh`, `compare_decl0_report.py`,
    `aggregate_decl0_report.py`, `_poc_decimate_l0.py`, `_poc_onl0_hausdorff.py`.
  - **cat7 POC**: subset → 0 shortcuts across the whole {92k..3k} ladder, all vertices EXACT
    on L0 (machine-0), Hausdorff ~0.6% bbox, 64/64 sources pinned. Both ideas exercised.
  - **Method comparison (cat7, `plans/report_decl0_compare_cat7.md`): SUBSET wins decisively.**
    quadric_proj re-creates the welding problem: 29,780 shortcuts, 530 folds, 153 holes,
    37% slivers (off-vertex quadric welds thin features; projecting to L0 folds onto the
    wrong sheet). subset: 0/0/~0/0.6%. quad's only edge (marginal Hausdorff) is on a broken
    mesh. ⇒ **build subset only** for all 87 (user-approved).
  - **Targets** changed to ~{92k,48k,24k,12k,6k,3k} (user). Output dir (non-destructive):
    `TrainData/TOSCA/mesh_multilevel_subset/` (live `mesh_multilevel` untouched, L0 symlinked).
  - **all-87 build**: 81/87 clean first pass; 6 thin-feature shapes (3 centaur, 2 horse,
    michael9) had residual shortcuts because the planar fill re-bridged near-self-contact
    NECKS (planar cross-section). Fix = shortcut-GUARD on the fill (reject fills that create a
    high-ratio edge → leave the neck OPEN; correct trade: an open boundary beats a phantom
    geodesic shortcut) + iterate + winding/dedup repair. After fixes: shortcuts → 0 on ALL 87.
  - Compute note: repo is mounted on gipdeep13/9/6/12/10 but NOT gipdeep7/1 (relaunched on
    repo-mounted nodes). One CPU srun/shape, cat-first, resumable (skip on manifest `ok`).
  - NEXT: full 87-shape validation + final report; docs/memory; then patch-regen + retrain
    (separate phase).

---

## Phase 2 — quality improvements (2026-06-26, 12-question Q&A)

Phase-1 full run = 87/87 with **shortcuts/onL0/folds/sources all perfect**; the strict
validator flagged 13 shapes for NON-topology causes: (i) **inherited L0 VTP source
asymmetry** (centaur0 0.07, horse0 0.09, horse7 0.12 — present in the existing L0
`gt_geodesic.npz`, faithfully reproduced; NOT a rebuild defect), (ii) **small new holes at
thin features** (horse legs etc.; QEM pinches thin tubes → 2 boundary loops/level; NOT
edge_flip, NOT Idea-B), (iii) **david3 coarse-level outlier** (60% slivers / 4.11% Haus at
3k — extreme 3.47M→3k decimation; its L0 is clean at 1.13%). Two improvement tracks:

### Fix 1 — clean the ORIGINAL butterfly meshes (delete-bad + fill, midpoint-project fallback)
Rationale: butterfly meshes have BETTER Hausdorff/slivers than aggressive subset
decimation but contain shortcuts. Surgically remove shortcuts instead of rebuilding.
- **Source:** `mesh_multilevel/` (original butterfly+project). **Output:**
  `mesh_multilevel_butterfly_cleaned/<shape>/` — new folder, **symlink L0**, write cleaned
  non-L0 levels + regenerated `bary_map` + geodesic.
- **Detect:** shortcut endpoints (`max_s|ΔD0|/chord`, to0 = bary-dominant / nearest-L0)
  ∪ degenerate/non-manifold; greedy vertex cover (reuse `detect_bad_vertices`).
- **Fill:** (a) L0 vertices inside the hole (existing guarded planar CDT); (b) **fallback
  when no interior L0 verts found** → fan the boundary loop to the **L0-projected hole
  centroid**, **GUARDED** (reject if any new edge has `|Δgeo|/chord > guard` → leave the
  neck open). New `projector`-based, only when `fill_fallback=True` (Fix-1; subset stays
  L0-only to preserve exact-subset).
- **Geodesic:** regenerate bary_map + barycentric transfer + exact sources, NO VTP.
- **Validate + compare vs current subset** (`mesh_multilevel_subset`).

### Fix 2 — curvature-aware + anti-sliver subset decimation
- **openmesh reality:** `ModQuadric` is ALREADY the Garland-Heckbert curvature-error
  priority but exposes NO per-vertex weight (only global `set_max_err`/`error_tolerance`).
  So the actionable levers are: **`ModRoundness.set_min_roundness` / `ModAspectRatio`**
  (binary anti-sliver guard — directly fixes the david3 60% slivers; may stall a little
  above target = acceptable, targets approximate) + optional **lock top-N highest-curvature
  L0 verts** (curvature detail preservation → lower Hausdorff; N small so aggressive targets
  still reachable). Stays exact-L0-subset (onL0=0, geodesic exact).
- **Shapes:** david3, horse9/12/13/16, centaur0/3/5, horse0/7, michael9 + **cat7 control**.
- **Output:** `mesh_multilevel_subset_curv/` (new, per-shape). Report Δ vs subset
  (slivers/Hausdorff/new-holes; shortcuts must stay 0, onL0 must stay 0).

### Status log (Phase 2)
- 2026-06-26: 12-Q&A complete; design locked (above). Implementing Fix1 fallback +
  clean_butterfly driver and Fix2 anti-sliver/curvature decimation; run end-to-end; compare.
- 2026-06-26 (RESULTS — both fixes do NOT beat subset; subset stays the method):
  - **Fix 1 (clean_butterfly), cat7:** removes shortcuts in the BUILD's own metric but the
    independent validator finds **1165/197/33… residual shortcuts** — because butterfly
    vertices are **NOT exact L0 vertices**, so the `to0 = nearest-L0-vertex` map is
    AMBIGUOUS (build uses bary-dominant, validator uses nearest-vertex; near a thin feature
    they pick different SHEETS) ⇒ shortcut detection on an off-L0 mesh is **unreliable**.
    Also: folds 12+8 (miswound fill faces), **109+46+… neck holes** left open, stays 0.2%
    OFF L0, and **Hausdorff WORSE than subset** (L1 0.48% vs subset 0.08%) despite 221k vs
    92k verts — because off-L0 verts approximate the surface worse than an EXACT L0 subset.
    ⇒ **Fix 1 is decisively dominated by subset on every axis.** Root reason = the same one
    that makes subset correct: only an exact-L0-vertex mesh has an unambiguous identity for
    shortcut detection + geodesic + on-L0. The midpoint-project fallback works but never
    fired on cat7 (butterfly is dense; holes have interior L0 verts). Output:
    `mesh_multilevel_butterfly_cleaned/cat7` (kept for the record).
  - **Fix 2 (curvature/anti-sliver), david3 (the 60% sliver outlier):** openmesh exposes NO
    per-vertex quadric weight, so "curvature-weighted" reduces to ModRoundness/ModAspectRatio
    (+ optional curvature-lock). The anti-sliver guard **STALLS** aggressive decimation
    (david3 L2–6 froze at ~80k, never reaching 48k…3k). Added a **relaxation loop** to
    `decimate_subset_qem` (decimate as far as the guard allows, then progressively relax to
    reach the target). With relaxation it REACHES 3k — but slivers are **unchanged**
    (60.1%→60.7%/61.4%): at the 3k target, david3's slivers are **intrinsic** to the extreme
    3.47M→3k decimation (david3 is a low-only shape whose L0 is 2× cat7's). ⇒ **Fix 2 is a
    negative result at the requested uniform targets.** The only real levers are a higher
    coarsest target for high-L0 shapes, or a smaller L0 (both excluded by the constraints).
  - **CONCLUSION: keep the Phase-1 `subset` dataset (`mesh_multilevel_subset/`).** Both
    improvement tracks confirm the exact-L0-subset is the right design; their residuals
    (inherited L0 VTP asym; thin-feature holes; coarse-level slivers on high-L0 shapes) are
    irreducible given "don't recompute L0" + "uniform 3k coarsest target".
  - Code kept (flagged, non-default): `--method clean_butterfly`, `--curvature`,
    `decimate_subset_qem(min_roundness=/aspect_ratio=)` + relaxation, the midpoint-project
    fallback (`fill_fallback=`). All additive; subset path unchanged.
