# Plan — Cascade-project every level onto L0 (subdivide+project chains) — 2026-06-17

Successor to `plan_snap_levels_onto_L0_2026-06-17.md` (independent per-level snap).
This adds a **cascading** on-L0 construction as a **preprocess step in the mesh
pipeline**, decided via a 20-question Q&A with the user (2026-06-17).

## Goal (user request)
After `TrainData/TOSCA/mesh_multilevel/<shape>/` is built, project every non-L0
level **onto the L0 surface** by a **cascade**: seed at the coarsest level of each
butterfly chain (projected onto L0), then **butterfly-step + project** the
**already-projected** mesh toward finer, repeating. Two independent chains (one
rooted at the high-res base, one at the low-res base); **same mechanism for both**.

## Resolved decisions (Q&A 2026-06-17)
1. **Method = cascade subdivide+project** (NOT the independent snap). Each step
   subdivides the **already-projected** mesh, so projection error never accumulates.
2. **Two chains**: HIGH family (coarsest high → … → finest non-L0 high) and LOW
   family (coarsest low → … → finest non-L0 low). L0 (level 0, the finest high /
   the VTP reference) is **never touched** — it is the projection target.
3. **Seed = coarsest level of the chain**, projected onto L0; cascade upward only
   (no decimate direction — "both ways" = both chains). For high+low shapes the high
   chain seed = the raw high base level, the low chain seed = the low base level.
4. **Internals = reuse validated machinery**: butterfly step `butterfly_subdivide(...,
   omega)` with **source-only pinning** (sources are the leading rows → invariant
   across a chain); projection = `snap_surface_normal_consistent` (normal-consistent
   closest L0-surface point) + `edge_flip_unfold` + **revert-offenders** cleanup.
5. **Geodesic = barycentric, unchanged**; geodesic GT is **out of scope** this task
   (mesh-only). Vertices land on the L0 *surface* (inside triangles) → barycentric is
   exact, so no transfer-code change is needed later.
6. **Hard pass gate**: every projected level has **0 folds / 0 non-manifold / 0
   degenerate** faces. (Sources kept byte-exact and no-triangle-removal come for free
   from the reused machinery; boundary preservation reported but not gated.)
7. **Wiring = flags on `create_mesh_levels.py`**:
   - `--project_onL0` — build the hierarchy as normal, then run the projection pass.
   - `--project_onL0_only` — **skip the build**; run the projection on an EXISTING
     `mesh_multilevel/<shape>/` tree (the "just preprocess" mode).
   Implementation lives in a new lib `GenerateData/tosca_mesh/project_levels_onto_L0.py`
   (also runnable standalone); the CLI flags call it.
8. **Output = overwrite the level dirs in place, backup first**: write the projected
   `mesh.ply` + `normals.npz` back into `level_<N>_v<count>/`; back up the pristine
   originals once to sibling `mesh.orig.ply` / `normals.orig.npz`. Vertex counts are
   invariant under projection+cascade (edge-flips/reverts/snap preserve V,E,F counts;
   butterfly counts depend only on those), so the `level_<N>_v<count>` dir names stay
   valid and downstream paths need no change.
9. **Idempotent**: every run reads the projection input from the backup original (if
   present), so re-running never compounds projection on an already-projected mesh.
10. **Report**: per-shape `project_onL0.json` (per-level folds/nm/degen before+after,
    reverts, on-L0 surface distance, min-angle, src_err). No manifest edit; no
    auto-validation.

## Algorithm (per shape)
```
load L0 (level 0) = V0,F0  (reference, untouched);  FN0, KDTree(L0 face centroids)
src_pos = sources.npz
for family in {high, low} (skip if absent):
    fam_levels = non-L0 levels of this family, sorted COARSEST-first
    omega = manifest omega / low_omega / low_only_omega (by family / low_only)
    seed = fam_levels[0]
    V,F = read seed mesh (from backup-or-original); src_local = seed source_map
    Vp,Ff = project_one_level(V,F, normals(V,F), src_local, src_pos, L0…)   # snap+flip+revert
    save_projected(seed_dir, Vp,Ff)                                          # backup+overwrite
    targets = {lv.n_verts: lv} for fam_levels;  remove seed
    cur = (Vp,Ff)
    while targets:
        v1,f1 = butterfly_subdivide(*cur, 1, omega); v1[src_local]=src_pos    # cascade on PROJECTED
        Vp1,Ff1 = project_one_level(v1,f1, normals(v1,f1), src_local, src_pos, L0…)
        cur = (Vp1,Ff1)
        if len(Vp1) in targets:  save_projected(targets[len].dir, Vp1,Ff1); pop
        elif len(Vp1) > max(targets): raise  # overshoot → suspicious, stop
        # else: skipped intermediate (low_skip/high_skip) → keep cascading
write project_onL0.json
```
`project_one_level` = prototype's per-level body: `snap_surface_normal_consistent`
→ pin sources → `edge_flip_unfold` → revert-offenders loop → re-flip. Guarantees
0 folds / 0 nm / 0 degenerate, no triangle removed, sources byte-exact.

## Files
1. **NEW** `GenerateData/tosca_mesh/project_levels_onto_L0.py` — promoted prototype
   helpers (`face_normals`, `tri_normal`, `min_angles_deg`, `geometric_vertex_normals`,
   `topology_report`, `snap_surface_normal_consistent`, `face_desired`,
   `edge_flip_unfold`) + `project_one_level` + `project_shape_onto_L0` + `__main__`.
2. **EDIT** `GenerateData/tosca_mesh/create_mesh_levels.py` — add `--project_onL0` /
   `--project_onL0_only` flags wired to `project_shape_onto_L0`.
3. **NEW** `scripts/tosca/subdivide_mesh/project_levels_onto_L0_all.sh` — parallel
   srun round-robin (mirrors `create_mesh_levels_all.sh`), `--project_onL0_only`.

## Quick test (this session)
- Shapes: **horse5, cat0, centaur0** (high+low) + **shark0, horse8** (low-only) —
  both chain types + thin features. 5 shapes, srun round-robin, CPU, parallel.
- Per shape, BEFORE overwriting, run the independent-snap prototype (no save) to get
  its metrics → **cascade-vs-independent delta**. Then run the cascade (overwrite).
- PASS = every level folds/nm/degen all 0. Report on-L0 dist, src_err, min-angle.
- Numbers only (no viz this round).
- **Defer**: applying to all 87 + geodesic re-transfer (after user reviews the test).

## Validation
- Each projected level: 0 folds / 0 nm / 0 degenerate; face count unchanged; src_err 0.
- Vertex counts match the `level_<N>_v<count>` dir name (cascade is count-preserving).
- On-L0 surface distance ~0 except a handful of reverted offenders (~0.01% bbox).

## Status
- [x] write `project_levels_onto_L0.py`
- [x] wire flags into `create_mesh_levels.py`
- [x] orchestration script (`scripts/tosca/subdivide_mesh/project_levels_onto_L0_all.sh`)
- [x] parallel quick-test on 5 shapes + cascade-vs-independent delta
- [ ] **DECISION PENDING** — winding-consistency regression (see below)
- [ ] (deferred) apply to 87 + geodesic

## Quick-test findings (2026-06-17)
Shapes: horse5, cat0, centaur0 (high+low) + shark0, horse8 (low-only). srun parallel.

**Mechanically works on all 5:** every non-L0 level projected onto L0 (on-L0 max
~0.000%, a few reverted verts ≤0.03%), manifold (nm=0), non-degenerate, no dups,
sources byte-exact (src_err=0), vertex counts preserved, cascade property confirmed
(horse5 delta: cascade ≥ independent-snap — fewer reverts, better on-L0).

**ISSUE (found by a check the prototype never ran):** `is_winding_consistent` goes
True→False on ~every level. Winding consistency depends ONLY on face orientations (F),
not vertex positions — so the SNAP can't cause it; the **edge-flip fold-repair** does
(it orients flipped triangles by the smooth-normal target, not by neighbor
consistency). Mis-wound directed edges: high+low 0.02–0.09%, low-only 0.20–0.76%
(originals: exactly 0). This **corrupts the saved geometric normals** at those faces.
The "folds vs butterfly-normals" gate I used missed it (passed high+low, flagged only
2 on low-only). **Implicates the original `_snap_levels_to_L0.py` prototype too** (it
validated folds/nm/degen, never winding).
- Repairable by a pure `trimesh.repair.fix_winding` relabel (no geometry/topology/
  count change) — but that fixes the LABEL, not any underlying geometric inversion at
  thin features (the reason flips were attempted).
- Root tension the plan didn't anticipate: "no geometric folds" (wants edge-flips) vs
  "winding-consistent" (wants F untouched). Snap-only keeps winding perfect by
  construction but leaves coarse-over-thin geometric straddles.

**Speed:** high+low ~4–7 min; low-only ~1 hr (CGAL AABB tree + face_lookup dict
rebuilt per level over the 3M-face L0). Fixable: build the L0 tree/lookup ONCE.

All 5 test shapes' live `mesh.ply` are currently in the projected (winding-broken)
state; pristine originals are in each level's `mesh.orig.ply` (fully restorable).
