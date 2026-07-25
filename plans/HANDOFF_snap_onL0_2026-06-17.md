# HANDOFF — TOSCA mesh-vertex: snap levels onto L0 + side-tasks (2026-06-17)

Full state so a fresh session can continue. Track = TOSCA mesh-vertex (butterfly,
`TrainData/TOSCA/mesh_multilevel/<shape>/`). Predecessor handoff:
`plans/HANDOFF_tosca_mesh_butterfly_2026-06-15.md`.

## TL;DR of what happened this session
1. Investigated the 3 non-manifold fails (david7, seahorse4, gorilla20). Applied the
   diagnosed `_make_low_base` fix. **User chose to LEAVE these 3 aside.**
2. Deleted 35 stale `mesh_validation.json` files → true state = **87/90 pass**
   (the only fails were those 3, now set aside).
3. Measured surface distance of every level's points to L0 (all 87): tiny
   (~0.01% bbox typical, ~1% worst at thin features). `plans/mesh_surf_to_L0_accuracy_2026-06-17.csv`.
4. **MAIN WORK: built + validated an algorithm to snap every level's vertices
   exactly onto the L0 surface, with clean topology.** Prototype done on 4 shapes,
   all clean. **NOT yet applied to all 87.**

## MAIN TASK — snap levels onto L0 (validated, ready to apply)
**Goal (user):** every level vertex lies exactly on L0; keep all triangles; clean
topology (NO folds, NO non-manifold edges); fix folds by EDGE-FLIPS (not removal).
Geodesic stays **barycentric** (exact when a vertex is on L0).

**Algorithm (validated)** — `GenerateData/tosca_mesh/_snap_levels_to_L0.py`:
1. **Surface-point snap** (NOT vertex-snap — vertex-snap was ~30x worse: folds,
   collisions, broken sources, no benefit). Closest L0-surface point via
   `find_closest_mesh_faces_barycentric_cgal`.
2. **Normal-consistent**: for vertices whose nearest L0 face is on the opposite
   sheet (thin features), re-pick the nearest of K=48 candidate faces (KDTree on L0
   face centroids) with a consistent normal and project onto it.
3. **Edge-flip fold repair** (`edge_flip_unfold`): target orientation = mean of the
   3 vertices' normals (`face_desired`), recomputed from CURRENT connectivity each
   iteration → robust to flips. (CRITICAL BUG FIXED: using the static pre-snap
   face-normal target both inflated the fold count AND blocked the flips.)
4. **Revert-offenders cleanup**: any vertex of a still-folded/degenerate face is
   reverted to its original butterfly position (never a source), then re-flipped.
   Guarantees 0 folds + 0 degenerate, no triangle removed.
5. Sources force-pinned byte-exact (`Vp[sl] = src_pos`).

**Prototype result (4 thin-feature shapes: horse5, shark0, centaur0, cat0):**
EVERY level → folds **0**, non-manifold **0**, degenerate **0**, duplicate **0**,
boundary preserved, src_err **0**. Reverts were **6–10 vertices, ALL at L1**
(finest non-L0 level; thin pinches < L1 edge), 0 reverts at L2–L6. cat0 needed 0
reverts. Reverted verts end ~0.01% off L0 (geodesic still exact via barycentric).
Visual (matplotlib) compare: snapped == original to the eye; slivers only on
already-thin features (tails/legs/fins). Per-shape JSON: `<shape>/snap_levels_to_L0.json`.
Viz PNG+PLY: `<shape>/_viz_onL0/` (horse5, cat0 done).

### NEXT STEPS for the snap task
- [ ] **Apply to all 87**: `python -m GenerateData.tosca_mesh._snap_levels_to_L0 <shape> --save`
      (writes `<level>/onL0/{mesh.ply,normals.npz,source_map.npz}`), one srun/shape,
      round-robin nodes (see dispatch pattern below). ~2–5 min/shape.
      DECIDE: write to `onL0/` sidecar (non-destructive; loader must point there) vs
      overwrite `level_<N>/mesh.ply` (direct, back up first).
- [ ] **Geodesic**: 53 shapes have no GT yet → computed fresh on snapped meshes.
      34 shapes HAVE gt_geodesic (e.g. centaur0) → re-transfer (cheap, barycentric,
      no VTP) since most snapped positions == the closest-L0 sample already; only
      the normal-consistent re-projected minority differ.
- [ ] (Optional) Builder integration: user wanted "snap low base before subdivide"
      for high+low. Post-process already gives clean results (normal-consistency +
      revert handle wrong-side), so builder integration is OPTIONAL. If done: edit
      `build_butterfly_levels` (pre-snap low base after L0 exists + post-snap all
      levels), rebuild 87.

### Key files (snap task)
- `GenerateData/tosca_mesh/_snap_levels_to_L0.py` — algorithm + per-shape topology
  report. Importable funcs: `snap_surface_normal_consistent`, `edge_flip_unfold`,
  `face_desired`, `topology_report`, `geometric_vertex_normals`. (Investigation `_`
  script; promote funcs to `mesh_levels_lib.py` when wiring into the builder.)
- `GenerateData/tosca_mesh/_viz_snap_onL0.py` — matplotlib CPU render (no GPU) +
  colored PLY, faces colored by min-angle (red=sliver), magenta=fold.
- `GenerateData/tosca_mesh/_surf_dist_to_L0.py` — distance of all level points to L0.
- `plans/plan_snap_levels_onto_L0_2026-06-17.md` — design + decisions.

## SIDE TASK A — the 3 non-manifold shapes (LEFT ASIDE per user)
david7, seahorse4, gorilla20 are LOW-ONLY shapes that failed validation ONLY on
non-manifold edges (sources/normals fine). Root cause: their raw low base has
frac≥0.97 (so the OLD `_make_low_base` did NOT wrap) but has 1 nm edge + >1
face-component; butterfly multiplied 1 nm edge → thousands.
**Fix APPLIED to `GenerateData/tosca_mesh/mesh_levels_lib.py` (uncommitted):**
- Added `count_nonmanifold_edges()` (line ~1209) and `decimate_pro_manifold()`
  (topology-preserving, after `decimate_quadric`).
- `_make_low_base`: wrap trigger now also fires on `count_nonmanifold_edges>0` OR
  `count_face_components>1` (not just frac<0.97); wrap path uses
  `decimate_pro_manifold` (was `decimate_quadric`, which re-injected nm on gorilla20).
The fix WORKS (verified base→0 nm). A rebuild of the 3 ran and logged success BUT
the output dirs VANISHED from NFS afterward (unexplained — `mesh_multilevel/{david7,
seahorse4,gorilla20}/` are gone; ~88 dirs remain). **User said leave them.** If
revisiting: rebuild via the dispatch below and verify the dirs persist on NFS.

## SIDE TASK B — stale validation cleanup (DONE)
Deleted 35 stale `mesh_validation.json` (old format, `n_levels=None`, from 06-08 /
06-12-13, shapes not in the 90-list). True current state = **90 fresh validations
→ 87 pass + the 3 nm fails**.

## SIDE TASK C — surface-to-L0 accuracy (DONE)
All 87 shapes, all levels, distance of ALL level vertices to L0 (CGAL projection):
per-point MEAN median **0.013%** of bbox diag, p95 0.028%, worst 0.044%; per-level
MAX median 0.13%, worst 1.11% (horse legs / shark fins). Sources project at
distance 0. Full table: `plans/mesh_surf_to_L0_accuracy_2026-06-17.csv`.

## Environment / how to run
- env `geo_splat`; heavy jobs via `srun` (CPU is enough for snap/validation; GPUs
  were FULL this session — render uses matplotlib CPU, no GPU needed).
- **srun gotcha**: the inner command MUST `cd /home/rotem.shezaf/RaDe-GS` (login
  shell resets CWD); relative `TrainData/...` paths fail otherwise.
- Dispatch pattern (round-robin, parallel) used throughout:
```bash
ROOT=/home/rotem.shezaf/RaDe-GS; PY=$ROOT/../miniconda3/envs/geo_splat/bin/python
NODES=(gipdeep12 gipdeep9 gipdeep7 gipdeep10)
i=0; for s in $(cat shapes.txt); do node=${NODES[$((i%${#NODES[@]}))]}
  inner="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate geo_splat && cd $ROOT && $PY -m GenerateData.tosca_mesh._snap_levels_to_L0 $s --save"
  srun --nodelist=$node --cpus-per-task=4 --mem=48G --time=00:30:00 -J snap_$s bash -lc "$inner" &> log_$s &
  i=$((i+1)); done; wait
```
- 87-shape list: `ls -d TrainData/TOSCA/mesh_multilevel/*/manifest.json | sed 's#.*/mesh_multilevel/##;s#/manifest.json##'`

## Open decisions for next session
1. Apply snap to 87 now? sidecar `onL0/` vs overwrite `level_*/mesh.ply`?
2. Geodesic re-transfer for the 34 with existing GT.
3. Builder integration (optional) vs keep post-process.
4. Whether to ever revisit the 3 left-aside shapes (fix is in place).
