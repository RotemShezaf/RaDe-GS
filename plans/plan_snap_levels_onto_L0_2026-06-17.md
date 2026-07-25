# Plan — Snap all level vertices onto L0 vertices (normal-consistent) — 2026-06-17

## Goal (user request)
Make every level's vertices lie **exactly on L0** by snapping each level vertex to
its **closest L0 vertex** (vertex-to-vertex, not closest surface point), using
**normal consistency** so a vertex can't jump to the opposite sheet of a thin
feature. Keep all triangles — repair folds with **edge-flips only** (no removal).

### Why vertex-snap (not surface-point snap)
If each level vertex IS an L0 vertex, the level becomes a **strict vertex-subset of
L0** → geodesic transfers by **exact index** (`dvert_Lk[i] = D0[map[i]]`), with NO
barycentric interpolation, NO wrong-side projection error. This recovers the legacy
nested-builder's exactness while KEEPING the butterfly connectivity/smoothness.

## Design

### Projection: normal-consistent, injective nearest L0 vertex
For each level vertex `v` (normal `nv`):
1. KDTree query the K nearest L0 vertices.
2. Keep candidates whose L0 vertex normal satisfies `dot(n_L0, nv) > 0`
   (normal-consistent — rejects the opposite sheet).
3. Pick the **nearest free** candidate (injective: no two level vertices map to the
   same L0 vertex; if the nearest is taken, take the next-nearest free one).
   → `map[i]` = L0 vertex index for level vertex `i`, all distinct.
4. Snap: `V_level[i] = V0[map[i]]`.

Edge-flip pass on the snapped mesh repairs any residual folded faces (no removal).
Recompute geometric vertex normals.

### Geodesic transfer: KEEP barycentric (user decision 2026-06-17)
No geodesic code change. Once a level vertex sits exactly on an L0 vertex, its
closest-face barycentric weight is 1 at that vertex → the existing barycentric
transfer returns the exact `D0` value anyway. (Pinned sources already exact.)

### HIGH+LOW: snap the low base to L0 BEFORE subdividing  ← key user note
The low family is built by butterfly-subdividing the low base (decimate-from-high,
~0.1% off L0). To avoid wrong-side jumps in the final snap:
1. **Snap the low base** (~3.4k) onto L0 vertices (normal-consistent) FIRST — coarse,
   easy to do correctly.
2. Butterfly-subdivide (with source pinning) as now.
3. **Snap each resulting low level** onto L0 vertices (final, small moves → clean).
4. Edge-flip folds.
(LOW-ONLY shapes: L0 is the low finest; coarser levels are intermediate
subdivisions — only the post-subdivision snap applies, no "before".)

## Resolved decisions (2026-06-17)
- **Geodesic:** keep barycentric (exact at on-L0 vertices) — no code change.
- **High family:** snap ALL non-L0 levels uniformly (high + low family) → whole
  hierarchy is a vertex-subset of L0.

## Steps
1. Add `snap_to_L0_vertices(V, F, V0, F0, vn, n0, kdtree)` (normal-consistent,
   injective) + reuse `edge_flip_unfold` → `mesh_levels_lib.py`.
2. Wire into the builder: low-base pre-snap (high+low) + per-level post-snap; save
   `l0_vertex_map.npz` per level.
3. Switch `mesh_geodesic_lib` transfer to exact index via `l0_vertex_map`.
4. Prototype on horse5 / centaur0 / shark0 / cat0 → check folds=0, injective, quality.
5. Rebuild + revalidate all 87 (parallel srun). Re-run geodesic where needed.

## Validation
- Every level vertex maps to a DISTINCT L0 vertex (injective); position == V0[map].
- folds_post == 0; no triangles removed (face count unchanged); min-angle reported.
- Sources still byte-exact in every level.
- Geodesic: `dvert_Lk == D0[:, map]` exact; symmetric; sentinel-free.

## REVISED design (2026-06-17, after prototyping)
- **Snap to closest SURFACE POINT, not vertex.** Vertex-snapping was ~30x worse
  (folds, collisions, broken sources) with NO benefit (barycentric kept). Dropped.
- **Normal-consistent** surface projection: for the minority whose nearest L0 face
  is on the opposite sheet, re-pick the nearest of K=48 candidate faces with a
  consistent normal and project onto it.
- **Edge-flip fold repair** with target = mean of the 3 vertices' normals
  (`face_desired`), recomputed from current connectivity → robust to the flips
  (using the stale pre-snap face normal was BOTH inflating folds AND blocking the
  flips — fixed).
- **Revert-offenders cleanup**: any vertex of a still-folded/degenerate face is
  reverted to its original (fold-free) butterfly position (never a source), then
  re-flipped → guarantees 0 folds + 0 degenerate, no triangle removed. Only a
  handful revert (≤10/level), ending ~0.01% off L0.
- Geodesic: KEEP barycentric (no recompute for most; the snapped position == the
  closest-L0 sample point used in transfer). Implementation prototype:
  `GenerateData/tosca_mesh/_snap_levels_to_L0.py` (+ `_viz_snap_onL0.py`).

## Prototype validation (2026-06-17) — ALL CLEAN
4 thin-feature shapes (horse5, shark0, centaur0, cat0): every level →
**folds 0, non-manifold 0, degenerate 0, duplicate 0, boundary preserved,
src_err 0**. Visual (matplotlib) compare: snapped == original to the eye; slivers
only on already-thin features (tails/legs/fins). The 3 fold/nm fails earlier are a
SEPARATE issue (the left-aside david7/seahorse4/gorilla20).

## Status
- [x] design (surface-snap + normal-consistent + edge-flip + revert)
- [x] prototype on 4 shapes → all clean
- [ ] apply to all 87 (write onL0 meshes) + validate
- [ ] (later) geodesic re-transfer for the 34 with existing GT; builder integration optional
