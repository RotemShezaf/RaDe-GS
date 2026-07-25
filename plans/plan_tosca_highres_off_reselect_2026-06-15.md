# Plan — process high-res .off files + re-select 90 shapes (2026-06-15)

## Discovery
`TrainData/TOSCA/matlab/high_res_off_files/` has **80 high-res `.off` meshes** across
9 animals (cat 11, centaur 6, david 7, dog 9, gorilla 4, horse 8, michael 20,
victoria 12, wolf 3). Only ~17 were processed before, so most shapes were
"low-only". The `.off` meshes are clean (e.g. gorilla5.off is watertight, 1
component — unlike the fragmented low-res scans). NO `.off`: lioness, seahorse,
shark (stay low-only).

## Tasks (user, 2026-06-15)
1. **Process the 80 high-res `.off` files** into `processed/<shape>/` (PLY + normals),
   matching the existing `mesh_high_res_arc*.ply` layout so `scan_pool`/`list_shape_meshes`
   discover them as `raw_high`. Add this to `preprocess_tosca.py`.
2. **Re-choose the 90 shapes**: balanced across animals, **high-res first**, then
   **low-res at highest quality** (existing `shape_selection.select_balanced` does this).
3. **Animals needing alpha blending** (fragmented low-only, e.g. lioness; and any
   fragmented low base used by the butterfly builder): **try a finer blend** (finer
   alpha-wrap) before subdividing.

## Notes / design
- `.off` normals: computed (angle-weighted geometric = the robust normal); written
  into the PLY (so no spikes).
- gorilla `.off` high-res is clean → no alpha-wrap needed for gorilla high family.
- Butterfly builder uses raw low/high directly; fragmented LOW bases (lioness
  low-only) shatter under butterfly → need alpha-wrap (finer) first.
- victoria0 low-res mismatch (26.8% bbox) is moot once the victoria high-res `.off`
  is used (high-first selection).

## Open questions
- 90 split: across the 9 high-res animals (~10 each) or all 12 incl. low-only
  lioness/seahorse/shark? high-first within each, low-res fills.
- Finer-blend alpha value for fragmented low bases.

## Status
- [ ] add `.off` processing to preprocess_tosca + run on 80 files
- [ ] re-inventory + re-select 90 (report per-animal high/low split)
- [ ] finer alpha-wrap for fragmented low bases (butterfly builder)
- [ ] rebuild + validate (gated)
