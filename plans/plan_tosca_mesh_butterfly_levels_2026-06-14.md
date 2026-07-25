# Plan — TOSCA mesh levels via Butterfly subdivision (2026-06-14)

## Motivation
Previous level-builders all had a flaw:
- vtkDecimatePro subset → slivers
- vtkQuadric + barycentric → moves verts, sources not exact
- openmesh subset-QEM + edge-flip → exact subset & sources but **faceted/rough**
- protected isotropic remesh → smoothest + sources exact but **~29 min/shape** (too slow)

**New approach (user):** build levels by **butterfly subdivision** (ω=0.4) of the
existing low-res / high-res meshes. Butterfly is *interpolating* → it preserves
every input vertex byte-exact and adds new vertices at edges → levels are
**nested within a family** and approximate one smooth limit surface. Cheap (no CGAL).

## Design
- **Lowest level = low-res mesh** (cat0: `mesh_low_res` ~3.4k). Sources = FPS on it.
- **Flexible counts via both families** (where they exist): butterfly the low-res
  AND high-res bases; combined counts give a finer spread, e.g. cat0:
  - low-res family: 3.4k → 13.6k → 54k → 218k → 870k → 3.48M
  - high-res family: 27.9k → 112k → 446k → 1.78M → 7.1M
  - combined sorted: 3.4k, 13.6k, 27.9k, 54k, 112k, 218k, 446k, 870k, …
- **ω = 0.4** (butterfly tension), per user.

## Source pinning (FPS from lowest resolution)
- FPS `num_sources` on the **low-res** base.
- low-res family: sources are base vertices → **auto-preserved** by butterfly. ✓
- high-res family: **embed the source positions into the high-res base before
  subdividing** (`embed_points_in_mesh`) → butterfly preserves them in every
  high-res level. ✓ (No need to modify the butterfly kernel.)
- Hinges on low-res↔high-res **surface similarity** (embedded source barely moves).

## Geodesic
- Nested within a family → exact-subset transfer for that family.
- Cross-family levels → barycentric transfer (near-exact if surfaces agree).
- VTP on the finest chosen level; transfer to coarser.

## Validation (this turn, on cat0)
1. **Surface similarity** — within-family (consecutive levels → same limit
   surface) and **cross-family** (low-res-fam surface vs high-res-fam surface,
   Hausdorff both directions, as % bbox). Decides whether families can be mixed.
2. **Source pinning** — FPS on low-res; verify auto-preserved in low-res family;
   embed into high-res base + subdivide, verify preserved; measure source
   displacement (low-res source → high-res surface).
3. **Mesh quality** — per level: min triangle angle, <10° fraction, dihedral
   (smoothness), components, non-manifold edges.

## Open questions / risks
- ω=0.4 is high tension — validate it doesn't distort/overshoot the surface.
- If cross-family surface distance is large → use a single (low-res) family only;
  flexible counts then limited to 4× steps.
- Finest level for geodesic VTP (cost vs accuracy) — decide after seeing sizes.

## Status
- [x] cat0 validation (surface similarity + pinning + quality) — DONE
- [x] decide omega + source/embedding fix — DONE: **ω=0.4 + source-only pinning +
      high-res family + FPS sources on the high-res base verts (NO embed)**
- [ ] decide single-family vs mixed; finest level (high family = 27.9k..1.78M;
      need coarser? low family is slivered)
- [ ] implement build_butterfly_levels in mesh_levels_lib + wire process_shape
- [ ] geodesic transfer (subset within family / barycentric cross-family)
- [ ] cat0 end-to-end + tests
- [ ] recreate 90 (gated)

## cat0 validation findings (2026-06-14)
Script: `GenerateData/tosca_mesh/_validate_butterfly_levels.py` (parallel + CGAL
AABB-tree projection; `--mode validate` and `--mode pin_sweep`). Results JSON:
`_butterfly_cat0_validation_{w0,w04}.json`, `_butterfly_cat0_pin_sweep.json`.
bbox_diag = 223.64. Low base = mesh_low_res (3.4k), high base = mesh_high_res (27.9k).

1. **ω=0.4 (as written in the plan) breaks the design.** MBASS ω>0 is
   *approximating* → it MOVES every interior vertex, so the plan's
   "butterfly is interpolating → vertices auto-preserved / exact nesting"
   assumption is FALSE at ω=0.4. Sources drift up to 0.33% bbox; coarse verts
   sit up to 0.13% off the finer surface (no exact-subset transfer).
2. **ω=0 (classical interpolating) restores the design** — sources preserved
   byte-exact (0 drift), within-family deviation 0.000% (exact nesting →
   index-subset geodesic transfer). But ω=0 is ROUGHER (L2 area-weighted RMS
   mean-curv ×diag at finest: low 374 vs 170 @ω0.4; high 205 vs 177).
3. **Source-ONLY pinning is the resolution (user idea).** Holding just the 64
   source rows fixed after each butterfly step keeps `srcPin=0` at EVERY ω
   (0/0.2/0.4), while non-source verts smooth normally. Cost is tiny:
   pinning distortion (pinned-vs-unpinned surface Hausdorff) ≤0.028% bbox
   (high+embed) / ≤0.110% (low) at ω=0.4; non-source barycentric-transfer
   error ≤0.052% / ≤0.130%. Smoothness benefit of ω>0 retained.
4. **Surfaces agree / mixable** — cross-family symmetric Hausdorff ~0.26% bbox.
   All levels: 1 component, 0 non-manifold.
5. **Two quality problems (ω-independent):**
   - **low-res family is slivered** (min∠ 0.06–0.59°, <10° ~7–10%) — inherits
     the poor low-res base (9.75% <10° at level 0). The high family is clean.
   - **embedding creates slivers AT the sources** (high+embed min∠ 0.05–0.23°
     vs plain-high 1.4–2.4°) — `embed_points_in_mesh` 3-splits the source
     triangle, producing near-degenerate faces exactly where VTP seeds.
     **Fix:** FPS sources directly on the high-res base verts + pin (no embed),
     or a sliver-aware (snap-to-vertex/edge) embedding.

6. **CHOSEN CONFIG (validated full-depth, ω=0.4):** FPS sources directly on the
   high-res base verts + source-only pinning beats both embed and low-family on
   every axis — srcPin=0, min∠ 2.36° (no slivers), L2 177 (smoothest),
   distortion 0.013% bbox, non-source barycentric error ≤0.052%. (`high_embed`
   gave min∠ 0.23° slivers; `low` gave min∠ 0.59° + 7% <10°.)
   NOTE: low-res ⊄ high-res for cat0 (only 6/3400 verts coincide; max gap
   0.70% bbox) — so sources can't be taken from low and "found" in high; FPS
   directly on the high base is the fix. Result JSON
   `_butterfly_cat0_pin_fpshigh.json`.

7. **GEODESIC ω=0 vs ω=0.4 (VTP, 32 src, finest 446k, ref 1.78M;
   `_geodesic_omega_compare.py` / `_geodesic_omega_compare.json`):** geodesic
   accuracy does NOT separate them. Transfer error negligible for both
   (rel p95 0.003% ω0 / 0.004% ω0.4; abs p95 ~0.001% bbox). Both highly
   resolution-converged (source-source 446k→1.78M ~0.001%). Second-order only:
   ω=0 has +0.02–0.03% systematic geodesic inflation (rougher); ω=0.4 has worse
   cut-locus outliers (max 506%/9.5%bbox vs 163%/5.9%) since barycentric
   interpolates across the geodesic ridge. (VTP on 1.78M ≈ 99s/src.)

**DECISION (revised):** ω is GEODESIC-NEUTRAL → choose on engineering grounds:
- ω=0  → simplest pipeline (exact index-subset transfer, NO pinning, NO
  barycentric, fully nested) + better cut-locus; rougher mesh (geodesic cost
  ~0.02%, negligible).
- ω=0.4 + source-only pinning → smoother mesh (maybe better xyz features) at
  the cost of pinning + barycentric machinery (validated, negligible error).

## FINAL DESIGN (user, 2026-06-14) — implement
- **ω = 0.4**, source-only pinning (sources held byte-exact through butterfly).
- **Sources** = FPS on the **high-res** mesh (real high verts → no high slivers),
  but ACCEPT a candidate only if its projection onto the **low-res** mesh has
  barycentric coords all in **[0.3, 0.7]** (well inside a low triangle) so it can
  be embedded into low WITHOUT slivers. (FPS a larger pool → filter by the
  low-projection barycentric constraint → FPS-subselect num_sources for spread.)
- **Both families, shared sources:** high family from the high base (sources
  pinned); **embed the same sources into the low base** (3-split, sliver-safe by
  the [0.3,0.7] filter) → low family supplies COARSE levels, high family the
  FINE levels. Sources identical across both.
- **Low-res-only shapes:** low family only, **higher ω** (more smoothing for the
  coarse base), pin sources (FPS on low).
- **Geodesic:** VTP on the finest level; transfer down. Sources exact (pinned);
  non-source coarse verts via barycentric (≤0.05% err, validated negligible).
- **Steps:** implement in pipeline (mesh_levels_lib + create_mesh_levels +
  geodesic transfer) → tests → validate cat0 on BOTH low and high families.

Result JSONs: `_butterfly_cat0_validation_{w0,w04}.json`,
`_butterfly_cat0_pin_sweep.json`, `_butterfly_cat0_pin_fpshigh.json`,
`_geodesic_omega_compare.json`. Validation script:
`_validate_butterfly_levels.py`; geodesic compare: `_geodesic_omega_compare.py`.

## cat0 END-TO-END pipeline validation (2026-06-15) — implemented config
Config: `--builder butterfly --omega 0.4 --high_steps 3 --high_skip 2 --low_steps 1
--num_sources 64` (bary_lo=0.2 source filter). Script
`_cat0_pipeline_validate.py`; report `_cat0_pipeline_report.json`.
Build 60.5s; L0 = 1.78M (446k DROPPED via high_skip=2).

MESH (sources FPS-on-high, embedded sliver-safe into low, pinned both families):
| lvl | fam | verts | min∠ | <10° | dihedral | srcPin | surf→L0 max |
|----|-----|-------|------|------|----------|--------|-------------|
| 0 | high | 1,783,088 | 2.37 | 2.10% | 0.79 | 0 (exact) | 0.000% |
| 1 | high | 111,500 | 2.29 | 2.16% | 3.16 | 0 (exact) | 0.015% |
| 2 | high | 27,894 | 2.70 | 2.29% | 6.26 | 0 (exact) | 0.052% |
| 3 | low | 13,824 | 0.57 | 8.18% | 5.89 | 0.13 (gap) | 0.107% |
| 4 | low | 3,464 | 1.70 | 10.19% | 10.70 | 0.13 (gap) | 0.091% |
- High family CLEAN + sources byte-exact (srcPin=0). Low family slivery (poor low
  base; geodesic-safe) + sources at the low-surface projection (0.13 = 0.058% bbox
  off the high source — the inherent low⊄high gap). All levels 1 comp, 0 nonmanifold.
- **Surfaces agree:** every level ≤ 0.107% bbox from the L0 surface.

GEODESIC (16 sources, PARALLEL VTP on the 1.78M L0):
- **Parallel VTP works: 130s for 16 sources = 8.1s/src wall** (vs ~120s/src serial
  → ~16× speedup via multiprocessing over sources).
- self-dist=0, non-neg, 0% inf, dmax≈203 consistent at EVERY level.
- High levels pass cleanly (euclid-LB slack ≈0, ≤0.0004% bbox). Low levels show a
  tiny euclid-LB slack (L3 −0.0055%, L4 −0.0213% bbox) — the geodesic is transferred
  from the HIGH surface while euclidean is measured on the LOW vertex positions, so
  the ~0.1% cross-family surface gap shows as a ≤0.02% bbox slack. NOT a real error
  (negligible; my validator's −0.01 threshold is just stricter than the low gap).

**VERDICT:** butterfly pipeline works end-to-end — fast build, smooth clean high
family + sources byte-exact, geodesic correct + parallelizable. Residuals: low
family slivery (geodesic-safe) + ~0.1% cross-family gap (negligible).
