# Report — cascade_ladder_rf vs subset_cascade (mesh-vertex levels), 2026-06-27

**Plan:** [plan_cascade_ladder_rf_2026-06-27.md](plan_cascade_ladder_rf_2026-06-27.md) ·
**New dataset:** `TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf/` (86 shapes, 7 levels
each, david3 excluded) · **Baseline:** `TrainData/TOSCA/mesh_multilevel_subset_cascade/`
(86 shapes, 6 levels, global `ratio_floor=5`).
Both validated INDEPENDENTLY by `validate_decimate_l0.py` (reads saved files; CGAL tree per
shape). Per-shape JSON in `<dir>/<shape>/validate_decl0.json`.

## Headline (dataset-wide, the metrics asked for)

| metric | **NEW** cascade_ladder_rf | BASELINE subset_cascade | verdict |
|---|---|---|---|
| **Hausdorff** max (% bbox-diag) | **1.129** | 1.301 | ✅ better |
| **Hausdorff** mean (% bbox-diag) | **0.263** | 0.338 | ✅ better (−22%) |
| **non-manifold edges** (total) | **0** | 0 | ✅ equal (perfect) |
| **new holes** (boundary loops, total) | **158** | 177 | ✅ better |
| **bridges** (shortcut edges sc>20, total) | **0** | 0 | ✅ equal (perfect) |
| **slivers** <10° max (%) | **7.94** | 9.47 | ✅ better |
| **slivers** <10° mean (%) | **0.19** | 0.34 | ✅ better (−44%) |
| min angle (°, single worst tri) | 0.010 | 0.021 | ~ (1 sliver tri) |
| on-L0 max (% diag) | 0 | 0 | ✅ exact |
| source error max | 0 | 0 | ✅ exact |
| geo bary-transfer err max | 0 | 0 | ✅ exact |
| new boundary frac max (%) | 14.65 (4 horse) | n/a | see below |

**Every quality metric you named improved or stayed perfect.** The ladder (gentler cascade
steps) lowered Hausdorff + slivers; the per-level `ratio_floor` ∈ [8,20] + 4 % boundary budget
removed the baseline's `floor=5` over-deletion. **0 bridges (shortcuts) and 0 non-manifold
edges in both** — the topology fix holds; on-L0 / sources / bary-transfer are machine-exact.

## Pass rate (independent validator)

| | **NEW** | BASELINE |
|---|---|---|
| **all_ok shapes** | **75 / 86** | 60 / 86 |
| fail: inherited L0 VTP symmetry | 5 (centaur0/4/5, horse0/7) | 5 (same) |
| fail: tiny triangle-ineq only (numerical) | 2 (dog7, michael0) | (folded into below) |
| fail: new_holes hard-fail (`floor=5` over-delete) | **0** | **25** |
| fail: new boundary > 4 % | 4 (horse9/12/13/16) | n/a (metric not computed) |

The new scheme **converts the baseline's 25 over-deletion hole-failures into 0** while keeping
slivers/Hausdorff better; the only NEW-specific failures are the 4 horse shapes below.

## The 11 NEW failures, classified

**(a) Inherited L0 VTP source-asymmetry — NOT a rebuild defect (7 shapes).**
`centaur0/4/5, horse0/7` (`symm` 0.013–0.124), `dog7, michael0` (1–2 triangle-ineq out of
200k samples, ~1e-5). This asymmetry lives in the L0 `gt_geodesic.npz` itself (VTP source rows
not perfectly symmetric); the rebuild transfers it faithfully — **no builder can fix it**, and
**the baseline fails the SAME 5 symmetry shapes.** Geometry (Hausdorff/slivers/holes/bridges)
is clean on all 7.

**(b) Decimation-torn small holes on the 3.48M sliver-heavy family — the real new flag (4).**
`horse9 (14.6 %), horse12/13/16 (10.9 %)` — fail ONLY at L6/L7 (the 6.8k/3.4k coarsest levels),
`sc>20=0, folds=0, src=0, geodesic VALID`. Root cause (diagnosed): their L0 (3,479,554 verts,
min-angle 0.06°, same pathological class as the **already-dropped david3**) has thin features
that `decimate_subset_qem` tears into 2–3 small holes (~370–500 boundary verts) during the
first ladder step; the SAME absolute holes are 0.17 % at L1 but 10–15 % at the 3.4k L7. NOT the
cleanup (`deleted=0, filled=0`). horse8 (same L0 size) is clean → pose-specific. **The geodesic
GT is correct**; this is a coarse-level mesh-topology blemish.

## Resolution (2026-06-27): the 4 horse shapes DROPPED

Tried to fix horse9/12/13/16 by **adding vertices to fill the torn holes** — three methods,
all fail (each closes the loop but introduces worse defects than the clean open boundary):

| fill method | holes closed | side effects |
|---|---|---|
| interior-L0 verts + Delaunay (`fill_torn_holes`) | partial (L7 8%) | folds 24–102, **non-manifold 8–24**, +24% verts (over-refine) |
| loop-only planar Delaunay | no (loops 2→28) | folds 104, nm 44 |
| `trimesh.repair.fill_holes` | yes (loops→0) | **folds 380**, nm 6 |

The torn loops are ~120-vert non-convex polygons in a min-angle-0.06° patch (same pathological
class as the dropped david3). The open-hole mesh is the cleanest (0 folds/0 nm/0 bridges,
geodesic valid). Since filling is a dead-end, **horse9/12/13/16 were DROPPED** to
`_dropped/` (like david3). `fill_new_boundary` defaults OFF; the code + a "dead-end" note are
kept for a future constrained-Delaunay (CDT) experiment.

## FINAL dataset — 82 shapes, 7 levels (574 levels), tighter-bound stats

| metric | value |
|---|---|
| **Bridges** sc>20 (ship) | **0** |
| **Bridges** sc>8 (TIGHT) | 18 across 16 shapes — **investigated all 18 with the TRUE L0 geodesic (Dijkstra): 18/18 near-contact, 0 shortcuts.** Endpoints are 0.08–1.52% bbox apart on the surface; the ratio is high only because the chord is even tinier (0.006–0.163% bbox) — short edges in high-curvature spots. A real shortcut would be L0geo>10%; none are. Model sees them as ring-1 neighbors and predicts ~the correct tiny distance ⇒ ~0 error. They survive because they sit below the per-level floor (mostly floor=20), which by design keeps genuine near-contact edges. |
| **Holes** — max new-boundary | **0.47 %** (mean 0.009 %), **0 shapes >4 %** |
| **Non-manifold edges** | **0** |
| **Slivers** <10° | max **0.71 %** (shark0), mean 0.124 % |
| Hausdorff | max 1.129 %, mean 0.262 % |
| Pass (independent validator) | **75 / 82** — the 7 fails are all inherited L0-VTP geodesic asymmetry (centaur0/4/5, dog7, horse0/7, michael0), NOT mesh defects (baseline fails the same), unfixable by any builder |

## Configs updated (2026-06-27)
`DataSets/configs/tosca/subdivide_mesh/mesh_multilevel/`: `mesh_root` → new dir (12 yamls);
per-animal `gaussian_sources/*.txt` + `all.txt` regenerated to **level_1..7** for the 82
shapes (david3 + horse9/12/13/16 excluded); combined-config david/horse weights →
1/7 (0.142857) and 1/9 (0.111111). Patch-regen + retrain remain a separate follow-up.

## Files
- New aggregate: `plans/report_cascade_ladder_rf_2026-06-27.md`
- Baseline aggregate: `plans/report_decl0_baseline_subset_cascade.md`
- Per-shape: `<dataset>/<shape>/{manifest_decl0.json, validate_decl0.json}`
</content>
</invoke>
