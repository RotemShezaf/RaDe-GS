# Report: sphere_iso — 3 extra coarse levels + 20 unseen eval spheres — 2026-07-30

Plan: [plan_sphere_iso_coarse_levels_eval_2026-07-30.md](plan_sphere_iso_coarse_levels_eval_2026-07-30.md).
Branch `feat/sphere-iso`. Model under test: `sphere_iso_mm_80_geo_ring4`
(ring-4, `geo_pe_scale: max_neighbors`, trained 2026-07-28).
Status: **DONE**. Geometry + validation + task-4 eval + task-5 eval (260/260,
0 failures) all complete; **extended 2026-07-31 with `level_16_v14`** on all 100
spheres (see the last two sections).

## What was produced

| Item | Result |
|---|---|
| 3 new coarse levels on `sphere0..79` | `level_13_v108`, `level_14_v54`, `level_15_v27` — 240 levels, **all attempt-0**, EVERY vertex a source (108/54/27) |
| 20 new eval-only spheres `sphere80..99` (seeds 80–99) | 15 levels each (435200…850, 425, 212, **108, 54, 27**) = 300 levels, **all attempt-0**, 0 retries, 9.7 GiB |
| Validation | 240/240 + 300/300 levels **PASS** (hard iso gates + analytic-geodesic battery) |
| Task-4 eval | 5 trained spheres × the 3 new levels: 15/15 jobs, 0 failures, 78 s |
| Task-5 eval | `sphere80..99` × levels 15→3, level-major, in flight |

Disk: new spheres 9.7 GiB; the 240 new coarse levels on the existing spheres
7.2 MiB (they are tiny by construction).

## Geometry quality (hard gates: edge-CV < 0.10, min face angle ≥ 25°)

| set | levels | edge-CV max / mean | min-angle min / mean | triangle viol. max | unit-norm max |
|---|---|---|---|---|---|
| `sphere0..79` levels 13–15 | 240 | **0.0948** / 0.0727 | **38.55°** / 45.79 | 2.09e-07 | 3.3e-16 |
| `sphere80..99` levels 1–15 | 300 | **0.0869** / 0.0732 | **33.87°** / 40.00 | 2.38e-07 | 3.3e-16 |

Triangle-inequality and Euclidean-lower-bound "violations" are at float32
storage rounding (`F32_EPS*4` tolerance); Euclid-LB max violation was exactly 0.
Every level: exact vertex count, Euler 2, watertight, winding-consistent, single
component, sources == all vertices at levels 13–15, `source_positions == V[idx]`.

Pre-flight (before committing compute) confirmed the gates hold at 108/54/27
across 5 seeds: CV 0.066–0.085, min angle 42–52°, attempt 0 every time.

## Task 4 — extrapolation BELOW the trained resolution range

5 spheres from the training set, full FM propagation, `seed_mode none`,
4 sources, ring 4 (15/15 jobs, 0 failures, **78 s** on 4 GPUs):

| sphere | L13 (108 v) | L14 (54 v) | L15 (27 v) |
|---|---|---|---|
| 4  | 0.00272 | 0.02049 | 0.02710 |
| 16 | 0.00362 | 0.03570 | 0.03245 |
| 37 | 0.00275 | 0.03088 | 0.04447 |
| 39 | 0.00285 | 0.01441 | 0.04611 |
| 42 | 0.00237 | 0.02476 | 0.03205 |
| **mean** | **0.00286** | **0.02525** | **0.03644** |

Trained-level reference on the same spheres: L12 (212 v) ≈ 9.2e-4,
L8 (3400 v) ≈ 8.2e-5, L3 (108800 v) ≈ 1.1e-5.

Reading: MAE rises ~3× from L12→L13 and a further ~10× by L14/L15. Two effects
compound below ~200 vertices: (a) the mesh edge length becomes a large fraction
of the sphere's radius, so a single FM step covers a big arc, and (b) a ring-4
BFS neighborhood spans a large fraction of the ENTIRE mesh (at 27 vertices it is
the whole mesh), a regime never present in training, where the model's geo-cap
keeps only the 57 geodesically-closest neighbors. Importantly the pipeline
degrades gracefully: no crashes, no unreachable vertices, and the saved→model
cap path handles ring sizes above the saved cap (23/45/73) without error.

## Task 5 — 20 unseen spheres (RUNNING)

260 jobs = `sphere80..99` × levels 15,14,13,12,11,10,9,8,7,6,5,4,3, dispatched
**level-major coarsest-first** (`--level_major`) so each level completes across
all 20 spheres before the next, expensive one starts.

RESULTS: **260/260 completed, 0 failures, 31 417 s (8 h 44 m)** on gipdeep9
4 GPU / 40 CPU — matching the 8–9 h estimate. MAE over the 20 unseen spheres
(ring-4 model, full propagation, `seed_mode none`, 4 sources):

| level | verts | mean MAE | std | min | max | mean RMSE |
|---|---|---|---|---|---|---|
| 3  | 108800 | 8.25e-06 | 7.0e-07 | 7.14e-06 | 9.27e-06 | 1.06e-05 |
| 4  | 54400  | 1.08e-05 | 1.1e-06 | 9.06e-06 | 1.27e-05 | 1.40e-05 |
| 5  | 27200  | 1.52e-05 | 1.2e-06 | 1.30e-05 | 1.82e-05 | 1.99e-05 |
| 6  | 13600  | 2.34e-05 | 2.0e-06 | 2.08e-05 | 2.84e-05 | 3.11e-05 |
| 7  | 6800   | 4.09e-05 | 4.8e-06 | 3.44e-05 | 5.50e-05 | 5.41e-05 |
| 8  | 3400   | 7.78e-05 | 9.9e-06 | 6.48e-05 | 1.12e-04 | 1.03e-04 |
| 9  | 1700   | 1.56e-04 | 2.8e-05 | 1.23e-04 | 2.23e-04 | 2.08e-04 |
| 10 | 850    | 3.10e-04 | 4.6e-05 | 2.60e-04 | 4.46e-04 | 4.20e-04 |
| 11 | 425    | 6.38e-04 | 6.7e-05 | 5.48e-04 | 8.15e-04 | 8.83e-04 |
| 12 | 212    | 1.12e-03 | 1.5e-04 | 8.81e-04 | 1.45e-03 | 1.50e-03 |
| 13 | 108    | 2.87e-03 | 4.8e-04 | 2.03e-03 | 3.97e-03 | 4.69e-03 |
| 14 | 54     | 2.77e-02 | 2.2e-02 | 7.62e-03 | 9.19e-02 | 5.19e-02 |
| 15 | 27     | 4.50e-02 | 1.6e-02 | 2.79e-02 | 8.70e-02 | 6.77e-02 |

**Unseen shapes generalize with no penalty.** Within the trained resolution
range (levels 3–12) MAE tracks mesh resolution cleanly, roughly ×1.5–2 per
halving of the vertex count, and the level-12 mean (1.12e-03) sits at the same
order as the 5 training spheres' L12 reference (≈9.2e-04) — i.e. the ~20 %
difference is level/shape noise, not a train-vs-unseen gap. The break is at
**resolution, not shape novelty**: the jump is L13→L14 (×9.6), exactly where
the mesh drops below ~100 vertices and a ring-4 neighborhood starts spanning
the whole surface. Spread also explodes there (std/mean 0.17 at L13 → 0.78 at
L14), because at those counts the outcome depends on where the 4 FPS sources
happen to land.

## Extension 2026-07-31 — `level_16_v14` (14 vertices, all 100 spheres)

Added one more coarse level, 14 vertices, on `sphere0..99` (plan Phase 7).

| Item | Result |
|---|---|
| Geometry | 100/100 shapes, **all attempt-0**, ≤0.12 s each, 2.0 MiB total |
| Validation | 20/20 (`sphere80..99`) + 80/80 (`sphere0..79`) levels **PASS** |
| Eval (`sphere80..99`) | 15 jobs gipdeep9 3 GPU/40 CPU (97 s) + 5 jobs gipdeep13 1 GPU/20 CPU (88 s) = **20/20, 0 failures**, 0 unvisited, 0 non-finite |
| MAE (20 unseen spheres) | mean **5.70e-02**, std 2.1e-02, min 3.71e-02, max 9.55e-02, mean RMSE 7.24e-02 |

**Every sphere's level_16 is the same mesh up to a rotation.** At 14 points the
force relaxation reaches the *global* optimum from any random init: all seeds
give V=14, F=24, edge-CV **0.0679**, min angle **50.44°**, valence 12×5 + 2×6
(a hexagonal antiprism plus two poles), with a bit-identical sorted pairwise
great-circle-distance signature. So level_16 measures the coarse-mesh limit of
the pipeline; it adds no shape diversity, and per-shape MAE variation comes
only from which 4 of the 14 vertices FPS picks as sources — the results cluster
into ~0.038–0.045 (13 spheres), ~0.075 (4) and ~0.091–0.096 (3).

Degradation stays graceful and is now clearly saturating: L14 2.77e-02 →
L15 4.50e-02 → L16 5.70e-02 (only ×1.27 for a further halving), against a
sphere whose mean GT geodesic is ≈π/2 ≈ 1.57 — i.e. ~3.6 % relative error at
14 vertices. No crashes, no unreachable vertices, no non-finite predictions;
the saved→model cap path (23/45/73 → 16/34/57) again handles a ring-4
neighborhood that IS the entire mesh.

## Code changes (all strictly additive; defaults byte-identical)

| File | Change |
|---|---|
| `GenerateData/sphere_mesh/sphere_mesh_lib.py` | `ISO_EXT_TARGETS = (108,54,27)`, `ISO_TARGETS_EXT`; `build_shape` now CARRIES FORWARD the previous manifest's per-level gate report for levels it skips (extending a ladder no longer erases levels 1–12's metrics) |
| `GenerateData/sphere_mesh/create_sphere_levels.py` | `--ext_coarse` (append the 3 coarse targets to the default ladder) |
| `scripts/sphere_mesh/validate_sphere.py` | `--levels` filter; level-scoped report name `validate_sphere_levels_<a_b_c>.json`; completeness judged over the requested levels |
| `scripts/sphere_mesh/aggregate_sphere_report.py` | `--report_name`, `--out`, `--shapes_range` |
| `scripts/sphere_mesh/iso/generate_iso_tmux.sh` | `--shapes`/`--shapes_file`/`--shape_start`, `--ext_coarse`, `--exclude_nodes` |
| `scripts/sphere_mesh/validate_spheres_tmux.sh` | `--root` (it previously always validated the **uv** track), `--levels`, shape selection, `--nodes`/`--exclude_nodes` |
| `scripts/sphere_mesh/iso/eval/run_eval_propagation_mesh_{all,tmux}.sh` | `--level_major` job ordering |
| `sphere_mesh_lib.py` (2026-07-31) | `ISO_EXT14_TARGETS = ISO_EXT_TARGETS + (14,)`, `ISO_TARGETS_EXT14` |
| `create_sphere_levels.py` + `iso/generate_iso_tmux.sh` (2026-07-31) | `--ext_coarse14` (append 108/54/27/**14** → level_13..16); `--ext_coarse` unchanged |

Tests: full sphere pytest suite **30 passed**. A scratch smoke run verified the
extend path (levels skipped WITH metrics preserved, 3 new levels built, all
vertices as sources, level-scoped validator PASS) before touching real data.
All 80 pre-existing manifests were backed up to `manifest_sphere.pre_ext.json`.

## Operational notes / gotchas found

- **`srun_parallel.sh` pins each job to a fixed node at dispatch time.** With
  `--nodes "gipdeep6 gipdeep12 gipdeep13"`, ~11 jobs queued behind gipdeep6
  (4 free CPUs, needed 8) while gipdeep9 had 90 free. Re-dispatching onto
  gipdeep9/13 cleared the backlog in ~1 min. Check `snode` free-CPU counts
  against `--cpus` before choosing `--nodes`.
- **Killing the dispatcher tmux session kills its in-flight `srun` clients.**
  Doing so terminated 5 mid-build shapes (86/92/96/97/99). No corrupt output
  resulted (`gt_geodesic.npz` is written last, and every on-disk level verified
  clean: dvert shape == V, finite, dirname count consistent), but their partial
  finest levels were deleted and rebuilt so manifests stayed uniform. To stop
  only the queue, `scancel` the PENDING job ids and leave the session alive.
- **`_ALL_DONE` markers are shared per logdir** and survive previous runs: a
  stale `_val_logs/_ALL_DONE` from 2026-07-26 made a completion wait fire early.
  Key completion checks off the actual per-shape artifacts.
- **Level indices are positional** (`enumerate(targets, start=1)`): extending a
  ladder is safe ONLY if the new targets are appended at the END of the sorted
  (descending) target list and `--skip_existing` is used.
- `spheres_all.txt` (the training/patch selector) was NOT touched, so the 20 new
  spheres cannot leak into `sphere_iso_mm_80` patch generation.
