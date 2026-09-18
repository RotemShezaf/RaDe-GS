# Plan: `--boost` — model-predicted geodesic-from-center PE (lockstep mini-propagations) — 2026-08-01

Status: **DONE** (2026-08-01). Branch: `feat/sphere-iso`.
Final report: [report_boost_geo_center_2026-08-01.md](report_boost_geo_center_2026-08-01.md).
Related: [plan_sphere_iso_track_2026-07-25.md](plan_sphere_iso_track_2026-07-25.md),
[plan_sphere_iso_coarse_levels_eval_2026-07-30.md](plan_sphere_iso_coarse_levels_eval_2026-07-30.md),
[plan_local_geodesic_neighbors_2026-06-30.md](plan_local_geodesic_neighbors_2026-06-30.md).

## Goal / Hypothesis

At mesh-track inference, the `geodesic_center` table (sort + cull + PE) is
computed by **polyhedral MMP** on the (noisy) triangulation. The model, however,
was **trained on analytic great-circle GT** (sphere track), so its *predictions*
of geodesic-from-center may be closer to the TRUE surface geodesic than the
mesh-polyhedral MMP values. **Hypothesis: replacing the MMP geo-center table
with model-predicted values ("boost") improves main-FM eval accuracy.**

`--boost` two-stage flow in `geodesic_propagation/run_eval_propagation.py`:

1. Compute the MMP `geo_center` table as today (parallel C++, all cores) —
   still required, because the boost-stage model calls themselves consume the
   MMP-based PE/sort/cull ("the first model computation").
2. **Boost stage**: for EVERY vertex `c`, run a **mini FM propagation** with
   `c` as the sole source, using the model + MMP-based patches, **stopping when
   all of `ring_neighbors[c]` are visited**. Mini-props run **lockstep in
   chunks** so model forwards form large GPU batches.
3. Replace `ib.geo_center` with the predicted table (MMP fallback for misses),
   **re-sort** `ib.ring_neighbors[c]` ascending by the boosted values
   (mirroring `compute_mesh_geodesic_neighbors` sort). Cull follows
   automatically (cull-by-closest-geo reads the swapped table inside
   `create_train_example`).
4. Build the propagator on the re-sorted neighbors and run the main FM eval
   unchanged.

## Decisions (user Q&A, 24 questions, 2026-07-31/2026-08-01)

- **D1 Motivation**: accuracy — model-predicted PE may beat polyhedral-MMP PE
  (model trained on analytic GT). NOT solver independence, NOT speed.
- **D2 Replace scope**: ALL THREE geo_center uses — sort, cull, PE.
- **D3 Mechanism**: per-center **mini FM propagation** ("predict the GT from
  the center to all of its neighbors"); MMP stays as the PE source for the
  boost-stage model calls.
- **D4 Track scope**: generic for any `input_type: mesh` +
  `use_geodesic_neighbors: true` dataset; validated on sphere_iso only.
- **D5 New engine**: create a NEW parallelized propagation component (test +
  document it), reusing existing code (build_input, model_handler, floor
  rules) as much as possible.
- **D6 Ring-1 / seeding**: ring-1 Euclidean seeding is **NOT active** in
  mini-props. Only the center starts visited (d=0); ring-1 targets are
  model-predicted with the center as sole context.
- **D7 Domain**: no hard confinement — the mini-prop simply **stops when all
  ring-R neighbors of the center are visited** (wavefront may step outside).
- **D8 Fallback**: any neighbor without a finite mini-prop value falls back to
  its **MMP value** (table always complete, never worse than today).
- **D9 Scheduling**: **chunked lockstep** — `--boost_chunk` (default 8192)
  centers in flight; each round gathers all pending predictions across active
  centers into shared GPU batches.
- **D10 FM fidelity**: FULL propagate_batch semantics per center — pop_all_min,
  ring-1 wavefront expansion, reverse-map re-prediction, Euclidean +
  max-visited monotonic floor, `estimated_distance` = current wavefront
  estimate.
- **D11 MMP parallelism**: already OpenMP-parallel in C++; just expose
  `--geo_threads` (default -1 = all cores) and log MMP wall time.
- **D12 Batch size**: new `--boost_batch_size` (default 1024), independent of
  the main FM `--batch_size`.
- **D13 CLI**: `--boost` store_true + `--boost_batch_size`, `--boost_chunk`,
  `--geo_threads`.
- **D14 Output**: `_boost` suffix appended to the eval output dir (like
  `_fps_*`) — A/B never clobbers.
- **D15 Diagnostics** (all): boost-vs-MMP per-ring stats, analytic check when
  the mesh is a unit sphere (auto-detect ‖v‖≈1), save boosted table npz
  (`boosted_geo_center.npz`), timing breakdown (MMP / boost / main FM).
- **D16 Caching**: none — recompute per run.
- **D17 Tests** (all): lockstep==sequential equivalence, boost-table unit
  tests (completeness / fallback counting / re-sort+re-cull), CLI smoke on the
  coarsest sphere level (slow/GPU marker), no-regression of the default path.
- **D18 A/B scenes**: SEVERAL levels of sphere16 (coarse → mid), via srun on a
  free gipdeep GPU node. Report-only acceptance — no hard accuracy gate.
- **D19 Shell**: add `--boost` passthrough to
  `scripts/sphere_mesh/iso/eval/run_eval_propagation_mesh_all.sh` + `_tmux.sh`.
- **D20 Docs**: update `geodesic_propagation/CLAUDE.md`, root `CLAUDE.md`,
  `scripts/CLAUDE.md`; final report `plans/report_boost_geo_center_2026-08-01.md`.
- **D21 Git**: stay on `feat/sphere-iso`; no commits unless asked.

## Design notes (implementation)

- **New module** `geodesic_propagation/parallel_propagation.py`:
  - `LocalWavefront` — dict-based lazy-deletion min-heap with
    `add_or_update(allow_increase=True)` semantics mirroring
    `WavefrontPriorityQueue` but O(|patch|) memory (the existing queue
    allocates N-sized arrays per instance — too heavy for 8192 concurrent
    mini-props).
  - `MiniPropagation` — per-center state: visited dict {vertex → dist},
    local wavefront, `max_visited_dist`, stop-set = `set(ring_neighbors[c])`.
  - `LockstepMiniPropagator.boost_geo_center(...)` — chunked lockstep driver:
    - Round 0 (per chunk): every center marks itself visited(0), puts its
      ring-1 (of the center) on the wavefront at `inf`, requests predictions.
    - Round k: each active center `pop_all_min` → visited → expand ring-1 →
      collect affected via the SHARED `reverse_ring_neighbors` map
      (membership is order-independent ⇒ built once from the MMP-sorted
      neighbors, unchanged by the later re-sort) → request (re)predictions.
    - All requests across active centers are built with
      `ib.build_input(..., visited_set=..., estimated_distance=wf_est)` using
      a **shared (N,) scratch distance array**: write the center's visited
      dict in, build its patches, revert (visited sets are ≤ ~150 entries).
    - Model forwards in chunks of `boost_batch_size`; results denormalized,
      floored (`max(euclid_to_center, max_visited_dist)`), pushed back into
      each center's queue.
    - A center finishes when its stop-set ⊆ visited (or wavefront empty /
      per-center iteration cap → remaining targets = MMP fallback, counted).
- **Equivalence guarantee**: mini-props share NO state except read-only
  structures, so lockstep == sequential exactly; the pytest asserts it.
- **Table swap** (in `run_eval_propagation.py`): after boost,
  `ib.geo_center[c] = boosted`, `ib.ring_neighbors[c]` re-sorted ascending by
  boosted values (self excluded, stable for ties); the propagator is
  constructed AFTER the swap. `build_input` re-aligns per call, so PE + cull
  pick up the new table with no further changes.
- **Boosted values for ring-1** are model predictions (D6) — near-center
  under-prediction is part of the experiment.
- Estimated cost: ~2-4 model calls per (center, neighbor) pair ⇒ ~O(4·N·|ring|)
  patch forwards; comparable to the main FM propagation itself. Fine for the
  A/B levels; finest levels will be slow (acceptable, research).

## Phases

- [x] **P1** `--geo_threads` plumbing (input_builder `geo_threads` param +
  CLI) + MMP wall-time logging.
- [x] **P2** `parallel_propagation.py` — lockstep engine (documented).
- [x] **P3** `--boost` wiring in `run_eval_propagation.py`: stage-2 run, table
  swap + re-sort, `_boost` output suffix, diagnostics (boost-vs-MMP, analytic
  sphere check, fallback counts), `boosted_geo_center.npz`, timing summary.
- [x] **P4** pytest: `tests/test_parallel_propagation.py` — 12 fast tests PASS
  (LocalWavefront mirrors WavefrontPriorityQueue op-for-op on 600 random ops;
  lockstep==sequential; completeness; inf-fallback; batch aggregation;
  resort/bfs helpers; CLI defaults) + slow CLI smoke PASS on gipdeep13
  (sphere16 level_15_v27, `_boost` dir + boosted_geo_center.npz verified).
  Pre-existing test_priority_queue.py 43/43 PASS (no regression).
- [x] **P5a** Unit tests + GPU smoke (above).
- [x] **P5b** A/B boost-vs-normal, sphere16 levels 15..7 (srun gipdeep13,
  4 GPUs, level-major) — 9/9 complete (levels 10/9/8/7 relaunched after the
  mid-run script-edit incident; see Results).
- [x] **P6** Shell passthrough (`run_eval_propagation_mesh_all.sh` /
  `_tmux.sh` `--boost`, `--boost_batch_size`; log dir gets `_boost` suffix).
- [x] **P7a** Docs (geodesic_propagation/CLAUDE.md, root CLAUDE.md,
  scripts/CLAUDE.md).
- [x] **P7b** Final report `plans/report_boost_geo_center_2026-08-01.md`.

## Results

A/B on sphere16 (model `sphere_iso_mm_80_geo_ring4`, seed 42, 4 sources —
identical source rows in both arms). Normal arm = pre-existing coarse-levels
eval results; boost arm = `--boost` (defaults 1024/8192). Training levels are
435200..850 verts, so levels 11-15 are extrapolation.

| level | verts | MAE normal | MAE boost | Δ | geo-PE vs analytic: MMP | boost | boost bias | t_boost |
|---|---|---|---|---|---|---|---|---|
| 15 | 27 | 0.032446 | 0.025380 | **-21.8%** | 0.0733 | 0.2257 | -0.152 | 11s |
| 14 | 54 | 0.035702 | 0.026875 | **-24.7%** | 0.0314 | 0.0942 | -0.063 | 46s |
| 13 | 108 | 0.003622 | 0.006301 | +74.0% | 0.0114 | **0.0061** | +0.005 | 123s |
| 12 | 212 | 0.000918 | 0.002770 | +201.8% | 0.0042 | **0.0011** | +0.003 | 278s |
| 11 | 425 | 0.000774 | 0.002801 | +262.0% | 0.0015 | **0.00045** | +0.001 | 590s |
| 10 | 850 | 0.000320 | 0.000838 | +161.5% | 0.00053 | **0.00018** | +0.0004 | 1182s |
| 9 | 1700 | 0.000153 | 0.000382 | +149.8% | 0.00019 | **0.00007** | +0.0001 | 2505s |
| 8 | 3400 | 0.000082 | 0.000262 | +221.1% | 0.000065 | **0.000039** | +0.0001 | 4974s |
| 7 | 6800 | 0.000048 | 0.000191 | +297.7% | **0.000023** | 0.000027 | +0.0000 | 9992s |

Findings (full analysis in the report):
- **Hypothesis CONFIRMED at the geo-center level for levels 13-8**: the
  model-predicted table beats polyhedral MMP against the ANALYTIC arccos GT by
  ~1.7-3.9x (e.g. level 11: 0.00045 vs 0.0015; level 9: 0.00007 vs 0.00019).
  At level 7 MMP catches up (h² convergence) — ~tie.
- **But main-FM accuracy got WORSE at those levels** (+74%..+262%): the model
  was trained with MMP-flavoured `geodesic_center` PE, so feeding it a
  *different* (even if truer) PE distribution at inference shifts its inputs
  off-distribution. A retrain with boosted PE would be the consistent test.
- At the extreme-extrapolation levels 14-15 the boosted table is far WORSE vs
  analytic (model under-predicts, bias -0.06..-0.15), yet main-FM MAE
  IMPROVES ~22-25% — with 27-54 vertices the ring-R patch covers most of the
  sphere and the analytic-trained model's compressed PE evidently orders the
  wavefront better than exact polyhedral values there. Treat as a curiosity,
  not signal.
- 0 MMP fallbacks at every completed level; lockstep==sequential and CLI
  smoke verified separately (P4/P5a).

Incident (2026-08-01): the first fleet launch died mid-run with an NFS
"stale file handle" reading the worker script — caused by editing
`run_eval_propagation_mesh_all.sh` (header docs + `_boost` log dir) WHILE the
fleet was executing it (bash reads scripts incrementally). Levels 10/9/8/7
were killed and relaunched with `--skip_existing`. Lesson: never edit a shell
script that a running fleet is executing.
