# Report: `--boost` — model-predicted geodesic-from-center PE — 2026-08-01

Status: **DONE**. Plan: [plan_boost_geo_center_2026-08-01.md](plan_boost_geo_center_2026-08-01.md).
Branch: `feat/sphere-iso` (uncommitted). Model under test:
`sphere_iso_mm_80_geo_ring4` (ring 4, trained on levels 1-12 = 435200..212 verts
with analytic great-circle labels and MMP `geodesic_center` PE).

## What was built

1. **`geodesic_propagation/parallel_propagation.py`** — new lockstep
   mini-propagation engine:
   - `LocalWavefront`: dict-based lazy-deletion heap, op-for-op mirror of
     `WavefrontPriorityQueue` at O(|patch|) memory (verified against it on 600
     random ops).
   - `LockstepMiniPropagator.boost_geo_center(batch_size, chunk_size)`: one
     mini FM propagation per vertex (center = source at 0, **no ring-1
     Euclidean seeding**, full `propagate_batch` semantics — pop_all_min,
     ring-1 expansion, reverse-map re-prediction, Euclidean/max-visited floor,
     `estimated_distance` pass-through — stop when all `ring_neighbors[c]`
     visited, wavefront unconfined). Mini-props run lockstep in chunks so all
     pending predictions across centers form large GPU batches. Lockstep is
     bit-identical to sequential (tested).
   - `resort_neighbors_by_geo` (stable re-sort + aligned extras),
     `bfs_ring_depths` (diagnostics).
2. **`run_eval_propagation.py --boost`** (+ `--boost_batch_size` 1024,
   `--boost_chunk` 8192, `--geo_threads` -1): computes the MMP table as usual
   (it feeds the boost-stage patches — "the first model computation"), runs the
   boost stage, swaps the table in (per-entry **MMP fallback** for non-finite
   values), re-sorts neighbors by the boosted values (cull follows the table
   automatically inside `create_train_example`), then runs the normal FM eval.
   Output dir gets a **`_boost` suffix**; saves `boosted_geo_center.npz`
   (CSR: indptr / neighbor_indices / boosted / mmp / from_model + stats);
   prints boost-vs-MMP stats, a per-ring sampled split, unit-sphere
   **analytic arccos** comparison, and a timing breakdown.
3. **`GaussianInputBuilder(geo_threads=...)`** + MMP wall-time log (the C++
   solver was already OpenMP-parallel across centers; the flag caps threads
   for SLURM CPU allocations).
4. **Shell passthrough**: `scripts/sphere_mesh/iso/eval/
   run_eval_propagation_mesh_{all,tmux}.sh --boost [--boost_batch_size N]`
   (log dir also gets `_boost`).
5. **Tests** `geodesic_propagation/tests/test_parallel_propagation.py`:
   12 fast tests PASS (queue mirror, lockstep==sequential equivalence, table
   completeness, inf→fallback marking, cross-center batch aggregation,
   resort/BFS helpers, CLI defaults = no-regression) + slow GPU CLI smoke
   PASS (sphere16 `level_15_v27`). Pre-existing `test_priority_queue.py`
   43/43 PASS.

## A/B results (sphere16, seed 42, 4 sources — identical in both arms)

Normal arm = pre-existing coarse-levels eval; boost arm = `--boost` defaults.
Training coarsest level ≈ 212-850 verts; levels 13-15 are strong extrapolation.

| level | verts | MAE normal | MAE boost | Δ main-FM | geo-PE vs analytic: MMP | boost | boost wins? | t_boost |
|---|---|---|---|---|---|---|---|---|
| 15 | 27 | 0.032446 | **0.025380** | **-21.8%** | 0.0733 | 0.2257 | no | 11s |
| 14 | 54 | 0.035702 | **0.026875** | **-24.7%** | 0.0314 | 0.0942 | no | 46s |
| 13 | 108 | **0.003622** | 0.006301 | +74.0% | 0.0114 | **0.0061** | yes | 123s |
| 12 | 212 | **0.000918** | 0.002770 | +201.8% | 0.0042 | **0.0011** | yes | 278s |
| 11 | 425 | **0.000774** | 0.002801 | +262.0% | 0.0015 | **0.00045** | yes | 590s |
| 10 | 850 | **0.000320** | 0.000838 | +161.5% | 0.00053 | **0.00018** | yes | 1182s |
| 9 | 1700 | **0.000153** | 0.000382 | +149.8% | 0.00019 | **0.00007** | yes | 2505s |
| 8 | 3400 | **0.000082** | 0.000262 | +221.1% | 0.000065 | **0.000039** | yes | 4974s |
| 7 | 6800 | **0.000048** | 0.000191 | +297.7% | **0.000023** | 0.000027 | ~tie | 9992s |

0 MMP fallbacks at every level (every mini-prop reached all its targets).

## Findings

1. **The core hypothesis is CONFIRMED at the geo-center level** for levels
   13-8: the model's predicted geodesic-from-center is **1.7-2.9× closer to
   the analytic great-circle GT than polyhedral MMP** (e.g. level 9:
   0.000074 vs 0.000185). The model, trained on analytic labels, out-predicts
   the mesh-polyhedral solver on the very quantity the PE encodes.
2. **But the truer PE HURTS the main-FM eval** (+74%..+298% MAE at levels
   13-7). The model consumes `geodesic_center` PE in the distribution it was
   *trained* with (MMP polyhedral values); swapping in model-predicted values
   at inference is a train/test input-distribution shift, and the FM pipeline
   loses more from that shift than it gains from PE accuracy. The boosted
   table also changes the sort/cull order, compounding the shift.
3. **Crossover at fine levels**: by level 7 MMP itself is at the analytic
   level (h² polyhedral convergence), so boost has nothing left to add even
   in table accuracy.
4. **Extrapolation curiosity** (levels 15/14, 27-54 verts): the boosted table
   is far WORSE vs analytic (bias -0.06..-0.15, the model compresses), yet
   main-FM MAE improves 22-25%. With so few vertices the ring-4 patch spans
   most of the sphere; self-consistent (same-model) PE apparently orders the
   wavefront better than exact values there. Interesting but not actionable.
5. **Cost**: boost ≈ 1.4-1.5 s/center at ring 4 on the gipdeep13 GPUs
   (~2.8 h at 6800 verts) — the mini-props re-predict on every visited event
   like real FM, so per-center prediction counts are high. `--boost_chunk`
   kept all centers of these levels in one lockstep chunk (maximal batches).

## Recommendation

Do NOT enable `--boost` for eval as-is. The natural follow-up that the result
motivates: **regenerate training patches with model-predicted (boosted)
`geodesic_center` PE — or fine-tune with it — so train and inference see the
same PE distribution**, then re-run this A/B; the table-level win (finding 1)
says the ceiling is real. A cheaper intermediate: use boost only for
`sort/cull` while keeping MMP PE values (a `--boost_scope`-style split, not
implemented).

## Incident log

The first fleet launch died mid-run ("error reading input file: Stale file
handle") because the worker script was EDITED while the fleet was executing
it (bash reads scripts incrementally). Levels 10/9/8/7 were relaunched with
`--skip_existing` and completed cleanly. Lesson recorded: never edit a shell
script a running fleet is executing.

## Artifacts

- Boost eval outputs: `geodesic_propagation/eval_propagation_debug/sphere/
  mesh_multilevel_iso/sphere_iso_mm_80_geo_ring4/Sphere/mesh_multilevel_iso/
  sphere16/level_<L>_v<V>_boost/` (`propagation_debug.{npz,csv}`,
  `boosted_geo_center.npz`, plots).
- Logs: `geodesic_propagation/eval_propagation_debug/
  _logs_sphere_iso_mm_80_geo_ring4_prop_boost/sphere16_level_*.log`.
- Docs updated: `geodesic_propagation/CLAUDE.md` (Boost section), root
  `CLAUDE.md` (Non-Obvious Design Decisions), `scripts/CLAUDE.md` (iso eval
  row).
