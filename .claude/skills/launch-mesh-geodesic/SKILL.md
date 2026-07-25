---
name: launch-mesh-geodesic
description: |
  Launch geodesic GT computation (VTP on L0 + barycentric transfer + EXACT pinned
  sources) in parallel via srun for every shape in a TOSCA mesh-vertex dataset, with
  a guaranteed pinned-source selection, then validate. Parameterized and resumable.

  TRIGGER whenever the user says any of: "launch geodesic", "launch mesh geodesic",
  "compute mesh geodesic", "run geodesic GT", "calculate geodesic for the mesh
  dataset", "geodesic for all shapes", "compute geodesic for tosca mesh", or asks to
  (re)launch the geodesic stage of the TOSCA mesh-vertex track
  (TrainData/TOSCA/mesh_multilevel/<shape>/).

  Scope: ASK start-new vs add-sources + how many sources -> dispatch one srun/shape
  (round-robin nodes, in a detached tmux session) -> monitor -> validate pinned
  sources + run the validate-geodesic skill. NOT for the Gaussian/polynomial geodesic
  tracks (those embed Gaussians; use their own scripts).
created: 2026-06-16
source_plan: plans/plan_tosca_mesh_no_wrap_87_2026-06-16.md
---

# launch-mesh-geodesic skill

Launch + validate the geodesic GT stage for the **TOSCA mesh-vertex** track. Reuses
`GenerateData.tosca_mesh.compute_mesh_geodesic` (the existing compute functionality)
via a parameterized launcher, and enforces that every chosen source is an **exact
pinned source** (the FPS pool in `sources.npz`, pinned per level in `source_map.npz`).

## 0. Preconditions
- Meshes built + validated: each `TrainData/TOSCA/mesh_multilevel/<shape>/` has
  `level_*/{mesh.ply,source_map.npz}`, `sources.npz`, `manifest.json`.
- Env `geo_splat`. Heavy VTP → always SLURM (`srun`). Run the launcher inside tmux.

## 1. ASK the user (always, before launching)
Use AskUserQuestion (clickable). Collect:
1. **Mode** — *start new* (`--mode new`: delete existing `gt_geodesic.npz` +
   `geodesic_validation.json` first, then FPS-subselect fresh) vs *add sources*
   (`--mode resume`: keep existing GT, compute the next not-yet-done pinned sources
   and merge).
2. **How many sources** this run (`--current_sources`, default 32; the pool
   `--num_sources` default 64). With current<pool it takes 2+ passes to cover the pool
   (resume mode for the rest).
3. **Dataset / shapes_file** (default the active list
   `DataSets/configs/tosca/subdivide_mesh/dataset_90/gaussian_sources/tosca_mesh87_clean_shapes.txt`),
   **nodes** (default `gipdeep7-14`), **cpus** (default 8), **time** (default 12:00:00).

## 2. Launch (detached tmux so it survives the chat)
```bash
tmux new-session -d -s geo "bash scripts/tosca/subdivide_mesh/launch_mesh_geodesic.sh \
  --shapes_file <list> --mode <new|resume> --num_sources <P> --current_sources <C> \
  --nodes '<nodes>' --cpus <N> --time <HH:MM:SS>; sleep infinity"
```
- The launcher does one `srun` per shape (round-robin nodes), then `wait`s so the srun
  clients persist for the whole run.
- **Pinned-source guarantee is enforced in-job**: `compute_mesh_geodesic` ABORTS a shape
  if a chosen current source is not an exact pinned pool source (subset + source_map +
  position, |err|<=1e-6). Disable only with `--no_strict_pinned` (don't, normally).
- Dry-run first to confirm the plan: add `--dry`.

## 3. Monitor (print these for the user)
```bash
squeue -u $USER | grep geo_                 # state (R/PD)
squeue -u $USER -t RUNNING | grep -c geo_   # running count
tmux attach -t geo                          # dispatcher
tail -f _mesh_geodesic_logs/<shape>.log     # per-shape progress
```
Light shapes (high+low, L0~1.78M) finish first; heavy low-only (L0~3.0-3.5M) run longest.

## 4. Validate (when jobs finish)
1. **Pinned-source + self-zero** check over all saved GT:
   ```bash
   python -m GenerateData.tosca_mesh.validate_geodesic_pinned \
     --shapes_file <list> --mesh_root TrainData/TOSCA/mesh_multilevel
   ```
   Verifies (1) sources ⊆ pinned pool, (2) `source_vertex_indices == source_map`
   `source_local`, (3) `V[source_vertex_indices] == source_positions`, plus self-dist≈0;
   aggregates each shape's `geodesic_validation.json`. Writes
   `_geodesic_pinned_validation.json`.
2. Then run the **validate-geodesic** skill for deeper numerical/geometry checks
   (symmetry, triangle inequality, Inf fraction, 1M-triple sampling) on the GT.

## Notes / gotchas
- **current_sources<num_sources needs multiple passes**: run once (e.g. 32), then re-run
  with `--mode resume` to compute the remaining pinned sources (deterministic seed → the
  resume pass takes the complementary set, seeded by the done sources).
- **mode=new deletes GT but KEEPS `bary_map.npz`** (level→L0 barycentric cache is
  source-independent, so reusing it is correct and faster).
- One `srun` per shape is the right pattern here (independent CPU jobs). Keep the
  launcher inside tmux; never let the dispatching shell exit before `wait`.
- Resumable: a job that times out can be re-run (`--mode resume`) to finish its sources.
