# Plan — Mesh-multilevel model-vs-GT evaluation (INDEX model)

**Date:** 2026-06-24
**Goal:** Evaluate the INDEX-PE mesh-multilevel transformer
(`checkpoints/subdivide_mesh/tosca_mesh_multilevel_87_index_ring3/best_model.pth`,
config `models/configs/subdivide_mesh/combined_tosca_mesh_multilevel_index_ring3.yaml`)
against GT geodesics on the mesh-vertex track, per shape × level, via
`evaluate_model_vs_gt.py` — then launch it for all 87 shapes in tmux on
gipdeep9 with 3 parallel GPU jobs.

## NOT remeshing / NOT projecting (clarified with user)
This eval only **reads the existing `mesh.ply`** (verts+faces already produced by
the subdivide_mesh build) and uses **mesh-topology rings** — the exact
`input_type='mesh'` path the model was trained on. No CGAL, no re-embedding, no
Gaussian-to-surface projection (that belongs to the Gaussian TOSCA track, which
this xyz-only mesh-vertex track deliberately skips).

## Decisions (user, 2026-06-24)
- **Impl:** extend existing `evaluate_model_vs_gt.py` (do NOT fork a new file).
- **Levels:** 3, 4, 5, 6 only (skip 0/1/2 — huge / not requested).
- **Shapes:** all 87 under `TrainData/TOSCA/mesh_multilevel/`.
- **Launch:** tmux, node gipdeep9, max_parallel=3, 1 GPU/job (= 3 GPUs total).

## Why the Python needs changes
`evaluate_model_vs_gt.py` is Gaussian-only: loads `point_cloud.ply`,
expects GT keys `geodesic_distances`/`source_gaussian_indices` at
`geodesic_distance/gt_geodesic.npz`, never passes `faces`/`input_type=mesh`.
Mesh data differs: input `mesh.ply` (verts+faces), GT at `<level>/gt_geodesic.npz`
with keys `dvert` (S,V) + `source_vertex_indices` (S,). `GaussianInputBuilder`
already supports `input_type='mesh'`+`faces`; only the driver needs a mesh path.

## Implementation
### 1. `geodesic_propagation/evaluate_model_vs_gt.py` (mesh branch)
- New CLI: `--input_type` (default None → auto from dataset config),
  `--mesh_filename` (default `mesh.ply`).
- After dataset_config resolved: `input_type = args.input_type or cfg['input_type']`;
  `is_mesh = input_type == 'mesh'`. If mesh and `--gt_subpath` is the Gaussian
  default, switch it to `gt_geodesic.npz`; recompute `gt_path`.
- Load branch: mesh → `trimesh.load(mesh.ply, process=False)` → positions=verts,
  faces; scales/rotations/opacities=None. Else existing Gaussian load; faces=None.
- GT branch: mesh → `dvert` / `source_vertex_indices`; else existing keys.
- Builder: pass `faces=faces, input_type=input_type`.
- SDF/FPS paths untouched (mesh attrs are xyz-only → sdf auto-skipped; FPS opt-in).

### 2. `scripts/tosca/subdivide_mesh/mesh_multilevel/_run_eval_model_vs_gt_mesh.py`
A/B of `scripts/tosca/subdivide/evaluate_scripts/_run_eval_model_vs_gt_ncc3d.py`:
enumerate shapes × levels {3,4,5,6}, one `srun --gres=gpu:1` per (shape,level),
`max_parallel` concurrent. Skip if `mesh.ply`/`gt_geodesic.npz` missing or
(skip_existing) expected `model_vs_gt.csv` already present (via `build_eval_output_dir`).

### 3. `scripts/tosca/subdivide_mesh/mesh_multilevel/evaluate_model_vs_gt_mesh_tmux.sh`
A/B of `evaluate_model_vs_gt_all_ncc3d_tmux.sh`: defaults node=gipdeep9,
max_parallel=3, gpus=1, train_config=index config, levels="3 4 5 6",
session=`eval_mvg_mm_index`. Builds inner cmd → tmux.

## Launch
```
bash scripts/tosca/subdivide_mesh/mesh_multilevel/evaluate_model_vs_gt_mesh_tmux.sh \
    --node gipdeep9 --max_parallel 3
```
Output: `geodesic_propagation/eval_output/subdivide_mesh/tosca_mesh_multilevel_87_index_ring3/mesh_multilevel/<shape>/level_<N>_v*/model_vs_gt.csv`

## Status
- [x] Python mesh branch — `evaluate_model_vs_gt.py` + `input_builder._compute_mesh_neighborhoods`
      utils-shadowing guard. Smoke test cat0/level_6: MAE 0.048, R²=0.99998, 3461 pts.
- [x] runner — `_run_eval_model_vs_gt_mesh.py`
- [x] tmux launcher — `evaluate_model_vs_gt_mesh_tmux.sh`
- [x] dry-run sanity + enumeration (340 runnable jobs)
- [x] LAUNCHED 2026-06-24 — tmux `eval_mvg_mm_index`, gipdeep9, max_parallel=3, --skip_existing

## Work scope
340 (shape×level) jobs = 87 shapes × levels 3,4,5 + 79 shapes × level 6.
8 shapes have NO level_6 dir (decimation produced none): david3, shark0,
victoria19, horse8/9/12/13/16 — runner skips them (benign, not corruption).

## Gotchas fixed
1. `_compute_mesh_neighborhoods` lacked the `utils`-namespace un-shadowing guard that
   `_compute_neighborhoods` (KNN path) already had → `ModuleNotFoundError: utils.general_utils`.
   Mirrored the same guard into the mesh method.
2. Runner originally passed ABSOLUTE `--gaussian_dir`; `build_eval_output_dir` only
   strips prefixes from a RELATIVE path, so the absolute path leaked
   `/home/rotem.shezaf/RaDe-GS/...` into the eval_output tree (and broke
   `--skip_existing` matching). Fix: runner passes `level_dir.relative_to(project_root)`
   (inner srun cmd cd's to project_root). Verified clean output + skip working.

## Monitoring / resume
- Attach: `tmux attach -t eval_mvg_mm_index`   Logs: `geodesic_propagation/eval_output/_logs_mesh_multilevel_mvg/`
- Resume after interruption: re-run the launcher with `--skip_existing` (keys off model_vs_gt.csv).
- Output root: `geodesic_propagation/eval_output/subdivide_mesh/tosca_mesh_multilevel_87_index_ring3/mesh_multilevel/<shape>/level_<N>_v*/`
