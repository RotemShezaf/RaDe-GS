# Plan — Render + Gaussian sweeps for all missing high-res TOSCA poses (ncc_3d)

**Date:** 2026-06-19 · **Status:** awaiting launch approval (dry-run done)

## Objective
Generate NCC-3D COLMAP renders + Gaussian-splat sweeps for every high-res TOSCA pose
that has a base mesh in `TrainData/TOSCA/processed/` but no entry under
`TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/`. Stop at trained Gaussians
(no geodesic/MMP, no patches).

## Decisions (from user)
- **Scope:** ALL missing high-res poses (count reported below).
- **Depth:** render + Gaussians only; new shapes added *commented-out* to `tosca_all_ncc_3d.txt`.
- **Launch:** dry-run, then approve before any real srun.
- **Subdivision:** auto-pick nearest 2M verts, with floor "≥1M" → david/michael bumped 2→3.

## Inventory — 63 missing poses
Existing rendered (17): cat0,cat2,centaur0,centaur1,centaur5,david0,dog0,gorilla5,gorilla8,horse0,horse10,michael0,michael2,michael16,victoria0,victoria2,wolf0.

| Animal | Missing (n) | base verts | steps | ~verts |
|---|---|---|---|---|
| cat | 9 (1,3,4,5,6,7,8,9,10) | 27,894 | 3 | 1.79M |
| centaur | 3 (2,3,4) | 15,768 | 3 | 1.0M |
| david | 6 (1,6,10,11,12,13) | 52,565 | 3 | 3.36M |
| dog | 8 (1,2,3,5,6,7,8,10) | 25,290 | 3 | 1.62M |
| gorilla | 2 (1,14) | 25,438 | 3 | 1.63M |
| horse | 6 (5,6,7,14,15,17) | 19,248 | 3 | 1.23M |
| michael | 17 (1,3-15,17,18,19) | 52,565 | 3 | 3.36M |
| victoria | 10 (1,4,7,10,12,17,21,23,24,25) | 45,659 | 3 | 2.92M |
| wolf | 2 (1,2) | 4,344 | 4 | 1.11M |

All steps == existing siblings (so each animal class stays homogeneous).

## Resource context (verified 2026-06-19)
- Disk: 38 TB free on /home — not a constraint (~60–190 GB expected).
- **Existing `geo_*` batch (70 jobs, 51 PD / 19 R) = the SEPARATE mesh-vertex geodesic track**
  (`GenerateData.tosca_mesh.compute_mesh_geodesic`, `mesh_root=TrainData/TOSCA/mesh_multilevel`,
  CPU-only). **No data-path overlap, no GPU contention.** Only CPU-scheduling competition for the render stage.

## Pipeline
### Prereq (config edit, applied at launch)
Append 63 lines to `DataSets/configs/tosca/subdivide/subdivide_steps.txt` (all `3`, wolf1/wolf2 `4`).

### Stage 1 — Render (CPU-only; Open3D offscreen)
Per-shape (verified via dry-run, identical for all 63 except wolf steps=4):
```
python3 GenerateData/create_synthetic_colmap_dataset_from_mesh_tosca.py --shape <S> \
  --colmap_resolution high_res --image_mesh_resolution high_res --num_views 900 \
  --image_width 1024 --image_height 1024 --auto_camera_radius --texture_name ncc_3d --adjust \
  --camera_distribution surface_bubble --bubble_standoff_factor 0.0 --bubble_fill_fraction 1.2 \
  --bubble_smoothing_iters 4 --num_subdivide_steps <3|4> --butterfly --butterfly_omega 0.4 --light_id 0
```
Launcher (note `--light_id 0` is REQUIRED — launcher defaults to decoupled_appearance):
```
bash scripts/tosca/subdivide/render/render_tmux_ncc3d_subdivide.sh \
  --node <node> --gpus 0 --cpus 6 --time 24:00:00 --session tosca_render_new \
  --shapes "<63 csv>" --light_id 0 --extra "--max_parallel 4"
```
Output: `ncc_3d_texture/<S>/high_res_subdivide_butterfly_<N>/light_0/{images,sparse}`.

### Stage 2 — Gaussian sweep (GPU; AFTER render) — 4 universal configs u8,u14,u15,u17 = 252 jobs
Split by resolution (benchmark skips shapes whose rendered source is missing):
```
# Group 1 — butterfly_3 (61 shapes)
bash scripts/tosca/benchmark/benchmark_tmux_ncc3d.sh --node <gpu> --gpus <N> \
  --shapes "<61 csv>" --colmap_resolutions high_res_subdivide_butterfly_3 \
  --no_wandb --skip_existing --session tosca_sweep_new_b3
# Group 2 — butterfly_4 (wolf1,wolf2)
bash scripts/tosca/benchmark/benchmark_tmux_ncc3d.sh --node <gpu> --gpus <N> \
  --shapes "wolf1,wolf2" --colmap_resolutions high_res_subdivide_butterfly_4 \
  --no_wandb --skip_existing --session tosca_sweep_new_b4
```
Produces `sweep_u{8,14,15,17}/point_cloud/iteration_45000/point_cloud.ply` per shape.

### Stage 3 — post (after sweeps)
`choose_sweep_results.py` to pick best sweep per shape; append (commented) to `tosca_all_ncc_3d.txt`.

## Defaults applied (deferred written questions)
num_views=900 · 1024² · light_0 · ncc_3d · surface_bubble(0.0/1.2/4) · iterations 45000 ·
no_wandb · render on CPU (--gpus 0) · 4 universal configs · dry-run-then-approve.

## Open / next
- Phase-1 CLAUDE.md docs (processed/, ncc_3d_texture augment, gaussian_sources) + Phase-2 analysis doc.
- Cost: render ~5–6 h (one node, max_parallel 4); benchmark ~2.5–5 days wall on one 4-GPU node.
