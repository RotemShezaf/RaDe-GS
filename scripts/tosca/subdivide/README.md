# `scripts/tosca/subdivide/`

Subdivide-aware variants of the TOSCA pipeline scripts. Use these instead of
their non-subdivide counterparts when working with √3-subdivided GT meshes
(target ≥ 1,000,000 vertices, p95 Hausdorff ≲ 0.22 % of bbox diagonal).

The subdivide variants are **thin wrappers** around the base scripts in
`scripts/tosca/{render,geodesic,patches,train_gaussians,train_model,benchmark,evaluate,evaluate_scripts}/`
with the following swaps:

| Resource                 | Base                                                      | Subdivide                                                                  |
| ------------------------ | --------------------------------------------------------- | -------------------------------------------------------------------------- |
| Dataset config dir       | `DataSets/configs/tosca/`                                 | `DataSets/configs/tosca/subdivide/`                                        |
| Combined dataset config  | `DataSets/configs/tosca/combined_tosca_all.yaml`          | `DataSets/configs/tosca/subdivide/combined_tosca_all.yaml`                 |
| Training model config    | `models/configs/tosca/combined_tosca_ring{N}.yaml`        | `models/configs/tosca/combined_tosca_subdivide_ring{N}.yaml`               |
| Checkpoint dir           | `checkpoints/combined_tosca_ring{N}/`                     | `checkpoints/combined_tosca_subdivide_ring{N}/`                            |
| Synthetic data dir name  | `<resolution>/`                                           | `<resolution>_subdivide_<N>/` (auto-detected per shape)                    |
| GT mesh                  | `mesh_high_res_*.ply`                                     | cached `mesh_high_res_subdivide_<N>_res_<arc>.ply` (auto-resolved)         |
| tmux session name        | `train_gpt_tosca`                                         | `train_gpt_tosca_subdivide`                                                |

## Per-folder entry points

| Folder            | Wrapper                                                       | Wraps                                                                      |
| ----------------- | ------------------------------------------------------------- | -------------------------------------------------------------------------- |
| render/           | `render_all_blue_subdivide.sh`                                | `scripts/tosca/render/render_all_blue.sh` (`--target_vertex_count 1000000` or `--num_subdivide_steps N`) |
| geodesic/         | `compute_geodesic_all_blue_subdivide.sh`                      | `scripts/tosca/geodesic/compute_geodesic_tosca_all.sh --subdivide`         |
| patches/          | `generate_tosca_training_patches_subdivide.sh`                | `scripts/tosca/patches/generate_tosca_training_patches.sh --subdivide --config_dir DataSets/configs/tosca/subdivide` |
| train_gaussians/  | `train_all_blue_subdivide.sh`                                 | `scripts/tosca/train_gaussians/train_tosca_all.sh --subdivide`             |
| train_model/      | `train_combined_tosca_subdivide.sh`                           | new tmux launcher with `models/configs/tosca/combined_tosca_subdivide_ring{N}.yaml` |
| benchmark/        | `run_all_benchmarks_subdivide.sh`                             | scans `_subdivide_<N>` sweeps only; subdivided GT picked up automatically by `evaluate_benchmark.py` |
| evaluate/         | `evaluate_geodesic_all_subdivide.sh`                          | per-shape resolution swap to `<res>_subdivide_<N>`; test set restricted to high-res available shapes |
| evaluate_scripts/ | `run_all_evaluations_subdivide.sh`                            | `scripts/tosca/evaluate_scripts/run_all_evaluations.sh` with subdivide configs |

## Underlying flag changes

- `scripts/tosca/render/render_all_tosca.sh` & `render_all_blue.sh` —
  added `--num_subdivide_steps N` (uniform-step mode, alternative to
  `--target_vertex_count`).
- `scripts/tosca/train_gaussians/train_tosca_all.sh` — added `--subdivide`
  (resolves `<res>` → `<res>_subdivide_<N>` per shape on disk).
- `scripts/tosca/patches/generate_tosca_training_patches.sh` — added
  `--subdivide` (same resolution swap).
- `scripts/tosca/geodesic/compute_geodesic_tosca_all.sh` — already had
  `--subdivide` from a prior session.

## Test set used by `evaluate/evaluate_geodesic_all_subdivide.sh`

`cat2 centaur5 david0 dog0 gorilla8 horse10 michael16 victoria2 wolf0`

(restricted from the original 12-shape test set to the high-res available
shapes — see `analysis_output/subdivide_distortion/recommendations.txt`).
