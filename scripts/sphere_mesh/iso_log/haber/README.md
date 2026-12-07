# `haber/` — order of accuracy, h-embedding and FMM correction on the sphere log ladder

Scripts of [plans/plan_haber_h_embedding_correction_2026-12-01.md](../../../../plans/plan_haber_h_embedding_correction_2026-12-01.md)
(the experiments Eldad Haber asked for). Everything here is opt-in; the existing sphere
pipeline is unchanged when the new config keys are absent.

## What the experiments are

| Question | What is run |
|---|---|
| Does the order hold below the trained range? | existing models evaluated at h_min/2, /4, /8, /16 and at 8 resolutions between the trained levels |
| Does an h-embedding help? | `model.h_embedding: sinusoidal_log` (check arm: `linear`) |
| Correction or full solution? | `model.formulation: fmm_correction` — the network outputs u_C and the prediction is u_FMM + h·u_C |

## Data

| Path | Content |
|---|---|
| `TrainData/Sphere/mesh_multilevel_iso_log_mid` | spheres 80–99 × V = 5533, 2425, 1063, 466, 204, 90, 39, 17 (between the trained levels) |
| `TrainData/Sphere/mesh_multilevel_iso` levels 5 / 3 / 1 | h_min/2, /4, /8 (V = 27,200 / 108,800 / 435,200) |
| `TrainData/Sphere/mesh_multilevel_iso_fine` | h_min/16: spheres 80–84 at V = 1,740,800 |
| `TrainData/datasets/gaussian_patches/sphere_iso_log_mm_80_{k4,uniform}_hfmm` | the parent datasets + columns `fmm`, `h_local`, `h_rel` (ring 4, 585 columns) |
| `<level>/fmm_dvert.npz` | cached global FMM solution, one row per stored source |

## Scripts

| Script | Purpose |
|---|---|
| `fmm_order_check.py` | why the FMM baseline measures an order below 1 (it follows h·ln(1/h)) |
| `make_hfmm_configs.py` | dataset configs `DataSets/configs/sphere/mesh_multilevel_iso_log_{k4,uniform}_hfmm/` |
| `generate_hfmm_datasets.sh` | CPU fleet for both datasets, one after the other |
| `combine_consume_parts.py` | merge parts into `all/` while deleting them (needs no extra disk) |
| `validate_hfmm_dataset.py --variant k4\|uniform` | shared columns identical to the parent, part by part; u_C statistics |
| `make_model_configs.py` | training configs `models/configs/sphere/mesh_multilevel_iso_log_haber/` |
| `train_and_eval_chain_haber.sh --name <arm>` | train one arm, then evaluate it on every set (inside a GPU host) |
| `eval_fine.sh --name <model> …` | evaluate any sphere log-ladder checkpoint on meshes outside its ladder |
| `collect_results.py [--models …]` | MAE / L∞ per resolution, local slopes, fitted orders in range and beyond |

## Things to know

- Generate patches on compute nodes only: on the 8-CPU login node the generator uses one
  worker instead of two and draws different samples.
- The home directory has a disk quota. Delete `_parts` after a verified merge (the part list
  stays in `<dataset>/_parts_manifest.json`), or merge with `combine_consume_parts.py`.
- Evaluation flags: `--arith_dtype float64` (same weights, float64 arithmetic, suffix
  `_f64arith`), `--no_floor` (suffix `_nofloor`), `--h_override H` (frozen embedded h,
  suffix `_hfix`).
- At V = 14, 21 and 32 the held-out spheres are the same point configuration as training
  spheres up to rotation, so those levels do not test generalisation.
