# Report: Sphere mesh-vertex training-patch dataset (`sphere_mm_80`) — 2026-07-17

Plan: [plan_sphere_patches_2026-07-17.md](plan_sphere_patches_2026-07-17.md).
Status: **COMPLETE — dataset generated (8.0 M examples/ring) and validated PASS.**

## What was built

The sphere GEOMETRY (80 noisy unit spheres × 10 pyacvd levels, analytic great-circle
geodesic GT, 128 sources/level; [report_sphere_mesh_track_2026-07-16.md](report_sphere_mesh_track_2026-07-16.md))
is now a mesh-vertex **training-patch** dataset, `sphere_mm_80`, on the same
`input_type: mesh` + `use_geodesic_neighbors` pipeline as the active TOSCA
`mesh_multilevel_clrf_v2_mmp_r1min`.

| Deliverable | Where |
|---|---|
| Dataset configs | `DataSets/configs/sphere/mesh_multilevel/{_base_geo.yaml, combined_sphere_mm_80.yaml}` (combined GENERATED from base) |
| Gen/analysis scripts | `scripts/sphere_mesh/patches/` (`generate_patches_perlevel.sh`, `combine_to_all.py`, `make_combined_config.py`, `validate_dataset.py`, `_valid_count_topo.py`, `_sliver_mmp_test.py`, `README.md`) |
| Train scripts | `scripts/sphere_mesh/train/train_geo_ring{3,4}{,_tmux}.sh` |
| Model configs | `models/configs/sphere/mesh_multilevel/combined_sphere_mm_80_geo_ring{3,4}.yaml` |
| Data (34 GB) | `TrainData/datasets/gaussian_patches/sphere_mm_80/all/gaussian_examples_ring{2,3,4}_n8000000.npy` (float32) |

## Key design decisions (measured, not assumed)

- **Wiring verified against source** before generating (user request): neighbours by mesh
  topology; `normalize_from_center`; load-time order reshape→dropout(drop source-geo >
  r1_min)→geo-cap(closest by `geodesic_center`)→normalize→pad; PE + sort by geodesic_center
  (zeroed as feature); geo-from-center via **mmp**.
- **Row layout** (`use_r1_min_val: true`): per-neighbour ENTRY=5 (xyz3+geo_center1+
  source_geo1), trailing=6 (p_features4 + r1_min1 + target1) ⇒ width `cap×5+6`.
- **Saved cap 38/71/108** = exact dataset-wide topology ring maxima ⇒ generation culls
  NOTHING (proven: on-disk widths 196/361/546 == saved×5+6).
- **Model cap {2:16, 3:34, 4:58}** — chosen from the measured VALID-neighbour distribution
  (`_valid_count_topo.py`, 11.5 M patches: valid = `dvert[src,nbr] ≤ dvert[src,pt]`):

  | ring | valid mean | p95 | p99 | p99.9 | max | model cap | %patches truncated | %valid kept |
  |---|---|---|---|---|---|---|---|---|
  | 2 | 9.4 | 12 | 13 | 15 | 26 | **16** | ~0.05% | ≥99.99% |
  | 3 | 19.4 | 24 | 26 | 33 | 52 | **34** | ~0.09% | ≥99.98% |
  | 4 | 33.1 | 40 | 44 | 59 | 84 | **58** | ~0.12% | ≥99.97% |

  Only ~half the ring is ever visited (ring4 valid 33.1 vs ring size 66.8). The geo-cap
  sorts invalid/padding LAST, so it drops a VALID neighbour only when valid_count>cap.
  Applied at LOAD ⇒ changing it needs no regeneration.

## Task 3 — MMP on slivers (the gate)

The classic MMP-on-slivers hang hazard. 5/5 worst-sliver levels PASS
(`_sliver_mmp_test.py`, gipdeep7): no hang, 0 non-finite / 0 negative / 0 Euclidean-LB
violation. Timing: ~51 s per 435k level (ring4), ~3 s for the 27k level.

| level | min angle | mmp s | fmm s | nonfin | mmp−fmm max |
|---|---|---|---|---|---|
| sphere5/level_5 (27k) | 0.0017° | 3.1 | 0.7 | 0 | 3.1e-2 |
| sphere40/level_1 (435k) | 0.0096° | 51.5 | 10.1 | 0 | 9.2e-3 |
| sphere7/level_1 | 0.0107° | 51.7 | 10.1 | 0 | 6.7e-3 |
| sphere41/level_1 | 0.0125° | 50.8 | 10.1 | 0 | 7.3e-3 |
| sphere22/level_1 | 0.0169° | 51.5 | 9.9 | 0 | 6.5e-3 |

(mmp−fmm differences are FMM's first-order error; MMP is the exact method used.)

## Generation

- 800 per-(shape,level) srun jobs (`generate_patches_perlevel.sh`, 26 concurrent 8-thread
  slots on gipdeep7/9/12/10; gipdeep1 is NOT repo-mounted, gipdeep7 IS), then
  `combine_to_all.py` → single `all/` file per ring (f64→**f32**), `_parts` auto-deleted.
- Wall clock ≈ **52 min** (14:23→15:15). No job errors.
- **8,000,000 examples/ring exactly** (80 × 10 × 500 × 20 — zero dropped targets: the
  sphere has no isolated vertices). 6.3 + 11.6 + 17.5 = **34 GB** float32.

## Validation (`validate_dataset.py`) — PASS, 0 problems

| ring | n | cols (exp) | dtype | NaN/Inf | label range | loader rows (exp) | geo-cap monotonic |
|---|---|---|---|---|---|---|---|
| 2 | 8,000,000 | 196 (196) | float32 | 0/0 | [0.35, 3.70] | 16 (16) | ✓ |
| 3 | 8,000,000 | 361 (361) | float32 | 0/0 | [0.59, 5.40] | 34 (34) | ✓ |
| 4 | 8,000,000 | 546 (546) | float32 | 0/0 | [0.61, 6.67] | 58 (58) | ✓ |

On-disk width == saved×5+6 (0-culling proof); loader returns the MODEL cap; labels finite
& non-negative; geo-cap keeps the closest by geodesic_center.

> **Model cap finalized 62→58 for ring4 (2026-07-17, user).** The initial
> `validate_dataset.py` run was at the placeholder cap 62; the cap is a LOAD-time knob so
> the on-disk dataset is unchanged (still 0-culling / 8 M / widths). The table shows the
> current cap 58 — confirmed live by the ring4 training run ("Max neighbors: 58", loads +
> trains clean). `model_ring_size_mapping` is the model-cap key; editing `ring_size_mapping`
> has no effect (it is overridden by `patch_max_neighbors` for the saved cap).

## Follow-ups / not done (by scope)
- **Ring4 training LAUNCHED** (2026-07-17) on gipdeep10 (1 GPU, 20 CPU, 18 workers, eager
  load ~35 GB of 965 GB free; lr 1.5e-4, min_lr 5e-7): tmux `train_sph_gr4`, seq-len 1 CLS
  + 58, `checkpoints/sphere/mesh_multilevel/sphere_mm_80_geo_ring4/`. Ring3 not launched.
- Known repo-wide (pre-existing) `_denormalize_results` xyz-offset bug will affect sphere
  eval/FM too (geodesic_center is PE/sort-only, low impact) — see
  `report_pipeline_bias_fixes_2026-07-14.md`.
- Diagnostic artifacts left in repo root: `_sphere_sliver_test/`, `_sphere_validate.{json,log}`,
  `_sphere_patches_logs/` (generation logs + `_PERLEVEL_DONE`/`_COMBINE_DONE` markers).
