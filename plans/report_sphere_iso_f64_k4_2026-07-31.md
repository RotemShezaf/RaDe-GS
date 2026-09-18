# Report: float64 pipeline + proportional-power k + `sphere_iso_mm_80_f64_k4` — 2026-07-31

Plan: [plan_sphere_iso_f64_k4_2026-07-31.md](plan_sphere_iso_f64_k4_2026-07-31.md).
Branch: `feat/sphere-iso`. Status: **DONE** (2026-08-01) — code, tests,
benchmark, GT upgrade, patch generation + validation all complete.

## 1. What was built

### `dtype` — pipeline float precision (opt-in, default byte-identical)

Dataset-config key `dtype: float32|float64` (absent ⇒ `float32`; typos raise).
Float64 flows through every stage:

| Stage | Change |
|---|---|
| Config plumbing | `DataSets/utils/config_utils.py`: `resolve_dtype()` + `dtype`,`proportional_power` in `SHARED_CONFIG_KEYS` |
| Patch generation | `create_tosca_training_patches.py` saves the combined file in the config dtype and echoes `dtype`/`proportional_power` into the merged `config.yaml` (`merge_config_with_args` validates) |
| Combine | `combine_to_all.py --dtype float64` (flag already existed; launcher passes it) |
| Loader | `GaussianPatchDataset`: `np_dtype/torch_dtype`; eager cast, lazy per-row cast, `get_item_from_raw`, subset materialization, geo-cap sort keys, `_normalize_patches` all dtype-faithful; transforms fixed (`flip_mask`, CanonicalRotate `target_direction` cast to the data dtype — `torch.cross`/matmul require it) |
| Training | `model.compute_dtype` (+`--compute_dtype` CLI): `float64` ⇒ `model.double()` BEFORE the optimizer; `float32` on f64 data ⇒ **boundary-cast mode** — Trainer `_boundary_cast` casts inputs at the model boundary, predictions cast back, **loss/metrics at DATA precision**; `float64` compute on f32 data is rejected |
| Inference | `ModelHandler.load_model` doubles the module from the **checkpoint-weight dtype** BEFORE `load_state_dict` (else `copy_` silently downcasts f64 weights); `predict()` boundary-casts and returns the input dtype; `GaussianInputBuilder.per_point_nn_distances` follows `dataset.np_dtype` (FM scratch was already f64) |
| Validators | `patches/validate_dataset.py` expects the config dtype (on-disk + loader item) |

### `proportional_power` (k)

`compute_proportional_iters.py --power k` allocates examples ∝ V^k (float64
weights, exact, **no floor**; `k=1` reproduces the shipped ∝V allocation
bit-for-bit). New `--config` (reads/cross-checks the dataset-config key),
`--shapes_range`, `--levels_range` fences. JSON records the power;
`check_proportionality.py` echoes it.

### GT dvert float64 (in-place)

`gt_geodesic.npz:dvert` was stored float32 (math was always f64; meshes are f64
PLY). Builder gained `--dvert_dtype {float32,float64}`
(`analytic_geodesic(out_dtype)` / `save_level(dvert_dtype)` / manifest
provenance). Existing data upgraded in place by
`scripts/sphere_mesh/iso/upgrade_dvert_f64.py`: recompute `arccos(clip(u·v))`
in f64 from the stored f64 mesh + the SAME `source_vertex_indices`,
**verify-before-write** (f32(new) must equal the stored f32 — it did, max diff
0.0 everywhere), atomic tmp+rename, resumable, mismatches refused.

**Run (2026-07-31/08-01): 100 spheres × 16 levels = 1600 files, ALL upgraded,
0 mismatches, 1364 s** (report
`TrainData/Sphere/mesh_multilevel_iso/_dvert_f64_upgrade.json`; every stored f32
dvert equaled the f32-rounding of the f64 recompute exactly, max diff 0.0).
Dataset 49 → 91 GB. Meshes untouched; eval spheres 80–99 included so future
f64 evals are label-consistent. Spot validation (sphere0, levels 1/4/12/16,
level-scoped report file): PASS with **triangle-inequality violation now 0.0**
(was ~2.4e-7 f32 rounding).

## 2. Tests (all green)

| Suite | Covers |
|---|---|
| `DataSets/tests/test_dtype_flag.py` (10) | resolve_dtype; eager/lazy/raw/subset dtypes; **bitwise f32 back-compat**; sub-f32-resolution values survive f64; denorm round-trip **<1e-12 rel (f64) vs ~1e-5 (f32)**; geo-cap dtype |
| `models/tests/test_dtype_training.py` (7) | full-f64 train step; boundary-cast train/val/predict; geo_pe_scale (const+learnable) under `.double()`; f32 default untouched; f32-vs-f64 numeric consistency |
| `geodesic_propagation/tests/test_dtype_inference.py` (4) | f64 checkpoint loads f64 **bit-exact**; f32 stays f32; predict returns the data dtype both ways |
| `GenerateData/sphere_mesh/tests/test_dvert_dtype.py` (4) | f64 storage == analytic recompute bit-exact; upgrade exact + resumable; **corrupt dvert REFUSED** |
| `test_proportional_alloc.py` (8) | k=1 bit-identity; V⁴ shares (93.75 % L1, 16× ratio, 0 for L≥5); budget drift <0.1 %; range fences |
| Existing suites | test_model_cap, geo_pe_scale, cls_pe_rule, sphere geometry suite, trainer suite — green (2 pre-existing stale `EarlyStopping.restore_weights` failures, unrelated) |

Battery: **93 passed, 2 skipped**.

## 3. Dtype benchmark (gipdeep13 L40S, batch 512, production ring-4 shape)

`plans/benchmark_dtype_f64_k4_2026-07-31.json`:

| mode | steps/s | ms/step | slowdown |
|---|---|---|---|
| f32 data / f32 model | 54.2 | 18.4 | 1.00× |
| **f64 data / f32 model (boundary-cast)** | **53.9** | **18.5** | **1.01× — free** |
| f64 data / f64 model (full) | 4.37 | 228.9 | **12.4×** |

Same-weights eval-mode consistency (GPU): max |pred_f32 − pred_f64| = **1.7e-7**
(pure f32 rounding). Practical guidance: use the `_f32c` (boundary-cast) config
unless the experiment specifically needs f64 model arithmetic; the f64
data/labels/normalization chain — the motivation for this track — is free.

## 4. V⁴ allocation

Fixed 8M/ring budget, ∝V⁴, no floor (D1), spheres 0–79 × levels 1–16:
**level_1 = 4687 iters (93.75 %), level_2 = 293, level_3 = 18, level_4 = 1,
levels 5–16 = 0**; 320 non-zero (shape,level) jobs; realized **7,998,400
examples/ring** (−0.02 %). Levels 5–16 remain in the selector with 0 allocation
(the launcher skips them); the raw levels exist for evaluation.

## 5. Caps

Carried over from `sphere_iso_mm_80` (saved 23/45/73 ⇒ 0 culling; model
16/34/57): allocated levels 1–4 are inside the original 960-level exact scan.
For the record, an exact BFS ring scan over ALL 100 spheres × levels 13–16:
maxima r2/r3/r4 = 13/18/22 (L13), 12/15/15 (L14), 10/10/5 (L15), 6/2/0 (L16) —
far below the saved caps.

## 6. Patch generation (`sphere_iso_mm_80_f64_k4`)

Smoke (sphere0/level_4, 1 iter, srun): float64 parts at exact widths
121/231/371, finite, merged config carries dtype/power/caps. Full run: 320 jobs
(L1 = 4687 iters each, MMP-dominated, ~1.9× the k=1 L1 job) dispatched via
`scripts/sphere_mesh/iso_f64_k4/generate_patches_perlevel_f64_k4.sh` in tmux
`spherepatch_f64k4`, 43 slots (gipdeep7:10 gipdeep13:16 gipdeep9:11
gipdeep12:6), then `combine_to_all.py --dtype float64` (~46 GB `all/`).

**RESULTS (2026-08-01): 320/320 jobs, 0 failures, ~35 min wall** on 43 CPU
slots (gipdeep7/9/12/13) — the per-level MMP geodesic-from-center is computed
once per level, so the V⁴ iteration re-weighting barely moves the wall clock.
Combine: **7,998,400 rows × 121/231/371 float64 per ring** (7.7 + 14.8 + 23.7
= 46.2 GB `all/`; `_parts/` kept, same convention as the k=1 run; 87 GB total).

Validation (both PASS):
- `validate_dataset.py` (`all/_validate.json`): on-disk **float64** at the
  exact saved-cap widths (0 culling), counts == allocation, loader returns the
  MODEL cap rows (16/34/57) as **torch.float64**, 0 NaN/Inf, geo-cap monotonic
  by geodesic_center, labels ≥ 0.
- `check_proportionality.py` (power=4 echoed): every (shape,level) on-disk
  count equals the V⁴ allocation EXACTLY; per-ring totals 7,998,400.

## 7. Deliverables

- Configs: `DataSets/configs/sphere/mesh_multilevel_iso_f64_k4/` (`_base_geo.yaml`;
  combined GENERATED via extended `make_combined_config.py --name/--header/--source_name`;
  `gaussian_sources/{spheres_all.txt,proportional_iters.json}`)
- Model configs: `models/configs/sphere/mesh_multilevel_iso_f64_k4/`
  (`…_geo_ring4.yaml` full-f64, `…_geo_ring4_f32c.yaml` boundary-cast, `…_geo_ring3.yaml`)
- Scripts: `scripts/sphere_mesh/iso_f64_k4/` (gen launcher, `benchmark_dtype.py`,
  `train/…×6`, README with the full workflow incl. the sphere80–99 eval command)
- Upgrade: `scripts/sphere_mesh/iso/upgrade_dvert_f64.py`
- Docs: root/DataSets/models/scripts/GenerateData CLAUDE.md updated
- Training NOT launched (as in the k=1 iso track).

## 7b. D6 addendum (2026-08-01) — geo-PE factor moved into Stage-2 normalization

For the boundary-cast mode the geo-PE input factor now runs in the DATA path:
new dataset-config key **`geo_center_norm_scale: float | max_neighbors`**
(absent ⇒ 1.0, byte-identical; in `SHARED_CONFIG_KEYS`). The loader multiplies
the `geodesic_center` column by the resolved factor (saved per-ring cap for
`max_neighbors`) at Stage-2 normalization — **in float64, BEFORE the f32
boundary cast** — and divides it back out in `_denormalize_results`;
`get_item_from_raw` shares the path so FM inference mirrors automatically.
`resolve_geo_pe_scale` is dataset-aware: with a dataset factor ≠1 the model
presets `max_neighbors`/`learnable` resolve to **1.0** (the learnable scalar
now inits at 1 and trains around 1), and an explicit numeric `geo_pe_scale ≠ 1`
raises (double-scaling guard). Mathematically identical PE input
(`enc(scale=1)(x·cap) == enc(scale=cap)(x)`, test-proven bitwise); LOAD-time
key ⇒ the generated patches were not regenerated. Applied dataset-wide to
`sphere_iso_mm_80_f64_k4` (base + regenerated combined; all 3 model configs
keep `geo_pe_scale: learnable`). Tests: 20 new
(`DataSets/tests/test_geo_center_norm_scale.py`,
`models/tests/test_geo_center_norm_scale_model.py`) + 228 regression green
(2 failures reproduced at clean HEAD ⇒ pre-existing).

## 8. Gotchas found on the way

- `np.savez(path_without_.npz_suffix)` silently appends `.npz` — atomic-rename
  writers must pass an open file handle.
- A dtype-consistency check on a model with dropout MUST `.eval()` — train-mode
  dropout masks produced a fake 2e-2 "precision" diff (real GPU eval diff 1.7e-7).
- CPU eval-mode f32-vs-f64 diff is ~9e-4 (CPU kernel implementation differences,
  e.g. GELU/attention paths) — benchmark precision claims on the GPU.
- `/tmp` (and the Claude scratchpad under it) is node-local — srun outputs must
  go under `/home` (hit again during the smoke test).
