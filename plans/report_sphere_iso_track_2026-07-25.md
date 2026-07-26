# Report: Isotropic Sphere Track + PE Scaling + Proportional Patches (`sphere_iso_mm_80`)

Date: 2026-07-26 (plan 2026-07-25). Branch: `feat/sphere-iso`.
Plan: [plan_sphere_iso_track_2026-07-25.md](plan_sphere_iso_track_2026-07-25.md)
(50-question decision record). Predecessors:
[report_sphere_mesh_track_2026-07-16.md](report_sphere_mesh_track_2026-07-16.md),
[report_sphere_patches_2026-07-17.md](report_sphere_patches_2026-07-17.md).

## What was delivered

A complete NEW sibling track (`sphere_mm_80` untouched):

1. **Isotropic sphere geometry** (`--base_mode iso_force_rand`): 80 shapes x
   12 levels, hard-gated at edge-CV < 10% and min-face-angle >= 25 deg.
2. **`model.geo_pe_scale`**: configurable multiplier on the geodesic_center
   PE input (float | `max_neighbors` preset | `learnable`); absent => 1.0.
3. **Proportional patches**: ~8M examples/ring split EXACTLY in proportion
   to each level's vertex count (replaces flat 10k/level).

## 1. Geometry: method benchmark and production

### Benchmark (Phase 1, 220 combos, 5 seeds each)

Both ORIGINALLY SPECIFIED methods failed the mandated CV<10% gate:
pyacvd clustering intrinsically injects ~12-17% edge-length spread (even at
sigma=0 on a perfect icosphere), and Lloyd-CVT from random inits stalls in a
glassy valence-defect state (val6~0.43, CV~0.17) regardless of iterations.

| method | worst-seed CV (435k/27k/850/212) | edge overlap | worst min-angle |
|---|---|---|---|
| iso_cvt (Lloyd) | 0.171 / 0.171 / 0.177 / 0.168 - FAIL | 0.75 | 14-26 deg |
| iso_icosphere+pyacvd | 0.169 / 0.170 / 0.108 / 0.084 - FAIL | 0.75-1.0 | 11-41 deg |
| **iso_force_rand @200** | **0.074 / 0.074 / 0.073 / 0.078 - PASS** | **0.83** | **34-40 deg** |
| iso_force_fib @200 | 0.067 / 0.067 / 0.063 / 0.075 - PASS | 0.90 | 35-42 deg |

**Winner (user-approved at the Q43 checkpoint): `iso_force_rand` @ 200
iterations** - DistMesh-style repulsive edge-spring relaxation on the unit
sphere from an i.i.d.-random init (`force_relax_sphere`: hull re-triangulation
every 2 iters, repulsion-only springs vs h0 = 1.2 x mean edge, dt 0.3, exact
radial re-projection every step). It is the only candidate passing the CV gate
at every level while giving each seed independent random connectivity
(cross-seed edge overlap 0.83, near the ~0.75 floor for unrelated isotropic
meshes; fib shares its spiral backbone at 0.90). Min-angle hard gate set to
25 deg from the observed worst 31.4 deg. Full tables:
`TrainData/Sphere/_iso_benchmark/benchmark_summary.{md,json}`.

### Production (Phase 2)

80 shapes x 12 levels (435200..850 doubling + NEW coarse 425, 212), 16-way
srun on gipdeep6/9/10/12, ~25.5 CPU-h total:

- **960/960 levels passed on attempt 0** (0 retries => the dataset is
  byte-reproducible from seeds alone).
- Isotropy: edge-CV mean 0.0731, max 0.0823 (gate 0.10); min-angle min
  31.54 deg, mean 38.4 (gate 25).
- Exact vertex counts (every point of a spherical set is a hull vertex =>
  force relaxation preserves the count; dirname v<count> == target).
- Analytic GT unchanged: `d = arccos(u.v)`, 128 analytic-FPS sources/level,
  unit-norm max dev 3.3e-16.

## 2. geo_pe_scale (Phase 3)

`model.geo_pe_scale` multiplies the LOAD-NORMALIZED `geodesic_center` scalar
inside `GeodesicScalarEncoding.forward` BEFORE the sinusoid (sort order,
features, labels, loss untouched). Accepted values: float |
`max_neighbors` (resolves to the SAVED per-ring cap - `patch_max_neighbors`,
NOT the model cap) | `learnable` (softplus-positive scalar, init = resolved
preset, value logged each epoch). Absent key => 1.0 => byte-identical old
behavior; resolution happens in `train_gaussian_patch_transformer.py` and the
RESOLVED numeric is written to the checkpoint companion YAML so
ModelHandler/FM inference mirror it automatically (conflicting manual
override raises). 11-test pytest (`models/tests/test_geo_pe_scale.py`):
float/preset/learnable, absent=>1.0 byte-compat, checkpoint round-trip,
softplus positivity - all pass.

## 3. Proportional patches (Phase 4)

- Allocation (`scripts/sphere_mesh/iso/compute_proportional_iters.py`):
  alloc(shape,level) = 8M x V_sl / sum(V) on ACTUAL dirname counts
  (sum V = 69,614,960), realized via per-job `--num_iterations` =
  round(alloc/20): 2501 (435200) -> 1 (212), realized EXACTLY 8,000,000
  examples/ring (+0.00% drift), no floor, 0 zero-allocation levels.
  GOTCHA fixed en route: the config merge is config-wins for numerics, so
  the iso base config sets `num_iterations: null` for the CLI value to
  survive.
- Caps re-derived on the iso geometry (Q39): **saved 23/45/73** (EXACT ring
  maxima over all 960 levels => 0 culling; vs noisy 38/71/108) and **model
  16/34/57** (~p99.9 of the valid-neighbour distribution, 18.9M patches/ring
  sampled: r2 mean 9.1/max 21, r3 18.3/42, r4 30.6/68; >=99.87% of valid
  neighbours kept).
- Generation: 960 per-(shape,level) srun jobs on 31 x 8-thread slots
  (gipdeep6/7/9/10/12), recipe identical to sphere_mm_80 otherwise
  (`use_r1_min_val: true`, `geodesic_method: mmp`, `cap_drop_policy:
  farthest`); combined to one float32 file/ring in `all/` (3.9/7.4/11.9 GB).

## 4. Validation (Phase 5) - ALL PASS

| check | scope | result |
|---|---|---|
| Extended per-shape gate (incl. HARD edge-CV + min-angle) | 80 shapes x 12 levels | 80/80 PASS |
| Deep geodesic (1M triangle-ineq triples + Euclid-LB + Inf/NaN) | 8 shapes, finest level | PASS (violations at f32 rounding; 0 Inf/NaN) |
| validate_dataset.py (widths/dtype/NaN/labels/loader caps/geo-cap monotonic) | all 3 rings x 8M | PASS |
| Proportionality (on-disk == allocation, per (shape,level,ring)) | 960 x 3 | PASS, exact |

Tests added: `test_iso_generation.py` (11), `test_geo_pe_scale.py` (11),
`test_proportional_alloc.py` (4); full sphere suite 30 passed; uv path and
absent geo_pe_scale byte-identical.

## Key file map

| What | Where |
|---|---|
| Iso builders + gates | `GenerateData/sphere_mesh/sphere_mesh_lib.py` (`build_iso_base`, `build_level_iso`, `check_level_quality_iso`, `force_relax_sphere`, `ISO_*`) |
| CLI | `GenerateData/sphere_mesh/create_sphere_levels.py --base_mode` |
| Benchmark | `scripts/sphere_mesh/iso/benchmark_iso_methods.py` (+ `launch_benchmark_tmux.sh`) |
| Geometry fleet | `scripts/sphere_mesh/iso/generate_iso_tmux.sh` |
| Allocation / proportionality | `scripts/sphere_mesh/iso/{compute_proportional_iters,check_proportionality}.py` |
| Patch fleet | `scripts/sphere_mesh/iso/generate_patches_perlevel_iso.sh` |
| Dataset configs | `DataSets/configs/sphere/mesh_multilevel_iso/{_base_geo,combined_sphere_iso_mm_80}.yaml` + `gaussian_sources/` |
| Model configs (geo_pe_scale) | `models/configs/sphere/mesh_multilevel_iso/combined_sphere_iso_mm_80_geo_ring{3,4}.yaml` |
| Train scripts (ready, NOT launched - Q44) | `scripts/sphere_mesh/iso/train/train_geo_ring{3,4}{,_tmux}.sh` |
| Data | `TrainData/Sphere/mesh_multilevel_iso/` (geometry) ; `TrainData/datasets/gaussian_patches/sphere_iso_mm_80/` (patches) |
| geo_pe_scale impl | `models/{GaussianPatchTransformer,trainer,utils,train_gaussian_patch_transformer}.py` |

## Follow-ups

- Launch ring3/ring4 training (`scripts/sphere_mesh/iso/train/*_tmux.sh`) and
  compare vs the sphere_mm_80 checkpoints (geo_pe_scale ablation: preset vs
  1.0 vs learnable).
- FM inference: checkpoint-driven geo_pe_scale is wired; evaluate on held-out
  iso spheres.
- Optional: `iso_force_fib` kept as the isotropy-optimal alternative base.
