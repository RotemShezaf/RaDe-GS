# Plan: Isotropic Sphere Track + PE Scaling + Proportional Patches (`sphere_iso_mm_80`) — 2026-07-25

Status: **DONE** (2026-07-26). Method approved at the Q43 checkpoint
(`iso_force_rand` @200, min-angle gate 25 deg); dataset generated, patched and
validated end-to-end. Final report:
[report_sphere_iso_track_2026-07-25.md](report_sphere_iso_track_2026-07-25.md).
Branch: `feat/sphere-iso` (branched after the 2026-07-25 repo cleanup commit).
Predecessors: [report_sphere_mesh_track_2026-07-16.md](report_sphere_mesh_track_2026-07-16.md),
[report_sphere_patches_2026-07-17.md](report_sphere_patches_2026-07-17.md).

## Goal

Three coupled changes, delivered as a NEW sibling track (existing `sphere_mm_80`
data/configs/models untouched):

1. **Isotropic sphere geometry** — a new `--base_mode` in the sphere generator
   producing highly isotropic meshes (hard per-level gate: edge-length CV < 10%)
   with distinct random connectivity per shape. Method chosen by benchmark
   (§Phase 1) between **icosphere + light Gaussian noise + pyacvd** (user's idea)
   and **spherical CVT/Lloyd** (proposed alternative).
2. **Geodesic PE input scaling** — `model.geo_pe_scale`: multiply the normalized
   `geodesic_center` scalar inside `GeodesicScalarEncoding` before the sinusoid.
   Float | `max_neighbors` preset | `learnable`. Absent key ⇒ 1.0 (byte-identical).
3. **Proportional patch sampling** — per-(shape,level) example counts split a
   fixed ~8M/ring total in exact proportion to the level's ACTUAL vertex count
   (no floor), replacing the flat 10k/level.

Dataset name: **`sphere_iso_mm_80`** (80 shapes × **12 levels**: the 10 doubling
levels 435200→850 **+ two new coarse levels 425 and 212**).

## Decision record (from the 50-question session)

### Geometry (Step 2)
- **Q1** Benchmark BOTH: (m1) spherical CVT/Lloyd on random points + convex-hull
  triangulation; (m4) icosphere base + light Gaussian noise + pyacvd. Small
  benchmark of isotropy + topology variance decides the production method.
- **Q2** Levels: keep 435200→850 doubling, ADD coarse 425 and 212 (12 levels).
- **Q3** Report ALL THREE isotropy metrics per level: CV (std/mean), max
  deviation from mean, max/min ratio — of edge lengths.
- **Q4** Edge length = ACTUAL mesh edge (Euclidean chord), not great-circle arc.
- **Q5** Sigma auto-tuned for the best isotropy↔topology-variety balance under
  the hard 10% CV gate; compared against spherical CVT in the benchmark.
- **Q6** Vertices EXACTLY on the unit sphere (radial re-projection, <1e-12) so
  analytic GT `d = arccos(u·v)` stays exact.
- **Q7** Distinct connectivity per shape REQUIRED; benchmark quantifies it
  (valence histograms, cross-seed edge-set overlap).
- **Q8** Per-shape `aspect` parameter dropped for this track.
- **Q9** Wiring: `--base_mode {uv,iso_icosphere,iso_cvt}` flag in
  `create_sphere_levels.py`/`sphere_mesh_lib.py`; output root
  `TrainData/Sphere/mesh_multilevel_iso/`; absent flag ⇒ byte-identical old path.
- **Q10** 80 shapes, seeds 0..79.
- **Q11** Levels independent per level (NOT nested) — same schema as sphere_mm_80.
- **Q12** Keep ALL v2 repair machinery (untangle/repair/keep_largest/gate/retries).
- **Q13** 128 analytic-FPS sources per level, independent, all 12 levels.
- **Q14** Gate policy: HARD-fail + retry on CV≥10%; HARD-fail on topology defects
  (non-manifold, holes, multi-component, winding) and off-sphere vertices;
  slivers always REPORTED; max-dev and max/min reported (warn-only).
- **Q15** Min-face-angle promoted to a HARD gate, threshold chosen from the
  benchmark (expected O(15–25°); noisy track was warn-only with 0.002° slivers).
- **Q16** Seed ⇒ byte-identical reproducibility kept (auto-tune results recorded
  in the manifest so regeneration replays them).

### PE scaling (Step 3)
- **Q17** Applied INSIDE `GeodesicScalarEncoding.forward` (model PE module).
- **Q18** Multiplies the `geodesic_center` PE input ONLY (sort order, features,
  labels, loss untouched).
- **Q19** Value: config float OR `learnable` scalar; presets; DEFAULT for new
  configs = `max_neighbors` (the SAVED cap, NOT the model cap).
- **Q20** Knob form: input multiplier only (`pe_periods` stays 10000).
- **Q21** Key: `model.geo_pe_scale` in the model YAML (saved to checkpoint).
- **Q22** Single scalar per model; the `max_neighbors` preset resolves per ring
  from the dataset config's saved cap (e.g. ring3→its saved cap, ring4→its).
- **Q23** ABSENT key ⇒ 1.0, byte-identical old behavior (strict opt-in); the new
  sphere-iso model configs set it explicitly.
- **Q24** Learnable variant: init = resolved preset value, softplus-positive,
  value logged during training.
- **Q25** Scale applies to the LOAD-NORMALIZED geodesic_center value (Stage-2
  normalization pipeline untouched).
- **Q26** Inference: checkpoint-driven, automatic in ModelHandler/propagator;
  conflicting manual override raises.
- **Q27** CLS/prefix-PE rule (2026-07-14) untouched — scaling affects neighbor
  tokens only.
- **Q28** Deliverables include new dataset configs + model configs + scripts for
  the new dataset; new-config deltas vs sphere_mm_80 = (1) geo_pe_scale init
  max_neighbors, (2) iso geometry route, (3) proportional level sampling,
  (4) the two new coarse levels.

### Proportional patches (Step 4)
- **Q29** Fixed TOTAL per ring split ∝ V: alloc(shape,level) = TOTAL × V_sl / ΣV.
- **Q30** TOTAL ≈ 8M examples/ring (parity with sphere_mm_80).
- **Q31** NO floor — pure proportionality (coarsest levels get tiny counts).
- **Q32** Allocation uses ACTUAL per-(shape,level) V (dirname count), not nominal.
- **Q33** Realized via per-level `num_iterations` = round(alloc/20); targets/iter
  stays 20 (approximation of exact ∝V accepted at rounding granularity).
- **Q34** Sampling unit unchanged: 4 random sources (of 128) × 20 targets/iter.
- **Q35** Repeated targets allowed (distinct (source,target) examples).
- **Q36** Recipe otherwise IDENTICAL to sphere_mm_80: `use_r1_min_val: true`,
  `geodesic_method: mmp`, `cap_drop_policy: farthest`, float32 merged `all/`
  file per ring, rings {2,3,4}.
- **Q37** Patches from the NEW iso geometry only (no sphere_mm_80 regen).
- **Q38** Names: dataset `sphere_iso_mm_80`; configs
  `DataSets/configs/sphere/mesh_multilevel_iso/`; models
  `models/configs/sphere/mesh_multilevel_iso/`; scripts `scripts/sphere_mesh/iso/`.
- **Q39** Caps RE-DERIVED on the new geometry: exact all-vertex ring-maxima scan
  (saved caps, 0 culling) + valid-neighbor-count analysis (~p99.9 → model caps),
  both including the two new coarse levels.
- **Q40** Both tracks kept on disk (~150 GB total sphere footprint accepted).

### Execution & validation (Step 5)
- **Q41** srun fan-out nodes AUTO-DETECTED free at launch (snode; exclude
  known-unmounted gipdeep1); chosen set printed before launching.
- **Q42** Concurrency: proven settings (16-way geometry; 26×8-thread patch slots,
  one job per (shape,level) — absorbs the proportional skew).
- **Q43** CHECKPOINT after the method benchmark: show isotropy/topology results +
  recommendation, WAIT for approval, then run geometry+patches unattended.
- **Q44** Task ends at validated dataset + ready-to-run train scripts/model
  configs (NO training launch).
- **Q45** Validation battery: (a) extended per-shape gate (all 80×12) with the
  new metrics/gates; (b) deep validate-geodesic skill on an 8-shape sample;
  (c) patch `validate_dataset.py` (widths/caps/NaN/labels/geo-cap monotonic);
  (d) NEW proportionality check (on-disk per-level counts == ∝V allocation).
- **Q46** Tests: (a) iso generation pytest (base construction, metrics, unit
  norm, reproducibility, gates); (b) PE-scale pytest (float/preset/learnable,
  absent⇒1.0 byte-compat, checkpoint round-trip, softplus positivity);
  (c) proportional loader/integration test.
- **Q47** Docs: this plan + final report; root/GenerateData/DataSets/models/
  scripts CLAUDE.md; DataSets + scripts READMEs; memory index.
- **Q48** Plan reviewed by the user BEFORE implementation (current stage).
- **Q49** Repo ordered & committed first (junk blobs quarantined to
  `_junk_blobs/`, heavy artifacts + NotebookLM auth profile gitignored), then
  branch `feat/sphere-iso`. DONE (commit e05d138).
- **Q50** Benchmark scale: ~5 seeds × 4 levels (435200, 27200, 850, 212), both
  methods; metrics: edge CV/max-dev/max-min, min face angle, valence histogram,
  cross-seed topology variance (edge-set overlap, valence-distribution distance),
  generation time → winner + auto-tuned sigma.

## Phases

### Phase 1 — Method benchmark (CHECKPOINT)
1. Implement in `sphere_mesh_lib.py`:
   - `build_icosphere_base(target_points)` — subdivided icosahedron ≥ target,
     light Gaussian noise (sigma from auto-tune loop), radial re-projection,
     `untangle_and_orient`; then pyacvd `cluster_to_target` (existing path).
   - `build_cvt_sphere(target_points, rng)` — random unit points → spherical
     Lloyd (weighted-centroid + re-project iterations) → convex hull → same
     repair/gate path. (scipy `ConvexHull`; no new deps.)
   - `edge_length_metrics(V, F)` — CV, max-dev, max/min of Euclidean edge lengths.
   - Sigma auto-tune: bisect the largest sigma with CV<10% at the gate margin;
     record per (shape,level) in the manifest.
2. Benchmark driver `scripts/sphere_mesh/iso/benchmark_iso_methods.py`:
   5 seeds × levels {435200, 27200, 850, 212} × {iso_icosphere, iso_cvt} →
   JSON + markdown table of all Q50 metrics.
3. **STOP: present results + method recommendation + proposed min-angle
   threshold; wait for user approval.**

### Phase 1 RESULTS (2026-07-25, 220/220 combos, gipdeep6/9/10/12, ~40 min)

Full tables: `TrainData/Sphere/_iso_benchmark/benchmark_summary.{md,json}`.
Worst-seed edge-length CV (gate < 0.10), 5 seeds, best knob per method:

| method | 435200 | 27200 | 850 | 212 | cross-seed edge overlap | min-angle worst |
|---|---|---|---|---|---|---|
| iso_cvt (Lloyd, m1 as specified) | 0.171 FAIL | 0.171 FAIL | 0.177 FAIL | 0.168 FAIL | 0.75 | 14-26 deg |
| iso_icosphere+pyacvd (m4 as specified) | 0.169 FAIL | 0.170 FAIL | 0.108 FAIL | 0.084 pass | 0.75-1.0 | 11-41 deg |
| **iso_force_rand @200** | **0.074 PASS** | **0.074 PASS** | **0.073 PASS** | **0.078 PASS** | **0.83** | **34-40 deg** |
| iso_force_fib @200 | 0.067 PASS | 0.067 PASS | 0.063 PASS | 0.075 PASS | 0.90 | 35-42 deg |

- Both ORIGINALLY SPECIFIED methods fail the mandated CV<10% gate at nearly
  all levels: pyacvd clustering intrinsically injects ~12-17% edge spread
  (even at sigma=0 on a perfect icosphere), and Lloyd-CVT from random points
  stalls in a glassy valence-defect state (val6~0.43) at CV~0.17 regardless
  of iterations.
- **force_relax_sphere** (DistMesh-style repulsive edge springs + hull
  re-triangulation, added per Q1's superior-alternative invitation) passes at
  EVERY level: from pure random init (`iso_force_rand`, maximal per-seed
  topology randomness - no deterministic backbone) worst CV 0.073-0.078;
  from jittered-Fibonacci init (`iso_force_fib`) worst CV 0.063-0.075 but
  higher cross-seed edge overlap (0.90 vs 0.83 - shapes share the lattice
  backbone).
- Sigma auto-tune (Q5) maps to the iteration knob for the force methods:
  **200 iters** (60 also passes for fib at CV<=0.083, 3x cheaper).
- Proposed min-angle HARD gate (Q15): **25 deg** (worst observed across all
  passing force combos: 31.4 deg).
- Cost at 435200: ~10 min/level/shape (force_rand@200), trivially srun-parallel.

**RECOMMENDATION: `iso_force_rand` @ 200 iterations** - the only candidate
meeting the CV gate at every level with seed-random topology by construction.
`iso_force_fib` kept as the isotropy-optimal alternative. AWAITING USER
APPROVAL (this is the Q43 checkpoint).

### Phase 2 — Geometry production (after approval)
- `--base_mode` + `--out_root` wiring; `LEVEL_TARGETS_ISO = [...doubling..., 425, 212]`.
- Gates per Q14/Q15; manifest `generator: sphere_mesh_lib v3-iso`.
- 80-shape srun fan-out (auto-detected nodes, 16-way), then validation:
  extended `validate_sphere.py` (edge metrics + hard gates) on 80/80,
  deep validate-geodesic 8-shape sample, aggregate report.

### Phase 3 — PE scaling (parallel with Phase 2)
- `GeodesicScalarEncoding(embed_dim, pe_features, pe_periods, scale=...)`;
  `geo_pe_scale` plumbed through `GaussianPatchTransformer.__init__`/args/
  config load/checkpoint save; `max_neighbors` preset resolved from the dataset
  config's saved cap for the trained ring; `learnable` → softplus parameter
  init at resolved preset; ModelHandler/propagator read it from checkpoint.
- pytest (Q46b) incl. absent-key byte-identity on an existing checkpoint config.

### Phase 2 RESULTS (2026-07-26)

- **Approved at the Q43 checkpoint: `iso_force_rand` @ 200 iters; min-angle
  hard gate 25 deg.**
- Phase 2a wiring (commit dd31c4b): `build_iso_base` / `build_level_iso` /
  `check_level_quality_iso` + CLI `--base_mode {uv,iso_force_rand,
  iso_force_fib}`, 12-level `ISO_TARGETS`, default iso out_root
  `TrainData/Sphere/mesh_multilevel_iso/`; uv path byte-identical (manifest
  included). 11 new pytest cases; full sphere suite 26 passed; byte-repro
  verified across runs.
- Phase 2c production (commit 77b332e launcher): 80 shapes x 12 levels on
  gipdeep6/9/10/12 (16-way srun). **80/80 manifests ok, 960/960 levels, 0
  retries (every level passed on attempt 0 => byte-reproducible), 25.5 CPU-h.**
  Isotropy across all 960 levels: edge-CV mean 0.0731 / max 0.0823 (gate
  0.10); min-angle min 31.54 deg / mean 38.4 (gate 25).
- Proportional allocation (Q29-Q33) computed on the ACTUAL dirname counts:
  sum V = 69,614,960; realized examples/ring = 8,000,000 exactly (drift
  +0.00%); iters 2501 (435200) -> 1 (212); 0 zero-allocation levels.
  `DataSets/configs/sphere/mesh_multilevel_iso/gaussian_sources/
  proportional_iters.json` + `spheres_all.txt`.
- `validate_sphere.py` extended with the iso hard gates (edge_cv +
  min_angle from the manifest gate values; manifest-driven, uv unchanged).

### Phase 4 — Proportional patch dataset
- Allocation utility + per-(shape,level) `num_iterations` in the launcher
  (`scripts/sphere_mesh/iso/generate_patches_perlevel.sh` + configs).
- Exact ring scan + valid-count analysis → saved/model caps → final configs
  (`_base_geo_iso.yaml` + combined, generated like sphere_mm_80).
- Generate (26×8-thread slots, auto nodes) → `combine_to_all.py` → f32 `all/`.
- Validate: `validate_dataset.py` + NEW proportionality check (Q45d).
- Model configs `combined_sphere_iso_mm_80_geo_ring{3,4}.yaml`
  (`geo_pe_scale: max_neighbors`) + tmux train scripts (NOT launched).

### Phase 5 — Docs & report
- Final report `plans/report_sphere_iso_track_2026-07-25.md`; CLAUDE.md/README
  updates; memory index update.

### Phase 4/5 RESULTS (2026-07-26)

- **Caps (Q39)**: saved 23/45/73 = EXACT ring maxima over all 960 levels
  (validate_sphere --ring_sizes; r1 max 7); model 16/34/57 = ~p99.9 of the
  valid-neighbour distribution (18.9M patches/ring, 12 shapes x 12 levels;
  >=99.87% of valid neighbours kept). Far tighter than noisy sphere_mm_80
  (38/71/108 / 16/34/58) - isotropy shrinks the irregular-vertex tail.
- **Patches**: 960 proportional jobs on 31 slots (gipdeep6/7/9/10/12),
  combine OK: EXACTLY 8,000,000 examples/ring, widths 121/231/371
  (= cap*5+6, 0 culling), float32, 23 GB total in `all/`.
- **Validation (Q45) - ALL PASS**:
  (a) 80/80 shapes, extended iso gate battery (incl. hard CV + min-angle);
  (b) deep 1M-triple geodesic check on 8 shapes (triangle + Euclid-LB at
      float32 rounding, 0 Inf/NaN) - `_deep_geodesic_8shape.json`;
  (c) validate_dataset.py: widths/dtype/NaN/labels/loader model-caps/geo-cap
      monotonicity - PASS (extended for proportional allocation);
  (d) proportionality: on-disk counts == allocation EXACTLY, all rings.
- **Model configs (Q28)**: `models/configs/sphere/mesh_multilevel_iso/`
  ring3+ring4 with `model.geo_pe_scale: max_neighbors`; train scripts
  `scripts/sphere_mesh/iso/train/`. NOT launched (Q44).
- geo_pe_scale implementation + 11-test pytest landed earlier (Phase 3).

## Risks / notes
- pyacvd on an icosphere base may still produce irregular valence (ACVD does not
  preserve the base's regularity) — exactly what the benchmark measures.
- Spherical Lloyd convergence at 435k points needs a vectorized implementation
  (kd-tree assignment or hull-neighbor averaging); budget ~minutes/level.
- Proportional counts make level_1 jobs ~50× the coarse jobs — per-(shape,level)
  fan-out load-balances; combine step unchanged.
- `arccos` clipping and f32 storage as in the existing track; MMP-on-sliver
  hazard should VANISH with the iso meshes (min-angle hard gate) — verify with
  the existing `_sliver_mmp_test.py` on the worst iso level anyway.
