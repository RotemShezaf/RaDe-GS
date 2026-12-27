# RaDe-GS — Geodesic Distance on Gaussian Splats

## Research Goal

Predict geodesic distances between 3D Gaussian splat centers using a learned Transformer, then propagate to all Gaussians via Fast Marching. The project is a research prototype — not a paper release, not production code.

The pipeline has two independent tracks:
- **Polynomial**: synthetic surfaces (Paraboloid, Saddle, HyperbolicParaboloid) for clean geometry
- **TOSCA**: real animal meshes (9 animals, 17 poses) for irregular/complex geometry

---

## Module Map

| Directory | Purpose | CLAUDE.md |
|-----------|---------|-----------|
| `GenerateData/` | Synthetic COLMAP datasets + GT geodesic computation on mesh | [CLAUDE.md](GenerateData/CLAUDE.md) |
| `DataSets/` | Training patch generation and loading (PyTorch datasets) | [CLAUDE.md](DataSets/CLAUDE.md) |
| `models/` | GaussianPatchTransformer training and architecture | [CLAUDE.md](models/CLAUDE.md) |
| `geodesic_propagation/` | Fast Marching inference using the trained model | [CLAUDE.md](geodesic_propagation/CLAUDE.md) |
| `sdf_analysis/` | Per-Gaussian SDF research: analysis, debug, and sweep scripts (experimental) | [CLAUDE.md](sdf_analysis/CLAUDE.md) |
| `scripts/` | Bash orchestration for all pipeline stages | [CLAUDE.md](scripts/CLAUDE.md) |
| `plans/` | Design plans — read before touching multi-step tasks | [CLAUDE.md](plans/CLAUDE.md) |
| `paper/` | **Git submodule** — the article's GitHub repository (synced with Overleaf). Only `generated/` and `experiments_report/` are written by tools; never edit `main.tex` | |
| `Gaussian_MAE/` | **Reference only** — copied from ShapeSplat repo for inspiration; do not run |
| `train.py`, `render.py` | Original RaDe-GS Gaussian splatting training (forked, may be modified) |
| `calculate_sdf.py`, `calculate_centers_sdf.py` | Per-Gaussian SDF computation (pipeline entry-points; see `sdf_analysis/`) |
| `scene/`, `gaussian_renderer/`, `arguments/` | RaDe-GS core (fork base) |

---

## TOSCA Mesh-Vertex Track (pure geometry)

A third track (alongside Polynomial and the Gaussian-based TOSCA track): predict
geodesics on **mesh vertices** directly, with **xyz-only** features (no Gaussian
splatting, no rendering, no embedding). Per shape, the butterfly mesh is
CGAL-remeshed to a ~2M-vertex **level 0**, then nested-decimated to levels 1-6
(160k…5k) where each level's vertices are a strict subset of the level above.
GT geodesics are computed once (exact VTP) on level 0 and transferred to all
levels by index subsetting. Neighborhoods use **mesh topology** (ring-1 =
1-ring), selected via the dataset config flag `input_type: mesh`.

- Build + geodesic: `GenerateData/tosca_mesh/` (see [CLAUDE.md](GenerateData/CLAUDE.md))
- Orchestration: `scripts/tosca/subdivide_mesh/` (no benchmark/remesh/render stages)
- Dataset / KNN / configs: [DataSets/CLAUDE.md](DataSets/CLAUDE.md) (`input_type: mesh`)
- Inference: [geodesic_propagation/CLAUDE.md](geodesic_propagation/CLAUDE.md) (`faces` + `input_type=mesh`)
- Data: `TrainData/TOSCA/mesh_multilevel/<shape>/level_<N>_v<count>/`

---

## Sphere Mesh-Vertex Track (analytic geodesics, 2026-07-16)

A fourth track: 80 noisy **unit-sphere** meshes (`sphere0..sphere79`, seed = shape
index) with **analytic** great-circle GT `d = arccos(u.v)` - no VTP, no L0, no
transfer. Per shape, 10 INDEPENDENT pyacvd (ACVD) levels (435200 -> 850, pure
doubling, +-2%, **NOT nested**); every vertex lies on the unit sphere to <1e-12
(float64 `mesh.ply`). 128 analytic-FPS sources per level (independent per level;
`source_level0_indices` = nearest finest-level vertex, bookkeeping only, no
`bary_map.npz`). Downstream it is the same `input_type: mesh` pipeline.

- Generation: `GenerateData/sphere_mesh/` (`create_sphere_levels.py`; tests via
  `pytest GenerateData/sphere_mesh/tests/`)
- Orchestration + validation: `scripts/sphere_mesh/` (`generate_spheres_tmux.sh`,
  `validate_sphere.py` [`--ring_sizes` = exact cap scan], `validate_spheres_tmux.sh`,
  `aggregate_sphere_report.py`, `make_selectors.py`)
- Configs: `DataSets/configs/sphere/mesh_multilevel/` (saved caps = EXACT dataset-wide
  ring maxima r2=38 r3=71 r4=108, 0 culling; model caps 16/34/58 = ~p99.9 valid)
- Data: `TrainData/Sphere/mesh_multilevel/sphere<i>/level_<N>_v<count>/`
- **Training patches (2026-07-17):** `sphere_mm_80` — mesh-vertex patches (mmp
  geodesic_center PE, `use_r1_min_val: true`, ~8.0 M examples/ring, float32, one merged
  `all/` file/ring) via `scripts/sphere_mesh/patches/` + `.../train/`; models
  `models/configs/sphere/mesh_multilevel/`. See DataSets/CLAUDE.md `sphere_mm_80`.
- **Isotropic sibling `sphere_iso_mm_80` (2026-07-26):** `--base_mode iso_force_rand`
  (force relaxation, hard CV<10% + min-angle≥25° gates, 12 levels incl. 425/212,
  exact counts, 0 retries) + PROPORTIONAL patches (8.0M/ring ∝V) + `model.geo_pe_scale`
  (geodesic_center PE input multiplier: float | max_neighbors | learnable; absent ⇒ 1.0).
  Data `TrainData/Sphere/mesh_multilevel_iso/` + `.../gaussian_patches/sphere_iso_mm_80/`;
  scripts `scripts/sphere_mesh/iso/`. See `plans/report_sphere_iso_track_2026-07-25.md`.
- **FLOAT64 + V⁴ sibling `sphere_iso_mm_80_f64_k4` (2026-07-31):** same iso geometry,
  four deltas — (1) **`dtype: float64`** (opt-in dataset-config key, absent ⇒ f32
  byte-identical) runs the WHOLE pipeline float64: gt `dvert` upgraded to f64 in place
  (`scripts/sphere_mesh/iso/upgrade_dvert_f64.py`, analytic recompute, verify-before-write),
  f64 patches (~46 GB), f64 loader tensors, model per `model.compute_dtype`
  (`float64` = full f64 model, **12.4× slower** on gipdeep GPUs; `float32` =
  boundary-cast mode — f64 data/normalization/loss, f32 model, **1.01× = free**;
  see `plans/benchmark_dtype_f64_k4_2026-07-31.json`); (2) **`proportional_power: 4`**
  — examples ∝ V⁴, EXACT no floor (levels 1–4 get 4687/293/18/1 iters per shape,
  levels 5–16 get 0), via `compute_proportional_iters.py --power`; (3) selector =
  levels 1..16 × `sphere0..79` ONLY (**`sphere80..99` are EVAL-ONLY**);
  (4) **`geo_center_norm_scale: max_neighbors`** (D6, 2026-08-01) — the geo-PE
  factor (saved ring cap) is applied to the `geodesic_center` column at Stage-2
  normalization IN FLOAT64 (before any model boundary cast, inverse at denorm;
  load-time, no patch regen) and the model `geo_pe_scale: learnable` init
  resolves to 1.0 (dataset-aware `resolve_geo_pe_scale`, double-scaling guard).
  Configs
  `DataSets/configs/sphere/mesh_multilevel_iso_f64_k4/` + models
  `models/configs/sphere/mesh_multilevel_iso_f64_k4/` (ring4 f64 / ring4_f32c /
  ring3); scripts `scripts/sphere_mesh/iso_f64_k4/`.
  See `plans/plan_sphere_iso_f64_k4_2026-07-31.md`.
- **LOG-ladder allocation study `sphere_iso_log` (2026-08-05):** NEW geometry
  `TrainData/Sphere/mesh_multilevel_iso_log/` — 100 iso_force_rand spheres × **16
  levels LOG-spaced 6800→14** (old level-7→level-16 range, inclusive, ratio ≈1.51;
  1600/1600 gates PASS), dvert f64 AT BUILD (`--dvert_dtype float64`), caps
  re-derived (saved 22/44/72 exact / model 17/35/60 p99.9). FOUR patch datasets
  `sphere_iso_log_mm_80_{uniform,k1,k2,k4}` differ ONLY in allocation power
  (∝V⁰/V¹/V²/V⁴, 8M/ring, no floor: k2 zeroes levels 12–16, k4 levels 7–16) with
  **`num_sources: 1`** (allocation JSONs use the num_sources-aware effective
  examples/iter = min(20, V−1)); four 2-LAYER ring-4 boundary-cast trainings
  (`models/configs/sphere/mesh_multilevel_iso_log/`) launched on gipdeep13
  2026-08-05. Scripts `scripts/sphere_mesh/iso_log/`. See
  `plans/plan_sphere_iso_log16_2026-08-04.md`.
- **ICML experiments on `sphere_iso_log` (2026-11-16 → 24, DONE):** all runs finished and
  evaluated — 4 transformers (∝V⁰/V¹/V²/V⁴), 6 Huberman `deep_solver` trainings (ring 3 ×
  {V⁴, uniform}, ring 4 × {uniform, V¹, V², V⁴}; floors AND `--no_floor`), W&B dataset-size
  sweep `ugef7aja` (14/14). Supervisor write-up:
  `report_presentation/experiments_report_2026-11-24/report.pdf` (rebuild:
  `scripts/sphere_mesh/iso_log/report/build_experiments_report.py`); project record
  `plans/report_sphere_icml_experiments_2026-11-16.md`; **next round starts from
  `plans/handoff_sphere_next_round_2026-11-24.md`**. Registry of experiments:
  `scripts/sphere_mesh/iso_log/EXPERIMENTS.md`. QOS `fourgpu` (max 4 GPUs) ⇒ shared 1-GPU
  host allocations (see scripts/CLAUDE.md).
- **Paper material — `geodesic-paper-report` skill (2026-11-17/24):** paper tables / figures /
  number macros for spheres + TOSCA* come from ONE registry,
  `report_presentation/paper_registry.yaml`, into `report_presentation/paper_generated/`
  (`generated/` + a tectonic-compiled preview `main.pdf`) and into the PAPER repository —
  the GitHub repository Overleaf syncs with, git submodule **`paper/`** (user 2026-11-29):
  `generated/` + `experiments_report/` (the supervisor report, self-contained) are committed
  on its `main` branch and pushed (`overleaf_push: main`; the article `main.tex` is never
  edited); the user then clicks *Menu → GitHub → Pull GitHub changes into Overleaf*. See
  `plans/plan_overleaf_github_submodule_2026-11-29.md`. **User decisions (2026-11-24):** THE Huberman baseline STAYS ring-3 V⁴
  (`main_huberman: hub_k4_r3`; the paper's support) with the other variants in the V^k figure;
  orders carry **± = standard error of the slope** and the all-levels order is the main number
  (the asymptotic range, which excludes the collapse jump, is secondary); a **model table**
  (registry `models:`) is generated from facts MEASURED on each checkpoint by
  `scripts/sphere_mesh/iso_log/tables/collect_models.py`. The early-stopped ring-4 run
  (`..._deep_ring4_f32c_earlystop69`) is never shown in the paper. TOSCA is marked `*`.
- **Precision-limit check (2026-11-24):** `scripts/sphere_mesh/iso_log/analysis/precision_limit.py`
  (+ `.yaml`: add a curve to add a range) tests the article's attainable-order formula and
  the Appendix-B error model `α h^p + β h^-s` on the log and doubling ladders (plug-in,
  assumptions, common ε, joint fits, sub-ranges, forecasts for float16/float64 and planned
  ladders). Result: common ε = 6.7e-7; a shared floor term fits both ladders (s ∈ [½, 1]);
  NOT yet shown that the floor is round-off (the network was float32 in every run).
- **Experiment plan E1–E3 — `geodesic-experiment-run` skill (2026-12-17 → 21, DONE):** the
  experiments of `experiment_plan.tex` (edited by the user in the paper repository; never by
  tools) are run from ONE registry, `scripts/sphere_mesh/iso_log/experiment_plan.yaml`
  (models, evaluation sets, items, GPU host slots), by
  `python ~/.claude/skills/geodesic-experiment-run/scripts/exp_run.py --stage status|prepare|launch|monitor|collect [--only E2,E3] [--dry_run] [--relaunch]`.
  Results → `report_presentation/experiments_E1_E3_2026-12/` (`results.json`, figures, generated
  tables + macros, two notes); checkpoints / eval trees under `…/mesh_multilevel_iso_log_plan/`.
  **Findings:** below the trained range the main V⁴ model stops converging (order 0.07 ± 0.07 to
  h_min/16); the signed error is c(h) + a·d with a → −9.2e-6. Of five new trainings only **E2c
  (uniform data, loss weight h⁻⁴)** is worth keeping: 2.06e-5 at h_min (main 1.41e-5), 1.22e-5 at
  h_min/8, order 2.25 ± 0.04 over all 24 levels. A 1 % floor (E2a), the h embedding (E2b), a
  bounded FMM correction (E3a) and the additive factorisation u = |x−x₀| + u₁ (E3b: accurate per
  update, unstable in propagation) are all worse. Four of the five trainings were resumed after
  preemption (schedule rebuilt). Record: `plans/report_experiment_run_E1_E3_2026-12-17.md`;
  scripts + new config keys: `scripts/sphere_mesh/iso_log/plan/README.md`; supervisor report
  Section 6.4 (18 Dec) and 6.5 (21 Dec). **User rule (2026-12-21):** new results go into the
  supervisor report with a dated remark of what changed (`\upd…` macros, `% [updated DD.MM]`).
- **Why the h embedding fails below the trained range (2026-12-22, diagnosis; no training):** on
  unit spheres the embedded `h_local` equals mesh size × curvature, so the network takes a term
  ∝ h² (the curvature term) from the embedding instead of from the patch. Evidence: with h frozen
  at h_min the slope of the signed error is `A·(1 − (h/h_min)²)` in five models (E1 and E1L share
  A = 1.66e-4 = 0.077·h_min²); inside the range one update of E1 changes by
  `0.278·(h_fed² − h²)·h`; **radius test** — E1 on the h_min spheres with
  `--h_override 0.0658 --out_suffix _sqrt2` (= √2·h_min, a trained value) gives slope 1.68e-4
  (predicted 1.66e-4) and an error 18× the model's own. Below h_min nothing constrains the term
  (E1 turns round, E1ft falls ∝ ln h, E1L ends below zero). NOT the cause: the zero last layer,
  the vector's scale, the injection point. Side defect: `GaussianPatchTransformer._init_weights`
  re-initializes the embedding's first layer (std 0.02) and the wavelengths 12–96 exceed the span
  of ln h, so e(h) is one direction, affine in ln h. **Consequence:** absolute h is not a variable
  of the scale-normalized local problem — an h input in mesh units learns the training radius;
  use dimensionless inputs (ratios to the mean edge length). Untested: the same model with the
  embedded h multiplied by a random factor per example. Scripts:
  `scripts/sphere_mesh/iso_log/analysis/hemb_{inspect_weights,signed_profile,fed_h_response,report_numbers}.py`
  (the last writes `analysis/numbers_hemb.tex` + two tables of the report) and
  `scripts/sphere_mesh/iso_log/haber/fmm_below_range.py` (FMM on the 31 resolutions of the
  report's Figure 6, from the evaluations' source; V = 1,740,800 needs ~10 GB — run it with
  `srun --mem=64G`, not on the login node). Supervisor report Section 6.3, point 5 (22 Dec).
- Plan/report: `plans/{plan,report}_sphere_mesh_track_2026-07-16.md`,
  `plans/plan_sphere_patches_2026-07-17.md`,
  `plans/{plan,report}_sphere_iso_track_2026-07-25.md`,
  `plans/plan_sphere_iso_f64_k4_2026-07-31.md`,
  `plans/plan_sphere_iso_log16_2026-08-04.md`

## Real-shape Mesh-Vertex Tracks: SMAL_r and FAUST_r (both DONE) — 2026-12-23 / 25

Datasets "exactly like `tosca_log_v2`" for experiment E5 (Appendix F of the experiment plan): low-resolution
meshes (SMAL_r 49 animals of 8 species, FAUST_r 100 humans; from the URSSM bundle, research licences) →
butterfly ×4 + CGAL isotropic remesh to a ~2 M-vertex **level 0** → halving ladder (3 extra levels
1.74 M / 870 k / 435 k, then 217,600 … 3,400) → 64 FPS sources → exact VTP distances on level 0
(source-parallel chunks) → index transfer → **16-level log ladder 217,600 → 850** (TOSCA targets).
Shape names `smal<species><n>` / `faust<n>`; splits SMAL_r 29 train / 20 held-out (cougar, hippo, horse),
FAUST_r 80 / 20.

- **Status:** SMAL_r **49/49 built and validated** (2026-12-23; 5 shapes carry one shortcut edge on an
  unused extra level, recorded in `_status/<shape>.json`; 2 log ladders have one retried level off the
  target count, as TOSCA centaur5 / michael12). FAUST_r **100/100 built and validated** (2026-12-25; 0 defect
  levels; faust22 log level 13 = 2,500 vertices instead of 2,577, a retried level); its v2 root (147 GB) is on
  the netapp share behind the same kind of symlink, its log ladder (19 GB) in home. Fresh `validate_l0_v2`
  200/200 ALL PASS + integrity sweep CLEAN 100/100 (`TrainData/FAUST_r/_validation/`).
- **Figure-5 replication on SMAL_r (2026-12-23 → 25, DONE):** dataset `smal_log_v2_k4` = the `tosca_log_v2_k4`
  recipe on the 29 training shapes (caps 103/166 → 39/67; patches on the netapp share behind
  `TrainData/datasets/gaussian_patches/smal_log_v2_k4`); ours (2-layer ring 4) and Huberman (ring 3) trained with
  the TOSCA hyper-parameters, checkpoints `checkpoints/smal_r/mesh_multilevel_log_v2/smal_log_v2_k4_{geo_ring4,deep_ring3_f32c}/`
  (kept for E5 transfer). On the 20 held-out shapes of three UNSEEN species ours is 1.35–2.3× below Huberman at all 16
  levels and below the exact polyhedral distances on 14/16; orders 1.80 ± 0.05 vs 1.64 ± 0.05. Supervisor report
  Section `sec:upd-smal` (`\upde`, 25 Dec), registry rows `sl_ours`/`sl_hub`. Generators, chain, watchdog:
  `scripts/real_shapes/log_v2_experiment/` (`--dataset SMAL_r|FAUST_r`; FAUST_r not run). Record:
  `plans/report_smal_log_v2_fig5_2026-12-23.md`.
- **Data:** `TrainData/SMAL_r/mesh_multilevel_log_v2/<shape>/level_<1..16>_v<count>/` (home, 9 GB;
  `level_0_v*` is a symlink into the v2 root) and
  `TrainData/SMAL_r/mesh_multilevel_subset_cascade_ladder_rf_v2/` — a **symlink to
  `/mnt/gipnetapp_public/rotem.shezaf/TrainData/SMAL_r/...`** (71 GB; the home quota killed the first
  build; the netapp share is mounted on every gipdeep node, 450–600 MB/s, but has NO symlinks, so only
  the big root lives there). Inputs `TrainData/<D>/processed/`, `shapes.txt`, `splits/`.
- **Scripts:** `scripts/real_shapes/` (README there): `run_all.sh` (three phases in tmux,
  `DATASETS=SMAL_r`), `run_pipeline.sh` / `run_shape.sh` (resumable, one srun per shape), `gate.py`,
  `check_parts.py` (**run before any resume** — a quota failure leaves TRUNCATED part files and 0-byte
  JSONs, not missing ones), `aggregate_status.py`, `revalidate_all.sh` (big-memory nodes only: the v2
  validator holds ~13 GB and was OOM-killed on gipdeep6), `integrity_sweep.py`. Level-0 / ladder /
  VTP / log-ladder code is the TOSCA v2 code (`scripts/tosca/subdivide_mesh/`).
- Plan / report: `plans/plan_faust_smal_log_v2_2026-12-20.md`, `plans/report_faust_smal_log_v2_2026-12-20.md`.

## Full Pipeline (End-to-End)

```
1. Render COLMAP dataset (GenerateData/)
   GenerateRawPolynomialMesh.py  →  create_synthetic_colmap_dataset_from_mesh.py
   OR preprocess_tosca.py  →  create_synthetic_colmap_dataset_from_mesh_tosca.py

2. Train Gaussian splatting (train.py)
   Output: TrainData/…/output/point_cloud/iteration_45000/point_cloud.ply

2b. [Optional] Compute per-Gaussian SDF (calculate_sdf.py)
    Estimates signed distance from each Gaussian center to the implicit surface.
    Output: …/output/point_cloud/iteration_45000/centers_sdf.ply
    See sdf_analysis/ for analysis and sweep scripts.

3. Compute GT geodesic on GT mesh (GenerateData/)
   compute_gaussian_geodesic_distances[_tosca].py
   Output: …/geodesic_distance/gt_geodesic.npz   (or mmp_debug/ for TOSCA)

4. Generate training patches (DataSets/)
   create_gaussian_training_patches.py  [or create_tosca_training_patches.py]
   Output: TrainData/datasets/gaussian_patches/new_data_4_sources/…/*.npz

5. Train transformer model (models/)
   python models/train_gaussian_patch_transformer.py \
       --train_config models/configs/new_data_4_sources/combined_polynomial_ring3.yaml

6. Run FM inference (geodesic_propagation/)
   python -m geodesic_propagation.evaluate_geodesic …
   OR use create_propagator() API
```

---

## Key Data Paths

All large data lives outside the repo:

| What | Path |
|------|------|
| Polynomial GT (Gaussians + geodesic) | `TrainData/Polynomial/SyntheticColmapData/blue_texture/<Surface>/<level>/output/` |
| TOSCA GT (current active dataset) | `TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/<shape>/high_res_subdivide_butterfly_3/light_0/sweep_uXX/` |
| Training patches (4-source, current) | `TrainData/datasets/gaussian_patches/new_data_4_sources/` |
| Training patches (1-source, older) | `TrainData/datasets/gaussian_patches/new_dataset_1_source/` |
| Sphere mesh track (analytic GT) | `TrainData/Sphere/mesh_multilevel/sphere<i>/level_<N>_v<count>/` |
| Active TOSCA shapes list | `DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt` |

`sweep_uXX` = best benchmark sweep index chosen per shape (see `scripts/tosca/benchmark/benchmark_tmux_ncc3d.sh`).

---

## Compute Infrastructure

- **Cluster**: University HPC (`gipdeep` nodes). Check available nodes: `snode`
- **GPU quota**: the account QOS is `fourgpu` — at most **4 GPUs allocated at once** (extra jobs pend with `QOSMaxGRESPerUser`). Share a GPU between several small jobs inside one allocation instead of one `srun` per job (see scripts/CLAUDE.md).
- **Preemption**: jobs in the default `all` partition can be preempted by the node owners' higher-priority partitions (`preempt/partition_prio`); interactive `srun --pty` jobs are killed, not requeued. Long runs need a watchdog / restart path (see scripts/CLAUDE.md).
- **Home quota**: the home directory has a per-user quota and no tool to read it; when it fills, every job dies with `Errno 122 Disk quota exceeded` (2026-12-20). Progress-bar logs are the cheap space to free. Do not test head-room with multi-GB files while jobs run (see scripts/CLAUDE.md).
- **Node choice (user, 2026-12-18)**: take the free GPU on the highest-numbered gipdeep node; use the 4-GPU quota before sharing a GPU. gipdeep14 is not in partition `all`.
- **Conda env**: `geo_splat` (activate before any Python/bash scripts)
- **Primary GPU node for benchmarks**: `gipdeep10` / `gipdeep12`
- **SLURM session pattern**: most scripts accept `--node`, `--gpus`, `--cpus`, `--time`, `--dry_run`
- **tmux sessions**: scripts auto-create or accept `--session`; attach with `tmux attach -t <session>`
- **Dev environment**: VSCode via Remote Desktop to `gipdeep` (Linux). Use `srun` for GPU jobs or heavy/slow scripts; light scripts can run directly on the login node.
- **No sudo access**: Cannot use `apt-get` or any `sudo` commands. Use `conda install` for system-level packages.
- **NotebookLM + MCP**: Integrated for research assistance. MCP server registered in `~/.claude/settings.json`.
  - CLI: `/home/rotem.shezaf/miniconda3/bin/notebooklm` (v0.4.1, conda base env)
  - MCP server: `/home/rotem.shezaf/miniconda3/bin/notebooklm-mcp` (stdio mode, auto-started by Claude Code)
  - Auth session: `~/.notebooklm/profiles/default/storage_state.json` (expires ~30 days)
  - To refresh auth: run `notebooklm login` on **local computer**, then `scp` the `storage_state.json` to the server at the path above.

---

## Important Conventions

### Plan Policy
**Before making any change that touches more than one file or has more than two steps:**
1. Ask if a plan is wanted.
2. Create a plan file in `plans/` (see [plans/CLAUDE.md](plans/CLAUDE.md)).
3. Keep the plan updated as decisions are made.
4. Create a final report when the plan is done.
5. Ask if relevant READMEs and CLAUDE.md files should be updated.

### Suspicious Data Policy
If any data looks wrong (unexpected file sizes, NaN/inf counts that regressed, missing files, mismatched counts), **stop and report before proceeding**.

### Validation After Geodesic Work
After any mesh repair, MMP computation, or gt_geodesic.npz change, run:
```bash
python scripts/tosca/subdivide/geodesic/step7b_validate_2026-05-22.py --subdir geodesic_distance
```
Expected: 0 sentinel rows for non-gorilla shapes; gt_geodesic.npz symmetric.

### Clickable Code References
When asking questions or pointing to code, always use clickable markdown links:
- Files: `[filename.py](path/to/filename.py)`
- Specific lines: `[filename.py:42](path/to/filename.py#L42)`
- Ranges: `[filename.py:42-51](path/to/filename.py#L42-L51)`
- Directories: `[path/to/](path/to/)`

This allows seamless navigation in VSCode and other IDEs.

### Clickable Checkbox Questions
Always ask questions using clickable checkboxes/interactive options, even for simple yes/no questions. Use the AskUserQuestion tool with explicit options instead of free-form responses. This provides a better user experience and creates a clear record of decisions.

---

## Active vs Deprecated Code

| Code | Status |
|------|--------|
| `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/` + `models/configs/subdivide_mesh/v2_mmp/` | **Active** — `tosca_mm_clrf_v2_84_mmp` (2026-07-15): v2 geometry, EXACT mmp geodesic PE, saved-vs-model cap split (saved 59/119/200 = absolute max ⇒ 0 culling; model 24/48/83 at load after dropout), 84 shapes × 9 levels. Supersedes `mesh_multilevel_clrf_tight` (which culled 7.7% of ring-4 patches at generation) |
| `mesh_multilevel_clrf_v2_mmp_r1min/` + `models/.../v2_mmp_r1min/` | **Active** — `tosca_mm_clrf_v2_84_mmp_r1min` (2026-07-16): sibling of v2_84_mmp with `use_r1_min_val: true` so dropout protects the geo-min anchor (r1_min is dropout-only, NOT a model feature); dropout p0.5/ratio1.0; built via per-(shape,level) fan-out |
| `GenerateData/sphere_mesh/` + `DataSets/configs/sphere/mesh_multilevel/` + `scripts/sphere_mesh/patches/` | **Active** - sphere mesh-vertex track (geometry 2026-07-16, `sphere_mm_80` PATCHES 2026-07-17): 80 noisy unit spheres × 10 independent pyacvd levels (435200→850), ANALYTIC geodesic GT, 128 sources/level; validated 80/80. Patches: mmp geodesic_center PE, `use_r1_min_val: true`, saved caps 38/71/108 (0 culling) / model caps 16/34/58 (~p99.9 valid), ~8.0 M examples/ring, float32 |
| `--base_mode iso_force_rand` + `DataSets/configs/sphere/mesh_multilevel_iso/` + `models/configs/sphere/mesh_multilevel_iso/` + `scripts/sphere_mesh/iso/` | **Active** - `sphere_iso_mm_80` (2026-07-26): ISOTROPIC sibling track — 80 force-relaxed spheres (DistMesh-style, random init, HARD gates edge-CV<10% + min-angle≥25°) × 12 levels (+coarse 425/212), 960/960 attempt-0, worst CV 0.082; PROPORTIONAL patches (8.0M/ring exactly, ∝V, iters 2501→1); saved caps 23/45/73 / model 16/34/57; model configs set `geo_pe_scale: max_neighbors`. Validated end-to-end (80/80 + deep + dataset + proportionality). See `plans/report_sphere_iso_track_2026-07-25.md` |
| `dtype: float64` + `proportional_power` + `DataSets/configs/sphere/mesh_multilevel_iso_f64_k4/` + `models/configs/sphere/mesh_multilevel_iso_f64_k4/` + `scripts/sphere_mesh/iso_f64_k4/` | **Active** - `sphere_iso_mm_80_f64_k4` (2026-07-31): FLOAT64 + V⁴ sibling of `sphere_iso_mm_80`. `dtype` (dataset config, opt-in) = float64 through gen→combine→loader→train→inference; `model.compute_dtype` picks full-f64 model (12.4× slower) vs boundary-cast f32 model (free); `proportional_power: 4` = examples ∝ V⁴ EXACT/no-floor (only levels 1–4 carry data); gt dvert upgraded to f64 in place (all 100 spheres × 16 levels); spheres 80–99 EVAL-ONLY. See `plans/plan_sphere_iso_f64_k4_2026-07-31.md` |
| `TrainData/Sphere/mesh_multilevel_iso_log` + `DataSets/configs/sphere/mesh_multilevel_iso_log_{uniform,k1,k2,k4}/` + `models/configs/sphere/mesh_multilevel_iso_log/` + `scripts/sphere_mesh/iso_log/` | **Active** - `sphere_iso_log` (2026-08-05): allocation-power study on a 16-level LOG ladder (6800→14, ratio 1.51, 100 spheres, dvert f64 at build, 1600/1600 gates PASS); caps re-derived 22/44/72 saved / 17/35/60 model; 4 datasets ∝V⁰/V¹/V²/V⁴ (8M/ring, num_sources 1, f64; validate + proportionality PASS ×4); 4 2-layer ring4 f32c trainings launched on gipdeep13. See `plans/plan_sphere_iso_log16_2026-08-04.md` |
| `models/deep_accurate_solver.py` + `model.architecture: deep_solver` + `models/configs/sphere/mesh_multilevel_iso_log/*_deep_ring4[_f32c].yaml` + `scripts/sphere_mesh/iso_log/eval/` | **Active** — `DeepAccurateSolver` (2026-09-18): replication of the Huberman/Bracha/Kimmel local solver (arXiv:2602.22275v1 Fig. 3 — residual point-MLP → max pool → MLP head, Table-4 presets) selectable next to the transformer everywhere (trainer, ModelHandler, FM, both eval CLIs); 8 iso_log configs (f64 + f32c × 4 variants) PREPARED, not launched; `run_eval_propagation.py --no_floor` = paper Algorithm 1. See `plans/{plan,report}_deep_accurate_solver_2026-09-18.md` |
| `scripts/sphere_mesh/iso_log/{tables,sweep,analysis,report}/` + `EXPERIMENTS.md` + `report_presentation/{icml_tables,experiments_report_2026-11-24}/` + `train/train_and_eval_chain.sh` + `eval/eval_checkpoint_fleet.py` | **Active** — sphere ICML experiments (2026-11-16 → 24, runs DONE): generated tables, Huberman baseline (ring 3/4 × allocations, floors + `--no_floor`), W&B dataset-size sweep `ugef7aja`, verified model table (`tables/collect_models.py`), precision-limit check (`analysis/precision_limit.py`), supervisor report PDF (`report/build_experiments_report.py`). Next round: `plans/handoff_sphere_next_round_2026-11-24.md` |
| `geodesic-experiment-run` skill + `scripts/sphere_mesh/iso_log/experiment_plan.yaml` + `scripts/sphere_mesh/iso_log/plan/` + `report_presentation/experiments_E1_E3_2026-12/` | **Active** — experiment plan runner (2026-12-17): registry of E1–E6, shared 1-GPU hosts within the 4-GPU limit, launch / monitor / relaunch after preemption / collect. E1–E3 DONE 2026-12-21 (`plans/report_experiment_run_E1_E3_2026-12-17.md`); E4–E6 are in the registry, not run |
| `scripts/real_shapes/` + `TrainData/{SMAL_r,FAUST_r}/` (log_v2 in home + v2 root on netapp) | **Active** — SMAL_r (2026-12-23, 49/49) and FAUST_r (2026-12-25, 100/100) mesh-vertex datasets like `tosca_log_v2`, validated; `log_v2_experiment/` = Figure-5 replication on SMAL_r (DONE 2026-12-25). See the "Real-shape Mesh-Vertex Tracks" section |
| `models/configs/new_data_4_sources/` | **Active** — current primary experiment |
| `models/configs/new_data_4_sources_uniform/` | **Active** — compared vs above |
| `models/configs/combined_polynomial_ring3.yaml` | **Active** — main combined config |
| `Gaussian_MAE/` | **Ignore** — reference copy, not integrated |
| Old polynomial scripts (non-`new_data_*`) | **Outdated** — superseded by `new_data_4_sources` |
| TOSCA pipeline without `_subdivide_butterfly_3` | **Outdated** — subdivision is required for geodesic quality |
| Some `scripts/tosca/*/validate_*.py` | **May be unmaintained** — verify before trusting |
| `GenerateData/tools/butterfly_embed.py` (`--embed_method butterfly`) | **Opt-in, NOT default** — tested vs isotropic 2026-06-24, lost on slivers (kept for reference) |
| `tosca_<animal>_ncc_3d_new.txt` | **Active** — Phase-1 quality-accepted NEW sweeps (distinct from `_sdf` SDF-track lists) |
| `embed-geodesic-pipeline` skill | **Active** — 4-stage embed→validate→geodesic→validate driver |
| `geodesic-paper-report` skill + `report_presentation/paper_registry.yaml` + `report_presentation/paper_generated/` | **Active** — paper tables/figures/number macros (spheres + TOSCA*) → `generated/` (+ `experiments_report/`) in the paper repository = submodule `paper/` (Overleaf's GitHub repository; committed on `main` and pushed, user 2026-11-29) with a tectonic compile check; stages `coverage \| generate \| publish`, `--dry_run`; orders ± standard error; float64/float32 table; model tables verified on the checkpoints; main Huberman baseline = ring-3 V⁴ (user 2026-11-24) |
| `geodesic-viz-report-mesh` skill | **Active** — mesh-track (clrf) report: VTP/FMM/heat baselines per level + convergence graphs + surface heatmaps + tables + docx (2026-07-09) |
| `report_presentation/notebooklm_2026-05-28/seventh_version_report.*` + `presentation_v7.*` | **Active** — current status report/deck (v7, 2026-07-13, mesh track headline); rebuild via `build_docx_v7.py` / `edit_pptx_v7.py`; PDFs via `~/apps/libreoffice/opt/libreoffice26.2/program/soffice` |

---

## Non-Obvious Design Decisions

- **Euclidean seeding for ring-1 source neighbors**: The FM propagator does NOT use the model for the immediate ring-1 neighbors of each source. Near the source, Euclidean ≈ geodesic (0–3% error), and the model is unreliable with only 1 visited neighbor. See `geodesic_propagation/debug/DIAGNOSIS.md`.
- **Two-stage normalization**: Stage 1 happens at patch generation time (geodesic shift + spatial scaling); Stage 2 at loading time (min-max, xyz centering, max-dist scaling). Both must be consistent between training and inference or predictions will be wrong.
- **SparseContextDropout with `use_r1_min`**: The dropout filter only removes neighbors with geodesic ≥ `r1_min_val` (minimum geodesic among ring-1 neighbors of the target point). This ensures training always keeps the closest-ring context, matching the FM scenario where nearby neighbors are visited first.
- **KNN is NOT symmetric**: `ring_neighbors[A]` containing `B` does NOT imply `ring_neighbors[B]` contains `A`. The FM propagator maintains a reverse neighbor map for correct wavefront updates.
- **Recursive KNN (opt-in `use_recursive_knn`)**: the geodesic-solver paper's KNNᵢ,ₖ (arXiv:2602.22275v1 §5.3 Eq 15) — ring-1 uses a small fixed `recursive_k` (default 6, Euclidean **or** Mahalanobis) and higher rings come from the existing recursive union, so a ring-i patch is exactly KNNᵢ,₆. It is **thin reuse** (`get_neighborhood_by_ring` already equals Eq 15; the option just shrinks ring-1's k), takes **precedence over adaptive kNN**, is wired into both patch generation and FM inference, and is **strictly opt-in** (absent keys ⇒ unchanged). See `DataSets/CLAUDE.md` → "Recursive KNN".
- **Geodesic neighbors (opt-in `use_geodesic_neighbors`, mesh track, 2026-06-30)**: a C++ localized FMM solver (`distance/external/local_geodesic/`, pybind11, reuses the repo FMM math; build `bash build.sh`) computes per-vertex **geodesic-from-center** distances to ring-R neighbors, early-terminating within ring-(R+2) (~3.6 s for 217k verts; **exact match to the repo full FMM**; Spearman ≈0.99 vs exact VTP). With the flag on, the mesh track **sorts/culls neighbors by geodesic instead of Euclidean** and adds a `geodesic_center` patch column + transformer `pos_encoding_type: geodesic_center` (sort/PE only, NOT a learned feature). THREE distances now coexist: geodesic-from-source (label), Euclidean-from-center (legacy sort), geodesic-from-center (new). Strictly opt-in (absent ⇒ unchanged), mesh-track only, train+inference mirrored. See `plans/{plan,report}_local_geodesic_neighbors_2026-06-30.md`, `distance/external/local_geodesic/README.md`, `DataSets/CLAUDE.md`.
- **Pipeline bias fixes (opt-in, 2026-07-14)**: three strictly-opt-in fixes (absent keys ⇒ byte-identical). See `plans/{plan,report}_pipeline_bias_fixes_2026-07-14.md`. (1) **Exact geodesic PE**: `local_geodesic.compute_ring_geodesics(method=)` adds `"mmp"`/`"vtp"` (exact, submesh-based) beside `"fmm"`; **MMP is exact (== full-mesh gdist, 0 unreachable) AND faster than FMM at fine levels** — set dataset-config `geodesic_method: mmp` for bias-free geodesic-from-center. **VTP is unreliable on bounded submeshes** (boundary +Inf/wrong finite) — use MMP. (2) **CLS-token PE** (`_prefix_pe`): no point token ⇒ CLS PE = 0 (fixes `index` silently giving `pe[0]`); point token ⇒ point PE = 0 + learned `cls_pos`. (3) **Saved-vs-model neighbour caps**: dataset-config `patch_max_neighbors` (save absolute max) + `model_ring_size_mapping` (model cap); the dataset geo-caps `saved→model` by closest-geodesic-from-center **after dropout, before normalization** (`cap_drop_policy: farthest|random`), mirrored deterministically at inference. Found (unfixed) `_denormalize_results` xyz-offset bug — see the report.
- **Boost — model-predicted geodesic-from-center PE (opt-in `--boost`, 2026-08-01)**: `run_eval_propagation.py --boost` (mesh track + `use_geodesic_neighbors` only) replaces the MMP `geo_center` table (sort + cull + `geodesic_center` PE) with **model predictions**: one mini FM propagation per vertex (center = source, NO ring-1 seeding, stop when all ring-R neighbors visited), run **lockstep in chunks** (`geodesic_propagation/parallel_propagation.py`) so model forwards form large GPU batches (`--boost_batch_size`/`--boost_chunk`); MMP is still computed first (feeds the boost-stage patches) and is the per-entry fallback. Output dir gets a `_boost` suffix; `boosted_geo_center.npz` + boost-vs-MMP-vs-analytic diagnostics saved. `--geo_threads` caps the C++ MMP OpenMP threads. Strictly opt-in. See `plans/{plan,report}_boost_geo_center_2026-08-01.md`.
- **Pipeline float precision (`dtype`, opt-in, 2026-07-31)**: dataset-config
  `dtype: float32|float64` (absent ⇒ float32, byte-identical). float64 flows
  end-to-end: patch parts saved f64 (`combine_to_all.py --dtype float64`), loader
  emits f64 tensors, normalization/denormalization + FM bookkeeping f64, model per
  `model.compute_dtype` — `float64` doubles the model (before the optimizer; 12.4×
  slower on the FP64-poor gipdeep GPUs), `float32` = **boundary-cast mode** (inputs
  cast at the model boundary, predictions cast back, loss at data precision, ~free).
  Inference mirrors automatically: `ModelHandler` doubles the model from the
  CHECKPOINT-WEIGHT dtype before `load_state_dict` (a f64 checkpoint loaded into an
  f32 module would silently downcast). `compute_dtype: float64` on an f32 dataset is
  rejected. Tests: `DataSets/tests/test_dtype_flag.py`,
  `models/tests/test_dtype_training.py`, `geodesic_propagation/tests/test_dtype_inference.py`.
- **Proportional-power allocation (`proportional_power`, opt-in, 2026-07-31)**:
  `compute_proportional_iters.py --power k` splits the example budget ∝ V^k (k=1
  bit-identical to the shipped ∝V allocation; NO floor — with k=4 and doubling levels
  the per-level ratio is 16× so levels ≥5 legitimately round to 0). The dataset-config
  key documents k; `--config` cross-checks it; `--shapes_range/--levels_range` fence
  out eval shapes (spheres 80–99) and extra levels.
- **Mesh refinement = isotropic, not butterfly (2026-06-24)**: a butterfly-subdivision embedding (`--embed_method butterfly`) was built and benchmarked vs the CGAL isotropic protected remesh on 16 sweeps (`plans/report_embedding_comparison.md`). Both pin Gaussians byte-exact and match GT topology, but butterfly yields 2–10% slivers (vs <0.8%) which hang MMP — so **isotropic stays the default**. Isotropic drops ~0.04% of Gaussians (CGAL dup-coord, *not* orphans); those are recovered by `transfer_geodesic_to_gaussians` **barycentric mode** (re-projects every Gaussian, no mesh-vertex needed). See `GenerateData/CLAUDE.md` + `plans/plan_butterfly_embed_tosca_2026-06-24.md`.
- **Second local-solver family — `architecture: deep_solver` (2026-09-18)**: `DeepAccurateSolver` (`models/deep_accurate_solver.py`) replicates the paper's local solver (shared residual point-MLP 4→128→256→512, masked max pool, head 1024/512/256/1, LeakyReLU 0.2 / 0.001; 1,676,161 params) and is selected by ONE key, `model.architecture`, inside `create_gaussian_patch_transformer` — absent ⇒ transformer, byte-identical. It consumes the SAME patches / two-stage normalization / CanonicalRotate as the transformer (only the architecture changes), drops the `geodesic_center` column and ignores point features (paper input = (x, y, z, u) of the visited neighbours). `ModelHandler` detects the solver from the state-dict layout and validates the attribute list from the training YAML's dataset config against the checkpoint's input width. `--no_floor` (`FastMarchingPropagator(use_floors=False)`) removes the Euclidean / max-visited / min_input floors for a paper-faithful Algorithm 1 run (output dir suffix `_nofloor`). Table-4 ablations = `solver_preset model1..model5|lpk`.
