# scripts/ — Pipeline Orchestration

Bash scripts for running each stage of the pipeline. Organized by dataset type and pipeline stage.

## Active Scripts

### Primary TOSCA Benchmark (Current Main Workflow)

```bash
# Launch TOSCA benchmark sweep on ncc_3d + butterfly-3 subdivision (GPU node)
bash scripts/tosca/benchmark/benchmark_tmux_ncc3d.sh \
    --shapes cat0 \
    --skip_existing

# All shapes with defaults (gipdeep12, 4 GPUs, ncc_3d, high_res_subdivide_butterfly_3)
bash scripts/tosca/benchmark/benchmark_tmux_ncc3d.sh
```

This script:
1. Trains Gaussian splatting on each shape (45,000 iterations)
2. Evaluates the trained Gaussians with the geodesic transformer
3. Compares vs GT

### TOSCA Embed → Geodesic Pipeline (`protected_remesh/`, 2026-06-24)

| Script | Purpose |
|--------|---------|
| `protected_remesh/analyze_sweeps_quality.py` | Phase-1 sweep quality: reads each sweep's `benchmark_report.json` (PSNR/Chamfer/MSD + recon CC/holes), computes GT-mesh topology, tiers sweeps SAVE/FALLBACK/DROP, writes `plans/report_sweeps_analysis.md` + per-animal `tosca_<animal>_ncc_3d_new.txt` lists (`--write_lists --chamfer_soft 0.13`). NEW poses only. |
| `protected_remesh/cleanup_commented_geodesic.py` | Dry-run manifest (default) → `--execute --yes` deletes `geodesic_distance*` dirs for COMMENTED sweeps. Protects active/saved sweeps + point_cloud/recon. |
| `protected_remesh/dispatch_remesh_all.sh` | Round-robin srun remesh. Now `--method {isotropic,butterfly} --embed_before N --sources <txt>`. |
| `protected_remesh/compare_build_butterfly.sh` + `compare_report.py` | Phase-3 butterfly-vs-isotropic comparison (L2-Lap smoothness + slivers + Hausdorff + pin-integrity → `plans/report_embedding_comparison.md`). Verdict: **isotropic**. |
| `protected_remesh/test_barycentric_dropped_gaussians.py` | Proves barycentric transfer gives every Gaussian (incl. remesh-dropped) a valid geodesic. |

**Skill `embed-geodesic-pipeline`** (`.claude/skills/embed-geodesic-pipeline/`) wraps the
4-stage flow (embed → validate-mesh → geodesic VTP → validate-geodesic) over a `--sources`
txt with `--dry_run` + checkpoint gates. Driver: `scripts/run_pipeline.sh`. Dry-run first.

### Polynomial Pipeline (Active)

```bash
# Generate patches (new_data_4_sources variant)
bash scripts/polynomial/new_data_4_sources/patches/generate_polynomial_training_patches.sh

# Train model
bash scripts/polynomial/new_data_4_sources/train_model/train_combined_polynomial.sh

# Evaluate
bash scripts/polynomial/new_data_4_sources/evaluate_scripts/evaluate_combined_polynomial.sh

# FM propagation sweep (1-source, level_02, all 4 lights, FPS targets 5k/10k/20k/40k)
bash scripts/polynomial/new_dataset_1_source/evaluate_scripts/run_eval_propagation_fps_sweep_all.sh \
    --max_parallel 3 --dry_run   # remove --dry_run to run for real
```

FPS downsampling is now built into `run_eval_propagation.py` via `--fps_target N` (absolute Gaussian count) or `--fps_downsample_pct P` (percentage). The old `run_eval_fps.py` and all `run_eval_fps*.sh` wrappers have been removed (2026-05-29).

### Mesh-multilevel diagnostics (`subdivide_mesh/`, 2026-06-25)

| Script | Purpose |
|--------|---------|
| `tosca/subdivide_mesh/debug_mesh_normalization.py` | Empirically verify the mesh-track normalization/denorm/config/eval-transform against a real `model_vs_gt.csv`: recompute-pred-vs-CSV (~1e-14), Stage-1/2 round-trips, mean-edge-length factor match, config propagation, deterministic eval transform. CPU-only; `--shape cat0 --levels 3 4 5 6 --device cpu`. Diagnose-only (proposes fixes, applies nothing). |

Outlier analysis for the mesh eval tree uses the **`analyze-outliers` skill** (it
auto-detects `mesh_multilevel/` trees): per-vertex L0-surface distance via `bary_map`
(cross-checked by an independent closest-L0-vertex cKDTree), ring-1 `|Δgeo|/chord`
anomaly, signed-error/bias, `off_L0`/`unreachable`/`leak`/`over` modes — no SDF, fold
detector disabled. See `plans/report_mesh_outlier_analysis_2026-06-25.md`.

### Mesh-multilevel TOPOLOGY-FIX rebuild (`subdivide_mesh/`, 2026-06-26) — decimate_l0

Fixes the shortcut-edge topology problem by rebuilding every non-L0 level by decimating
the clean L0 (subset-QEM). Core lib: `GenerateData/tosca_mesh/decimate_l0_lib.py`. Output
(non-destructive): `TrainData/TOSCA/mesh_multilevel_subset/` — **87/87 clean (0 shortcuts,
0 folds, sources exact, all on L0)**. See `GenerateData/CLAUDE.md` → "decimate_l0 builder"
and `plans/plan_mesh_topology_fix_2026-06-25.md`.

| Script | Purpose |
|--------|---------|
| `rebuild_levels_decimate_l0.py` | Per-shape driver: load existing L0+D0 → subset-QEM ladder → Idea-B cleanup → bary_map + geodesic transfer (NO VTP). `--method subset` (default) / `quadric_proj` / `clean_butterfly`; `--cascade` = decimate each level from the previous finer one; **`--scheme cascade_ladder_rf` (2026-06-27, CURRENT) = `--cascade --ladder --perlevel_ratio` + V2 7-level targets `{217600…3400}` + 4% boundary budget (`--max_boundary_frac`), → `mesh_multilevel_subset_cascade_ladder_rf/`**; `--curvature` (anti-sliver, rejected); `--skip_existing` keys on manifest `ok`. |
| `rebuild_levels_decimate_l0_tmux.sh` | Parallel launcher: one CPU srun/shape, cat-first, resumable. `--exclude "david3"` skips shapes; `--time 02:00:00` for the heavier ladder runs. **Repo is NOT mounted on gipdeep7/1** — use `--nodes "gipdeep6 gipdeep9 gipdeep13"`. |
| `validate_decimate_l0.py` + `validate_decl0_tmux.sh` | Independent comprehensive validator: onL0, Hausdorff (both ways), source-exactness, new holes vs L0, folds (miswound), slivers, non-manifold, + geodesic (self0/Inf/symmetry/triangle-ineq/bary-transfer). |
| `compare_decl0_report.py` | Side-by-side subset-vs-quadric_proj report (→ `plans/report_decl0_compare_cat7.md`). |
| `aggregate_decl0_report.py` | Dataset-wide pass/fail + worst-case summary across all shapes. |
| `_poc_decimate_l0.py`, `_poc_onl0_hausdorff.py` | POC: shortcut count vs butterfly; on-L0 + Hausdorff check. |

### `tosca_mm_clrf_v2_84_mmp` dataset (`subdivide_mesh/mesh_multilevel_clrf_v2_mmp/`, 2026-07-15) — CURRENT

Mesh-vertex dataset on the **v2** geometry: 84 shapes, 9 levels (`level_1..7` + the two
coarsest EXCLUDED levels), EXACT **mmp** geodesic-from-center PE, and the saved-vs-model
cap split (saved `{2:59,3:119,4:200}` = absolute max ⇒ **0 culling**; model
`{2:24,3:48,4:83}` applied at load AFTER dropout). ~7.56M examples/ring, 108 GB.
See `DataSets/CLAUDE.md` and `plans/{plan,report}_clrf_v2_84_mmp_dataset_2026-07-15.md`.

| Script | Purpose |
|--------|---------|
| `make_selectors.py` | Per-animal + per-shape selectors. Encodes the validation gate (`--gate_dir`), `--exclude`, and `--force_include` (kept despite a non-PASS verdict — **hard-fails if the failing level is actually emitted**). Emits FULLY-RESOLVED `ex` dir names (the ex INDEX varies per shape; the vertex count does not). |
| `make_combined_config.py` | Builds `combined_tosca_mm_clrf_v2_84_mmp.yaml` from the selectors + `_base_geo.yaml` (so combined/per-shape can't drift). |
| `generate_patches_parallel.sh` | One CPU srun/shape across free nodes, `--skip_existing`, then per-animal merge. **MMP dominates the runtime.** |
| `validate_dataset.py` | Task-4 validator: on-disk width == saved cap (**the no-culling proof**), loader returns the MODEL cap, NaN/Inf, per-animal counts. |
| `train_geo_ring4{,_tmux}.sh` | Train the geo_ring4 model (seq-len 1 CLS + 83). |

Validation/statistics helpers (repo root `subdivide_mesh/`):
`_ring_size_exact_v2.py` + `_ring_size_aggregate_v2.py` (EXACT ring-size histograms over
ALL vertices via sparse k-hop reachability — a 9-shape sample under-estimates the max
badly), `_validate_v2_one.py` (per-shape gate = `validate_l0_v2.py` + deep L0 check),
`_validate_geo_mesh_l0.py` (deep 1M-triple + Euclidean-LB on the mesh `dvert` layout).

### `sphere_mm_80` patches (`sphere_mesh/patches/` + `sphere_mesh/train/`, 2026-07-17)

Mesh-vertex patch dataset on the SPHERE geometry (80 noisy unit spheres × 10 pyacvd
levels, ANALYTIC geodesic, 128 sources). Mirrors `mesh_multilevel_clrf_v2_mmp_r1min`:
EXACT **mmp** geodesic_center PE, `use_r1_min_val: true`, saved caps **38/71/108** (0
culling) / model caps **16/34/58** (~p99.9 valid), ~8.0 M examples/ring, **float32**
(~35 GB), ONE merged `all/` file per ring. See
[README](tosca/../sphere_mesh/patches/README.md) and
`plans/plan_sphere_patches_2026-07-17.md`.

| Script | Purpose |
|---|---|
| `patches/make_combined_config.py` | Regenerate `combined_sphere_mm_80.yaml` from `_base_geo.yaml` (single source of truth) |
| `patches/_valid_count_topo.py` | PRE-gen VALID-neighbour distribution → sizes the model cap |
| `patches/_sliver_mmp_test.py` | Task-3: MMP OK on worst-sliver levels (no hang / finite / ≈fmm) |
| `patches/generate_patches_perlevel.sh` | One srun per (shape,level) = 800 jobs, resumable, then `combine_to_all.py` |
| `patches/combine_to_all.py` | vstack `_parts/` → ONE `all/…ring{r}.npy` per ring, cast f64→f32 |
| `patches/validate_dataset.py` | Task-9 validator (width==saved, loader==model cap, NaN/Inf, counts, geo-cap monotonic) |
| `train/train_geo_ring{3,4}{,_tmux}.sh` | Train the geo_ring3/ring4 models (seq-len 1 CLS + 34/58) |

**Gotcha:** `/tmp` is node-local; write srun outputs under `/home` (NFS). gipdeep1 is NOT
repo-mounted; gipdeep7 IS.

### `sphere_iso_mm_80` (`sphere_mesh/iso/`, 2026-07-26)

Isotropic sibling: iso geometry benchmark + fleet + PROPORTIONAL patches + train.

| Script | Purpose |
|---|---|
| `iso/benchmark_iso_methods.py` (+`launch_benchmark_tmux.sh`) | Phase-1 method benchmark (220 combos; force_relax won, both specified methods fail CV<10%) + `--aggregate` |
| `iso/generate_iso_tmux.sh` | 80-shape geometry fleet (`--base_mode iso_force_rand`, 12 levels) |
| `iso/compute_proportional_iters.py` | ∝V allocation -> `proportional_iters.json` + selector (exact 8M/ring) |
| `iso/generate_patches_perlevel_iso.sh` | 960 per-(shape,level) srun jobs passing per-job `--num_iterations` |
| `iso/check_proportionality.py` | Q45(d): on-disk counts == allocation exactly |
| `iso/train/train_geo_ring{3,4}{,_tmux}.sh` | Train iso models (geo_pe_scale: max_neighbors; NOT launched) |
| `iso/eval/run_eval_propagation_mesh_{all,tmux}.sh` | FM eval fleet (SRUN_GPU_SPLIT); `--boost [--boost_batch_size N]` forwards the model-predicted geo-center PE option (results + logs get a `_boost` suffix — see `plans/plan_boost_geo_center_2026-08-01.md`) |

Validation reuses `validate_sphere.py` (now applies iso HARD gates manifest-driven,
`--root .../mesh_multilevel_iso`) + `patches/validate_dataset.py` (extended for
proportional allocation).

### `sphere_iso_mm_80_f64_k4` (`sphere_mesh/iso_f64_k4/`, 2026-07-31)

FLOAT64 + V⁴ sibling of `sphere_iso_mm_80` (same geometry root; see
[README](sphere_mesh/iso_f64_k4/README.md) + `plans/plan_sphere_iso_f64_k4_2026-07-31.md`).

| Script | Purpose |
|---|---|
| `iso/upgrade_dvert_f64.py` | one-time in-place gt dvert f32→f64 (analytic recompute, verify-before-write ≤2e-7, atomic, resumable; run 2026-07-31 on all 100 spheres × 16 levels) |
| `iso/compute_proportional_iters.py --power 4` | V^k allocation (+`--config`/`--shapes_range`/`--levels_range` fences; spheres 80–99 EVAL-ONLY) |
| `iso_f64_k4/generate_patches_perlevel_f64_k4.sh` | 320 non-zero (shape,level) srun jobs → `combine_to_all.py --dtype float64` (~46 GB) |
| `iso_f64_k4/benchmark_dtype.py` | GPU dtype benchmark: f64/f32 boundary-cast 1.01× (free), f64/f64 12.4× slower (L40S) |
| `iso_f64_k4/train/train_geo_ring4{,_f32c,_ring3}{,_tmux}.sh` | full-f64 / boundary-cast / ring3 training (NOT launched) |

Eval on the unseen `sphere80..99` reuses `iso/eval/run_eval_propagation_mesh_*` with
`--train_config`/`--model_path` pointed at the f64_k4 configs (see the README).
Patch validation: `patches/validate_dataset.py` (expects the config `dtype`) +
`iso/check_proportionality.py` (echoes the allocation power).

### `sphere_iso_mm_80_f32_k4` (`sphere_mesh/iso_f32_k4/`, 2026-08-01)

FLOAT32 CONTROL of the dtype experiment (plan Phase 9 / D7): the SAME V⁴
training examples — f64_k4 `_parts` re-combined `--dtype float32` (~23 GB) —
with a config identical except `dtype: float32`. Training it vs the f64_k4
`_f32c` isolates pipeline float precision; vs the iso baseline (∝V) isolates
the V⁴ allocation. See [README](sphere_mesh/iso_f32_k4/README.md).

| Script | Purpose |
|---|---|
| `iso_f32_k4/combine_f32_from_f64_parts.sh` | rebuild the f32 `all/` from the shared f64 parts + patch provenance dtype |
| `iso_f32_k4/train/train_geo_ring4{,_tmux}.sh` | train the f32 control (defaults gipdeep13, 1 GPU, 50 CPU) |

Both Phase-9 arms (this + `iso_f64_k4/train/train_geo_ring4_f32c_tmux.sh
--node gipdeep13 --cpus 50`) LAUNCHED 2026-08-01, identical baseline
hyperparams. Eval deferred (conventions locked in the plan).

### `sphere_iso_log` (`sphere_mesh/iso_log/`, 2026-08-05)

LOG-ladder allocation-power study (plan_sphere_iso_log16_2026-08-04): new
geometry (100 spheres × 16 LOG levels 6800→14, dvert f64 at build) + FOUR patch
datasets `sphere_iso_log_mm_80_{uniform,k1,k2,k4}` (∝V⁰/V¹/V²/V⁴, 8M/ring,
num_sources 1) + four 2-layer ring-4 f32c trainings. See
[README](sphere_mesh/iso_log/README.md).

| Script | Purpose |
|---|---|
| `iso_log/generate_iso_log_tmux.sh` | 100-shape geometry fleet (`--base_mode iso_force_rand --targets <16 log counts> --dvert_dtype float64`) |
| `iso/compute_proportional_iters.py --power {0,1,2,4} --num_sources 1` | V^k allocation with the num_sources-aware effective examples/iter (per-tag `examples` map in the JSON) |
| `iso_log/generate_patches_perlevel_iso_log.sh --variant <v>` | per-(shape,level) srun fleet for ONE variant, then `combine_to_all.py --dtype float64` |
| `iso_log/train/train_geo_ring4{,_tmux}.sh --variant <v> [--model geo_ring4\|deep_ring4\|deep_ring4_f32c]` | ring-4 training (default gipdeep13, 1 GPU + 32 CPU). `--model` (2026-09-18) picks the config: `geo_ring4` = 2-layer geo-PE transformer (default, unchanged), `deep_ring4` / `deep_ring4_f32c` = `DeepAccurateSolver` full-f64 / boundary-cast (arXiv:2602.22275v1 replication; `plans/plan_deep_accurate_solver_2026-09-18.md`) |
| `iso_log/eval/run_eval_propagation_mesh_{all,tmux}.sh --variant <v> --model <m> [--eval_shapes] [--no_floor]` | FM eval fleet on the iso_log root (SRUN_GPU_SPLIT worker + tmux launcher, 2026-09-18): `--eval_shapes` = the EVAL-ONLY spheres 80..99, `--no_floor` = paper-faithful Algorithm 1 (no Euclidean / max-visited / min_input floors; results + logs get a `_nofloor` suffix), `--boost` forwarded as in the iso scripts |

Validation reuses `validate_spheres_tmux.sh --root .../mesh_multilevel_iso_log
--ring_sizes`, `patches/validate_dataset.py`, `iso/check_proportionality.py`.

**ICML experiments (2026-11-16, `plans/plan_sphere_icml_experiments_2026-11-16.md`)** —
registry + tables mirror in [sphere_mesh/iso_log/EXPERIMENTS.md](sphere_mesh/iso_log/EXPERIMENTS.md).

| Script | Purpose |
|---|---|
| `iso_log/train/train_and_eval_chain.sh --variant <v> --model <m> [--no_floor_too]` | train → FM eval (floors) → FM eval `--no_floor`, INSIDE an existing GPU allocation (no srun) |
| `iso_log/eval/eval_checkpoint_fleet.py` | FM-evaluate any checkpoint on spheres 80–99 × 16 levels (resumable; shares the allocation's GPU) |
| `iso_log/sweep/{sweep_datasize.yaml,run_datasize_trial.py,launch_agent.sh,agent_after_chain.sh}` | W&B dataset-size sweep (transformer + Huberman × 7 sizes; fixed shared val, nested subsets, fixed step budget; trains then FM-evals each trial) |
| `iso_log/tables/make_icml_tables.py` + `experiments.yaml` | ICML tables → `report_presentation/icml_tables/*.tex` + Markdown block in `EXPERIMENTS.md`; pending cells `--` |

**Paper output + reruns (2026-11-17, `plans/plan_geodesic_paper_report_skill_2026-11-17.md`):**
`python ~/.claude/skills/geodesic-paper-report/scripts/paper_report.py --stage coverage|generate|publish|all [--dry_run]`
(registry `report_presentation/paper_registry.yaml`; also run by `tables/refresh_reports.py`).
`iso_log/train/run_chains_seq.sh [--after <chain_log>] --tag rerun k4:deep_ring4_f32c k2:deep_ring4_f32c`
runs several train+eval chains one after another inside one host allocation (Huberman reruns
with early stopping off). Sweep Huberman trials now use ring 3 and no early stopping
(`sweep/run_datasize_trial.py`).

**Report + analysis (2026-11-24, `plans/plan_sphere_experiments_report_2026-11-24.md`):**

| Script | Purpose |
|---|---|
| `iso_log/tables/collect_models.py` | VERIFIED facts of every model in the registry `models:` list — rebuilds each network through `ModelHandler`, counts parameters, asserts `params + saved buffers == checkpoint elements`, reads epochs / best val from the checkpoint and time / early stopping from `train.log` → cached JSON (imports torch: run as its own process) |
| `iso_log/analysis/precision_limit.py` + `.yaml` | attainable-order formula + Appendix-B error-model check on the curves listed in the YAML (add a curve = add a range): plug-in, assumptions, common ε, joint fits, sub-ranges, float16/float64 + planned-ladder forecasts → tables, figures, `numbers_pl.tex` |
| `iso_log/report/build_experiments_report.py` | builds `report_presentation/experiments_report_2026-11-24/report.pdf` (macros + tables from the results, then tectonic) |

**Gotcha — `snode` inside tmux** prints colour codes between the fields; a script that
regex-parses it must call `TERM=dumb snode` and strip ANSI codes (the watchdog did not, and
reported "no node available" for an hour, 2026-11-17).

**Gotcha — `fourgpu` QOS:** the account may hold at most **4 GPUs at once**
(`QOSMaxGRESPerUser`). Pattern used here: ONE 1-GPU "host" allocation per node in tmux
(`icml_host_<node>`: `srun --gres=gpu:1 --cpus-per-task=N --pty bash -l`), and every
training / eval / sweep agent started inside it with `nohup … &` — the models are small
and data-loader-bound, so several share a 48 GB GPU.

**Gotcha — preemption:** SLURM runs `preempt/partition_prio`; every gipdeep node also
belongs to an owner partition (gipmed, dekel, tamar, cath, …) with a higher priority
tier, so a job in the default `all` partition can be killed at any time (gipdeep10 host,
2026-11-16). `srun --pty` hosts are not requeued. For multi-day work run
`sphere_mesh/iso_log/sweep/icml_watchdog.py` (replaces dead hosts, restarts the Huberman
chains from scratch) and `sweep/run_missing_trials.py` (reruns dead sweep trials).

**Experiment plan runner (2026-12-17, `plans/{plan,report}_experiment_run_E1_E3_2026-12-17.md`).**
The experiments of `experiment_plan.tex` (E1–E6) are launched, watched and collected by the
`geodesic-experiment-run` skill from `sphere_mesh/iso_log/experiment_plan.yaml`:

```bash
PY=~/miniconda3/envs/geo_splat/bin/python; S=~/.claude/skills/geodesic-experiment-run/scripts
$PY $S/exp_run.py --stage status                      # what exists, what runs, what is pending
$PY $S/exp_run.py --stage launch --only E2,E3         # opens 1-GPU hosts (tmux plan_host_<slot>) and starts the items
$PY $S/exp_run.py --stage monitor --relaunch          # restart items whose host died (trainings resume, evaluations skip finished results)
$PY $S/exp_run.py --stage collect                     # results.json, tables, macros, figures
```

| Script (`sphere_mesh/iso_log/plan/`) | Purpose |
|---|---|
| `make_floor_rowlists.py`, `make_loss_weights.py`, `build_src_euclid_sidecar.py` | data of the five E2 / E3 trainings (row lists, loss weights, side-car column); nothing is regenerated or copied |
| `make_model_configs.py` | the five training configs from the reference config |
| `build_caps.sh`, `check_cap_inference.py` | spherical caps for E1 (meshes finer than a full sphere allows) |

Host slots A–D of the registry follow `limits.node_preference` (highest-numbered node first —
user rule 2026-12-18) unless pinned with `node:`.

**Gotchas of the E1–E3 run (2026-12-17 → 21):**
- **A session-bound watcher is not a watchdog.** A background loop started from a Claude
  session dies with the session; twice all hosts stayed dead for hours. Use cron or a tmux
  session for anything that must survive.
- **Stale `knn_cuda` lock** after a preemption blocks every evaluation (see
  geodesic_propagation/CLAUDE.md); the skill's launchers clear it.
- **Home quota.** When it fills, all jobs die at once with `Errno 122`; state files may be left
  empty. Progress-bar logs are large (a training console log ≈ 300 MB, an evaluation log of a
  435,200-vertex sphere tens of MB) and shrink to nothing when only the text after the last
  carriage return of each line is kept. A multi-GB write test is itself counted against the
  quota for minutes after it is deleted and made 33 jobs fail (2026-12-21) — do not do it while
  jobs run.
- **`srun --jobid --overlap … ps -u $USER`** lists the processes of ALL your jobs on that node,
  not only of that job.
- **Evaluation cost on fine spheres:** the propagation accepts 18–28 vertices per second per job
  (8 jobs share a GPU), so V = 108,800 takes 1–1.6 h and V = 435,200 about 4.5 h per sphere.

---

## Pipeline Checklist: Adding a New Shape

### Polynomial Surface (New Surface Type)

1. **Generate mesh**: `python GenerateData/GenerateRawPolynomialMesh.py --surface <name>`
2. **Render COLMAP dataset**: `python GenerateData/create_synthetic_colmap_dataset_from_mesh.py --config …`
3. **Train Gaussian splatting**: `python train.py -s <colmap_path> -m <output_path> --iterations 45000`
4. **Extract mesh** (for GT): include `--extract_mesh` flag or run post-training mesh extraction
5. **Compute GT geodesic**:
   ```bash
   python GenerateData/compute_gaussian_geodesic_distances.py \
       --gaussian_output <output_path> --mesh_path <gt_mesh.ply>
   ```
6. **Generate patches**: Add config to `DataSets/configs/polynomial/new_data_4_sources/` + run `create_gaussian_training_patches.py`
7. **Update combined config**: Add new surface to `DataSets/configs/polynomial/new_data_4_sources/combined_polynomial_all.yaml`
8. **Retrain model**: `python models/train_gaussian_patch_transformer.py --train_config …`
9. **Evaluate**: `python -m geodesic_propagation.evaluate_geodesic …`

### TOSCA Shape (New Animal or Pose)

1. **Preprocess TOSCA mesh**: `python GenerateData/preprocess_tosca.py --shape <name>`
2. **Butterfly-subdivide**: run subdivision script (see `scripts/tosca/subdivide/`)
3. **Render COLMAP dataset**: `python GenerateData/create_synthetic_colmap_dataset_from_mesh_tosca.py`
4. **Run benchmark sweep** to find best hyperparameters:
   ```bash
   bash scripts/tosca/subdivide/benchmark/benchmark_sweep_subdivide.sh --shapes <name>
   ```
5. **Choose best sweep** (`sweep_uXX` = best result from the sweep)
6. **Train Gaussian splatting** on best sweep configuration
7. **Compute GT geodesic** (embedded mesh approach):
   ```bash
   python GenerateData/compute_gaussian_geodesic_distances_tosca.py \
       --gaussian_output <sweep_path>/output --mesh_path <subdivided_mesh.ply>
   ```
8. **Handle orphan Gaussians**: check `repair_orphan_gaussians` in `GenerateData/utils/geodesic_mesh_utils.py`
9. **Run protected isotropic remesh** (CGAL)
10. **Run MMP** (32 sources, each a SLURM job):
    ```bash
    # One job per source slot (srun, --cpus-per-task=1, --time=24:00:00, no --mem)
    ```
11. **Merge MMP batches** → `gt_geodesic.npz`
12. **Validate**: `python scripts/tosca/subdivide/geodesic/step7b_validate_2026-05-22.py`
13. **Add to sources list**: `DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt`
14. **Generate TOSCA patches**: `python DataSets/create_tosca_training_patches.py …`
15. **Update/retrain model**

---

## SLURM Conventions

All major scripts accept these standard arguments:

| Arg | Default | Purpose |
|-----|---------|---------|
| `--node NAME` | `gipdeep12` | SLURM node (check available: `snode`) |
| `--gpus N` | 4 | GPU count |
| `--cpus N` | varies | CPU count |
| `--time HH:MM:SS` | varies | Job time limit |
| `--session NAME` | auto | tmux session name |
| `--dry_run` | false | Print commands without executing |
| `--skip_existing` | false | Skip already-completed runs |

```bash
# Attach to a running session
tmux attach -t <session_name>

# Check cluster node availability
snode

# Check running SLURM jobs
squeue -u $USER
```

---

## Script Directory Map

```
scripts/
├── polynomial/
│   ├── new_data_4_sources/        ← ACTIVE polynomial pipeline
│   │   ├── patches/               ← Generate training patches
│   │   ├── train_model/           ← Train transformer
│   │   └── evaluate_scripts/      ← Evaluate trained model
│   ├── new_dataset_1_source/      ← 1-source polynomial pipeline
│   │   └── evaluate_scripts/
│   │       ├── run_eval_propagation_all.sh          ← All combos
│   │       ├── run_eval_propagation_tmux.sh         ← tmux launcher
│   │       └── run_eval_propagation_fps_sweep_all.sh ← FPS sweep (5k/10k/20k/40k)
│   ├── render/                    ← Render COLMAP datasets
│   ├── train_gaussians/           ← Train Gaussian splatting
│   └── geodesic/                  ← Compute GT geodesics
│
├── tosca/
│   ├── benchmark/
│   │   ├── benchmark_tmux_ncc3d.sh   ← PRIMARY TOSCA BENCHMARK
│   │   └── benchmark_sweep_ncc3d.sh  ← Sweep driver
│   ├── subdivide/
│   │   ├── benchmark/             ← Hyperparameter sweep for new shapes
│   │   ├── geodesic/              ← MMP + FMM repair scripts
│   │   │   ├── step7b_validate_2026-05-22.py   ← TOSCA geodesic validator
│   │   │   ├── collapse_slivers_and_remap.py   ← Sliver fix (Track A)
│   │   │   └── geodesic_remesh_orphan_fix.py   ← Root-cause fix (Track B)
│   │   └── render/                ← Render subdivided TOSCA datasets
│   ├── train_gaussians/
│   └── geodesic/
```

---

## Deprecated / Outdated Scripts

| Script/Dir | Reason |
|------------|--------|
| `scripts/tosca/` (non-subdivide) | Superseded by `tosca/subdivide/`; subdivision required for geodesic quality |
| `scripts/polynomial/` (non-new_data) | Old pipeline without `new_data_4_sources` normalization |
| Some `validate_*.py` scripts | May not be maintained; verify output before trusting |

---

## Environment

```bash
# Always activate before running any script
conda activate geo_splat

# The scripts assume they're run from project root
cd /home/rotem.shezaf/RaDe-GS
bash scripts/tosca/benchmark/benchmark_tmux_ncc3d.sh
```

---

## Common Gotchas

- **MMP jobs**: Use `--cpus-per-task=1`, `--time=24:00:00`, no `--mem` for most shapes. High-RAM shapes (gorilla, david, michael2, victoria2 with >2.5M vertices) may need a high-RAM node.
- **Sliver collapse before MMP**: Run `collapse_slivers_and_remap.py` on any shape's embedded mesh before MMP if slivers are present — they cause MMP to hang indefinitely.
- **Backup before mesh mutation**: Any script that modifies `geodesic_mesh_data.npz` or `mesh_batch_cache/` should back up first. See Track A convention in `planes/`.
- **One srun, split GPUs (don't `srun` per job)**: A multi-GPU "run many jobs" script must request GPUs **once** (a single `srun --gres=gpu:N` in the tmux launcher) and split jobs across them with `CUDA_VISIBLE_DEVICES` + a free-slot pool — NOT one `srun --gres=gpu:N` per job in a `max_parallel` loop (that requests N×max_parallel GPUs). Reference: `tosca/benchmark/benchmark_{tmux,sweep}_ncc3d.sh` and `tosca/subdivide/evaluate_scripts/{run_eval_propagation_tmux,run_eval_propagation_all}.sh`. Full writeup: [evaluate_scripts/SRUN_GPU_SPLIT.md](tosca/subdivide/evaluate_scripts/SRUN_GPU_SPLIT.md). (One `srun` per job is only right for genuinely independent cluster jobs, e.g. CPU-only MMP sources.)
- **`--skip_existing` checks the RESULT, not the log**: Skip decisions must key off the final result artifact (`propagation_debug.npz`), never the log file — a log is created the moment a run starts, so an interrupted run would be wrongly skipped. `run_eval_propagation.py --skip_existing` does this correctly; bash workers just forward the flag.
