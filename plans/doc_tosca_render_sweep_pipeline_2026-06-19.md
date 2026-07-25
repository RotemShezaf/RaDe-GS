# TOSCA NCC-3D Render + Gaussian-Sweep Pipeline — Analysis (Phase 2)

Reference for the render + benchmark scripts used by the Gaussian track.
Verified from source 2026-06-19. Companion to
`plan_tosca_ncc3d_missing_highres_2026-06-19.md`.

## Stage 1 — Render

**Launcher** `scripts/tosca/subdivide/render/render_tmux_ncc3d_subdivide.sh`
→ `srun --nodelist=$NODE --cpus-per-task=$CPUS --gres=gpu:$GPUS --time=$TIME --pty bash -c '<inner>'`
sent into a tmux session.

| Flag | Default | Notes |
|------|---------|-------|
| `--node` | gipdeep6 | SLURM node |
| `--gpus` / `--cpus` / `--time` | 4 / 4 / 24:00:00 | render is **CPU-bound**; GPUs ~idle (only optional CUDA FPS) |
| `--shapes` / `--animals` | (all in map) | comma list / animal filter |
| `--light_id N` | — | sets `light_N/`; **disables** decoupled |
| `--use_decoupled_appearance` | **ON by default** | → `decoupled_appearance/`. Pass `--light_id 0` to override |
| `--num_subdivide_steps` | (per-shape map) | forces ONE level for all shapes if set |
| `--butterfly_omega` | 0.4 (worker) | |
| `--extra "..."` | — | forwarded to worker (e.g. `--max_parallel 4`) |
| `--dry_run` | false | launcher prints srun only |

**Worker** `render_all_ncc3d_subdivide.sh`:
- Reads `DataSets/configs/tosca/subdivide/subdivide_steps.txt` (`<shape> <steps>`);
  **skips shapes not in the map** (`[skip] … not in steps map`).
- Per shape runs `GenerateData/create_synthetic_colmap_dataset_from_mesh_tosca.py`
  with baked-in recipe: `--num_views 900 --image_width/height 1024 --texture_name ncc_3d
  --camera_distribution surface_bubble --bubble_standoff_factor 0.0 --bubble_fill_fraction 1.2
  --bubble_smoothing_iters 4 --auto_camera_radius --adjust --butterfly --butterfly_omega 0.4
  --num_subdivide_steps <steps>`.
- **Parallelism**: `--max_parallel N` background python procs (default 1 = sequential),
  15 s stagger. No GPU binding (CPU work).
- **Inputs**: `processed/<shape>/mesh_high_res_arc*.ply` (base; subdivided in memory & cached).
- **Output**: `ncc_3d_texture/<shape>/high_res_subdivide_butterfly_<N>/light_0/{images,sparse/0}`
  (900 views, COLMAP sparse). ncc_3d colours are deterministic (3D fBm of vertex xyz).

## Stage 2 — Gaussian benchmark sweep

**Launcher** `scripts/tosca/benchmark/benchmark_tmux_ncc3d.sh`
→ single `srun --gres=gpu:$GPUS` into tmux.

| Flag | Default |
|------|---------|
| `--node` | gipdeep12 |
| `--gpus` / `--cpus` / `--time` | 4 / 1 / 96:00:00 |
| `--shapes` | the 17 existing |
| `--colmap_resolutions` | high_res_subdivide_butterfly_3 (**single value**) |
| `--light_id` | 0 |
| `--iterations` | 45000 |
| `--max_parallel` / `--max_parallel_cpu` | 4 / 1 |
| `--no_wandb`, `--skip_existing`, `--evaluate_only`, `--dry_run` | forwarded |

**Worker** `benchmark_sweep_ncc3d.sh`:
- `UNIVERSAL_CONFIGS` active = **u8, u14, u15, u17** (4); applied identically to every
  shape (`expand_universal_configs`). Config line = `name bpsf mop lmvg ldist dgt ldn ldssim psa pd pmst`.
- Per (shape × texture × resolution × config): `SOURCE_PATH=<synth>/<tex>_texture/<shape>/<res>/light_0`,
  `MODEL_PATH=$SOURCE_PATH/sweep_<name>`. **Skips** if no processed mesh or `images/` empty
  (⇒ wolf at butterfly_3 silently skips; run wolf separately at `butterfly_4`).
- Per job: `train.py -s SOURCE -m MODEL --eval --iterations 45000 --resolution 1 --data_device cpu <cfg flags>`
  → `mesh_extract_tetrahedra.py` → CPU eval `evaluate_benchmark.py` (`benchmark_report.json`).
- **GPU parallelism**: one `srun --gres=gpu:N`, free-slot pool, `CUDA_VISIBLE_DEVICES`
  per job, `MAX_PARALLEL` clamped to detected GPUs. CPU eval phase is separate
  (`CUDA_VISIBLE_DEVICES=""`, up to `MAX_PARALLEL_CPU`).
- `--skip_existing` keys on `benchmark_report.json`; resumes from latest `chkpnt*.pth`.

**Best-sweep selection**: `scripts/tosca/benchmark/choose_sweep_results.py` (scores
PSNR / chamfer / g2s) → hand-curated into `tosca_all_ncc_3d.txt`.

## Subdivision strategy
`subdivide_steps.txt` is a hand-maintained per-shape `<shape> <steps>` map (butterfly,
ω=0.4). Not auto-targeted at runtime; the "nearest ~2M verts, ≥1M floor" rule is applied
when adding shapes (→ 3 for all animals except wolf=4). On-the-fly subdivision (×4
verts/step) caches `*_subdivide_butterfly_<N>*.ply` into `processed/<shape>/`.

## Dependencies & assumptions
- conda env `geo_splat`; run from project root; SLURM (`srun`) + tmux.
- Hardcoded default nodes (gipdeep6/12) may be busy — pass `--node`.
- Render output `light_0` requires explicit `--light_id 0` (launcher default is decoupled).
- Benchmark `--colmap_resolutions` is a single value applied to all shapes ⇒ group by level.
- `--cpus-per-task=1` on the benchmark srun is the existing convention (GPU-bound work,
  `--data_device cpu`); raise if CPU eval becomes a bottleneck.
- One `srun`, split GPUs (never `srun` per job) — see `scripts/CLAUDE.md`.
