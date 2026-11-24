---
name: geodesic-viz-report-mesh
description: >
  Generate a comprehensive visual evaluation report for RaDe-GS geodesic predictions on the
  TOSCA mesh-vertex multilevel dataset (TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf,
  levels 1-7). Optionally computes baseline geodesic solvers (VTP, FMM, heat via libigl;
  MMP/gdist opt-in) per level mesh with srun parallelization across free cluster nodes, then
  produces: log-log MAE-vs-mean-edge-length convergence graphs (all-animals / per-animal /
  per-shape, with and without baselines), true-surface pyrender heatmaps per shape×level
  (geodesic value with 40 continuous isolines + zoom on the worst-error region, and signed error),
  5-shape × methods comparison grids, MAE and L∞ tables split by level, and a compiled Word
  document with article-style captions. Use this skill whenever the user says "mesh geodesic
  report", "mesh multilevel report", "clrf report", "mesh-track report", "compare geodesic
  methods", "baseline geodesic comparison", "geodesic convergence graphs", "run the mesh
  report skill", or points at an eval output tree containing per-(shape, level)
  propagation_debug.csv / model_vs_gt.csv files from the mesh-vertex track and asks for
  analysis, visualization, comparison, or a report. For the Gaussian-track TOSCA sweeps use
  geodesic-viz-report-tosca instead.
---

# Geodesic Visualization Report — Mesh Multilevel (clrf)

## What this skill does

Given an eval output tree of the mesh-vertex track (per-(shape, level) CSVs), it
(optionally) computes classic-solver baselines per level mesh, then generates
convergence graphs, surface heatmap renderings, summary tables, and a Word report.
Everything lands in `<eval_dir>/report_mesh/`; baseline distance caches land inside
the dataset's level folders so every future report reuses them.

**Skill input** (ask if not given): the eval output directory, e.g.
`geodesic_propagation/eval_propagation_debug/subdivide_mesh/tosca_mm_clrf_81_tight_geo_ring4`.
Expected layout: `<eval_dir>/**/<shape>/level_<N>_v<count>/propagation_debug.csv`
(FM propagation eval) or `model_vs_gt.csv` (index eval) — both accepted, auto-detected.

All scripts live in `~/.claude/skills/geodesic-viz-report-mesh/scripts/` and run with
`conda run -n geo_splat python …` from any cwd (repo root resolved via `$RADEGS_ROOT`,
default `/home/rotem.shezaf/RaDe-GS`).

## Fixed conventions (decided 2026-07-09 — do not re-ask)

- Dataset root default: `TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf`
  (`--mesh_root` to override). **Level 0 is never computed on** — it is the GT source.
- Eval sources: replicate `np.random.seed(seed=42)` + `np.random.choice(64, num_sources=4)`
  and **verify** against the CSV `gt_dist` (min-over-sources field); data-driven fallback
  (sources = GT pool vertices absent from the CSV). Baselines compare the **min over the
  same sources**, on **exactly the CSV's point set**.
- Baseline caches: `<level_dir>/geodesic_baselines/<method>.npz`, **per-source rows keyed
  by GT pool row** — a new source combination computes only missing rows. Never recompute
  cached sources (except `--force`).
- Missing (shape, level) eval results are **skipped from all calculations** and listed in
  `report_mesh/missing_report.txt` — never fail, never auto-launch evals.
- Graphs: X = mean edge length (log), Y = MAE raw geodesic units (log), macro aggregation
  (per-shape MAE → mean across shapes), error bars ±1 std on every point except the
  all-animals-lines graph (item 4). Animal = shape name minus trailing digits.
- Renderings (quality conventions revised 2026-07-10): pyrender EGL surface rendering
  (GPU node) at **1600×1300 with 4× MSAA**, composed at **dpi 240**; camera **elev 30° /
  azim 225°** (225° shows the animals' front-3/4 — 45° showed them from behind); camera
  distance is **fitted analytically to the per-vertex angular extent** (margin ~4%) so
  every animal fills its panel; each panel is **auto-cropped to the union content bbox**
  of its row (per-combo) / column (grids) and subplot cells take their aspect from the
  crop — minimal whitespace between animals. Viridis for value + **40 continuous isolines
  drawn as vector overlays**, thin (`ISO_LW=0.32`) and **dark gray** (`0.30`, not black):
  marching-triangle segments on the mesh, projected with the panel camera, occlusion-tested
  against the depth buffer — NEVER painted on vertices, which dissolves into dots on coarse
  meshes. Coolwarm ±max for signed error, zoom auto-picked at the worst-Ours-|error|
  vertex, grid columns cat0/centaur1/horse0/david0/dog0 with per-column shared scales and
  no separator lines; signed grid drops the GT row.
  - **srun scheduling gotcha**: render srun WITHOUT `--mem` defaults to ~503 GB/GPU on the
    A40 nodes (blocks co-scheduling 3 on one node); always pass `--mem=24G`. And an 8 h
    `--time` won't backfill past a higher-priority user's GPU reservation — use
    `--time=2:00:00` (a full sweep is ~1–1.5 h). Detach dispatch with `setsid … </dev/null
    &` so a Bash-tool timeout can't SIGKILL the srun's process group.
- Tables: MAE = mean±std across shapes; L∞ = **mean of per-shape maxes** ±std; combined
  table cells split by level (`L<k>: MAE±std / L∞`).
- Document: docx, plots at **level 3 (~54k verts)**, item-6 heatmaps for cat2 + horse8,
  article-style captions under every figure/table.

## Runtime questions (ask EVERY invocation, with AskUserQuestion)

1. **Which baselines to compute/include** — options: VTP, FMM, Heat (default all three),
   MMP via gdist (opt-in). Computing is optional: if baselines are already cached or the
   user only wants my-method graphs, skip stage 1.
2. **Which levels** (default 1–7) and **which shapes** (default: all in the eval).
3. **Whether to launch the baseline compute now** and on **which nodes** — run `snode`
   first and show free nodes (exclude gipdeep1/gipdeep7 — repo not mounted). Empty node
   list = auto-discover.
4. Before overwriting an existing `report_mesh/`, confirm (or pass `--force` semantics).

## Pipeline stages

### Stage 0 — status scan (cheap, always first)

```bash
conda run -n geo_splat python ~/.claude/skills/geodesic-viz-report-mesh/scripts/aggregate_metrics.py \
  --eval_dir <EVAL_DIR> --methods vtp,fmm,heat
```

This writes `metrics.csv` + `missing_report.txt` using whatever baselines are already
cached — read the printed per-method combo counts to see what compute is missing, and
use that to inform the runtime questions above.

### Stage 1 — baseline computation (srun, optional)

```bash
bash ~/.claude/skills/geodesic-viz-report-mesh/scripts/launch_baselines.sh \
  --eval_dir <EVAL_DIR> --methods "vtp fmm heat" --levels 1-7 \
  [--shapes "dog0 cat0" | --shapes_file F] [--nodes "gipdeep10 gipdeep12"] \
  [--cpus 8] [--time 6:00:00] [--max_parallel 12] [--dry_run]
```

One srun job per shape×method (levels loop inside), dispatched via the repo's
`scripts/tosca/subdivide_mesh/srun_parallel.sh` in a detached tmux session per method
(`geo_bl_vtp`, `geo_bl_fmm`, …). Resumable — cached sources no-op. Monitor:
`tmux ls`, per-shape logs + `_ALL_DONE` marker in
`<EVAL_DIR>/report_mesh/_baseline_logs/<method>/`. VTP at level_1 (217k verts) is the
slow part (minutes per source); heat/FMM are fast. After completion, **rerun Stage 0**
and check `missing_report.txt`; per the suspicious-data policy, stop and report if
non-finite distances appear.

### Stage 2 — graphs (items 2–5 + A/B/C, login node OK)

```bash
conda run -n geo_splat python .../scripts/graphs.py --eval_dir <EVAL_DIR> --methods vtp,fmm,heat \
  [--arms "uniform=<EVAL_DIR_A>,k1=<EVAL_DIR_B>,k4=<EVAL_DIR_C>"] [--fit_levels 2-13]
```

→ `report_mesh/graphs/`: `item2_all_animals_{mine,with_baselines}.png`,
`per_animal/item3_*`, `item4_animals_lines_mine.png`, `per_shape/item5_*`,
plus the **convergence-rate graphs** (2026-08-05):

| Output | Rate is fitted per… |
|---|---|
| `itemA_convergence_slopes_{allfit,asymptotic}.png` | **method** (Ours vs VTP/FMM/Heat) |
| `itemB_shapes_lines_mine_{allfit,asymptotic}.png` | **shape** (Ours only, + mean) |
| `itemC_arms_{allfit,asymptotic}.png` | **training arm** (needs `--arms`, ≥2) |
| `convergence_rates.csv` | every local + fitted order (auditable) |

Each graph annotates the fitted order **p** of `MAE ~ C·h^p` (least squares on
log MAE vs log h) and draws the fit dashed. **Two variants are always emitted:**

- **`allfit`** — fit over every level present. Honest, but blends regimes when
  the coarse end saturates.
- **`asymptotic`** — fit over the **auto-detected** asymptotic range: the
  longest contiguous run of level intervals whose *local* order
  `p_i = Δlog MAE / Δlog h` clears `max(AUTO_RATE_FLOOR=0.5,
  AUTO_KEEP_FRAC=0.6 × median(p_i))` **and is not a collapse jump** (a high
  outlier: `p_i > median + max(AUTO_JUMP_K=3 × MAD, 0.5 × median)` of the
  candidate intervals; `--auto_jump_k 0` restores the pre-2026-11-17 rule). This
  drops a saturated coarse tail, a flattened fine end, and the one-level error
  jump of a learned solver outside its training resolutions. The range is chosen
  **per curve** and printed in the annotation (`p=3.63 (L3-12)`);
  `--fit_levels 3-12` forces one shared range.

> Why two variants: on a coarse ladder the error *plateaus* once the mesh can no
> longer represent the true geodesic (on the sphere track a 14–48-vertex
> polyhedron vs the analytic great circle), so `p_i → 0` there and a single
> all-levels fit understates the real convergence order. Validated on the
> `sphere_iso_log` k4 eval (16 log levels 6800→14): local orders 3.2–4.3 across
> levels 2–12, 0.10–0.57 at levels 14–16, 1.9 at the finest interval, and **7.6
> between levels 12 and 13** (the model collapses: 4e-2 → 2e-1 in one level). The
> rule selects **L3–12** (p=3.63 asymptotic vs 3.53 all-levels). Before the jump
> exclusion (2026-11-17) the jump sat inside the range and inflated the order to
> 3.83 (and the V² arm's from 2.68 to 4.30).

**`--arms` (itemC)** is the cross-variant comparison: pass `label=<eval_dir>`
pairs (a `metrics.csv` path also works) and each arm's `ours` curve is drawn with
its own fitted order — this is the graph that answers an allocation/ablation
study. Each arm must have had Stage 0 run on it first.

### Stage 3 — surface renderings (items 6–9, GPU node REQUIRED)

```bash
srun --nodelist=<gpu_node> --gres=gpu:1 --cpus-per-task=4 --time=8:00:00 \
  conda run -n geo_splat python .../scripts/render_heatmaps.py \
  --eval_dir <EVAL_DIR> --methods vtp,fmm,heat --mode both --grid_level 3
```

Per-combo figures for every (shape, level) in the eval (`heatmaps/<shape>/<level>/
{value,signed}.png`, cached — reruns skip existing) plus the two grids. The full
82-shape sweep takes a few hours; to fan out, run several srun jobs with disjoint
`--shapes` chunks and finish with one `--mode grids` run.

### Stage 4 — tables (items 10–12)

```bash
conda run -n geo_splat python .../scripts/tables.py --eval_dir <EVAL_DIR> --methods vtp,fmm,heat
```

→ `report_mesh/tables/`: 3 CSVs + standalone `tables.docx`.

### Stage 5 — final document (item 13)

```bash
conda run -n geo_splat python .../scripts/compile_report.py \
  --eval_dir <EVAL_DIR> --methods vtp,fmm,heat --doc_level 3 --doc_shapes cat2,horse8
```

→ `report_mesh/geodesic_mesh_report.docx`. Missing artifacts are skipped with warnings,
so the document builds even from partial runs — but prefer completing stages 2–4 first.

## Output layout

```
<EVAL_DIR>/report_mesh/
├── metrics.csv, missing_report.txt
├── graphs/{item2_*, per_animal/, item4_*, per_shape/,
│           itemA_convergence_slopes_{allfit,asymptotic}.png,
│           itemB_shapes_lines_mine_{allfit,asymptotic}.png,
│           itemC_arms_{allfit,asymptotic}.png, convergence_rates.csv}
├── heatmaps/<shape>/<level>/{value,signed}.png
├── grid_value_level3.png, grid_signed_level3.png
├── tables/{*.csv, tables.docx}
├── _baseline_logs/<method>/
└── geodesic_mesh_report.docx
<mesh_root>/<shape>/<level>/geodesic_baselines/{vtp,fmm,heat}.npz (+ *_stats.json)
```

## Troubleshooting

- **EGL errors in stage 3** → you are not on a GPU node, or `PYOPENGL_PLATFORM` was
  overridden. Always render under `srun --gres=gpu:1`.
- **Blank/white renders or `startswith first arg must be bytes` in stage 3** →
  PyOpenGL is too old. pyrender pins `PyOpenGL==3.1.0`, whose EGL cannot create a
  context on the cluster (GL strings come back None). Fix:
  `pip install "PyOpenGL==3.1.10"` in geo_splat — pip's complaint about pyrender's
  pin is expected and harmless. (Verified working: NVIDIA RTX A6000, driver 570.)
- **`srun` pending on `QOSMaxGRESPerUser`** → the per-user GPU cap is already
  consumed by running allocations. Either wait, or run the render as a step inside
  an existing GPU allocation: `srun --jobid=<running_jobid> --overlap --ntasks=1 …`
  (adds no new GPU request).
- **Renderer/compute finds 0 combos on a compute node** → the eval_dir lives on
  node-local storage (`/tmp` on the login node). Keep eval dirs on shared
  storage (home or the repo tree).
- **`SourceResolveError`** → that combo's CSV doesn't match any source hypothesis;
  it is skipped and listed. If widespread, check `--num_sources`/`--seed` against the
  eval's train config (dataset config `num_sources`, eval `--seed`, default 4 / 42).
- **Baseline "missing" in metrics for cached files** → the cache holds different source
  rows than the eval needs; rerun stage 1 (it appends only the missing rows).
- **igl TypeError on faces/gamma dtype** → handled internally (int64→int32 fallback);
  if it still fails, report the libigl version (expected 2.6.2).
- **Level_1/2 gaps in the tight_geo eval** (70/82 shapes) are expected — skip-missing
  policy applies; the level-1/2 graph points aggregate over the covered shapes only.
- Suspicious data (non-finite distances, regressed counts, empty CSVs): **stop and
  report before proceeding** (repo policy).

## Extra learned methods — `--extra_model` (opt-in, 2026-11-16)

To compare several LEARNED methods (e.g. a baseline network, or other training arms
of our model) next to "Ours" and the classical baselines, pass one or more
`--extra_model "LABEL=EVAL_DIR[@LEVEL_SUFFIX]"` flags to **`aggregate_metrics.py`**
(repeatable, at most 4):

```bash
python scripts/aggregate_metrics.py --eval_dir <primary_eval_dir> --mesh_root <root> \
    --extra_model "Huberman et al. (our reimpl.)=<huberman_eval_dir>" \
    --extra_model "Huberman et al. (our reimpl., no floors)=<huberman_eval_dir>@_nofloor"
python scripts/graphs.py --eval_dir <primary_eval_dir>    # picks the extras up automatically
python scripts/tables.py --eval_dir <primary_eval_dir>
python scripts/compile_report.py --eval_dir <primary_eval_dir> ...
```

- `EVAL_DIR` = that method's eval output tree (same `<shape>/level_<N>_v<V>/propagation_debug.csv`
  layout). `@LEVEL_SUFFIX` selects sibling result dirs `level_<N>_v<V><suffix>` — the
  variants `run_eval_propagation.py` writes next to the plain result (`_nofloor`, `_boost`).
- Each extra row is accepted only if its CSV has the **same point set and the same GT**
  as the primary eval for that (shape, level) (⇒ same sources); otherwise it is listed in
  `missing_report.txt` (`extra missing` / `extra mismatch`) and skipped.
- The extras are stored in `metrics.csv` under a slug key (`method` column) and their
  display labels in `report_mesh/method_labels.json`; graphs, tables and the docx read
  that sidecar — no further flags. "mine" graphs still show Ours only; every
  `*_with_baselines` graph and `itemA_convergence_slopes_*` include the extras.
- Colors: four fixed slots (wine `#882255`, indigo `#332288`, sky `#56B4E9`, orange
  `#E69F00`) with their own markers, assigned in flag order and never cycled; more than
  four extras is an error (split into several reports). The right-edge `p=…` labels are
  now spread vertically so they never overlap.
- **Absent flag ⇒ `metrics.csv` is byte-identical to before** (a stale
  `method_labels.json` is removed). For the sphere `iso_log` evals use `--num_sources 1`.
- `mesh_report_lib.discover_eval(eval_dir, level_suffix="")` is the underlying API.
