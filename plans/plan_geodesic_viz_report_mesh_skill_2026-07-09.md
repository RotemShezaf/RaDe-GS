# Plan: `geodesic-viz-report-mesh` skill (2026-07-09)

**Goal**: New skill at `~/.claude/skills/geodesic-viz-report-mesh/`, based on
`geodesic-viz-report-tosca`, adapted to the TOSCA **mesh-vertex multilevel** dataset
(`TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf`), adding classic-solver
baselines (VTP / FMM / heat; MMP-via-gdist available but off by default),
convergence graphs, true-surface heatmap renderings, MAE/L∞ tables, and a compiled
Word report.

Built with the **skill-creator** skill (interview → draft → smoke-test → eval loop).
All decisions below were confirmed by the user via 53 checkbox questions (2026-07-09).

---

## Inputs

| Input | Value |
|---|---|
| eval_dir (skill argument) | current: `geodesic_propagation/eval_propagation_debug/subdivide_mesh/tosca_mm_clrf_81_tight_geo_ring4` |
| eval layout | `<eval_dir>/mesh_multilevel_subset_cascade_ladder_rf/<shape>/level_<N>_v<count>/propagation_debug.csv` |
| accepted CSV formats | `propagation_debug.csv` (FM propagation eval) AND `model_vs_gt.csv` (index eval) — sniff by header |
| mesh_root (default) | `TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf` (`--mesh_root` overridable) |
| per-level data | `mesh.ply`, `gt_geodesic.npz` (dvert 64×V, source_vertex_indices), `avg_edge_length.txt`; dataset-root `avg_edge_length_summary.csv` |
| eval coverage (tight_geo ring4, checked 2026-07-09) | L3–L7: 82/82 CSVs; L1: 70; L2: 70 |

**Missing (shape,level) my-method results are skipped from all calculations + listed in a warning** (no auto-launch, no hard fail).

## Baseline computation (stage 1)

- **Methods**: VTP + FMM (repo backends `distance.dist.exact_geodesic_via_vtp_vertex_distance` / `geodesic_via_fmm_vertex_distance`, same dispatch as `mesh_geodesic_lib.compute_geodesic`), **heat** via `igl.heat_geodesics_precompute` + `heat_geodesics_solve` (libigl 2.6.2). MMP via gdist implemented but **not** in the default runtime menu.
- Computed **per level, on that level's own mesh** (GT stays the L0-derived `gt_geodesic.npz`). Levels 1–7 by default ("7 coarsest"); **level_0 never**.
- **Sources**: replicate eval selection — `np.random.seed(seed=42)`; `np.random.choice(64, num_sources=4, replace=False)` (num_sources from dataset config; brute-force 1..16 fallback) — then **verify** min-over-rows of `dvert` matches the CSV `gt_dist` column on `point_idx`; fallback: sources = GT source vertices **absent** from CSV `point_idx` (eval excludes selected sources), re-verified. Combo skipped + warned if unresolvable.
- **Storage**: `<level_dir>/geodesic_baselines/<method>.npz` — per-source rows keyed by GT pool row: `dists (S_computed × V) float32`, `source_rows`, `source_local_idx`, timing meta + `<method>_stats.json`. **Incremental**: a new source combination computes only missing rows and appends (never recompute cached sources). `--force` recomputes.
- Min-over-sources happens at **analysis** time (matches eval's min-field semantics).
- **Parallelization**: reuse `scripts/tosca/subdivide_mesh/srun_parallel.sh` (snode auto-discover free gipdeep nodes, excl. gipdeep1/7; round-robin; detached tmux; resumable) — **one job per shape×method**, each job loops requested levels. `-c 8`, `--time 6:00:00`.
- **Runtime asks** (every invocation, AskUserQuestion): which methods to compute/include, which levels, which shapes; node list (from snode output); whether to launch compute at all.

## Metrics (stage 2) — `report_mesh/metrics.csv`

Per (shape, level, method ∈ {ours, vtp, fmm, heat, …}): MAE, std of |err| across points, L∞ (max |err|), n_points, mean_edge, n_vertices.
- **Points**: exactly the CSV `point_idx` set (apples-to-apples with my method).
- Baseline error = |min-over-selected-source-rows − csv gt_dist|.
- Cached; `--force` rebuilds.

## Graphs (stage 3) — items 2–5

All: **X = mean edge length (log)**, **Y = MAE raw geodesic units (log)**, one point per level, points connected by lines, **macro** aggregation (per-shape MAE → mean across shapes). **Error bars on every point** (std across shapes; per-shape graphs: std of |err| across points) — **except item 4** (too crowded). Two variants each (`*_mine.png`, `*_with_baselines.png`) for items 2, 3, 5; baselines included = runtime selection.

1. **Item 2**: all animals pooled (macro over all shapes).
2. **Item 3**: one graph per animal (mean line only, no faint shape lines). Animal = name minus trailing digits (michael/victoria/david stay separate).
3. **Item 4**: ONE graph, my method only: one line per animal + bold overall mean, no error bars.
4. **Item 5**: one graph per shape (all 82), under `per_shape/`.

## Renderings (stage 4) — items 6–9

- **Backend**: pyrender/trimesh offscreen **surface** rendering, `PYOPENGL_PLATFORM=egl` on an srun **GPU** node. Env prep: `conda install -c conda-forge libglu` + `pip install pyrender` into `geo_splat` (approved).
- Field: **min over eval sources**; camera convention adapted from the tosca skill (`_build_camera`, animals upright).
- **Item 6** (geodesic value): per **shape × level** — panels GT / Ours / baselines, shared scale per shape×level, **20 very thin isolines** of equal geodesic, plus a **zoom** panel on the auto-picked worst-my-method-|error| region. → `report_mesh/heatmaps/<shape>/<level>/value.png`
- **Item 7** (signed error = pred − GT): per shape × level, Ours + baselines (no GT), **coolwarm ±max**, no isolines. → `signed.png`
- **Item 8**: grid at **level_3** — columns cat0, centaur1, horse0, david0, dog0; rows GT, Ours, VTP, FMM, Heat; isolines, **no separator lines**, color scale shared per column. → `grid_value_level3.png`
- **Item 9**: same grid, signed errors, **GT row dropped**, no lines. → `grid_signed_level3.png`

## Tables (stage 5) — items 10–12 (CSV + docx)

- **Item 10**: MAE per method per animal per level — cells `mean ± std` across the animal's shapes.
- **Item 11**: L∞ per method per animal per level — **mean of per-shape maxes** (± std).
- **Item 12**: ONE combined table, rows = animals, columns = methods, **cell split by level**: one line per level `L<k>: MAE±std / L∞`.

## Document (stage 6) — item 13, `report_mesh/report.docx`

python-docx; **article-style captions** ("Figure 1: …", "Table 1: …") under every element. Level for all embedded plots/renders: **level_3_v54400 (~54k)**. Contents:
1. Title + date + run config (eval dir, methods, coverage warnings)
2. Figure: item-2 graph **with baselines**
3. Figure: item-4 graph (mine, per-animal lines)
4. Figures: item-8 and item-9 grids
5. Figures: item-6 value heatmaps (with zoom) for **cat2** and **horse8**
6. Tables: items 10, 11, 12 (level-split format)

Everything written to `<eval_dir>/report_mesh/`.

## Skill structure

```
~/.claude/skills/geodesic-viz-report-mesh/
├── SKILL.md                  # trigger + staged workflow + runtime-ask policy
└── scripts/
    ├── mesh_report_lib.py    # discovery, CSV sniffing, source resolution+verify, per-source npz cache, animal()
    ├── compute_baselines.py  # per-shape worker (methods × levels, incremental per-source cache)
    ├── launch_baselines.sh   # thin wrapper → srun_parallel.sh, one session per method
    ├── aggregate_metrics.py  # → report_mesh/metrics.csv
    ├── graphs.py             # items 2–5
    ├── render_heatmaps.py    # items 6–9 (pyrender EGL, per-shape batching, --shapes filter)
    ├── tables.py             # items 10–12 (CSV + docx table builders)
    └── compile_report.py     # item 13 (docx assembly with captions)
```

## Risks / notes

- Seed replication may drift if np.random is consumed between `seed()` and `choice()` in the eval → the **verify + absent-source fallback** makes source resolution data-driven and exact.
- VTP at level_1 (217k) ≈ minutes per source — inside 6h/job budget; heat/FMM trivial.
- EGL must be validated on a GPU node at smoke time (login node has no GPU); OSMesa deliberately not installed.
- Item 6–7 full sweep = 82 shapes × 7 levels × 2 figures — a few hours on one GPU node; `--shapes` chunking allows fan-out over several nodes.
- Suspicious-data policy applies: NaN/Inf regressions or count mismatches → stop and report.

## Checklist

- [x] Interview (53 questions) + verifications
- [x] Env: libglu + pyrender into geo_splat (+ PyOpenGL 3.1.10 — pyrender's 3.1.0 pin cannot create an EGL context here)
- [x] Scripts + SKILL.md (8 files; fixes during smoke: env-libstdc++ preload for compiled solvers, np.savez `.npz` temp naming, right-handed look-at camera, scene-scale clip planes, vertex-spacing-aware isolines)
- [x] Smoke test — dog0 L6+L7 all 3 solvers (VTP 0.24 < FMM 0.93 < Heat 1.07 MAE vs GT at L7, ours 0.177), cache idempotence, graphs/tables/docx, EGL renders on GPU (per-combo + grids)
- [x] Skill-creator eval loop — 3 evals × with/without skill: with-skill 15/15 assertions, baseline 14/15; full-report task 3.3× faster / 39% fewer tokens with the skill (workspace: `~/.claude/skills/geodesic-viz-report-mesh-workspace/iteration-1/`, benchmark.md; bundled HTML viewer template was an empty stub → results presented inline)
- [x] Final report ([report](report_geodesic_viz_report_mesh_skill_2026-07-09.md)) + CLAUDE.md row + memory note

**Status: DONE 2026-07-09.** Not yet run at scale: stage-1 baselines for all 82 shapes and the full stage-3 render sweep (launch via the skill when wanted).
