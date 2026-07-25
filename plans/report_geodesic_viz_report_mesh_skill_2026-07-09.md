# Report: `geodesic-viz-report-mesh` skill — DONE (2026-07-09)

Plan: [plan_geodesic_viz_report_mesh_skill_2026-07-09.md](plan_geodesic_viz_report_mesh_skill_2026-07-09.md)
Skill: `~/.claude/skills/geodesic-viz-report-mesh/` (SKILL.md + 8 scripts). Built with skill-creator;
53-question interview fixed every convention (see plan).

## What the skill does

Given a mesh-track eval tree (current: `eval_propagation_debug/subdivide_mesh/tosca_mm_clrf_81_tight_geo_ring4`,
levels 3–7 = 82/82 shapes, levels 1–2 = 70), it optionally computes VTP/FMM/heat (MMP-gdist opt-in)
baselines per level mesh via srun (per-source incremental caches in
`<level_dir>/geodesic_baselines/<method>.npz`), then produces convergence graphs, pyrender surface
heatmaps (value + isolines + worst-error zoom; signed error), 5-shape grids, MAE/L∞ level-split
tables, and a captioned Word report — all under `<eval_dir>/report_mesh/`.

## Verified in smoke tests (real data)

- **Source resolution**: seed-42 replication reproduces the eval's rows [0,44,52,58]; min-field
  matches CSV gt_dist to 1.4e-14 (fallback: absent-from-CSV detection; both verified paths).
- **Solvers** (dog0): L7 MAE vs GT — VTP 0.240, FMM 0.931, Heat 1.074 (ours 0.177 — beats exact
  VTP at L7, ties at L6 0.135 vs 0.131). Zero non-finite. Cache reruns are no-ops; new source
  combinations recompute only missing rows.
- **Renders** (GPU, EGL): upright animals, viridis + adaptive-width isolines, worst-error zoom row,
  coolwarm signed panels showing the expected per-method signatures; grids with per-column scales
  and "missing" placeholders.

## Bugs found & fixed during smoke

1. Compiled vtp/fmm/gdist backends need the conda env's libstdc++ (CXXABI_1.3.15) — preloaded via
   ctypes at module import, before scipy/trimesh can bind the system one.
2. `np.savez` silently appends `.npz` → atomic-rename temp file must end in `.npz`.
3. pyrender camera: original tosca-style basis was left-handed → mirrored winding → backface culling
   blanked everything; rebuilt right-handed (right×up=back).
4. Default pyrender clip planes (zfar=100) clip TOSCA-scale scenes → set from camera-to-scene geometry.
5. PyOpenGL 3.1.0 (pyrender's pin) cannot create an EGL context on gipdeep → upgraded to 3.1.10.
6. Isoline width made vertex-spacing-aware (fixed-width lines dissolve into dots on coarse levels).

## Benchmark (skill-creator eval loop, iteration 1)

3 sandboxed evals × with/without skill (claude-fable-5): with-skill **15/15** assertions, baseline 14/15.
Full-report task: **3.3× faster (175 s vs 581 s), 39% fewer tokens, 11 vs 31 tool calls** with the skill.
Caveats: baseline saw a pre-built report template + protocol details in the prompt, so real-world gaps
are larger. Workspace: `~/.claude/skills/geodesic-viz-report-mesh-workspace/iteration-1/`
(`benchmark.{json,md}`, grading.json per run; bundled HTML viewer template was an empty stub).

## Environment changes (geo_splat)

`conda install -c conda-forge libglu`; `pip install pyrender PyOpenGL==3.1.10` (pip's warning about
pyrender's `PyOpenGL==3.1.0` pin is expected and harmless).

## Not yet run at scale

- Stage-1 baselines for all 82 shapes × levels 1–7 (launch via skill; one srun job per shape×method,
  `-c 8 --time 6:00:00`, snode round-robin).
- Full stage-3 render sweep (82 shapes × 7 levels, srun GPU; a few hours on one node).
- Leftover: SLURM job **91077** (`geo_render_smoke`, pending on QOSMaxGRESPerUser, submitted by an
  eval subagent) — harmless, `scancel 91077` to clear it.
