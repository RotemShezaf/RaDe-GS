# Plan: Adapt `analyze-outliers` to the TOSCA Mesh-Vertex Track + Norm/Denorm Debug

---

## Metadata

| field | value |
|-------|-------|
| author | Claude (agent session) |
| created | 2026-06-25 |
| status | DRAFT — implementing after 44-question Q&A |
| workspace | `/home/rotem.shezaf/RaDe-GS` |
| runtime env | conda `geo_splat` |
| compute | **srun on CPU nodes, parallel; no GPU needed** |
| skill edited | `~/.claude/skills/analyze-outliers/` (script + SKILL.md + references) |

---

## TL;DR

Two deliverables, built and run **in parallel**:

1. **Mesh-aware `analyze_outliers.py`** — extend the bundled skill analyzer with an
   `input_type=mesh` branch (auto-detected, `--input-type` override). Guard ALL mesh
   logic so the Gaussian/polynomial path is **behavior-identical** (zero regression).
   New mesh checks: **L0-surface distance** (via `bary_map` residual), **ring-1
   geodesic-vs-Euclidean gradient consistency**, **signed-error/bias**, **off_L0** and
   **unreachable** failure modes. SDF/embedded-mesh machinery and the `n_valid_nbrs>80`
   fold detector are **disabled for mesh** (no Gaussians; topology rings ⇒ no KNN folds).

2. **`scripts/tosca/subdivide_mesh/debug_mesh_normalization.py`** — empirically verify the
   two-stage normalization/denormalization + config→model/dataset propagation + the eval
   transform are correct for mesh. Round-trips, patch-gen↔inference consistency, mean-edge
   factor match, recompute-pred-vs-CSV (via the **real** `GaussianInputBuilder`). Runs on a
   real cat level. **Diagnose + propose fix, do NOT apply** if a bug is found.

Iterate on **all `cat*`** first; scale to all 87 after validation. Follow Plan Policy
(this file + final report) and the Suspicious-Data Policy (stop & report on anomalies).

---

## Provenance of the eval under analysis

`geodesic_propagation/eval_output/subdivide_mesh/tosca_mesh_multilevel_87_index_ring3/`

- **Model config:** `models/configs/subdivide_mesh/combined_tosca_mesh_multilevel_index_ring3.yaml`
  (`pos_encoding_type: index`, `ring: 3`, `point_attributes: []`, `encoder_type: linear`).
  Transforms: `GaussianPatchCanonicalRotate` + `SparseContextDropout`.
- **Checkpoint:** `checkpoints/subdivide_mesh/tosca_mesh_multilevel_87_index_ring3/best_model.pth` (exists).
- **Dataset config:** `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel/combined_tosca_mesh_multilevel.yaml`
  — `input_type: mesh`, `mesh_root: TrainData/TOSCA/mesh_multilevel`, `attributes: [xyz]`,
  `rings: [2,3]`, `ring_size_mapping.euclidean: {2:40, 3:62, 4:128}`, `mask_constant: -10.0`,
  `nn_mean: 1`, `use_r1_min_val: false`, `num_sources: 4`, `disable_outlier_filtering: true`,
  `normalize_per_patch/from_center/all_neighbors: false`. No transform keys in dataset config.
- **Eval launch:** `scripts/tosca/subdivide_mesh/mesh_multilevel/evaluate_model_vs_gt_mesh_tmux.sh`
  → `_run_eval_model_vs_gt_mesh.py` → per (shape, level 3–6):
  `python geodesic_propagation/evaluate_model_vs_gt.py --train_config <model cfg> --gaussian_dir
  <mesh_root>/<shape>/level_<N>_v<count> --input_type mesh --device cuda`. No args.json persisted in the tree.
- **Eval transform:** reads `dataset.transforms` and filters to
  `INFERENCE_SAFE_TRANSFORMS = {GaussianPatchCanonicalRotate}` (`models/const.py:70`), stripping
  stochastic `SparseContextDropout`. ⇒ **eval applies deterministic PCA canonical-rotate**,
  `normalize_all_neighbors=false`. `normalize_all_neighbors` kwarg threaded at
  `DataSets/gaussian_dataset.py:1004-1008` (historical bug fixed). Mesh path differs only in
  neighborhoods (topology rings) + Stage-1 scale (per-vertex mean incident-edge length), not transforms.

## Mesh data realities (confirmed)

- `gt_geodesic.npz`: 64 sources; keys `dvert (64,V)`, `source_vertex_indices`,
  `source_positions`, `source_level0_indices`, `all_source_level0_indices`. Field = `dvert.min(0)`.
  **But eval uses `num_sources: 4`** — so the analyzer reads `gt_dist` straight from the CSV
  (authoritative eval field) rather than recomputing `dvert.min(0)`, and uses `gt_geodesic.npz`
  only for source exclusion + positions.
- `bary_map.npz`: `face_vertices (V,3)` int into L0 verts, `bary_weights (V,3)` → projected point
  on L0; L0-residual = ‖vertex − projected‖. Basis of `surf_dist_to_L0.json` (per-level global stats).
- CSV `point_idx` = this-level `mesh.ply` vertex index. Sources (gt=0) excluded ⇒ rows < verts.
  cat0/L6: 3461 rows vs 3465 verts, 4 missing = 4 sources, **no Inf/NaN**, max abs_err 0.90.
- Eval tree: levels **3–6 only** (not 0–2), some pose gaps. Process what exists, note gaps.

---

## Decisions (from the 44-question Q&A, 2026-06-25)

### Scope & packaging
1. **Extend the skill** (`analyze_outliers.py` + SKILL.md + references/failure_modes.md), not a separate analyzer. One source of truth.
2. **Minimal diff**: change only what's needed to adapt; **adapt directly** (no throwaway baseline run).
3. **Backward-compatible**: all mesh logic guarded behind `input_type=mesh`; Gaussian/polynomial output identical (spot-check an existing Gaussian CSV).
4. **Auto-detect** mesh trees (path `mesh_multilevel`/`level_N_vM`, or `mesh.ply`+`bary_map` present) with `--input-type {mesh,gaussian}` override.
5. **Iterate on all `cat*`** first; scale to all 87 (340 CSVs) after.
6. Plan file (this) + **final report** in `plans/`.

### Classification semantics (mesh)
7. Keep the **`leak`** label for the severe under-prediction tail (`gt>gt90 & under>rel_thr`), even though the cause on a mesh is topological/GT/norm not a KNN fold.
8. **Disable the `n_valid_nbrs>80` fold-suspect detector** for mesh (won't fire; topology rings bounded by valence).
9. **No SDF / off-surface.** Instead add **signed-error/bias** (aggregate per shape/level) **and flag both tails** (`leak` under, `over` over).
10. **Ring-1 gradient check**: per vertex, over its mesh **1-ring** neighbors compute Euclidean edge length and the **GT-geodesic difference**; ratio `Δgeo/Δeuclidean` should be ≈1 locally. Emit as a per-flagged **attribute** AND as its own **`ring1_anomaly`** kind for standalone-anomalous points.
11. **Keep starvation** flag (`starv`, abnormally low `n_valid_nbrs`/low valence) — real on coarse decimated levels.
12. Thresholds **per shape/level** (existing per-CSV behavior). Keep defaults (`rel_thr=0.5`, `gt>90th pct`) **+ report a sensitivity sweep** (rel_thr 0.3/0.5/0.7).

### L0-surface check (request #3)
13. Per-vertex L0 distance via **`bary_map` residual** (fast, exact projection residual).
14. Compute for **all points (distribution) + per-outlier**.
15. Report in **% of mesh scale** (match `surf_dist_to_L0.json`).
16. **Cross-check** existing `surf_dist_to_L0.json` / `triangle_ineq.json` / `geodesic_validation.json`.
17. New **`off_L0`** kind when an outlier's residual is in the tail.
18. **Enrichment** stat: median L0-dist outlier vs non-outlier (ratio) + Pearson r(L0-dist, abs_err).

### Surface test
19. **Skip** the Dijkstra graph-vs-gt surface test for mesh (gt is VTP-exact on the same mesh.ply; GT validated separately by `validate-geodesic`). Rely on ring-1 gradient + L0 checks.

### Inf / unreachable
20. For Inf gt rows: **check whether the vertex is genuinely unreachable** (disconnected mesh component / no path to any eval source) ⇒ `unreachable` kind if real, else flag as GT/eval bug. Count + report dropped rows.

### Norm/denorm debug (request #4) — `debug_mesh_normalization.py`
21. **Standalone repo script** under `scripts/tosca/subdivide_mesh/`.
22. Verify (all): **Stage-1 + Stage-2 round-trips**; **patch-gen↔inference consistency**;
    **mean-edge-length factor match** (patch-gen vs builder); **recompute-pred-vs-CSV** via the
    **real `GaussianInputBuilder.build_input` + `denormalize_result`** (so the canonical-rotate +
    `normalize_all_neighbors=false` are exercised exactly as eval does); **config→dataset/model
    parameter propagation** (`input_type`/topology rings, `attributes`+input dim, `ring`+
    `ring_size_mapping`/max_neighbors, `mask_constant`, `nn_mean`, `use_r1_min`, recursive-knn) and
    **the eval transform path** (that the inference-safe filter yields the right transform and the
    transformation itself doesn't corrupt mesh xyz-only patches).
23. Run on a **real cat level**.
24. Use the **auto-located** config+checkpoint above (report before use). Recompute scope:
    **a few points × 2–3 cat levels** (e.g. cat0 L3/L4/L6).
25. On a bug: **diagnose + propose fix, do NOT apply**. Treat as Suspicious-Data ⇒ stop & report.

### Reporting & output
26. Analyzer machine outputs → **eval-tree subdir** `…/tosca_mesh_multilevel_87_index_ring3/outlier_analysis_mesh/`.
27. Report aggregations: **per animal-category, per level (across shapes), per shape (across levels)** (leaf per-CSV kept in `outlier_summary.csv`).
28. Plots (all): **RMSE before/after filter**, **L0-distance vs abs_err scatter**, **ring-1 geo/euclidean ratio distribution**, **signed-error (bias) per level**.
29. **Recommend a deployable, GT-free mesh detector** (off_L0 residual percentile and/or ring-1 gradient ratio) with concrete thresholds.
30. **Separate, self-contained** mesh report (its own `outlier_report.md` + `plans/` final report); don't change the Gaussian report format.
31. **Full mesh section** in SKILL.md + `references/failure_modes.md`.

### Compute / policy / docs
32. **srun on CPU nodes, parallel**; no GPU in either script (model forward on CPU for the few recompute points).
33. **Stop & report** on anomalies (off-L0 clustering, failed round-trips, config mismatch) before final conclusions / pipeline edits.
34. Update **scripts/CLAUDE.md, DataSets/CLAUDE.md, geodesic_propagation/CLAUDE.md** at the end.
35. **Process what exists, note gaps** (levels 3–6, pose gaps).

---

## Implementation steps

### A. Mesh-aware analyzer (skill `analyze_outliers.py`)
- A1. `detect_input_type(input_path/csv_path)` + `--input-type` arg; thread `is_mesh` through.
- A2. `shape_tag()` mesh branch: parse `mesh_multilevel/<shape>/level_<N>` → `"<shape>/level_<N>"` (fix the collapse-to-`level_6` collision).
- A3. `mesh_dir_from_csv()`: map eval CSV → `TrainData/TOSCA/mesh_multilevel/<shape>/level_<N>_v<count>` (resolve `mesh.ply`, `bary_map.npz`, `gt_geodesic.npz`, `level_0_*`, and the per-shape JSONs).
- A4. `analyse_shape_mesh()` (guarded; reuses shared metrics): exclude sources; leak (under) + over (over) + starv; signed-error/bias; ring-1 gradient (needs faces + CSV gt + positions) → attribute + `ring1_anomaly`; L0 residual (bary_map) for all points + per-outlier → `off_L0` + enrichment + correlation; Inf→reachability→`unreachable`; cross-check JSONs.
- A5. Disable SDF/embedded-mesh/fold-suspect/verify-leak/leak-grad for mesh.
- A6. Reporting: mesh tables (category/level/shape) + 4 plots + recommended detector; mesh failure-mode caveat text.
- A7. Regression spot-check on one Gaussian CSV (identical output).

### B. `debug_mesh_normalization.py`
- B1. Load auto-located model+dataset config; print resolved params; assert config→builder propagation.
- B2. Stage-1 (`normalize_neighborhood`/`denormalize_neighborhood`) + Stage-2 (`_normalize_patches`/`_denormalize_results`) round-trip on a real cat patch (tol asserts).
- B3. mean-edge-length factor: compute at patch-gen and in the builder; assert equal.
- B4. Recompute pred for ~10 points × cat0 L3/L4/L6 via real `GaussianInputBuilder` + `denormalize_result`; compare to CSV `pred_dist`/`raw_pred`.
- B5. Exercise the eval transform (canonical-rotate, `normalize_all_neighbors=false`) on a mesh patch; confirm no corruption.
- B6. Report PASS/FAIL table; on FAIL, write a diagnosis + proposed fix to the plan/report, do not apply.

### C. Orchestration
- C1. tmux + parallel srun (CPU) over `cat*` first, then all 87. Follow the "one srun, split work" idiom; key skip on the result artifact.
- C2. Final report `plans/report_mesh_outlier_analysis_2026-06-25.md`; update the 3 CLAUDE.md files; ask before scaling to all 87.

---

## Open items / risks
1. `num_sources=4` vs 64 in `gt_geodesic`: analyzer uses CSV `gt_dist` directly to avoid source-subset mismatch; ring-1 gradient compares CSV gt of adjacent vertices (consistent).
2. L0 mesh is 1.78M verts (85 MB ply) — only **vertices** needed for bary projection; cache per shape.
3. `% of mesh scale` denominator must match `surf_dist_to_L0.json` convention — confirm at implementation, cross-check values.
4. Static analysis says the eval transform is correct; the empirical recompute-pred is the real test — if it disagrees with the CSV, that's the bug to surface (stop & report).
5. Reachability for Inf: needs mesh connected-components + source set; only relevant for shapes that had Inf-repair (gorilla, etc.).

## Status log
- 2026-06-25: Plan drafted from 44-question Q&A + provenance/eval-transform investigation. Implementing analyzer + norm-debug in parallel; iterating on `cat*`.
- 2026-06-25 (done): Both deliverables built + validated. norm-debug ALL-PASS (denorm↔CSV 1e-14) ⇒ no pipeline bug. Gaussian path regression-clean. Detector fixed to key on the abs-error tail (v1 missed mid-gt over-predictions). **Root cause of the tail = LEVEL decimation shortcut edges** (not GT/transfer/slivers), established via `_investigate_high_gradient.py`. Report + memory written; SKILL.md/failure_modes.md + 3 CLAUDE.md updated. All-87 run complete (340 CSVs / 9.0M pts; report §5.2): mean RMSE 0.119→0.038 no-tail; severity tracks thin-feature density (victoria/gorilla/david/michael worst, wolf/centaur/shark clean). DONE.
