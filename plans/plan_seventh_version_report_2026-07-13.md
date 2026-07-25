# Plan — Seventh Version Report + Presentation (2026-07-13)

**Goal:** produce `seventh_version_report.md/.docx` and `presentation_v7.pptx` (+ PDFs) in
`report_presentation/notebooklm_2026-05-28/`, adding the **mesh-vertex track** results
(clrf-81 tight, geo ring-4, geodesic PE) as a first-class citizen alongside the Gaussian track.

## Decisions (from 16 clickable questions, 2026-07-13)

1. **Plan file**: yes (this file); final report at the end.
2. **Structure**: keep the v6 skeleton but **refactor so the mesh track gets importance
   comparable to the Gaussian track** (method + results sections of its own).
3. **PPTX**: edit a copy of `presentation_updated.pptx` via python-pptx (preserve design);
   **8+ new/modified slides** for the mesh track.
4. **Supervisor conclusions**: dedicated "Conclusions from supervision & next steps" section
   (replaces/updates Path Forward) + slides. **Sphere benchmark listed FIRST**, marked not-yet-run.
5. **Convergence framing**: cautious — "approaching O(h³) is the target; the measured
   log-log slope is **below h³** (ours ≈ 1.4)". More accurate than FMM & Heat at every level;
   not yet at VTP accuracy.
6. **Report figures** (main body): `graphs/item2_all_animals_with_baselines.png`,
   `graphs/item4_animals_lines_mine.png`; heatmaps (level_5_v13600) for **centaur1, david10,
   wolf1** — value.png + signed.png each. Everything else (grids, per-animal graphs) → appendix.
7. **Tables**: full `tables/summary_by_animal_level.csv` reorganized **one sub-table per level**
   (the skill's tables.docx puts all levels in one cell — fix that).
8. **Baselines**: full table + honest caveats — heat fails on centaur0/horse0/michael0 + 45
   fine-level blow-ups (annotate, don't filter); VTP still more accurate than ours.
9. **Dataset pipeline description**: in-report at a relatively abstract level (butterfly-variant
   continuous L0, quadric/QEM decimation cascade-ladder-rf, isotropic remeshing motivation,
   obtuse-triangle motivation, ring-4); **full implementation detail in appendices** (allowed
   for other parts too).
10. **Geodesic PE**: methodology section describes the method only; the **Euclidean failure
    (jumps) explanation goes in the Discussion** (scientific-article convention); short mention
    in the abstract.
11. **Citations**: add the Butterfly article
    (https://www.sciencedirect.com/science/article/pii/S0893965924001071) **and** the PE paper
    arXiv:2201.12674 **with an "independently developed, found afterwards" note**.
12. **Naming**: `seventh_version_report.md/.docx`, `presentation_v7.pptx`; sixth-version files
    untouched.
13. **Outputs**: report .md + .docx, presentation .pptx, **PDF exports** of both.
14. **Build**: local only (python-docx / python-pptx); no NotebookLM.

## Source data

- v6 report: `report_presentation/notebooklm_2026-05-28/sixth_version_report.md` (499 lines).
- Mesh skill output: `geodesic_propagation/eval_propagation_debug/subdivide_mesh/tosca_mm_clrf_81_tight_geo_ring4/report_mesh/`
  (metrics.csv: 82 shapes × 7 levels × 4 methods; graphs/, heatmaps/, tables/).
- Key numbers (computed from metrics.csv, macro across 82 shapes):
  - Overall median MAE: **VTP 0.067 < Ours 0.090 < FMM 0.478 < Heat 0.683**.
  - Per-level macro-mean MAE (ours): L1 0.039 → L7 0.731; VTP L1 0.013 → L7 0.422;
    FMM L1 0.254 → L7 1.009.
  - Log-log slope (MAE vs mean edge length): ours ≈ **1.44**, VTP ≈ 1.69, FMM ≈ 0.66,
    Heat ≈ 0.35. (Below the cubic target — state honestly.)
  - Heat: fails entirely on centaur0/horse0/michael0 (Cholesky), 45/553 fine-level blow-ups.
- Method/config: `models/configs/subdivide_mesh/combined_tosca_mm_clrf_81_tight_geo_ring4.yaml`
  (ring 4, depth 4, cap 80, `pos_encoding_type: geodesic_center`, sort_by geodesic) +
  `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/combined_tosca_mm_clrf_81_tight.yaml`
  (input_type mesh, `use_geodesic_neighbors: true`, `normalize_from_center: true`, 4 sources).
- Dataset: `TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf` (82 shapes, 7 levels
  217600→3400, cascade-ladder-rf QEM subset decimation on butterfly L0; GenerateData/CLAUDE.md).
- Local geodesic solver: `distance/external/local_geodesic/` (C++ localized FMM,
  `plans/report_local_geodesic_neighbors_2026-06-30.md`).
- Supervisor discussion summary (user-provided, 2026-07): sphere benchmark mandatory; obtuse
  triangles hurt FMM → cleaner meshes (curvature-aware decimation + isotropic remesh);
  MMP-in-patches for mesh; Mahalanobis + recursive KNN for Gaussians; Laplacian first-eigenvector
  PE per patch; Roi CVPR 2026 + Gil/Aflalo functional-space papers; learn FMM error deltas.

## Report skeleton (v7)

1. Project Overview — reframed: two carriers (Gaussian splats / mesh vertices), mesh track promoted.
2. Background & Related Work — + butterfly subdivision ref [new], PE ref [new, independent note].
3. Why Geodesics on Gaussian Splats Are Hard (kept, trimmed).
4. Method — Gaussian track (condensed v6 §4).
5. **Method — Mesh-Vertex track [NEW]**: dataset pipeline (abstract), ring-4 topology patches,
   geodesic-from-center neighbors + geodesic PE (method only), FM propagation, 4 sources.
6. Results — Gaussian track (condensed v6 §5).
7. **Results — Mesh track [NEW]**: convergence graphs, baseline comparison + caveats,
   per-level tables, heatmaps (centaur1/david10/wolf1 L5).
8. **Discussion [NEW]**: Euclidean-PE/neighborhood failure ("jumps") → why geodesic PE fixes it;
   bias recap; convergence slope below h³; VTP gap.
9. **Conclusions from supervision & next steps [NEW]**: sphere first, obtuse triangles,
   MMP-in-patches, Mahalanobis+recursive KNN, Laplacian PE, literature integration, learn-FMM-delta.
10. Status and Next Steps (updated).
11. Bibliography (+2).
12. Appendix A — Changelog vs sixth version.
13. Appendix B — Mesh dataset implementation details (cascade-ladder-rf, on-L0 rebuild, VTP+repair).
14. Appendix C — Full per-animal × level tables (one sub-table per level) + comparison grids +
    per-animal convergence graphs.

## Presentation (presentation_v7.pptx)

Copy `presentation_updated.pptx` → `presentation_v7.pptx`; template = duplicate of slide 28 style.
New slides (inserted after slide 30 "Transformer on mesh", before Conclusions):

1. Mesh track — overview & motivation (splat failure modes vanish by construction).
2. Mesh dataset — butterfly L0 + decimation ladder (7 levels, 82 shapes).
3. Method — ring-4 topology patches + geodesic-from-center neighbors + geodesic PE.
4. Results — convergence graph (all animals + baselines) + slope caveat.
5. Results — per-level MAE table vs VTP/FMM/Heat + heat caveat.
6. Results — heatmaps (value): centaur1 / david10 / wolf1.
7. Results — signed-error heatmaps + what they show.
8. Discussion — why Euclidean PE fails (jumps) → geodesic PE.
9. Supervision conclusions & next steps (sphere first) — replaces/updates "Conclusions 3/3".
Also update title slide + conclusions slides to v7 status.

## Build steps

1. Copy needed figures into `figures/seventh_version/` (graphs, 6 heatmaps, 2 grids, per-animal).
2. Write `seventh_version_report.md`; derive per-level tables from summary_by_animal_level.csv.
3. `build_docx_v7.py` (extend build_docx_v6.py, param'd paths).
4. `edit_pptx_v7.py` (based on edit_pptx_v6.py duplicate-slide machinery).
5. PDFs via libreoffice (`soffice --convert-to pdf`).
6. Final report `plans/report_seventh_version_report_2026-07-13.md`; ask about README/CLAUDE.md.

## Amendments (rounds 5–8, 32 more questions, 2026-07-13)

1. **Headline stat = macro-MEAN** per (shape, level), consistent with graphs/tables:
   Ours 0.232 vs VTP 0.137, FMM 0.564, Heat 0.844 (median dropped).
2. **Slope framing**: ≈1.4 stated relative to FMM (≈2× FMM's measured 0.7), below h³.
3. **Drop shape-level VTP wins** (dog0 L7); frame VTP as the exact O(n² log n) class,
   ours leads the O(n log n) fast class.
4. **Scientific format**: NO supervisor attribution — §9 renamed **Next Steps** (impersonal);
   deck slide = "Future work — in priority order"; supervision content kept as the roadmap.
5. Training details → Appendix B; sibling ablation configs not mentioned; shark = caveat.
6. **§8.3 below-h³ causes** (user-specified): propagation accumulation; the PE distances are
   computed by FIRST-ORDER FMM; small edge lengths untested.
7. Heat failure details → Appendix C (one line in §7.4).
8. Deck: v6 slide 30 DELETED; title-slide subtitle updated (two-track + v7 date);
   all 3 conclusions slides refreshed; all slide numbers renumbered sequentially (42 slides).
9. PDFs via LibreOffice 26.2.4 extracted to `~/apps/libreoffice/` (conda-forge has no
   libreoffice package; official deb tarball, dpkg-deb extract, no sudo).
10. No git commit; no backup cleanup; update root CLAUDE.md + memory note.

## Status

- [x] Questions answered (16 + 32)
- [x] Plan written + amended
- [x] Report md (599 lines, 12 refs, appendices A–C with per-level tables)
- [x] Report docx (21 MB) + PDF (40 pages)
- [x] Presentation pptx (42 slides; 9 new mesh slides at 30–38) + PDF
- [x] Final report: [report_seventh_version_report_2026-07-13.md](report_seventh_version_report_2026-07-13.md)
