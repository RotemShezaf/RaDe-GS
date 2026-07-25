# NotebookLM Source Manifest — RaDe-GS 2026-05-28 Presentation & Report

Notebook title: **`RaDe-GS — 2026-05-28 Presentation & Report`**  
Output dir: `/home/rotem.shezaf/RaDe-GS/report_presentation/notebooklm_2026-05-28/`  
Source count: **44 / 50** (headroom: 6 slots for late additions)

Legend: 📄 file upload · 🔗 URL · 🖼 image · 📝 Claude-authored text

---

## A. External papers (7)

| # | Type | Source | Label |
|---|---|---|---|
| 1 | 📄 | `/home/rotem.shezaf/RaDe-GS/RaDe_Gs.pdf` | RaDe-GS — Rasterizing Depth in Gaussian Splatting (Zhang et al. 2024) |
| 2 | 📄 | `/home/rotem.shezaf/RaDe-GS/geodesic_propagation/2602.22275v1.pdf` | Deep Accurate Solver for the Geodesic Problem (Huberman, Bracha, Kimmel 2026 arXiv — patch propagator) |
| 3 | 🔗 | `https://arxiv.org/abs/2404.10772` | Gaussian Opacity Fields (Yu et al. 2024) |
| 4 | 🔗 | `https://arxiv.org/abs/2506.24096` | MILo: Mesh-In-the-Loop Gaussian Splatting (Guédon et al. 2025) |
| 5 | 🔗 | `https://arxiv.org/abs/2406.06521` | PGSR: Planar-based Gaussian Splatting (Chen et al. 2024) |
| 6 | 🔗 | `https://arxiv.org/abs/2401.05320` | Shape-Splats (Liu et al. 2024) |
| 7 | 🔗 | `https://arxiv.org/abs/2408.10380` | ShapeSplat / Gaussian-MAE (Ma et al. 2024) |

## B. Repo documentation (8)

| # | Type | Source | Label |
|---|---|---|---|
| 8 | 📄 | `CLAUDE.md` | Project root — pipeline overview |
| 9 | 📄 | `README.md` | Project root README — RaDe-GS install & training |
| 10 | 📄 | `GenerateData/CLAUDE.md` | Data generation module |
| 11 | 📄 | `DataSets/CLAUDE.md` | Training patch generation module |
| 12 | 📄 | `models/CLAUDE.md` | GaussianPatchTransformer module |
| 13 | 📄 | `geodesic_propagation/CLAUDE.md` | Fast Marching propagation module |
| 14 | 📄 | `sdf_analysis/CLAUDE.md` | Per-Gaussian SDF analysis module |
| 15 | 📄 | `scripts/CLAUDE.md` | Pipeline orchestration scripts |

## C. Current configs (4)

| # | Type | Source | Label |
|---|---|---|---|
| 16 | 📄 | `DataSets/configs/polynomial/combined_polynomial.yaml` | Polynomial combined config (1 src) |
| 17 | 📄 | `models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml` | 1-source polynomial training config |
| 18 | 📄 | `models/configs/new_data_4_sources_uniform/combined_polynomial_ring3.yaml` | 4-sources uniform polynomial training config |
| 19 | 📄 | `models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml` | TOSCA subdivide-butterfly-3 SDF training config |

## D. Model architecture code (1, concatenated)

| # | Type | Source | Label |
|---|---|---|---|
| 20 | 📝 | `report_presentation/notebooklm_2026-05-28/transformer_architecture_code.txt` | Concatenated: GaussianPatchTransformer.py + transformer.py + train script + const.py |

## E. Reports (4)

| # | Type | Source | Label |
|---|---|---|---|
| 21 | 📄 | `report_presentation/Roni Kimel's Project Description - fourth version.docx` | Fourth-version report (April 2026) — base for the fifth |
| 22 | 📄 | `plans/report_bias_investigation_2026-05-27.md` | Bias investigation report (2026-05-27) |
| 23 | 📄 | `geodesic_propagation/eval_output/new_dataset_1_source/report/geodesic_eval_report.docx` | 1-source raw-model eval DOCX |
| 24 | 📄 | `geodesic_propagation/eval_propagation_debug/backup_20260527_144827/new_dataset_1_source/report/geodesic_eval_report.docx` | 1-source FM propagation eval DOCX (backup snapshot) |

## F. Claude-authored synthesis text (5)

| # | Type | Source | Label |
|---|---|---|---|
| 25 | 📝 | `report_presentation/notebooklm_2026-05-28/fifth_version_skeleton.md` | Fifth-version report skeleton with TBD placeholders |
| 26 | 📝 | `report_presentation/notebooklm_2026-05-28/tosca_ncc_sdf_eval_plan.md` | TOSCA NCC SDF evaluation action plan |
| 27 | 📝 | `report_presentation/notebooklm_2026-05-28/architecture_notes.md` | Architecture notes (transformer + FM + normalization + SDF + TOSCA repair) |
| 28 | 📝 | `report_presentation/notebooklm_2026-05-28/mae_comparison_table.md` | Raw model vs full FM propagation comparison table |
| 29 | 📝 | `report_presentation/notebooklm_2026-05-28/bias_summary_for_slides.md` | One-page bias summary for the slide deck |

## G. Numerical results (2 CSVs)

| # | Type | Source | Label |
|---|---|---|---|
| 30 | 📄 | `geodesic_propagation/eval_output/new_dataset_1_source/report/mae_table.csv` | 1-source raw model MAE table |
| 31 | 📄 | `geodesic_propagation/eval_propagation_debug/backup_20260527_144827/new_dataset_1_source/report/mae_table.csv` | 1-source full FM propagation MAE table |

## H. Figures (13)

### Tables / error graphs
| # | Type | Source |
|---|---|---|
| 32 | 🖼 | `report_presentation/notebooklm_2026-05-28/figures/mae_table_raw_model.png` |
| 33 | 🖼 | `report_presentation/notebooklm_2026-05-28/figures/mae_table_propagation.png` |
| 34 | 🖼 | `report_presentation/notebooklm_2026-05-28/figures/error_graph_raw_model.png` |
| 35 | 🖼 | `report_presentation/notebooklm_2026-05-28/figures/error_graph_propagation.png` |

### Heatmaps — level_02 light_0 per shape (raw model)
| # | Type | Source |
|---|---|---|
| 36 | 🖼 | `report_presentation/notebooklm_2026-05-28/figures/raw_level_02_light_0_HyperbolicParaboloid.png` |
| 37 | 🖼 | `report_presentation/notebooklm_2026-05-28/figures/raw_level_02_light_0_Paraboloid.png` |
| 38 | 🖼 | `report_presentation/notebooklm_2026-05-28/figures/raw_level_02_light_0_Saddle.png` |

### Heatmaps — level_02 light_0 per shape (FM propagation)
| # | Type | Source |
|---|---|---|
| 39 | 🖼 | `report_presentation/notebooklm_2026-05-28/figures/propagation_level_02_light_0_HyperbolicParaboloid.png` |
| 40 | 🖼 | `report_presentation/notebooklm_2026-05-28/figures/propagation_level_02_light_0_Paraboloid.png` |
| 41 | 🖼 | `report_presentation/notebooklm_2026-05-28/figures/propagation_level_02_light_0_Saddle.png` |

### Fourth-version DOCX embedded figures
| # | Type | Source |
|---|---|---|
| 42 | 🖼 | `report_presentation/notebooklm_2026-05-28/figures/v4_image1.png` — pipeline diagram |
| 43 | 🖼 | `report_presentation/notebooklm_2026-05-28/figures/v4_image2.png` — architecture / mesh figure |
| 44 | 🖼 | `report_presentation/notebooklm_2026-05-28/figures/v4_image3.png` — architecture / mesh figure |

---

## Excluded (per user instructions)

- Kerbl et al. 3DGS paper (Q10: no).
- sqrt(3) subdivision paper (Q7: no).
- Generic FMM paper (1-s2.0-S0893965924001071) (Q8: ignore).
- TOSCA mesh validation summary PDFs (Q45: no).
- Per-source eval JSONs (Q34: yes was given — but rolled into CSV + summary instead; can add later if needed).
- Old `notebooklm_context_2026-05-24_TOSCA*.txt` (Q22: no).
- `plans/report_eval_propagation_debug_2026-05-26.md` as a source (Q28: no) — but its key findings are embedded in `bias_summary_for_slides.md`, `architecture_notes.md`, and the 5th-version skeleton.
- 3DGS-rendered views of Gaussian fields (Q40: no).
- Training curves (Q39: no).
- All 60+ heatmaps — only 6 representative ones included (Q36 ambiguous, defaulted to representative subset to fit 50-source cap).

## Headroom (6 slots reserved for late additions)

Possible later additions if you want:
- TOSCA eval CSV/DOCX once Stage 1 of `tosca_ncc_sdf_eval_plan.md` completes.
- Saddle level_03/level_04 propagation CSV once the run finishes.
- New bias-bin chart from the FPS-source experiment.
- Heatmap from a TOSCA shape (cat0 sweep_u17).
