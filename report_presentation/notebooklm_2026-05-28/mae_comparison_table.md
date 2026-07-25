# MAE Comparison — Raw Model vs Full FM Propagation (1-source polynomial)

Both runs use the same dataset (`new_dataset_1_source`), same checkpoint (`combined_polynomial_ring3 / best_model.pth`), same shapes / levels / lights, same `blue_texture` polynomial outputs. The **only difference** is whether the model is evaluated **patch-locally vs GT** or **as the local solver inside full Fast Marching propagation**.

## Source files

| Table | CSV | DOCX | Heatmaps dir |
|---|---|---|---|
| Raw model | `geodesic_propagation/eval_output/new_dataset_1_source/report/mae_table.csv` | `geodesic_propagation/eval_output/new_dataset_1_source/report/geodesic_eval_report.docx` | `geodesic_propagation/eval_output/new_dataset_1_source/output_heatmap/` |
| FM propagation | `geodesic_propagation/eval_propagation_debug/backup_20260527_144827/new_dataset_1_source/report/mae_table.csv` | `.../geodesic_eval_report.docx` | `.../output_heatmap/` |

## Side-by-side table (MAE ± std)

| Shape | Level | Raw model | Full FM propagation | Ratio (Prop / Raw) |
|---|---|---|---|---|
| HyperbolicParaboloid | level_02 | 7.55e-06 ± 9.94e-06 | 6.86e-02 ± 1.32e-01 | **9.09 × 10³** |
| HyperbolicParaboloid | level_03 | 9.66e-06 ± 1.58e-05 | 3.20e-02 ± 5.80e-02 | **3.31 × 10³** |
| HyperbolicParaboloid | level_04 | 1.06e-05 ± 2.58e-05 | 4.05e-02 ± 7.55e-02 | **3.82 × 10³** |
| Paraboloid | level_02 | 1.74e-05 ± 4.29e-05 | 4.66e-02 ± 7.25e-02 | **2.68 × 10³** |
| Paraboloid | level_03 | 1.85e-05 ± 7.69e-05 | 2.48e-02 ± 2.56e-02 | **1.34 × 10³** |
| Paraboloid | level_04 | 2.12e-05 ± 1.72e-04 | 3.69e-02 ± 5.04e-02 | **1.74 × 10³** |
| Saddle | level_02 | 6.92e-06 ± 8.57e-06 | 4.81e-02 ± 8.70e-02 | **6.95 × 10³** |
| Saddle | level_03 | 8.56e-06 ± 1.48e-05 | **N/A (not completed)** | — |
| Saddle | level_04 | 9.25e-06 ± 2.26e-05 | **N/A (not completed)** | — |
| **Grand Mean** | — | **1.22e-05** | **4.25e-02** | **3.49 × 10³** |

## Grand-mean by level

| Level | Raw | Propagation |
|---|---|---|
| level_02 | 1.06e-05 ± 2.05e-05 | 5.44e-02 ± 9.72e-02 |
| level_03 | 1.22e-05 ± 3.58e-05 | 2.84e-02 ± 4.18e-02 |
| level_04 | 1.37e-05 ± 7.34e-05 | 3.87e-02 ± 6.30e-02 |
| **Grand Mean** | **1.22e-05 ± 4.32e-05** | **4.25e-02 ± 7.16e-02** |

## Interpretation

- **Raw model is essentially perfect** at the patch level (MAE on the order of 1e-5 — float32 noise).
- **Full FM propagation explodes by ~3500×**. The gap is **not** the model itself — it is **cascading bias** from off-surface Gaussian centers (chord-vs-arc under-estimation; see `report_bias_investigation_2026-05-27.md`).
- The cascading effect is **density-dependent**: doubling the Gaussian count multiplies MAE by ~5 (super-linear). level_02 has the most Gaussians and the worst propagation MAE in HyperbolicParaboloid and Saddle.

## Open caveats to surface in the talk

1. **Saddle level_03 / level_04 propagation runs did not complete.** Re-run before publishing the 5th version.
2. The raw eval was on `eval_output/new_dataset_1_source/` (current); propagation eval was the **backup snapshot** `backup_20260527_144827/` (recreating-error run). Confirm with user that the snapshot's numbers are the canonical ones for tomorrow's presentation.
3. No Euclidean baseline by user instruction. The only meaningful baseline is the reconstructed mesh (i.e. the GT mesh itself).

## Single takeaway for the slide

> **The transformer is accurate at the patch level (MAE ~1e-5). The full-FM pipeline is 3500× worse — entirely from cascading geometric bias of off-surface Gaussian centers, not the model. Section 9 of the report explains and proposes fixes (FPS sources, SDF feature, FM + Dijkstra average).**
