# TOSCA NCC SDF Evaluation — Action Plan (2026-05-28)

> Plan only. User will run. NotebookLM should treat this as the to-do for the 5th-version report Section 8.3.

## Goal

Produce TOSCA `ncc_3d_texture / high_res_subdivide_butterfly_3 / sweep_uXX` evaluation numbers using the SDF-variant model checkpoint, so the 5th-version report has TOSCA results comparable to the polynomial table.

Two evaluations are wanted:
- **Raw model vs GT** — fast, single shape, one source.
- **Full FM propagation** — much slower, only worth running on a shape that already validated cleanly.

## Configs (current, SDF variant)

| Role | Path |
|---|---|
| Train config | `models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml` |
| Dataset config | auto-resolved from train config |
| Gaussian sources list | `DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt` |
| Default example shape | `cat0 / high_res_subdivide_butterfly_3 / light_0 / sweep_u17` |
| Per-shape sweep index | from `scripts/tosca/benchmark/benchmark_tmux_ncc3d.sh` |

## Preconditions to verify before launching

For each shape you want to evaluate:

1. `output/point_cloud/iteration_45000/point_cloud.ply` exists (Gaussian splat training complete).
2. `output/point_cloud/iteration_45000/centers_sdf.ply` exists (per-Gaussian SDF computed).
3. `geodesic_distance/gt_geodesic.npz` exists, is symmetric, and has 0 sentinel rows.
4. `geodesic_distance/embedded_mesh/geodesic_mesh_data.npz` exists (CGAL projection).
5. Run validation:
   ```bash
   python scripts/tosca/subdivide/geodesic/step7b_validate_2026-05-22.py --subdir geodesic_distance
   ```

If any precondition fails, **stop and report** before proceeding (per CLAUDE.md "suspicious data policy").

## Stage 1 — raw-model evaluation (fast)

```bash
bash scripts/tosca/subdivide/evaluate_scripts/evaluate_model_vs_gt.sh \
  --node gipdeep10 \
  --gpus 1 \
  --time 1:00:00 \
  --train_config models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml \
  --gaussian_dir TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17
```

Expected output:
- `geodesic_propagation/eval_output/combined_tosca_subdivide_sdf_ring3/...` (CSV + heatmaps + DOCX report)

## Stage 2 — full FM propagation (slow)

Once raw-model accuracy looks good (MAE comparable to the polynomial 1.22e-05 scale or, more realistically, with the TOSCA `high_res_subdivide_butterfly_3` scale baseline you established earlier), run propagation:

```bash
bash scripts/tosca/subdivide/evaluate_scripts/run_eval_propagation.sh \
  --node gipdeep10 \
  --gpus 1 \
  --time 4:00:00 \
  --train_config models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml \
  --gaussian_dir TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17 \
  --max_visited 5000
```

Then for full propagation drop `--max_visited` (script default is 5000 for debug; remove it for full).

## Stage 3 — multi-shape sweep (if time allows)

```bash
bash scripts/tosca/subdivide/evaluate_scripts/run_all_evaluations_subdivide.sh \
  --shapes "cat0 dog0 centaur5 ..." \
  --skip_existing
```

Pick shapes from `tosca_all_ncc_3d.txt`. **Order by validation cleanliness first** — start with shapes whose `step7b_validate` passes without warnings. Gorilla and high-vertex shapes (>2.5M verts) may need a high-RAM node.

## Known gotchas (must document in 5th-version §4.2)

1. **MMP slivers**: collapse with `collapse_slivers_and_remap.py` before MMP — slivers cause MMP to hang indefinitely.
2. **Orphan Gaussians**: FMM repair (`geodesic_remesh_orphan_fix.py`) needed for any Gaussian whose nearest mesh vertex moved during subdivision.
3. **High-RAM shapes**: gorilla, david, michael2, victoria2 (>2.5M verts) need `--mem` on a high-RAM node.
4. **MMP per-source**: 32 sources × 24h jobs, no `--mem` for most shapes, `--cpus-per-task=1`.
5. **Backup before mesh mutation**: any script that modifies `geodesic_mesh_data.npz` or `mesh_batch_cache/` should back up first.

## After eval is done

1. Update `report_presentation/notebooklm_2026-05-28/fifth_version_skeleton.md` §8.3 with the resulting MAE table.
2. Optionally re-generate this NotebookLM notebook (or just add new sources to it) with:
   - The new `geodesic_eval_report.docx` for TOSCA.
   - The new `mae_table.csv` for TOSCA.
   - Representative heatmaps for TOSCA.
3. Re-generate the briefing-doc report and slide-deck artifacts so they include the TOSCA numbers.

## Open question for FPS-source test

User: *"It's actually expected because the recon surface is below the true one. I will run with FPS to see if it's better."*

Suggested experiment plan (in case it helps frame Section 9.4 of the report):
1. Pick `HyperbolicParaboloid / level_02 / light_0 / output` (the worst polynomial scene per the bias report).
2. Re-select sources via FPS over the **projected** Gaussian positions (not the raw centers) — this puts sources on the surface, not below it.
3. Re-run patch generation + raw eval + full FM.
4. Compare bias-vs-FM-rank curves to the existing run (`plans/report_bias_investigation_2026-05-27.md` §7).
5. If bias is reduced at deep bins, you have a strong "expected and explainable" framing.
