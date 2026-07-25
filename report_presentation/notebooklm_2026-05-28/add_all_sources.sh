#!/bin/bash
# Add all 44 sources to notebook e779b20c-d8ac-4e2e-a3da-1caf68bc16d1
# Uses the v0.4.1 CLI syntax: notebooklm source add -n NB CONTENT [--type file]

set +e
NB="e779b20c-d8ac-4e2e-a3da-1caf68bc16d1"
NB_CMD="/home/rotem.shezaf/miniconda3/bin/notebooklm"
LOG="/home/rotem.shezaf/RaDe-GS/report_presentation/notebooklm_2026-05-28/ingest.log"
PRES_DIR="/home/rotem.shezaf/RaDe-GS/report_presentation/notebooklm_2026-05-28"

: > "$LOG"

addf() {
  local path="$1"
  echo "[$(date +%H:%M:%S)] file: $path" | tee -a "$LOG"
  $NB_CMD source add -n "$NB" --type file "$path" 2>&1 | tee -a "$LOG"
}

addu() {
  local url="$1"
  echo "[$(date +%H:%M:%S)] url: $url" | tee -a "$LOG"
  $NB_CMD source add -n "$NB" --type url "$url" 2>&1 | tee -a "$LOG"
}

# Papers
addf "/home/rotem.shezaf/RaDe-GS/RaDe_Gs.pdf"
addf "/home/rotem.shezaf/RaDe-GS/geodesic_propagation/2602.22275v1.pdf"
addu "https://arxiv.org/abs/2404.10772"
addu "https://arxiv.org/abs/2506.24096"
addu "https://arxiv.org/abs/2406.06521"
addu "https://arxiv.org/abs/2401.05320"
addu "https://arxiv.org/abs/2408.10380"

# Repo docs
addf "/home/rotem.shezaf/RaDe-GS/CLAUDE.md"
addf "/home/rotem.shezaf/RaDe-GS/README.md"
addf "/home/rotem.shezaf/RaDe-GS/GenerateData/CLAUDE.md"
addf "/home/rotem.shezaf/RaDe-GS/DataSets/CLAUDE.md"
addf "/home/rotem.shezaf/RaDe-GS/models/CLAUDE.md"
addf "/home/rotem.shezaf/RaDe-GS/geodesic_propagation/CLAUDE.md"
addf "/home/rotem.shezaf/RaDe-GS/sdf_analysis/CLAUDE.md"
addf "/home/rotem.shezaf/RaDe-GS/scripts/CLAUDE.md"

# Configs
addf "/home/rotem.shezaf/RaDe-GS/DataSets/configs/polynomial/combined_polynomial.yaml"
addf "/home/rotem.shezaf/RaDe-GS/models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml"
addf "/home/rotem.shezaf/RaDe-GS/models/configs/new_data_4_sources_uniform/combined_polynomial_ring3.yaml"
addf "/home/rotem.shezaf/RaDe-GS/models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml"

# Model code (concatenated)
addf "$PRES_DIR/transformer_architecture_code.txt"

# Reports
addf "/home/rotem.shezaf/RaDe-GS/report_presentation/Roni Kimel's Project Description - fourth version.docx"
addf "/home/rotem.shezaf/RaDe-GS/plans/report_bias_investigation_2026-05-27.md"
addf "/home/rotem.shezaf/RaDe-GS/geodesic_propagation/eval_output/new_dataset_1_source/report/geodesic_eval_report.docx"
addf "/home/rotem.shezaf/RaDe-GS/geodesic_propagation/eval_propagation_debug/backup_20260527_144827/new_dataset_1_source/report/geodesic_eval_report.docx"

# Claude-authored synthesis
addf "$PRES_DIR/fifth_version_skeleton.md"
addf "$PRES_DIR/fifth_version_report.md"
addf "$PRES_DIR/tosca_ncc_sdf_eval_plan.md"
addf "$PRES_DIR/architecture_notes.md"
addf "$PRES_DIR/mae_comparison_table.md"
addf "$PRES_DIR/bias_summary_for_slides.md"

# CSVs
addf "/home/rotem.shezaf/RaDe-GS/geodesic_propagation/eval_output/new_dataset_1_source/report/mae_table.csv"
addf "/home/rotem.shezaf/RaDe-GS/geodesic_propagation/eval_propagation_debug/backup_20260527_144827/new_dataset_1_source/report/mae_table.csv"

# Figures
for f in mae_table_raw_model.png mae_table_propagation.png error_graph_raw_model.png error_graph_propagation.png \
         raw_level_02_light_0_HyperbolicParaboloid.png raw_level_02_light_0_Paraboloid.png raw_level_02_light_0_Saddle.png \
         propagation_level_02_light_0_HyperbolicParaboloid.png propagation_level_02_light_0_Paraboloid.png propagation_level_02_light_0_Saddle.png \
         v4_image1.png v4_image2.png v4_image3.png; do
  addf "$PRES_DIR/figures/$f"
done

echo "[$(date +%H:%M:%S)] DONE adding sources"
$NB_CMD source list -n "$NB" 2>&1 | tail -5
