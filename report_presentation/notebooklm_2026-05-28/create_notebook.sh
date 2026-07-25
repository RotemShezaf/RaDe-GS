#!/bin/bash
# Create the RaDe-GS NotebookLM notebook and ingest all 44 sources.
#
# Prerequisite: notebooklm session is valid.
#   Verify with:  /home/rotem.shezaf/miniconda3/bin/notebooklm list
#   If auth expired:
#     1) On LOCAL machine: notebooklm login    (opens browser, saves storage_state.json)
#     2) From LOCAL machine: scp ~/.notebooklm/profiles/default/storage_state.json \
#          gipdeep:~/.notebooklm/profiles/default/storage_state.json
#
# Usage:
#   bash report_presentation/notebooklm_2026-05-28/create_notebook.sh
#
# Output: prints NOTEBOOK_ID, which you can then feed into generate_artifacts.sh

set -e
cd /home/rotem.shezaf/RaDe-GS
NB_CMD="/home/rotem.shezaf/miniconda3/bin/notebooklm"
TITLE="RaDe-GS — 2026-05-28 Presentation & Report"
PRES_DIR="/home/rotem.shezaf/RaDe-GS/report_presentation/notebooklm_2026-05-28"
LOG="$PRES_DIR/create_notebook.log"

echo "[$(date)] Creating notebook: $TITLE" | tee "$LOG"

# Step 1: create notebook
NOTEBOOK_ID=$($NB_CMD create "$TITLE" --json 2>&1 | tee -a "$LOG" | python3 -c "import sys, json; print(json.loads(sys.stdin.read()).get('notebook_id') or json.loads(sys.stdin.read()).get('id'))" 2>/dev/null || true)

# Fallback: parse from text output
if [ -z "$NOTEBOOK_ID" ]; then
  NOTEBOOK_ID=$($NB_CMD list 2>/dev/null | grep -F "$TITLE" | head -1 | awk '{print $1}')
fi

if [ -z "$NOTEBOOK_ID" ]; then
  echo "ERROR: could not obtain NOTEBOOK_ID. Check log: $LOG"
  exit 1
fi

echo "NOTEBOOK_ID=$NOTEBOOK_ID" | tee -a "$LOG"
echo "$NOTEBOOK_ID" > "$PRES_DIR/notebook_id.txt"

# Helper
add_file()  { echo "[$(date)] add_file  $1" | tee -a "$LOG"; $NB_CMD source add "$NOTEBOOK_ID" --file "$1" 2>&1 | tee -a "$LOG"; }
add_url()   { echo "[$(date)] add_url   $1" | tee -a "$LOG"; $NB_CMD source add "$NOTEBOOK_ID" --url "$1"  2>&1 | tee -a "$LOG"; }

# A. External papers (7)
add_file "/home/rotem.shezaf/RaDe-GS/RaDe_Gs.pdf"
add_file "/home/rotem.shezaf/RaDe-GS/geodesic_propagation/2602.22275v1.pdf"
add_url  "https://arxiv.org/abs/2404.10772"
add_url  "https://arxiv.org/abs/2506.24096"
add_url  "https://arxiv.org/abs/2406.06521"
add_url  "https://arxiv.org/abs/2401.05320"
add_url  "https://arxiv.org/abs/2408.10380"

# B. Repo documentation (8)
add_file "/home/rotem.shezaf/RaDe-GS/CLAUDE.md"
add_file "/home/rotem.shezaf/RaDe-GS/README.md"
add_file "/home/rotem.shezaf/RaDe-GS/GenerateData/CLAUDE.md"
add_file "/home/rotem.shezaf/RaDe-GS/DataSets/CLAUDE.md"
add_file "/home/rotem.shezaf/RaDe-GS/models/CLAUDE.md"
add_file "/home/rotem.shezaf/RaDe-GS/geodesic_propagation/CLAUDE.md"
add_file "/home/rotem.shezaf/RaDe-GS/sdf_analysis/CLAUDE.md"
add_file "/home/rotem.shezaf/RaDe-GS/scripts/CLAUDE.md"

# C. Configs (4)
add_file "/home/rotem.shezaf/RaDe-GS/DataSets/configs/polynomial/combined_polynomial.yaml"
add_file "/home/rotem.shezaf/RaDe-GS/models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml"
add_file "/home/rotem.shezaf/RaDe-GS/models/configs/new_data_4_sources_uniform/combined_polynomial_ring3.yaml"
add_file "/home/rotem.shezaf/RaDe-GS/models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml"

# D. Model code (1)
add_file "$PRES_DIR/transformer_architecture_code.txt"

# E. Reports (4)
add_file "/home/rotem.shezaf/RaDe-GS/report_presentation/Roni Kimel's Project Description - fourth version.docx"
add_file "/home/rotem.shezaf/RaDe-GS/plans/report_bias_investigation_2026-05-27.md"
add_file "/home/rotem.shezaf/RaDe-GS/geodesic_propagation/eval_output/new_dataset_1_source/report/geodesic_eval_report.docx"
add_file "/home/rotem.shezaf/RaDe-GS/geodesic_propagation/eval_propagation_debug/backup_20260527_144827/new_dataset_1_source/report/geodesic_eval_report.docx"

# F. Claude-authored synthesis (5)
add_file "$PRES_DIR/fifth_version_skeleton.md"
add_file "$PRES_DIR/tosca_ncc_sdf_eval_plan.md"
add_file "$PRES_DIR/architecture_notes.md"
add_file "$PRES_DIR/mae_comparison_table.md"
add_file "$PRES_DIR/bias_summary_for_slides.md"

# G. CSVs (2)
add_file "/home/rotem.shezaf/RaDe-GS/geodesic_propagation/eval_output/new_dataset_1_source/report/mae_table.csv"
add_file "/home/rotem.shezaf/RaDe-GS/geodesic_propagation/eval_propagation_debug/backup_20260527_144827/new_dataset_1_source/report/mae_table.csv"

# H. Figures (13)
add_file "$PRES_DIR/figures/mae_table_raw_model.png"
add_file "$PRES_DIR/figures/mae_table_propagation.png"
add_file "$PRES_DIR/figures/error_graph_raw_model.png"
add_file "$PRES_DIR/figures/error_graph_propagation.png"
add_file "$PRES_DIR/figures/raw_level_02_light_0_HyperbolicParaboloid.png"
add_file "$PRES_DIR/figures/raw_level_02_light_0_Paraboloid.png"
add_file "$PRES_DIR/figures/raw_level_02_light_0_Saddle.png"
add_file "$PRES_DIR/figures/propagation_level_02_light_0_HyperbolicParaboloid.png"
add_file "$PRES_DIR/figures/propagation_level_02_light_0_Paraboloid.png"
add_file "$PRES_DIR/figures/propagation_level_02_light_0_Saddle.png"
add_file "$PRES_DIR/figures/v4_image1.png"
add_file "$PRES_DIR/figures/v4_image2.png"
add_file "$PRES_DIR/figures/v4_image3.png"

echo ""
echo "DONE. Notebook ID saved at $PRES_DIR/notebook_id.txt"
echo "Notebook ID: $NOTEBOOK_ID"
echo ""
echo "Next: run generate_artifacts.sh to produce report + slides + audio + mind-map + data-table"
