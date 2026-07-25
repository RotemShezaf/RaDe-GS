#!/bin/bash
# Generate the requested artifacts from the RaDe-GS notebook:
#   - briefing-doc report (markdown, with placeholders for TBDs)
#   - slide deck (PDF, presenter format)
#   - audio podcast (deep_dive, default length)
#   - mind map (JSON)
#   - data table comparing configs (CSV)
#
# Prerequisite: create_notebook.sh has been run successfully and
#               notebook_id.txt exists in this directory.
#
# Usage:
#   bash report_presentation/notebooklm_2026-05-28/generate_artifacts.sh

set -e
PRES_DIR="/home/rotem.shezaf/RaDe-GS/report_presentation/notebooklm_2026-05-28"
NB_CMD="/home/rotem.shezaf/miniconda3/bin/notebooklm"
NOTEBOOK_ID=$(cat "$PRES_DIR/notebook_id.txt")
LOG="$PRES_DIR/generate_artifacts.log"

echo "[$(date)] Generating artifacts for notebook $NOTEBOOK_ID" | tee "$LOG"

# 1. Briefing-doc report (with placeholders for TBDs)
echo "[$(date)] [1/5] generate report (briefing_doc)" | tee -a "$LOG"
$NB_CMD generate report "$NOTEBOOK_ID" --format briefing_doc \
  --instructions "Use the fifth_version_skeleton.md as the structural backbone. For every <TBD-USER> placeholder, leave a clearly-marked placeholder and explain what data is needed. For every <TBD-CLAUDE> placeholder, fill in using the cited research from the notebook sources. Preserve the section numbering. Cite sources for every numerical claim." \
  2>&1 | tee -a "$LOG"

# 2. Slide deck (presenter_slides format for dynamic 20-min talk)
echo "[$(date)] [2/5] generate slide-deck (presenter_slides)" | tee -a "$LOG"
$NB_CMD generate slide-deck "$NOTEBOOK_ID" --format presenter_slides \
  --instructions "20-minute presentation to the report instructor. Build 25–35 slides organized so the speaker can pick which subset to show: (1) Title, (2) one-slide overview, (3) pipeline diagram, (4) polynomial GT geodesic, (5) TOSCA subdivide+NCC+SDF — open issue: in progress, (6) transformer architecture, (7) two-stage normalization, (8) FM propagation + Euclidean ring-1 seeding, (9) results table raw vs propagation, (10) heatmaps, (11) the BIAS — root cause + GT-oracle confirmation, (12) bias mitigations: FPS sources / SDF / FM+Dijkstra average, (13) what's next, (14) thank you. Include placeholders for TOSCA NCC SDF results and FPS-source results that the user is still running. Cite sources." \
  2>&1 | tee -a "$LOG"

# 3. Audio podcast
echo "[$(date)] [3/5] generate audio (deep_dive default)" | tee -a "$LOG"
$NB_CMD generate audio "$NOTEBOOK_ID" --format deep_dive --length default --language en \
  --instructions "Single-host, 10–15 min deep dive. Focus 50% on the bias root-cause and the GT-oracle ablation that proves it. Mention that this is a research prototype, not production. Don't downplay the open issues (Saddle propagation incomplete, TOSCA NCC SDF eval pending)." \
  2>&1 | tee -a "$LOG"

# 4. Mind map
echo "[$(date)] [4/5] generate mind-map" | tee -a "$LOG"
$NB_CMD generate mind-map "$NOTEBOOK_ID" 2>&1 | tee -a "$LOG"

# 5. Data table — config / dataset / result comparison
echo "[$(date)] [5/5] generate data-table" | tee -a "$LOG"
$NB_CMD generate data-table "$NOTEBOOK_ID" \
  --instructions "Compare current configs side-by-side. Rows: configuration (1-source / 4-sources-uniform / TOSCA-SDF). Columns: dataset path, train config, dataset config, # GT sources per shape, key features (SDF in/out, ring depth, normalize_all_neighbors), evaluation MAE (raw / propagation), known issues, status. Include the past attempts row at the bottom marked 'deprecated'." \
  2>&1 | tee -a "$LOG"

echo "[$(date)] All artifact generation requests submitted. Run download_artifacts.sh after polling."
