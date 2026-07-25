#!/bin/bash
# Wait for generated artifacts and download them.

set -e
PRES_DIR="/home/rotem.shezaf/RaDe-GS/report_presentation/notebooklm_2026-05-28"
NB_CMD="/home/rotem.shezaf/miniconda3/bin/notebooklm"
NOTEBOOK_ID=$(cat "$PRES_DIR/notebook_id.txt")

echo "[$(date)] Waiting for artifacts and downloading to $PRES_DIR"

# Wait for each artifact type (uses the CLI's built-in wait)
for t in report slide-deck audio mind-map data-table; do
  echo "[$(date)] Waiting for $t ..."
  $NB_CMD artifact wait "$NOTEBOOK_ID" --type "$t" --timeout 1800 || echo "  (timeout — will try download anyway)"
done

# Download
$NB_CMD download report     "$NOTEBOOK_ID" "$PRES_DIR/fifth_version_draft.md"
$NB_CMD download slide-deck "$NOTEBOOK_ID" "$PRES_DIR/presentation.pdf"
$NB_CMD download audio      "$NOTEBOOK_ID" "$PRES_DIR/podcast.m4a"
$NB_CMD download mind-map   "$NOTEBOOK_ID" "$PRES_DIR/mindmap.json"
$NB_CMD download data-table "$NOTEBOOK_ID" "$PRES_DIR/configs_comparison.csv"

echo ""
echo "[$(date)] Downloads complete. Contents of $PRES_DIR:"
ls -lh "$PRES_DIR/"
