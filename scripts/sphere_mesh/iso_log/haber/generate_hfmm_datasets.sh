#!/usr/bin/env bash
# generate_hfmm_datasets.sh — build sphere_iso_log_mm_80_{k4,uniform}_hfmm one after the
# other (plan_haber_h_embedding_correction_2026-12-01, step E-6). CPU only; run in tmux.
# The two variants run SEQUENTIALLY so the per-level FMM cache (fmm_dvert.npz, written by
# whichever job touches a level first) is never written by two jobs at once.
#   bash scripts/sphere_mesh/iso_log/haber/generate_hfmm_datasets.sh ["node:slots ..."]
set -uo pipefail
cd "$(dirname "$0")/../../../.."
SLOTS="${1:-gipdeep12:16 gipdeep13:16 gipdeep7:10 gipdeep10:10}"
for V in k4_hfmm uniform_hfmm; do
  LOGD="_sphere_isolog_${V}_patches_logs"
  rm -f "$LOGD/_COMBINE_DONE" "$LOGD/_PERLEVEL_DONE" "$LOGD/_ABORT"
  bash scripts/sphere_mesh/iso_log/generate_patches_perlevel_iso_log.sh \
      --variant "$V" --rings "4" --node_slots "$SLOTS" --skip_existing
  until [[ -f "$LOGD/_COMBINE_DONE" || -f "$LOGD/_ABORT" ]]; do
    sleep 30
    tmux has-session -t "spherepatch_isolog_$V" 2>/dev/null || { sleep 20; break; }
  done
  if [[ ! -f "$LOGD/_COMBINE_DONE" ]]; then echo "[$V] FAILED (no _COMBINE_DONE)"; exit 1; fi
  echo "[$V] $(date '+%F %T') done"
done
echo HFMM_ALL_DONE
