#!/bin/bash
# Continuous MMP monitor: every 10 min checks each of the 28 shapes,
# auto-merges when all 16 batches are present, validates the result,
# and prints a progress summary.
# Run inside tmux: tmux attach -t mmp_monitor
set -uo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
LOGDIR="$ROOT/_mmp_logs"
PYTHON=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SCRIPT=GenerateData/compute_gaussian_geodesic_distances_tosca.py
BASE=TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture
INTERVAL=600   # seconds between checks

declare -a ALL_SHAPES=(
  "cat0|sweep_u16|3"    "cat0|sweep_u17|3"    "cat2|sweep_u20|3"
  "centaur0|sweep_u17|3" "centaur0|sweep_u8|3" "centaur1|sweep_u14|3"
  "centaur5|sweep_u14|3" "centaur5|sweep_u19|3"
  "david0|sweep_u16|3"  "david0|sweep_u17|3"
  "dog0|sweep_u15|3"    "dog0|sweep_u17|3"
  "gorilla5|sweep_u14|3" "gorilla5|sweep_u8|3" "gorilla8|sweep_u27|3"
  "horse0|sweep_u8|3"   "horse10|sweep_u14|3"  "horse10|sweep_u15|3"
  "michael0|sweep_u15|3" "michael0|sweep_u17|3"
  "michael16|sweep_u16|3" "michael16|sweep_u17|3"
  "michael2|sweep_u14|3" "michael2|sweep_u17|3"
  "victoria0|sweep_u15|3" "victoria2|sweep_u15_okd|3" "victoria2|sweep_u17|3"
  "wolf0|sweep_u8|4"
)

validate_geodesic() {
  local npz="$1"
  python3 -c "
import numpy as np, sys
d = np.load('$npz', allow_pickle=False)
src = d['source_indices'] if 'source_indices' in d else d.get('source_gaussian_indices', None)
dist = d['geodesic_distances']
n_src = int(len(src)) if src is not None else int(dist.shape[0])
n_gauss = int(dist.shape[1])
# Gaussians unreachable from ALL sources (disconnected components — expected/benign)
all_inf_gauss = int(np.isinf(dist).all(axis=0).sum())
all_inf_pct = float(all_inf_gauss / n_gauss * 100)
frac_inf = float(np.isinf(dist).mean() * 100)
# Accept up to 1% all-inf Gaussians (tiny disconnected mesh parts like teeth)
ok = n_src == 64 and all_inf_pct < 1.0
tag = 'OK' if ok else ('WARN:src' if n_src != 64 else 'WARN:inf>1%')
print(f'  sources={n_src}  gaussians={n_gauss}  all-inf-gauss={all_inf_gauss}({all_inf_pct:.2f}%)  inf%={frac_inf:.2f}  [{tag}]')
sys.exit(0 if ok else 1)
" 2>&1
}

run_merge() {
  local shape="$1" sweep="$2" but="$3"
  local gauss_out="$BASE/$shape/high_res_subdivide_butterfly_${but}/light_0/$sweep"
  local merge_log="$LOGDIR/${shape}_${sweep}.merge.log"
  echo "  [merge] $shape/$sweep → $merge_log"
  cd "$ROOT"
  source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
  conda activate geo_splat 2>/dev/null || true
  "$PYTHON" -u "$SCRIPT" \
    --gaussian_output "$gauss_out" \
    --shape "$shape" \
    --data_root TrainData/TOSCA/processed \
    --mesh_type gt \
    --embed_gaussians \
    --merge_only \
    > "$merge_log" 2>&1 && echo "  [merge] OK" || echo "  [merge] FAILED — see $merge_log"
}

do_check() {
  echo ""
  echo "════════════════════════════════════════════════════════"
  echo "  MMP MONITOR  $(date '+%Y-%m-%d %H:%M:%S')"
  echo "════════════════════════════════════════════════════════"

  local n_done=0 n_running=0 n_partial=0 n_none=0

  for entry in "${ALL_SHAPES[@]}"; do
    IFS='|' read -r SHAPE SWEEP BUT <<< "$entry"
    local but_dir="high_res_subdivide_butterfly_${BUT}/light_0"
    local geo_dir="$BASE/$SHAPE/$but_dir/$SWEEP/geodesic_distance"
    local npz="$geo_dir/gt_geodesic.npz"
    local partial_dir="$geo_dir/gt_partial"
    local in_queue
    in_queue=$(squeue -u "$USER" -o "%j" 2>/dev/null | grep -c "mmp_${SHAPE}_${SWEEP}" || true)

    # --- Already merged ---
    if [[ -f "$npz" ]]; then
      echo "  ✓ DONE    $SHAPE/$SWEEP"
      n_done=$((n_done+1))
      continue
    fi

    # --- Count today's partial files ---
    local n_partial_files
    n_partial_files=$(find "$partial_dir" -name "sources_batch_*.npz" \
      -newermt "2026-05-20 00:00:00" 2>/dev/null | wc -l)

    # --- All 16 batches present → auto-merge ---
    if [[ "$n_partial_files" -ge 16 ]]; then
      echo "  ⚡ MERGING $SHAPE/$SWEEP  ($n_partial_files batches ready)"
      run_merge "$SHAPE" "$SWEEP" "$BUT"
      # Validate
      if [[ -f "$npz" ]]; then
        local val
        val=$(validate_geodesic "$npz")
        echo "  → $val"
        if echo "$val" | grep -q "ok=YES"; then
          n_done=$((n_done+1))
        else
          echo "  ⚠ VALIDATION FAILED for $SHAPE/$SWEEP"
          n_done=$((n_done+1))  # still counts as done (investigation needed)
        fi
      else
        echo "  ⚠ Merge did not produce $npz"
      fi
      continue
    fi

    # --- Running with partial progress ---
    if [[ "$in_queue" -gt 0 ]] && [[ "$n_partial_files" -gt 0 ]]; then
      # Get last batch progress from log
      local progress
      progress=$(grep -o '[0-9]\+%|.*it/s\]' "$LOGDIR/${SHAPE}_${SWEEP}.log" 2>/dev/null | tail -1 || true)
      echo "  ⏳ RUNNING $SHAPE/$SWEEP  partials=$n_partial_files/16  $progress"
      n_running=$((n_running+1))
      continue
    fi

    # --- Running but no partials yet ---
    if [[ "$in_queue" -gt 0 ]]; then
      local elapsed
      elapsed=$(squeue -u "$USER" -o "%j %M" 2>/dev/null | grep "mmp_${SHAPE}_${SWEEP}" | awk '{print $2}' || true)
      echo "  ⏳ RUNNING $SHAPE/$SWEEP  no partials yet  elapsed=$elapsed"
      n_running=$((n_running+1))
      continue
    fi

    # --- Not running, has some partials (crashed mid-run) ---
    if [[ "$n_partial_files" -gt 0 ]]; then
      echo "  ✗ STALLED $SHAPE/$SWEEP  partials=$n_partial_files/16 (not in queue!)"
      n_partial=$((n_partial+1))
      continue
    fi

    # --- Nothing ---
    echo "  ✗ ABSENT  $SHAPE/$SWEEP  (no partials, not in queue)"
    n_none=$((n_none+1))
  done

  echo ""
  echo "  Summary: done=$n_done  running=$n_running  stalled=$n_partial  absent=$n_none / 28"
  echo "  Queue: $(squeue -u "$USER" -o "%T" 2>/dev/null | grep -c RUNNING || true) running, \
$(squeue -u "$USER" -o "%T" 2>/dev/null | grep -c PENDING || true) pending"
}

# Initial check immediately, then every INTERVAL seconds
do_check
while true; do
  sleep "$INTERVAL"
  do_check
done
