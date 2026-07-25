#!/usr/bin/env bash
# merge_when_ready.sh — Check all 28 shapes; merge any that finished computing.
#
# Rules:
#   - non-gorilla shapes: 16 partial files = all 64 sources computed (1 run)
#   - gorilla shapes    : 32 partial files = all 64 sources computed (2 runs)
#   - never merge while a tmux mmp/chain session is still alive for that shape
#   - skip shapes that already have gt_geodesic.npz
#
# Usage:
#   bash merge_when_ready.sh            # dry-run: shows what would be merged
#   bash merge_when_ready.sh --merge    # actually run --merge_only for ready shapes

set -u
DRY=true
[[ "${1:-}" == "--merge" ]] && DRY=false

PYTHON=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SCRIPT=/home/rotem.shezaf/RaDe-GS/GenerateData/compute_gaussian_geodesic_distances_tosca.py
BASE=TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture

cd /home/rotem.shezaf/RaDe-GS

ENTRIES=(
  "cat0|sweep_u16|3"       "cat0|sweep_u17|3"
  "cat2|sweep_u20|3"
  "centaur0|sweep_u17|3"   "centaur0|sweep_u8|3"
  "centaur1|sweep_u14|3"   "centaur5|sweep_u14|3"  "centaur5|sweep_u19|3"
  "david0|sweep_u16|3"     "david0|sweep_u17|3"
  "dog0|sweep_u15|3"       "dog0|sweep_u17|3"
  "gorilla5|sweep_u14|3"   "gorilla5|sweep_u8|3"   "gorilla8|sweep_u27|3"
  "horse0|sweep_u8|3"      "horse10|sweep_u14|3"   "horse10|sweep_u15|3"
  "michael0|sweep_u15|3"   "michael0|sweep_u17|3"
  "michael16|sweep_u16|3"  "michael16|sweep_u17|3"
  "michael2|sweep_u14|3"   "michael2|sweep_u17|3"
  "victoria0|sweep_u15|3"  "victoria2|sweep_u15_okd|3"  "victoria2|sweep_u17|3"
  "wolf0|sweep_u8|4"
)

echo "============================================================"
echo "  Merge-when-ready sweep  [dry=$DRY]  $(date)"
echo "============================================================"
printf "%-28s %-14s %7s / %6s  %s\n" "SHAPE" "SWEEP" "PARTIAL" "TARGET" "ACTION"
echo "--------------------------------------------------------------------"

n_merged=0
n_ready=0
n_done=0
n_running=0

for e in "${ENTRIES[@]}"; do
  IFS='|' read -r shape sweep but <<< "$e"
  dir="$BASE/$shape/high_res_subdivide_butterfly_${but}/light_0/$sweep"
  partial_dir="$dir/geodesic_distance/gt_partial"
  gaussian_output="$dir"

  # Already done?
  if [[ -f "$dir/geodesic_distance/gt_geodesic.npz" ]]; then
    n_done=$((n_done+1))
    printf "%-28s %-14s %7s / %6s  DONE\n" "$shape" "$sweep" "-" "-"
    continue
  fi

  partial_count=$(find "$partial_dir" -maxdepth 1 -name "*.npz" 2>/dev/null | wc -l)

  # Expected partials: gorilla → 32 (two runs of 32 sources each), others → 16
  if [[ "$shape" == gorilla* ]]; then
    target=32
  else
    target=16
  fi

  # Active? Check any tmux session whose name contains shape+sweep parts,
  # OR any SLURM job matching mmp_<shape> that's RUNNING/PENDING.
  sweep_short="${sweep#sweep_}"   # e.g. "u27" from "sweep_u27"
  tmux_active=$(tmux ls 2>/dev/null | grep -c "${shape}.*${sweep_short}\|${sweep_short}.*${shape}" || true)
  slurm_active=$(squeue -u rotem.shezaf -h -o "%j %T" 2>/dev/null | grep -c "^mmp_${shape}.*${sweep_short}" || true)
  active=$((tmux_active + slurm_active))

  if [[ "$partial_count" -ge "$target" && "$active" -eq 0 ]]; then
    n_ready=$((n_ready+1))
    if $DRY; then
      printf "%-28s %-14s %7d / %6d  READY (run with --merge)\n" "$shape" "$sweep" "$partial_count" "$target"
    else
      printf "%-28s %-14s %7d / %6d  MERGING...\n" "$shape" "$sweep" "$partial_count" "$target"
      $PYTHON "$SCRIPT" --gaussian_output "$gaussian_output" --merge_only
      n_merged=$((n_merged+1))
      echo "  -> merged: $dir/geodesic_distance/gt_geodesic.npz"
    fi
  elif [[ "$active" -gt 0 ]]; then
    n_running=$((n_running+1))
    printf "%-28s %-14s %7d / %6d  RUNNING\n" "$shape" "$sweep" "$partial_count" "$target"
  else
    # Not running, not complete: stalled or not started yet
    printf "%-28s %-14s %7d / %6d  IDLE\n" "$shape" "$sweep" "$partial_count" "$target"
  fi
done

echo "--------------------------------------------------------------------"
echo "  Done=$n_done  Running=$n_running  Ready(unmerged)=$n_ready  Merged=$n_merged"
if $DRY && [[ "$n_ready" -gt 0 ]]; then
  echo ""
  echo "  Re-run with --merge to merge $n_ready shape(s)."
fi
