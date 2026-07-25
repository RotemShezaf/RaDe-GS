#!/usr/bin/env bash
# A3 dispatcher: launches one SLURM job per sweep (collapse_slivers_and_remap.py
# --angle-thresh 0.5 --max-rounds 5) as soon as that sweep's backup tar.gz
# appears in --backup-dir. Skips sweeps already collapsed (collapse_stats.json
# exists) and sweeps known to have 0 slivers (cat0/sweep_u17 per scan_slivers).
#
# Usage:
#   dispatch_collapse_when_backed_up.sh \
#       --backup-dir TrainData/_geodesic_backups_2026-05-23 \
#       --angle-thresh 0.5 --max-rounds 5
#
# Idempotent: re-launching it skips already-launched/completed sweeps.

set -euo pipefail
cd "$(dirname "$0")/../../../.."

BACKUP_DIR=TrainData/_geodesic_backups_2026-05-23
ANGLE=0.5
MAX_ROUNDS=5
POLL=60
LOG_DIR=/tmp/A3_collapse_logs
mkdir -p "$LOG_DIR"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --backup-dir) BACKUP_DIR="$2"; shift 2;;
    --angle-thresh) ANGLE="$2"; shift 2;;
    --max-rounds) MAX_ROUNDS="$2"; shift 2;;
    --poll) POLL="$2"; shift 2;;
    *) echo "unknown arg: $1" >&2; exit 1;;
  esac
done

PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SCRIPT=scripts/tosca/subdivide/geodesic/collapse_slivers_and_remap.py

# Map a backup tar name (e.g., cat0__u16__geodesic.tar.gz) → sweep path.
sweep_for_tar() {
  local fname="$1"
  local stem="${fname%__geodesic.tar.gz}"
  local shape="${stem%%__*}"
  local sweep_id="${stem##*__}"  # e.g., u16
  echo "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/${shape}/high_res_subdivide_butterfly_3/light_0/sweep_${sweep_id}"
}

# Sweeps that scan_slivers identified as already clean: skip.
declare -A SKIP=(
  ["cat0__u17__geodesic.tar.gz"]=1
)

declare -A LAUNCHED=()

while true; do
  # Count remaining (not launched, not skipped) tars.
  remaining=0
  for tar in "$BACKUP_DIR"/*.tar.gz; do
    [[ -f "$tar" ]] || continue
    fname="$(basename "$tar")"
    [[ -n "${SKIP[$fname]:-}" ]] && continue
    [[ -n "${LAUNCHED[$fname]:-}" ]] && continue

    sweep="$(sweep_for_tar "$fname")"
    stats="$sweep/geodesic_distance/embedded_mesh/collapse_stats.json"
    if [[ -f "$stats" ]]; then
      echo "[skip-collapsed] $fname (stats exist)"
      LAUNCHED[$fname]=1
      continue
    fi

    if [[ ! -d "$sweep/geodesic_distance/embedded_mesh" ]]; then
      echo "[warn] no sweep dir for $fname → $sweep"
      LAUNCHED[$fname]=1
      continue
    fi

    job_name="col_${fname%__geodesic.tar.gz}"
    log_file="$LOG_DIR/${job_name}.log"
    echo "[launch] $job_name → $sweep"
    sbatch --job-name="$job_name" \
           --cpus-per-task=4 --time=1:00:00 \
           --output="$log_file" --error="$log_file" \
           --wrap "$PY -u $SCRIPT --sweep $sweep --angle-thresh $ANGLE --max-rounds $MAX_ROUNDS" \
           || { echo "[FAIL-sbatch] $job_name"; remaining=$((remaining+1)); continue; }
    LAUNCHED[$fname]=1
  done

  # Exit when backup process is done AND all tars are launched/skipped.
  if ! pgrep -u "$USER" -f backup_geodesic_all.sh >/dev/null; then
    echo "[backup-done] checking final tar count..."
    final_remaining=0
    for tar in "$BACKUP_DIR"/*.tar.gz; do
      [[ -f "$tar" ]] || continue
      fname="$(basename "$tar")"
      [[ -n "${SKIP[$fname]:-}" ]] && continue
      [[ -n "${LAUNCHED[$fname]:-}" ]] && continue
      final_remaining=$((final_remaining+1))
    done
    if [[ "$final_remaining" -eq 0 ]]; then
      echo "[dispatcher-done] all sweeps launched/skipped"
      exit 0
    fi
  fi

  sleep "$POLL"
done
