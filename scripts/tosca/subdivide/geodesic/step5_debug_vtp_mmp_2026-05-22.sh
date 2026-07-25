#!/bin/bash
# Step 5 dispatcher (2026-05-22 campaign)
#
# For each shape in DataSets/configs/.../tosca_all_ncc_3d.txt, launch
# TWO srun jobs in parallel:
#   1) VTP one-source debug   → <base>/geodesic_distance/             (reusable)
#   2) MMP one-source debug   → <base>/geodesic_distance_mmp_debug/   (discardable)
#
# Both use --num_sources 64 --current_sources 1 --fps_seed 0 so the
# computed source is the FPS-of-1 from a 64-pool and CAN be re-used by
# a subsequent --current_sources 32 production run with the same seed.
#
# 28 shapes × 2 backends = 56 srun jobs, dispatched round-robin across
# the configured node list.
#
# USAGE:
#   bash scripts/tosca/subdivide/geodesic/step5_debug_vtp_mmp_2026-05-22.sh
#
# Flags:
#   --dry_run      Print but do not launch
#   --nodes LIST   Comma-separated nodelist (default: gipdeep7,9,10,11,12,13,14)
#   --cpus N       cpus-per-task (default: 8)
#   --time T       SLURM time limit (default: 04:00:00)
#   --shapes LIST  Comma-separated <shape>|<sweep> (default: all from sources_txt)
#   --backends L   Comma-separated subset of {vtp,mmp} (default: vtp,mmp)

set -euo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
COMPUTE="$ROOT/GenerateData/compute_gaussian_geodesic_distances_tosca.py"
SOURCES_TXT="$ROOT/DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"
DATA_ROOT="$ROOT/TrainData/TOSCA/processed"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$ROOT/scripts/tosca/subdivide/geodesic/_step5_logs_$STAMP"

NODES="gipdeep7,gipdeep9,gipdeep10,gipdeep11,gipdeep12,gipdeep13,gipdeep14"
CPUS=8
TIME="04:00:00"
SHAPES_FILTER=""
BACKENDS="vtp,mmp"
DRY_RUN=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --dry_run)  DRY_RUN=true;       shift ;;
    --nodes)    NODES="$2";         shift 2 ;;
    --cpus)     CPUS="$2";          shift 2 ;;
    --time)     TIME="$2";          shift 2 ;;
    --shapes)   SHAPES_FILTER="$2"; shift 2 ;;
    --backends) BACKENDS="$2";      shift 2 ;;
    *) echo "Unknown opt $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$LOG_DIR"
echo "log_dir = $LOG_DIR"

IFS=',' read -ra NODE_ARR <<< "$NODES"
IFS=',' read -ra BACKEND_ARR <<< "$BACKENDS"

declare -A WANT=()
if [[ -n "$SHAPES_FILTER" ]]; then
  IFS=',' read -ra WA <<< "$SHAPES_FILTER"
  for k in "${WA[@]}"; do WANT["$k"]=1; done
fi

# Build job list from sources_txt
JOBS=()
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  base="$line"
  # extract <shape>/<sweep>
  shape=$(echo "$base" | grep -oP 'ncc_3d_texture/\K[^/]+')
  sweep=$(echo "$base" | awk -F'/' '{print $NF}')
  key="${shape}|${sweep}"
  if [[ ${#WANT[@]} -gt 0 && -z "${WANT[$key]+x}" ]]; then continue; fi
  for be in "${BACKEND_ARR[@]}"; do
    JOBS+=("$shape|$sweep|$base|$be")
  done
done < "$SOURCES_TXT"

N=${#JOBS[@]}
echo "Total jobs: $N  (backends=$BACKENDS)"

cd "$ROOT"
i=0
PIDS=(); LABELS=(); LOGS=()
for entry in "${JOBS[@]}"; do
  IFS='|' read -r shape sweep base be <<< "$entry"
  node="${NODE_ARR[$(( i % ${#NODE_ARR[@]} ))]}"
  if [[ "$be" == "vtp" ]]; then
    subdir="geodesic_distance"
  else
    subdir="geodesic_distance_mmp_debug"
  fi
  label="${shape}_${sweep}_${be}"
  log="$LOG_DIR/${label}.log"

  CMD=( "$PY" -u "$COMPUTE"
        --gaussian_output "$base"
        --shape "$shape"
        --data_root "$DATA_ROOT"
        --mesh_type gt
        --embed_gaussians
        --num_sources 64
        --current_sources 1
        --fps_seed 0
        --geodesic_method "$be"
        --output_subdir "$subdir"
        --n_jobs "$CPUS"
  )

  echo "[$((i+1))/$N] node=$node be=$be  $shape/$sweep  → $subdir  log=$log"
  if [[ "$DRY_RUN" == true ]]; then
    echo "    srun --nodelist=$node --cpus-per-task=$CPUS --time=$TIME ${CMD[*]}"
  else
    srun --nodelist="$node" \
         --cpus-per-task="$CPUS" \
         --time="$TIME" \
         --job-name="s5_${be}_${shape:0:6}" \
         --output="$log" --error="$log" \
         "${CMD[@]}" &
    PIDS+=("$!"); LABELS+=("$label"); LOGS+=("$log")
  fi
  i=$(( i + 1 ))
done

if [[ "$DRY_RUN" == true ]]; then
  echo "[DRY RUN] would dispatch $N jobs"
  exit 0
fi

echo ""
echo "Dispatched $N srun jobs.  PIDs: ${#PIDS[@]}"
echo "Live logs: $LOG_DIR"
echo "Use:  squeue -u \$USER | head"
echo ""
echo "(Not waiting — jobs run in background. Check completion via squeue.)"
