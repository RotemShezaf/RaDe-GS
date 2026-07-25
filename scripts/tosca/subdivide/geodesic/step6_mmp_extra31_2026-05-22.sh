#!/bin/bash
# Step 6 dispatcher (2026-05-22 campaign) — MMP extra 31 sources per shape.
#
# Builds on Step 5: each shape already has source #0 from the FPS pool
# (--num_sources 64 --fps_seed 0).  This script enqueues 31 ADDITIONAL
# srun jobs PER SHAPE, one per source index k ∈ [1..31], each computing
# exactly one source via --source_start k --source_end k+1.
#
# Backend:  MMP only        → writes to <base>/geodesic_distance_mmp_debug/
# Pool   :  --num_sources 64 --fps_seed 0   (identical to Step 5, so
#                                           source indices line up 1-to-1
#                                           with the same FPS pool)
# Range  :  --source_start k --source_end k+1, k=1..31
#
# Output : <base>/geodesic_distance_mmp_debug/gt_partial/
#              sources_batch_0_<k>_<k+1>.npz   (unique per k → no collision)
#          computation_metadata.json + mesh_batch_cache/ overwritten in-place
#          (deterministic from same inputs, race-tolerant).
#
# Totals : 28 shapes × 31 sources = 868 srun jobs, round-robin nodes.
#
# USAGE  : bash scripts/tosca/subdivide/geodesic/step6_mmp_extra31_2026-05-22.sh
#
# Flags  :
#   --dry_run         Print but do not launch.
#   --nodes LIST      Comma-separated nodelist (default: gipdeep7,9..14)
#   --cpus N          cpus-per-task (default: 4)
#   --time T          SLURM time limit per job (default: 04:00:00)
#   --shapes LIST     Comma-separated <shape>|<sweep> subset (default: all)
#   --src_start K     First source index to dispatch (default: 1)
#   --src_end K       Last  source index (exclusive) to dispatch (default: 32)

set -euo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
COMPUTE="$ROOT/GenerateData/compute_gaussian_geodesic_distances_tosca.py"
SOURCES_TXT="$ROOT/DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"
DATA_ROOT="$ROOT/TrainData/TOSCA/processed"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$ROOT/scripts/tosca/subdivide/geodesic/_step6_logs_$STAMP"

NODES="gipdeep7,gipdeep9,gipdeep10,gipdeep11,gipdeep12,gipdeep13,gipdeep14"
CPUS=4
TIME="04:00:00"
SHAPES_FILTER=""
SRC_START=1
SRC_END=32
DRY_RUN=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --dry_run)   DRY_RUN=true;       shift ;;
    --nodes)     NODES="$2";         shift 2 ;;
    --cpus)      CPUS="$2";          shift 2 ;;
    --time)      TIME="$2";          shift 2 ;;
    --shapes)    SHAPES_FILTER="$2"; shift 2 ;;
    --src_start) SRC_START="$2";     shift 2 ;;
    --src_end)   SRC_END="$2";       shift 2 ;;
    *) echo "Unknown opt $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$LOG_DIR"
echo "log_dir = $LOG_DIR"
echo "src range: [$SRC_START, $SRC_END)  →  $((SRC_END-SRC_START)) sources per shape"

IFS=',' read -ra NODE_ARR <<< "$NODES"

declare -A WANT=()
if [[ -n "$SHAPES_FILTER" ]]; then
  IFS=',' read -ra WA <<< "$SHAPES_FILTER"
  for k in "${WA[@]}"; do WANT["$k"]=1; done
fi

# Build job list:  (shape, sweep, base, k)  for k in [SRC_START, SRC_END)
JOBS=()
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  base="$line"
  shape=$(echo "$base" | grep -oP 'ncc_3d_texture/\K[^/]+')
  sweep=$(echo "$base" | awk -F'/' '{print $NF}')
  key="${shape}|${sweep}"
  if [[ ${#WANT[@]} -gt 0 && -z "${WANT[$key]+x}" ]]; then continue; fi
  for ((k=SRC_START; k<SRC_END; k++)); do
    JOBS+=("$shape|$sweep|$base|$k")
  done
done < "$SOURCES_TXT"

N=${#JOBS[@]}
echo "Total jobs: $N"

cd "$ROOT"
i=0
for entry in "${JOBS[@]}"; do
  IFS='|' read -r shape sweep base k <<< "$entry"
  node="${NODE_ARR[$(( i % ${#NODE_ARR[@]} ))]}"
  kp1=$((k + 1))
  label="${shape}_${sweep}_src${k}"
  log="$LOG_DIR/${label}.log"

  CMD=( "$PY" -u "$COMPUTE"
        --gaussian_output "$base"
        --shape "$shape"
        --data_root "$DATA_ROOT"
        --mesh_type gt
        --embed_gaussians
        --num_sources 64
        --fps_seed 0
        --source_start "$k"
        --source_end   "$kp1"
        --geodesic_method mmp
        --output_subdir geodesic_distance_mmp_debug
        --n_jobs "$CPUS"
  )

  if (( i < 3 || i % 50 == 0 )); then
    echo "[$((i+1))/$N] node=$node  $shape/$sweep  k=$k  log=$(basename "$log")"
  fi
  if [[ "$DRY_RUN" == true ]]; then
    if (( i < 3 )); then
      echo "    srun --nodelist=$node --cpus-per-task=$CPUS --time=$TIME ${CMD[*]}"
    fi
  else
    srun --nodelist="$node" \
         --cpus-per-task="$CPUS" \
         --time="$TIME" \
         --job-name="s6_${shape:0:5}_k${k}" \
         --output="$log" --error="$log" \
         "${CMD[@]}" &
  fi
  i=$(( i + 1 ))
done

if [[ "$DRY_RUN" == true ]]; then
  echo "[DRY RUN] would dispatch $N jobs"
  exit 0
fi

echo ""
echo "Dispatched $N srun jobs.  Logs: $LOG_DIR"
echo "Check:  squeue -u \$USER -h | wc -l"
echo ""
echo "(Background — not waiting.)"
