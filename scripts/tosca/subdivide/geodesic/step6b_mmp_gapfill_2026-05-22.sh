#!/bin/bash
# Step 6b dispatcher — gap-fill MMP sources after Step 6 first pass.
#
# Usage:
#   bash step6b_mmp_gapfill_2026-05-22.sh [--dry_run] [--chunk N]
#                                         [--cpus N] [--time T]
#                                         [--shapes shape|sweep,...]
#                                         [--max_chunks N] [--plan FILE]
#
# What it does:
#   1. Calls _plan_step6b_gapfill.py to compute per-shape missing-slot lists
#      (slots = canonical FPS pool of 32 sources from num_sources=64, seed=0).
#   2. For each shape, groups its missing slots into chunks of CHUNK (default 8),
#      one srun per chunk. Each chunk covers [min(slots), max(slots)+1) — note
#      compute_gaussian_geodesic_distances_tosca picks the FPS-pool slot RANGE
#      so it will redo any already-present slots inside that range as well
#      (safe overwrite: same input → same npz filename, race-tolerant).
#   3. Each srun is RIGHT-SIZED:
#        --cpus-per-task=$n_in            # actual count of missing slots
#        --n_jobs=$((n_in + 1))           # +1 main thread
#        --time=$TIME                     # default 12h
#        --nodelist=$NODE                 # manual round-robin (see NODES below)
#      So a chunk with 3 missing only books 3 CPUs (not full CHUNK=8).
#
# Output target: <base>/geodesic_distance_mmp_debug/gt_partial/
# Pool         : --num_sources 64 --fps_seed 0  (matches Step 5/6)

set -euo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
COMPUTE="$ROOT/GenerateData/compute_gaussian_geodesic_distances_tosca.py"
DATA_ROOT="$ROOT/TrainData/TOSCA/processed"
PLANNER="$ROOT/scripts/tosca/subdivide/geodesic/_plan_step6b_gapfill.py"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$ROOT/scripts/tosca/subdivide/geodesic/_step6b_logs_$STAMP"

CHUNK=8
CPUS=8                                # legacy/upper-bound; per-chunk cpus = min(CPUS, n_in)
TIME="12:00:00"
# Manual round-robin nodelist (high free-CPU + high RAM at time of dispatch).
# Reorder to put high-capacity nodes first so big meshes land on them.
NODES=(gipdeep9 gipdeep13 gipdeep14 gipdeep12 gipdeep10 gipdeep7)
SHAPES_FILTER=""
DRY_RUN=false
MAX_CHUNKS=0
EXTERNAL_PLAN=""

while [[ $# -gt 0 ]]; do
  case $1 in
    --dry_run)    DRY_RUN=true;       shift ;;
    --chunk)      CHUNK="$2";         shift 2 ;;
    --cpus)       CPUS="$2";          shift 2 ;;
    --time)       TIME="$2";          shift 2 ;;
    --shapes)     SHAPES_FILTER="$2"; shift 2 ;;
    --max_chunks) MAX_CHUNKS="$2";    shift 2 ;;
    --plan)       EXTERNAL_PLAN="$2"; shift 2 ;;
    *) echo "Unknown opt $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$LOG_DIR"
echo "log_dir       = $LOG_DIR"
echo "chunk         = $CHUNK sources/srun (max; cpus right-sized per chunk)"
echo "cpus cap      = $CPUS  (per-chunk cpus = max(2, min(CPUS, n_missing)))"
echo "time          = $TIME"
echo "nodes         = ${NODES[*]}  (manual round-robin)"
[[ -n "$SHAPES_FILTER" ]] && echo "shapes        = $SHAPES_FILTER"

# -------- build plan --------
PLAN_FILE="$LOG_DIR/gap_plan.json"
if [[ -n "$EXTERNAL_PLAN" ]]; then
  cp "$EXTERNAL_PLAN" "$PLAN_FILE"
  echo "reusing plan: $EXTERNAL_PLAN"
else
  echo "building gap plan ..."
  "$PY" "$PLANNER" --out "$PLAN_FILE" \
                   ${SHAPES_FILTER:+--shapes "$SHAPES_FILTER"}
fi

# -------- expand plan into chunks via Python, emit one TSV line per chunk --------
CHUNKS_FILE="$LOG_DIR/chunks.tsv"
"$PY" - "$PLAN_FILE" "$CHUNK" > "$CHUNKS_FILE" <<'PYEOF'
import json, sys
plan_file, chunk_str = sys.argv[1], sys.argv[2]
CHUNK = int(chunk_str)
plan = json.loads(open(plan_file).read())
for p in plan:
    miss = p["missing_slots"]
    if not miss:
        continue
    for start in range(0, len(miss), CHUNK):
        group = miss[start:start+CHUNK]
        a, b = min(group), max(group) + 1
        # TSV: shape \t sweep \t base \t src_start \t src_end \t n_in_chunk
        print(f"{p['shape']}\t{p['sweep']}\t{p['base']}\t{a}\t{b}\t{len(group)}")
PYEOF

n_chunks=$(wc -l < "$CHUNKS_FILE")
echo "total chunks to dispatch: $n_chunks"
echo

# -------- dispatch loop --------
cd "$ROOT"
i=0
while IFS=$'\t' read -r shape sweep base src_start src_end n_in; do
  # Right-size cpus to actual missing-slot count (min 2: 1 worker + 1 main).
  cpus=$n_in
  (( cpus < 2 )) && cpus=2
  (( cpus > CPUS )) && cpus=$CPUS
  njobs=$((cpus + 1))

  # Manual node round-robin.
  node="${NODES[$(( i % ${#NODES[@]} ))]}"

  label="${shape}_${sweep}_slots_${src_start}_${src_end}"
  log="$LOG_DIR/${label}.log"

  CMD=( "$PY" -u "$COMPUTE"
        --gaussian_output "$base"
        --shape "$shape"
        --data_root "$DATA_ROOT"
        --mesh_type gt
        --embed_gaussians
        --num_sources 64
        --fps_seed 0
        --source_start "$src_start"
        --source_end   "$src_end"
        --geodesic_method mmp
        --output_subdir geodesic_distance_mmp_debug
        --n_jobs "$njobs"
  )

  if (( i < 5 || i % 20 == 0 )); then
    echo "  [$((i+1))/$n_chunks] $shape/$sweep  slots=[$src_start..$src_end) (miss=$n_in, cpus=$cpus, node=$node)"
  fi

  if [[ "$DRY_RUN" == true ]]; then
    if (( i < 3 )); then
      echo "      srun --nodelist=$node --cpus-per-task=$cpus --time=$TIME ${CMD[*]}"
    fi
  else
    srun --nodelist="$node" \
         --cpus-per-task="$cpus" \
         --time="$TIME" \
         --job-name="s6b_${shape:0:5}_${src_start}" \
         --output="$log" --error="$log" \
         "${CMD[@]}" &
  fi

  i=$((i + 1))
  if (( MAX_CHUNKS > 0 && i >= MAX_CHUNKS )); then
    echo "  [stopped early: --max_chunks=$MAX_CHUNKS]"
    break
  fi
done < "$CHUNKS_FILE"

echo
if [[ "$DRY_RUN" == true ]]; then
  echo "[DRY RUN] no jobs dispatched. Plan: $PLAN_FILE   Chunks: $CHUNKS_FILE"
else
  echo "Dispatched $i srun jobs (backgrounded). Logs in $LOG_DIR"
  echo "Check: squeue -u \$USER -h | wc -l"
fi
