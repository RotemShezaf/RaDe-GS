#!/bin/bash
# Step 6c dispatcher — one srun per missing source (n_jobs=1, fully sequential).
#
# Why: Step 6b 8-worker jobs (multiprocessing.Pool) all hung at
# "Dispatching 8 batches across 8 processes" — likely fork-safety / RAM /
# OMP issue in the parallel pipeline. 1-source/1-job avoids the parallel
# path entirely (see helper.py line 247: n_jobs=1 → sequential).
#
# Usage:
#   bash step6c_mmp_1src_dispatcher_2026-05-22.sh [--dry_run]
#                                                 [--throttle N]
#                                                 [--time T]
#                                                 [--plan FILE]
#                                                 [--shapes filter]
#
# Strategy: sbatch --array=1-N%THROTTLE; each task picks a row from chunks.tsv
# Resources per task: cpus=1, mem=auto, time=4:00:00 by default.

set -euo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
PLANNER="$ROOT/scripts/tosca/subdivide/geodesic/_plan_step6b_gapfill.py"
JOBSCRIPT="$ROOT/scripts/tosca/subdivide/geodesic/step6c_mmp_1src_jobscript.sh"
STAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$ROOT/scripts/tosca/subdivide/geodesic/_step6c_logs_$STAMP"

THROTTLE=50
TIME="4:00:00"
SHAPES_FILTER=""
DRY_RUN=false
EXTERNAL_PLAN=""
# High-RAM nodes (preferred for big meshes; OK for small too).
NODES="gipdeep10,gipdeep12,gipdeep13,gipdeep14,gipdeep9,gipdeep7"

while [[ $# -gt 0 ]]; do
  case $1 in
    --dry_run)    DRY_RUN=true;       shift ;;
    --throttle)   THROTTLE="$2";      shift 2 ;;
    --time)       TIME="$2";          shift 2 ;;
    --shapes)     SHAPES_FILTER="$2"; shift 2 ;;
    --plan)       EXTERNAL_PLAN="$2"; shift 2 ;;
    --nodes)      NODES="$2";         shift 2 ;;
    *) echo "Unknown opt $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$LOG_DIR"
echo "log_dir       = $LOG_DIR"
echo "throttle      = $THROTTLE (max concurrent tasks)"
echo "time          = $TIME"
echo "nodes         = $NODES"
[[ -n "$SHAPES_FILTER" ]] && echo "shapes        = $SHAPES_FILTER"

# -------- build / load plan --------
PLAN_FILE="$LOG_DIR/gap_plan.json"
if [[ -n "$EXTERNAL_PLAN" ]]; then
  cp "$EXTERNAL_PLAN" "$PLAN_FILE"
  echo "reusing plan: $EXTERNAL_PLAN"
else
  echo "building gap plan ..."
  "$PY" "$PLANNER" --out "$PLAN_FILE" \
                   ${SHAPES_FILTER:+--shapes "$SHAPES_FILTER"} \
                   > "$LOG_DIR/_planner.log" 2>&1
  echo "  planner log: $LOG_DIR/_planner.log"
fi

# -------- expand into 1 task per missing slot --------
TSV_FILE="$LOG_DIR/tasks.tsv"
"$PY" - "$PLAN_FILE" > "$TSV_FILE" <<'PYEOF'
import json, sys
plan = json.loads(open(sys.argv[1]).read())
for p in plan:
    for slot in p["missing_slots"]:
        # TSV: shape \t sweep \t base \t slot
        print(f"{p['shape']}\t{p['sweep']}\t{p['base']}\t{slot}")
PYEOF

n_tasks=$(wc -l < "$TSV_FILE")
echo "total tasks (1 src each): $n_tasks"
echo

if (( n_tasks == 0 )); then
  echo "Nothing to do."
  exit 0
fi

# -------- preview first / last 3 --------
echo "first 3 tasks:"
head -3 "$TSV_FILE" | awk -F'\t' '{printf "  [%d] %s/%s slot=%s\n", NR, $1, $2, $4}'
echo "last 3 tasks:"
tail -3 "$TSV_FILE" | awk -F'\t' '{printf "  %s/%s slot=%s\n", $1, $2, $4}'
echo

if [[ "$DRY_RUN" == true ]]; then
  echo "[DRY RUN] sbatch command would be:"
  echo "  sbatch --array=1-${n_tasks}%${THROTTLE} \\"
  echo "         --cpus-per-task=1 --time=$TIME \\"
  echo "         --job-name=s6c \\"
  echo "         --nodelist=$NODES \\"
  echo "         --output=$LOG_DIR/task_%A_%a.log --error=$LOG_DIR/task_%A_%a.log \\"
  echo "         --export=ALL,TSV_FILE=$TSV_FILE \\"
  echo "         $JOBSCRIPT"
  exit 0
fi

# -------- dispatch via sbatch --array --------
chmod +x "$JOBSCRIPT"
jobid=$(sbatch --parsable \
    --array=1-${n_tasks}%${THROTTLE} \
    --cpus-per-task=1 \
    --time="$TIME" \
    --job-name=s6c \
    --nodelist="$NODES" \
    --output="$LOG_DIR/task_%A_%a.log" \
    --error="$LOG_DIR/task_%A_%a.log" \
    --export=ALL,TSV_FILE="$TSV_FILE" \
    "$JOBSCRIPT")

echo "Submitted array job $jobid with $n_tasks tasks (throttle=$THROTTLE)"
echo "Monitor: squeue -u \$USER -j $jobid -h | wc -l"
echo "Logs:    $LOG_DIR/task_${jobid}_*.log"
echo "$jobid" > "$LOG_DIR/_array_jobid.txt"
