#!/usr/bin/env bash
# srun_parallel.sh — generic per-shape srun launcher for the cascade_ladder_rf_v2 rebuild.
# Auto-discovers FREE gipdeep nodes via `snode` (EXCLUDES gipdeep1/gipdeep7 — repo not
# mounted — and full nodes), round-robins ONE srun per shape across them (max_parallel
# pool), inside a DETACHED tmux session so the run survives the chat. Resumable: the
# per-shape driver is expected to no-op if its output already exists.
#
# The command template uses the literal token @SHAPE@ (replaced per shape). Example:
#   bash scripts/tosca/subdivide_mesh/srun_parallel.sh \
#     --shapes_file DataSets/.../all.txt --session geo_audit --cpus 8 --time 12:00:00 \
#     --logdir TrainData/TOSCA/mesh_multilevel/_audit_logs \
#     --cmd 'python -m GenerateData.tosca_mesh._audit_triangle_ineq_v2 --shape @SHAPE@'
#
#   # explicit nodes instead of auto:  --nodes "gipdeep6 gipdeep9 gipdeep12"
#   # dry run (print dispatch, no tmux): --dry_run
set -euo pipefail
cd "$(dirname "$0")/../../.."          # repo root

SHAPES_FILE=""
SHAPES=""                              # space-separated inline shapes (alt to --shapes_file)
NODES=""                               # explicit; empty => auto-discover via snode
EXCLUDE_NODES="gipdeep1 gipdeep7"      # repo NOT mounted here
MAX_PARALLEL=12
CPUS=8
TIME="12:00:00"
SESSION="srun_par"
LOGDIR="_srun_par_logs"
CMD=""
CAT_FIRST=1
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --shapes_file) SHAPES_FILE="$2"; shift 2;;
    --shapes) SHAPES="$2"; shift 2;;
    --nodes) NODES="$2"; shift 2;;
    --exclude_nodes) EXCLUDE_NODES="$2"; shift 2;;
    --max_parallel) MAX_PARALLEL="$2"; shift 2;;
    --cpus) CPUS="$2"; shift 2;;
    --time) TIME="$2"; shift 2;;
    --session) SESSION="$2"; shift 2;;
    --logdir) LOGDIR="$2"; shift 2;;
    --cmd) CMD="$2"; shift 2;;
    --no_cat_first) CAT_FIRST=0; shift;;
    --dry_run) DRY_RUN=1; shift;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
[[ -z "$CMD" ]] && { echo "ERROR: --cmd is required (use @SHAPE@ token)"; exit 2; }

# ---- shape list ----
if [[ -n "$SHAPES_FILE" ]]; then
  mapfile -t RAW < <(grep -vE '^\s*(#|$)' "$SHAPES_FILE" | awk '{print $1}' | cut -d/ -f1 | awk '!seen[$0]++')
elif [[ -n "$SHAPES" ]]; then
  read -ra RAW <<< "$SHAPES"
else
  echo "ERROR: provide --shapes_file or --shapes"; exit 2
fi
if [[ $CAT_FIRST -eq 1 ]]; then
  CATS=(); REST=()
  for s in "${RAW[@]}"; do [[ "$s" == cat* ]] && CATS+=("$s") || REST+=("$s"); done
  SHAPE_ARR=("${CATS[@]}" "${REST[@]}")
else
  SHAPE_ARR=("${RAW[@]}")
fi

# ---- node discovery ----
if [[ -z "$NODES" ]]; then
  # parse snode: "gipdeepN  Used: U  Free: F  Total: T ...". Keep nodes with Free>=CPUS,
  # not in EXCLUDE_NODES. Sort by most-free (desc).
  mapfile -t NODE_ARR < <(
    TERM=dumb snode 2>/dev/null | awk -v need="$CPUS" '
      /^gipdeep/ { node=$1; free=""
        for (i=1;i<=NF;i++) if ($i=="Free:") { free=$(i+1); break }
        if (free!="" && free+0>=need) print free, node }' \
    | sort -rn | awk '{print $2}' \
    | grep -vwFf <(printf '%s\n' $EXCLUDE_NODES) || true
  )
else
  read -ra NODE_ARR <<< "$NODES"
fi
[[ ${#NODE_ARR[@]} -eq 0 ]] && { echo "ERROR: no free mounted nodes found (snode). Pass --nodes."; exit 3; }

echo "[srun_par] ${#SHAPE_ARR[@]} shapes; nodes=[${NODE_ARR[*]}] max_parallel=$MAX_PARALLEL cpus=$CPUS time=$TIME"
echo "[srun_par] session=$SESSION logdir=$LOGDIR"
mkdir -p "$LOGDIR"

if [[ $DRY_RUN -eq 1 ]]; then
  i=0
  for s in "${SHAPE_ARR[@]}"; do
    node="${NODE_ARR[$((i % ${#NODE_ARR[@]}))]}"
    cmd="${CMD//@SHAPE@/$s}"
    echo "  srun --nodelist=$node --cpus-per-task=$CPUS --time=$TIME --job-name=${SESSION}_$s $cmd"
    i=$((i+1))
  done
  exit 0
fi

WORK=$(mktemp)
{
  echo 'set -e'
  echo "cd $(pwd)"
  echo 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate geo_splat'
  i=0
  for s in "${SHAPE_ARR[@]}"; do
    node="${NODE_ARR[$((i % ${#NODE_ARR[@]}))]}"
    cmd="${CMD//@SHAPE@/$s}"
    echo "srun --nodelist=$node --cpus-per-task=$CPUS --time=$TIME --job-name=${SESSION}_$s \
$cmd > $LOGDIR/$s.log 2>&1 &"
    echo "while [[ \$(jobs -r | wc -l) -ge $MAX_PARALLEL ]]; do sleep 5; done"
    i=$((i+1))
  done
  echo 'wait'
  echo "echo ALL_DONE > $LOGDIR/_ALL_DONE"
} > "$WORK"

tmux new-session -d -s "$SESSION" "bash $WORK"
echo "[srun_par] dispatched in tmux '$SESSION'. Attach: tmux attach -t $SESSION"
echo "[srun_par] logs: $LOGDIR/<shape>.log ; done marker: $LOGDIR/_ALL_DONE"
