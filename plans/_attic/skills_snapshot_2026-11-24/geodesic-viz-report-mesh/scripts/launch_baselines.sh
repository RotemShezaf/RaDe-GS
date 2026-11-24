#!/usr/bin/env bash
# launch_baselines.sh — dispatch baseline geodesic computation across the cluster.
#
# One srun job per shape × method (each job loops the requested levels), using
# the repo's generic scripts/tosca/subdivide_mesh/srun_parallel.sh: free-node
# auto-discovery via snode (excl. gipdeep1/gipdeep7), round-robin dispatch in a
# detached tmux session per method, resumable (compute_baselines.py no-ops on
# cached sources).
#
# Usage:
#   bash launch_baselines.sh --eval_dir <eval_output_dir> \
#     [--mesh_root PATH] [--methods "vtp fmm heat"] [--levels 1-7] \
#     [--shapes "dog0 cat0"] [--shapes_file F] [--nodes "gipdeep10 gipdeep12"] \
#     [--cpus 8] [--time 6:00:00] [--max_parallel 12] [--session geo_bl] \
#     [--num_sources 4] [--seed 42] [--force] [--dry_run]
#
# Monitor:  tmux attach -t <session>_<method>
# Done:     <eval_dir>/report_mesh/_baseline_logs/<method>/_ALL_DONE
set -euo pipefail

SKILL_SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${RADEGS_ROOT:-/home/rotem.shezaf/RaDe-GS}"
SRUN_PAR="$REPO_ROOT/scripts/tosca/subdivide_mesh/srun_parallel.sh"

EVAL_DIR=""
MESH_ROOT="$REPO_ROOT/TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf"
METHODS="vtp fmm heat"
LEVELS="1-7"
SHAPES=""
SHAPES_FILE=""
NODES=""
CPUS=8
TIME="6:00:00"
MAX_PARALLEL=12
SESSION="geo_bl"
NUM_SOURCES=4
SEED=42
FORCE=""
DRY_RUN=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --eval_dir)     EVAL_DIR="$2";     shift 2;;
    --mesh_root)    MESH_ROOT="$2";    shift 2;;
    --methods)      METHODS="$2";      shift 2;;
    --levels)       LEVELS="$2";       shift 2;;
    --shapes)       SHAPES="$2";       shift 2;;
    --shapes_file)  SHAPES_FILE="$2";  shift 2;;
    --nodes)        NODES="$2";        shift 2;;
    --cpus)         CPUS="$2";         shift 2;;
    --time)         TIME="$2";         shift 2;;
    --max_parallel) MAX_PARALLEL="$2"; shift 2;;
    --session)      SESSION="$2";      shift 2;;
    --num_sources)  NUM_SOURCES="$2";  shift 2;;
    --seed)         SEED="$2";         shift 2;;
    --force)        FORCE="--force";   shift;;
    --dry_run)      DRY_RUN="--dry_run"; shift;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
[[ -z "$EVAL_DIR" ]] && { echo "ERROR: --eval_dir is required"; exit 2; }
[[ -x "$SRUN_PAR" || -f "$SRUN_PAR" ]] || { echo "ERROR: missing $SRUN_PAR"; exit 2; }

# Default shape list: every shape dir in the dataset root.
TMP_SHAPES=""
if [[ -z "$SHAPES" && -z "$SHAPES_FILE" ]]; then
  TMP_SHAPES=$(mktemp)
  find "$MESH_ROOT" -mindepth 1 -maxdepth 1 -type d ! -name '_*' -printf '%f\n' \
    | sort > "$TMP_SHAPES"
  SHAPES_FILE="$TMP_SHAPES"
fi

for M in $METHODS; do
  LOGDIR="$EVAL_DIR/report_mesh/_baseline_logs/$M"
  CMD="python $SKILL_SCRIPTS/compute_baselines.py --shape @SHAPE@ --methods $M \
--levels $LEVELS --eval_dir $EVAL_DIR --mesh_root $MESH_ROOT \
--num_sources $NUM_SOURCES --seed $SEED $FORCE"
  echo "=== launching method '$M' (session ${SESSION}_${M}) ==="
  bash "$SRUN_PAR" \
    ${SHAPES_FILE:+--shapes_file "$SHAPES_FILE"} \
    ${SHAPES:+--shapes "$SHAPES"} \
    ${NODES:+--nodes "$NODES"} \
    --max_parallel "$MAX_PARALLEL" --cpus "$CPUS" --time "$TIME" \
    --session "${SESSION}_${M}" --logdir "$LOGDIR" \
    ${DRY_RUN} \
    --cmd "$CMD"
done

[[ -n "$TMP_SHAPES" ]] && rm -f "$TMP_SHAPES"
echo "=== all methods dispatched ==="
