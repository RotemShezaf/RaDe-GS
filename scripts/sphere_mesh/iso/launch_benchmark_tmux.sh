#!/usr/bin/env bash
# launch_benchmark_tmux.sh — srun fan-out of the sphere_iso Phase-1 benchmark.
# One CPU srun per combo token, round-robined over free gipdeep nodes (auto via
# snode), detached tmux, resumable (done combos are skipped).
#
#   bash scripts/sphere_mesh/iso/launch_benchmark_tmux.sh [--session iso_bench]
#       [--max_parallel 24] [--cpus 8] [--time 01:30:00]
#       [--nodes "gipdeep7 gipdeep9"] [--dry_run]
set -euo pipefail
cd "$(dirname "$0")/../../.."            # repo root

SESSION="iso_bench"
MAX_PARALLEL=24
CPUS=8
TIME="01:30:00"
NODES=""
DRY=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --session)      SESSION="$2"; shift 2;;
    --max_parallel) MAX_PARALLEL="$2"; shift 2;;
    --cpus)         CPUS="$2"; shift 2;;
    --time)         TIME="$2"; shift 2;;
    --nodes)        NODES="$2"; shift 2;;
    --dry_run)      DRY="--dry_run"; shift;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done

OUT_DIR="TrainData/Sphere/_iso_benchmark"
LOGDIR="$OUT_DIR/_logs"
mkdir -p "$LOGDIR"

# resumable: skip combos whose JSON already exists
COMBOS_FILE=$(mktemp)
python scripts/sphere_mesh/iso/benchmark_iso_methods.py --list | while read -r t; do
  [[ -f "$OUT_DIR/${t//:/_}.json" ]] || echo "$t"
done > "$COMBOS_FILE"
echo "$(wc -l < "$COMBOS_FILE") combos to run (existing JSONs skipped)"

EXTRA=()
[[ -n "$NODES" ]] && EXTRA+=(--nodes "$NODES")
[[ -n "$DRY" ]] && EXTRA+=($DRY)

bash scripts/tosca/subdivide_mesh/srun_parallel.sh \
  --shapes_file "$COMBOS_FILE" \
  --session "$SESSION" --max_parallel "$MAX_PARALLEL" \
  --cpus "$CPUS" --time "$TIME" --logdir "$LOGDIR" --no_cat_first \
  --cmd 'python scripts/sphere_mesh/iso/benchmark_iso_methods.py --combo @SHAPE@' \
  "${EXTRA[@]}"
