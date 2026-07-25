#!/usr/bin/env bash
# validate_spheres_tmux.sh — srun fan-out of validate_sphere.py over all shapes,
# then aggregate. --ring_sizes adds the EXACT max ring-size scan (for caps).
#
#   bash scripts/sphere_mesh/validate_spheres_tmux.sh [--num_shapes 80]
#       [--session sphere_val] [--max_parallel 16] [--ring_sizes] [--dry_run]
set -euo pipefail
cd "$(dirname "$0")/../.."               # repo root

NUM_SHAPES=80
SESSION="sphere_val"
MAX_PARALLEL=16
CPUS=4
TIME="02:00:00"
RING=""
DRY=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --num_shapes)   NUM_SHAPES="$2"; shift 2;;
    --session)      SESSION="$2"; shift 2;;
    --max_parallel) MAX_PARALLEL="$2"; shift 2;;
    --cpus)         CPUS="$2"; shift 2;;
    --time)         TIME="$2"; shift 2;;
    --ring_sizes)   RING="--ring_sizes"; shift;;
    --dry_run)      DRY="--dry_run"; shift;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done

LOGDIR="TrainData/Sphere/mesh_multilevel/_val_logs"
SHAPES_FILE=$(mktemp)
for i in $(seq 0 $((NUM_SHAPES - 1))); do echo "sphere$i"; done > "$SHAPES_FILE"

EXTRA=()
[[ -n "$DRY" ]] && EXTRA+=($DRY)

bash scripts/tosca/subdivide_mesh/srun_parallel.sh \
  --shapes_file "$SHAPES_FILE" \
  --session "$SESSION" --max_parallel "$MAX_PARALLEL" \
  --cpus "$CPUS" --time "$TIME" --logdir "$LOGDIR" --no_cat_first \
  --cmd "python scripts/sphere_mesh/validate_sphere.py --shape @SHAPE@ $RING" \
  "${EXTRA[@]}"

echo "After the tmux session finishes, aggregate with:"
echo "  python scripts/sphere_mesh/aggregate_sphere_report.py --expected $NUM_SHAPES"
